"""Phase 1.27 & 2X: Windows-native Restic artifact manager for Aegis."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from ml_research.manifest import sha256_file
from ml_research.phase120.freeze_and_registry import (
    TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
    verify_research_freeze,
)

SCHEMA_VERSION = "aegis_artifact_v1"
BACKUP_PROFILES = ("frozen_portfolio", "source_data", "complete_workspace")
REMOTE_SCHEMES = (
    "s3:",
    "sftp:",
    "rest:",
    "rclone:",
    "b2:",
    "azure:",
    "gs:",
    "http://",
    "https://",
)
TEMP_SENTINEL_SUFFIXES = (".tmp", ".partial", ".lock", ".writing")
REGENERABLE_CACHE_REL = "aegis-research/data_local/cache"
BOUND_CACHE_FILES = (
    "aegis-research/data_local/cache/phase19_wave2/circadian_baseline.npz",
    "aegis-research/data_local/cache/phase19_wave2/selected_contract.json",
)
CRITICAL_FREEZE_MANIFEST_REL = (
    "aegis-research/data_local/reports/"
    "phase120_research_freeze_manifest_private.json"
)
EVAL_REGISTRY_REL = (
    "aegis-research/data_local/reports/evaluation_history_registry_private.json"
)


class ArtifactManagerError(RuntimeError):
    """Structured error with deterministic exit code and safe message."""

    def __init__(self, code: str, message: str, exit_code: int = 1) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.exit_code = exit_code


def _scrub_secret(text: str, secret: str | None) -> str:
    if not secret:
        return text
    return text.replace(secret, "<REDACTED_SECRET>")


def _is_remote_repo(repo: str) -> bool:
    low = repo.strip().lower()
    return any(low.startswith(s) for s in REMOTE_SCHEMES)


def find_restic_binary(explicit: str | None = None) -> Path:
    """Locate restic.exe on Windows or POSIX without requiring shell restart."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_bin = os.environ.get("AEGIS_RESTIC_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    which_bin = shutil.which("restic")
    if which_bin:
        candidates.append(Path(which_bin))
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        la = Path(local_app)
        candidates.append(la / "Microsoft/WinGet/Links/restic.exe")
        pkg_root = la / "Microsoft/WinGet/Packages"
        if pkg_root.is_dir():
            candidates.extend(
                sorted(pkg_root.glob("restic.restic_*/restic*.exe"))
            )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise ArtifactManagerError(
        "RESTIC_NOT_FOUND",
        "Restic binary not found. Install via winget (`winget install "
        "restic.restic`) or set AEGIS_RESTIC_BIN.",
        exit_code=2,
    )


def _build_restic_env(
    repo: str,
    password_file: Path | None = None,
    *,
    authorize_remote: bool = False,
) -> tuple[dict[str, str], str | None]:
    if _is_remote_repo(repo) and not authorize_remote:
        raise ArtifactManagerError(
            "REMOTE_DESTINATION_UNAUTHORIZED",
            "Remote backup destination rejected. Pass --authorize-remote "
            "after explicit owner authorization.",
            exit_code=3,
        )
    env = dict(os.environ)
    env["RESTIC_REPOSITORY"] = repo
    secret_val: str | None = env.get("RESTIC_PASSWORD")
    if password_file is not None:
        pf = Path(password_file).resolve()
        if not pf.is_file():
            raise ArtifactManagerError(
                "PASSWORD_FILE_MISSING",
                f"Password file not found: {pf.name}",
                exit_code=4,
            )
        env["RESTIC_PASSWORD_FILE"] = str(pf)
        env.pop("RESTIC_PASSWORD", None)
        secret_val = pf.read_text(encoding="utf-8").strip()
    elif not env.get("RESTIC_PASSWORD_FILE") and not secret_val:
        raise ArtifactManagerError(
            "CREDENTIALS_MISSING",
            "Provide --password-file or set RESTIC_PASSWORD_FILE / "
            "RESTIC_PASSWORD in environment.",
            exit_code=4,
        )
    return env, secret_val


def _run_restic(
    restic_bin: Path,
    args: list[str],
    env: dict[str, str],
    secret: str | None,
    *,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [str(restic_bin), *args],
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err = _scrub_secret((proc.stderr or proc.stdout or "").strip(), secret)
        low = err.lower()
        if "wrong password" in low or "no key found" in low:
            raise ArtifactManagerError(
                "INCORRECT_PASSWORD",
                "Restic rejected repository credentials (wrong password).",
                exit_code=5,
            )
        if "snapshot" in low and ("not found" in low or "no matching" in low):
            raise ArtifactManagerError(
                "SNAPSHOT_NOT_FOUND",
                f"Requested snapshot not found: {err}",
                exit_code=6,
            )
        raise ArtifactManagerError(
            "RESTIC_COMMAND_FAILED",
            f"Restic failed ({proc.returncode}): {err}",
            exit_code=7,
        )
    return proc


def _git_head(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return "unknown"


def _dir_stats(path: Path) -> tuple[int, int]:
    files = 0
    total = 0
    if path.is_file():
        return 1, path.stat().st_size
    if not path.is_dir():
        return 0, 0
    for dp, _, fns in os.walk(path):
        for fn in fns:
            fp = Path(dp) / fn
            try:
                total += fp.stat().st_size
                files += 1
            except OSError:
                continue
    return files, total


def _frozen_portfolio_rel_paths(repo_root: Path) -> list[str]:
    rel_paths = [
        "aegis-research/models_local/phase19_baseline_epoch",
        "aegis-research/models_local/frozen_phase1_3",
        "aegis-research/data_local/freeze/phase15_epoch",
        "aegis-research/data_local/models/phase119_arm_b_v1",
        "aegis-research/data_local/models/phase119_arm_c_v1",
        "aegis-research/data_local/models/phase119_arm_n_v1",
        "aegis-research/data_local/models/reliability_method_c_v2",
        CRITICAL_FREEZE_MANIFEST_REL,
        EVAL_REGISTRY_REL,
        "aegis-research/data_local/processed_v2",
        "aegis-research/data_local/phase114_real_eval",
        "aegis-research/data_local/phase119_predictions",
        *BOUND_CACHE_FILES,
    ]
    fm_path = repo_root / CRITICAL_FREEZE_MANIFEST_REL
    if fm_path.is_file():
        fm = json.loads(fm_path.read_text(encoding="utf-8"))
        for k in sorted(fm.get("bound_files", {}).keys()):
            rel = f"aegis-research/{str(k).replace(chr(92), '/')}"
            if not any(rel == p or rel.startswith(p + "/") for p in rel_paths):
                rel_paths.append(rel)
    return rel_paths


def _source_data_rel_paths(repo_root: Path) -> list[str]:
    candidates = [
        "apple_health_export",
        "glooko_export",
        "aegis_shadow_export",
        "aegis-research/apple_health_export",
        "aegis-research/glooko_export",
        "aegis-research/aegis_shadow_export",
        "aegis-research/data_local/processed",
        "aegis-research/data_local/processed_v2",
        "aegis-research/data_local/processed_glooko_v1",
        "aegis-research/data_local/processed_glooko_v2",
        "aegis-research/data_local/processed_glooko_v3",
        "aegis-research/data_local/processed_glooko_v4",
        "aegis-research/data_local/reports",
    ]
    return [c for c in candidates if (repo_root / c).exists()]


def resolve_profile_paths(
    repo_root: Path,
    profile: str,
    *,
    include_regenerable_cache: bool = False,
) -> tuple[list[str], list[str]]:
    """Return (include_rel_paths, exclude_patterns) for a backup profile."""
    if profile not in BACKUP_PROFILES:
        raise ArtifactManagerError(
            "INVALID_PROFILE",
            f"Unknown profile '{profile}'. Expected one of {BACKUP_PROFILES}.",
            exit_code=2,
        )
    if profile == "frozen_portfolio":
        inc = [
            p
            for p in _frozen_portfolio_rel_paths(repo_root)
            if (repo_root / p).exists()
        ]
        return inc, []
    if profile == "source_data":
        return _source_data_rel_paths(repo_root), [
            "aegis-research/data_local/reports/phase127_*",
        ]

    # complete_workspace
    inc_set = set(_frozen_portfolio_rel_paths(repo_root))
    inc_set.update(_source_data_rel_paths(repo_root))
    for base_rel in (
        "aegis-research/models_local",
        "aegis-research/data_local",
    ):
        base = repo_root / base_rel
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir()):
            rel = child.relative_to(repo_root).as_posix()
            if rel == REGENERABLE_CACHE_REL and not include_regenerable_cache:
                continue
            if child.name.startswith("phase127_"):
                continue
            inc_set.add(rel)
    inc = sorted(p for p in inc_set if (repo_root / p).exists())
    excludes = [
        "aegis-research/data_local/phase127_*",
        "*.restic-pass",
        "*.restic-key",
    ]
    return inc, excludes


def collect_inventory(repo_root: Path) -> dict[str, Any]:
    """Inventory private artifact categories without exposing sensitive rows."""
    root = Path(repo_root).resolve()
    categories = [
        (
            "models_local",
            "aegis-research/models_local",
            "mixed_frozen_and_legacy",
        ),
        (
            "data_local_cache",
            REGENERABLE_CACHE_REL,
            "regenerable_except_2_bound",
        ),
        (
            "data_local_freeze",
            "aegis-research/data_local/freeze",
            "irreplaceable_frozen",
        ),
        (
            "data_local_models",
            "aegis-research/data_local/models",
            "irreplaceable_frozen",
        ),
        (
            "data_local_processed",
            "aegis-research/data_local/processed",
            "regenerable_from_raw",
        ),
        (
            "data_local_processed_v2",
            "aegis-research/data_local/processed_v2",
            "irreplaceable_or_pinned",
        ),
        (
            "data_local_processed_glooko",
            "aegis-research/data_local/processed_glooko_v2",
            "regenerable_from_raw",
        ),
        (
            "data_local_eval_archives",
            "aegis-research/data_local/phase114_real_eval",
            "irreplaceable_frozen_eval",
        ),
        (
            "data_local_p119_preds",
            "aegis-research/data_local/phase119_predictions",
            "irreplaceable_frozen_eval",
        ),
        (
            "data_local_reports",
            "aegis-research/data_local/reports",
            "irreplaceable_registry_and_manifests",
        ),
        (
            "apple_health_export",
            "apple_health_export",
            "irreplaceable_raw_source",
        ),
        ("glooko_export", "glooko_export", "irreplaceable_raw_source"),
        (
            "aegis_shadow_export",
            "aegis_shadow_export",
            "irreplaceable_raw_source",
        ),
    ]
    items = []
    for name, rel, cls in categories:
        p = root / rel
        fc, b = _dir_stats(p)
        items.append(
            {
                "category": name,
                "relative_path": rel,
                "present": p.exists(),
                "classification": cls,
                "file_count": fc,
                "logical_bytes": b,
            }
        )
    prof_summary = {}
    for prof in BACKUP_PROFILES:
        inc, _ = resolve_profile_paths(root, prof)
        fc_sum = 0
        b_sum = 0
        for rel in inc:
            fc, b = _dir_stats(root / rel)
            fc_sum += fc
            b_sum += b
        prof_summary[prof] = {
            "path_count": len(inc),
            "file_count": fc_sum,
            "logical_bytes": b_sum,
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "git_head": _git_head(root),
        "categories": items,
        "profiles": prof_summary,
        "freeze_manifest_present": (
            root / CRITICAL_FREEZE_MANIFEST_REL
        ).is_file(),
        "evaluation_registry_present": (root / EVAL_REGISTRY_REL).is_file(),
    }


def _check_quiescent(repo_root: Path, rel_paths: list[str]) -> dict[str, str]:
    """Ensure no temp/lock files and capture critical pre-backup hashes."""
    for rel in rel_paths:
        p = repo_root / rel
        if p.is_file():
            if any(p.name.endswith(s) for s in TEMP_SENTINEL_SUFFIXES):
                raise ArtifactManagerError(
                    "WORKSPACE_NOT_QUIESCENT",
                    f"Active temporary/lock file detected: {rel}",
                    exit_code=8,
                )
        elif p.is_dir():
            for dp, _, fns in os.walk(p):
                for fn in fns:
                    if any(fn.endswith(s) for s in TEMP_SENTINEL_SUFFIXES):
                        raise ArtifactManagerError(
                            "WORKSPACE_NOT_QUIESCENT",
                            f"Active temporary/lock file detected in {rel}",
                            exit_code=8,
                        )
    crit_hashes: dict[str, str] = {}
    for crit in (CRITICAL_FREEZE_MANIFEST_REL, EVAL_REGISTRY_REL):
        cp = repo_root / crit
        if cp.is_file():
            crit_hashes[crit] = sha256_file(cp)
    return crit_hashes


def _parse_tags(tags: list[str] | None) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for t in tags or []:
        if ":" in t:
            k, v = t.split(":", 1)
            parsed[k] = v
    return parsed


def _list_snapshots_raw(
    restic_bin: Path, env: dict[str, str], secret: str | None
) -> list[dict[str, Any]]:
    proc = _run_restic(restic_bin, ["snapshots", "--json"], env, secret)
    raw = proc.stdout.strip()
    return json.loads(raw) if raw else []


def list_snapshots(
    repo: str,
    *,
    password_file: Path | None = None,
    authorize_remote: bool = False,
    restic_bin: Path | None = None,
) -> list[dict[str, Any]]:
    """List Restic snapshots with parsed Aegis metadata tags."""
    rbin = restic_bin or find_restic_binary()
    env, secret = _build_restic_env(
        repo, password_file, authorize_remote=authorize_remote
    )
    snaps = _list_snapshots_raw(rbin, env, secret)
    out = []
    for s in snaps:
        tags = _parse_tags(s.get("tags"))
        out.append(
            {
                "id": s.get("short_id") or str(s.get("id", ""))[:8],
                "full_id": s.get("id"),
                "time": s.get("time"),
                "profile": tags.get("profile", "unknown"),
                "generation": tags.get("generation", "unknown"),
                "source_rev": tags.get("source_rev", "unknown"),
                "freeze_sha256": tags.get("freeze", "unknown"),
                "schema": tags.get("schema", "unknown"),
            }
        )
    return out


def backup_workspace(
    repo_root: Path,
    repo: str,
    *,
    profile: str = "frozen_portfolio",
    password_file: Path | None = None,
    init_repo: bool = False,
    include_regenerable_cache: bool = False,
    authorize_remote: bool = False,
    verify_freeze_before_backup: bool = True,
    restic_bin: Path | None = None,
) -> dict[str, Any]:
    """Create a consistent, encrypted incremental Restic snapshot."""
    root = Path(repo_root).resolve()
    rbin = restic_bin or find_restic_binary()
    env, secret = _build_restic_env(
        repo, password_file, authorize_remote=authorize_remote
    )
    if init_repo:
        if not (Path(repo) / "config").exists():
            _run_restic(rbin, ["init"], env, secret)

    inc, excludes = resolve_profile_paths(
        root, profile, include_regenerable_cache=include_regenerable_cache
    )
    if not inc:
        raise ArtifactManagerError(
            "NOTHING_TO_BACKUP",
            f"No existing artifacts found for profile '{profile}'.",
            exit_code=9,
        )

    pre_hashes = _check_quiescent(root, inc)
    freeze_sha = "none"
    if profile in ("frozen_portfolio", "complete_workspace"):
        if verify_freeze_before_backup:
            fv = verify_research_freeze(
                root / "aegis-research", verify_epoch_tree=True
            )
            if not fv.get("verified"):
                raise ArtifactManagerError(
                    "FREEZE_VERIFICATION_FAILED",
                    "Source freeze verification failed before backup.",
                    exit_code=10,
                )
            freeze_sha = str(fv["freeze_receipt_sha256"])

    existing_snaps = _list_snapshots_raw(rbin, env, secret)
    gen = len(existing_snaps) + 1
    git_rev = _git_head(root)

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".txt", delete=False
    ) as ff:
        ff_path = Path(ff.name)
        ff.write("\n".join(inc) + "\n")

    try:
        args = [
            "backup",
            "--json",
            "--files-from",
            str(ff_path),
            "--tag",
            f"schema:{SCHEMA_VERSION}",
            "--tag",
            f"profile:{profile}",
            "--tag",
            f"generation:{gen}",
            "--tag",
            f"source_rev:{git_rev}",
            "--tag",
            f"freeze:{freeze_sha}",
        ]
        for ex in excludes:
            args.extend(["--exclude", ex])
        proc = _run_restic(rbin, args, env, secret, cwd=root)
    finally:
        ff_path.unlink(missing_ok=True)

    post_hashes = _check_quiescent(root, inc)
    if pre_hashes != post_hashes:
        raise ArtifactManagerError(
            "CONCURRENT_MODIFICATION_DURING_BACKUP",
            "Critical freeze/registry files changed during backup.",
            exit_code=11,
        )

    summary = {}
    snap_id = "unknown"
    for line in proc.stdout.splitlines():
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("message_type") == "summary":
            summary = obj
            snap_id = str(obj.get("snapshot_id", "unknown"))

    return {
        "status": "BACKUP_VERIFIED",
        "snapshot_id": snap_id[:8],
        "full_snapshot_id": snap_id,
        "profile": profile,
        "generation": gen,
        "source_rev": git_rev,
        "freeze_sha256": freeze_sha,
        "schema": SCHEMA_VERSION,
        "summary": summary,
    }


def verify_repository(
    repo: str,
    *,
    password_file: Path | None = None,
    read_data: bool = True,
    read_data_subset: str | None = None,
    authorize_remote: bool = False,
    restic_bin: Path | None = None,
) -> dict[str, Any]:
    """Verify Restic repository structure and encrypted pack integrity."""
    rbin = restic_bin or find_restic_binary()
    env, secret = _build_restic_env(
        repo, password_file, authorize_remote=authorize_remote
    )
    args = ["check"]
    if read_data_subset:
        args.extend(["--read-data-subset", read_data_subset])
    elif read_data:
        args.append("--read-data")
    _run_restic(rbin, args, env, secret)
    snaps = list_snapshots(
        repo,
        password_file=password_file,
        authorize_remote=authorize_remote,
        restic_bin=rbin,
    )
    return {
        "status": "REPO_VERIFIED",
        "read_data": bool(read_data or read_data_subset),
        "snapshot_count": len(snaps),
    }


def _validate_destination(
    dest_root: Path, repo_str: str, *, allow_existing_approved: bool
) -> Path:
    raw_str = str(dest_root)
    if ".." in Path(raw_str).parts:
        raise ArtifactManagerError(
            "UNSAFE_DESTINATION_PATH",
            "Destination path must not contain '..' traversal segments.",
            exit_code=12,
        )
    resolved = dest_root.resolve()
    if dest_root.exists() and dest_root.is_symlink():
        raise ArtifactManagerError(
            "UNSAFE_DESTINATION_SYMLINK",
            "Destination path cannot be a symbolic link.",
            exit_code=12,
        )
    if not _is_remote_repo(repo_str):
        repo_p = Path(repo_str).resolve()
        if (
            resolved == repo_p
            or repo_p in resolved.parents
            or resolved in repo_p.parents
        ):
            raise ArtifactManagerError(
                "UNSAFE_DESTINATION_OVERLAP",
                "Destination cannot overlap the backup repository directory.",
                exit_code=12,
            )
    if resolved.exists() and not allow_existing_approved:
        has_private = any(
            (resolved / d).exists()
            for d in (
                "aegis-research/models_local",
                "aegis-research/data_local",
                "apple_health_export",
                "glooko_export",
            )
        )
        if has_private:
            raise ArtifactManagerError(
                "CONFLICTING_DESTINATION_FILES",
                "Destination already contains private artifact directories. "
                "Use an empty target or --allow-existing-approved.",
                exit_code=13,
            )
    return resolved


def _check_disk_space(
    target: Path, required_bytes: int, min_free_override: int | None
) -> None:
    probe = target if target.exists() else target.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free_bytes = shutil.disk_usage(probe).free
    needed = (
        min_free_override
        if min_free_override is not None
        else int(required_bytes * 1.15) + 64 * 1024 * 1024
    )
    if free_bytes < needed:
        raise ArtifactManagerError(
            "INSUFFICIENT_DISK_SPACE",
            f"Insufficient disk space: free={free_bytes} < needed={needed}.",
            exit_code=14,
        )


def _check_registry_conflict(staged_root: Path, dest_root: Path) -> None:
    st_reg = staged_root / EVAL_REGISTRY_REL
    dst_reg = dest_root / EVAL_REGISTRY_REL
    if not st_reg.is_file() or not dst_reg.is_file():
        return
    st_obj = json.loads(st_reg.read_text(encoding="utf-8"))
    dst_obj = json.loads(dst_reg.read_text(encoding="utf-8"))
    if st_obj == dst_obj:
        return
    raise ArtifactManagerError(
        "EVALUATION_REGISTRY_CONFLICT",
        "Destination evaluation registry differs from snapshot registry; "
        "refusing automatic merge or overwrite.",
        exit_code=15,
    )


def _inspect_snapshot_nodes(
    restic_bin: Path,
    snap_id: str,
    env: dict[str, str],
    secret: str | None,
) -> tuple[int, list[str]]:
    proc = _run_restic(restic_bin, ["ls", snap_id, "--json"], env, secret)
    total_bytes = 0
    files: list[str] = []
    for line in proc.stdout.splitlines():
        try:
            node = json.loads(line)
        except json.JSONDecodeError:
            continue
        if node.get("message_type") != "node":
            continue
        ntype = node.get("type")
        npath = str(node.get("path", ""))
        if ntype == "symlink":
            raise ArtifactManagerError(
                "UNSAFE_SNAPSHOT_SYMLINK",
                f"Snapshot contains unsafe symlink node: {npath}",
                exit_code=12,
            )
        parts = Path(npath).parts
        if ".." in parts:
            raise ArtifactManagerError(
                "UNSAFE_SNAPSHOT_TRAVERSAL",
                f"Snapshot contains unsafe path traversal: {npath}",
                exit_code=12,
            )
        if ntype == "file":
            total_bytes += int(node.get("size", 0))
            files.append(npath.lstrip("/"))
    return total_bytes, files


def restore_snapshot(
    repo: str,
    dest_root: Path,
    *,
    snapshot_id: str = "latest",
    password_file: Path | None = None,
    staging_parent: Path | None = None,
    allow_revision_mismatch: bool = False,
    allow_existing_approved: bool = False,
    verify_repo: bool = False,
    expected_receipt: str = TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
    min_free_bytes_override: int | None = None,
    authorize_remote: bool = False,
    simulate_stage_interrupt: bool = False,
    restic_bin: Path | None = None,
) -> dict[str, Any]:
    """Staging-first verified restoration from an encrypted Restic snapshot."""
    rbin = restic_bin or find_restic_binary()
    env, secret = _build_restic_env(
        repo, password_file, authorize_remote=authorize_remote
    )
    dest = _validate_destination(
        dest_root, repo, allow_existing_approved=allow_existing_approved
    )

    snaps = _list_snapshots_raw(rbin, env, secret)
    if not snaps:
        raise ArtifactManagerError(
            "SNAPSHOT_NOT_FOUND",
            "Repository contains no snapshots.",
            exit_code=6,
        )
    target_snap = None
    if snapshot_id == "latest":
        target_snap = snaps[-1]
    else:
        for s in snaps:
            if s.get("id") == snapshot_id or s.get("short_id") == snapshot_id:
                target_snap = s
                break
    if target_snap is None:
        raise ArtifactManagerError(
            "SNAPSHOT_NOT_FOUND",
            f"Snapshot '{snapshot_id}' not found in repository.",
            exit_code=6,
        )

    tags = _parse_tags(target_snap.get("tags"))
    if tags.get("schema") != SCHEMA_VERSION:
        raise ArtifactManagerError(
            "INCOMPATIBLE_SCHEMA",
            f"Unsupported snapshot schema: {tags.get('schema')}",
            exit_code=16,
        )
    dest_rev = _git_head(dest) if (dest / ".git").exists() else "no_git"
    snap_rev = tags.get("source_rev", "unknown")
    if (
        dest_rev != "no_git"
        and snap_rev != "unknown"
        and dest_rev != snap_rev
        and not allow_revision_mismatch
    ):
        raise ArtifactManagerError(
            "INCOMPATIBLE_SOURCE_REVISION",
            f"Destination HEAD {dest_rev[:8]} != snapshot {snap_rev[:8]}.",
            exit_code=17,
        )

    if verify_repo:
        _run_restic(rbin, ["check", "--read-data"], env, secret)

    snap_full_id = str(target_snap["id"])
    total_bytes, snap_files = _inspect_snapshot_nodes(
        rbin, snap_full_id, env, secret
    )
    _check_disk_space(dest, total_bytes, min_free_bytes_override)

    stg_base = Path(staging_parent).resolve() if staging_parent else dest.parent
    stg_base.mkdir(parents=True, exist_ok=True)
    stg_dir = stg_base / f".aegis_restore_staging_{uuid.uuid4().hex[:8]}"
    stg_dir.mkdir(parents=True, exist_ok=False)

    try:
        _run_restic(
            rbin,
            ["restore", snap_full_id, "--target", str(stg_dir)],
            env,
            secret,
        )
        if simulate_stage_interrupt:
            raise ArtifactManagerError(
                "INTERRUPTED_RESTORATION",
                "Simulated interruption during staged verification.",
                exit_code=18,
            )
        for dp, dns, fns in os.walk(stg_dir, followlinks=False):
            for name in (*dns, *fns):
                if (Path(dp) / name).is_symlink():
                    raise ArtifactManagerError(
                        "UNSAFE_RESTORED_SYMLINK",
                        f"Symlink detected in staging: {name}",
                        exit_code=12,
                    )

        profile = tags.get("profile", "unknown")
        if profile in ("frozen_portfolio", "complete_workspace"):
            staged_aegis = stg_dir / "aegis-research"
            if not (stg_dir / CRITICAL_FREEZE_MANIFEST_REL).is_file():
                raise ArtifactManagerError(
                    "INCOMPLETE_FROZEN_PORTFOLIO",
                    "Restored snapshot is missing the freeze manifest.",
                    exit_code=19,
                )
            fv = verify_research_freeze(staged_aegis, verify_epoch_tree=True)
            if not fv.get("verified"):
                raise ArtifactManagerError(
                    "FREEZE_VERIFICATION_FAILED",
                    f"Restored freeze verification failed: {fv}",
                    exit_code=10,
                )
            if fv.get("freeze_receipt_sha256") != expected_receipt:
                raise ArtifactManagerError(
                    "INVALID_TRUSTED_RECEIPT",
                    "Restored freeze receipt mismatches pinned trust receipt.",
                    exit_code=20,
                )

        _check_registry_conflict(stg_dir, dest)

        dest.mkdir(parents=True, exist_ok=True)
        for rel_file in snap_files:
            src_f = stg_dir / rel_file
            dst_f = dest / rel_file
            if not src_f.is_file():
                raise ArtifactManagerError(
                    "MISSING_STAGED_FILE",
                    f"Expected restored file missing from staging: {rel_file}",
                    exit_code=21,
                )
            if dst_f.exists() and not allow_existing_approved:
                raise ArtifactManagerError(
                    "CONFLICTING_DESTINATION_FILES",
                    f"Refusing to overwrite existing file: {rel_file}",
                    exit_code=13,
                )
        for rel_file in snap_files:
            src_f = stg_dir / rel_file
            dst_f = dest / rel_file
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)

        return {
            "status": "RESTORE_VERIFIED",
            "snapshot_id": snap_full_id[:8],
            "profile": profile,
            "restored_files": len(snap_files),
            "restored_bytes": total_bytes,
            "freeze_verified": profile
            in ("frozen_portfolio", "complete_workspace"),
        }
    finally:
        shutil.rmtree(stg_dir, ignore_errors=True)


def workspace_status(repo_root: Path) -> dict[str, Any]:
    """Summarize freeze, registry, and gitignore status for the workspace."""
    root = Path(repo_root).resolve()
    ar = root / "aegis-research"
    fv = verify_research_freeze(ar, verify_epoch_tree=True)
    return {
        "git_head": _git_head(root),
        "freeze_verified": fv.get("verified"),
        "receipt_matches_pinned": (
            fv.get("freeze_receipt_sha256")
            == TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
        ),
        "n_verified_files": fv.get("n_verified_files"),
        "evaluation_registry_present": (root / EVAL_REGISTRY_REL).is_file(),
    }


def doctor_check(
    repo_root: Path,
    *,
    repo: str | None = None,
    password_file: Path | None = None,
    authorize_remote: bool = False,
) -> dict[str, Any]:
    """Verify Windows runtime, Restic, Python deps, disk, and gitignore."""
    root = Path(repo_root).resolve()
    rbin = find_restic_binary()
    rver = subprocess.run(
        [str(rbin), "version"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    gi = (root / ".gitignore").read_text(encoding="utf-8")
    gi_ok = all(
        pat in gi
        for pat in (
            "models_local/",
            "data_local/",
            "apple_health_export/",
            "*.restic-pass",
            "restic_repo/",
        )
    )
    free_gb = round(shutil.disk_usage(root).free / (1024**3), 2)
    repo_ok = None
    if repo:
        env, secret = _build_restic_env(
            repo, password_file, authorize_remote=authorize_remote
        )
        _run_restic(rbin, ["snapshots", "--json"], env, secret)
        repo_ok = True
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "python_minor_compatible": sys.version_info[:2] in ((3, 12), (3, 13)),
        "restic_binary": str(rbin),
        "restic_version": rver,
        "gitignore_protected": gi_ok,
        "free_disk_gib": free_gb,
        "repository_accessible": repo_ok,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="aegis-artifacts",
        description="Windows-native Restic artifact manager for Project Aegis",
    )
    parser.add_argument("--workspace", default="..", help="Repo root path")
    parser.add_argument("--repo", default="", help="Restic repository path")
    parser.add_argument("--password-file", default="", help="Password file")
    parser.add_argument("--authorize-remote", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("inventory")
    sub.add_parser("status")
    sub.add_parser("doctor")
    sub.add_parser("list")

    p_bk = sub.add_parser("backup")
    p_bk.add_argument(
        "--profile", default="frozen_portfolio", choices=BACKUP_PROFILES
    )
    p_bk.add_argument("--init", action="store_true")
    p_bk.add_argument("--include-regenerable-cache", action="store_true")

    p_vf = sub.add_parser("verify")
    p_vf.add_argument("--read-data", action="store_true")
    p_vf.add_argument("--read-data-subset", default="")

    p_rs = sub.add_parser("restore")
    p_rs.add_argument("--snapshot", default="latest")
    p_rs.add_argument("--target", required=True)
    p_rs.add_argument("--staging-parent", default="")
    p_rs.add_argument("--allow-revision-mismatch", action="store_true")
    p_rs.add_argument("--allow-existing-approved", action="store_true")
    p_rs.add_argument("--verify-repo", action="store_true")

    args = parser.parse_args(argv)
    ws = Path(args.workspace).resolve()
    pw = Path(args.password_file) if args.password_file else None
    try:
        if args.cmd == "inventory":
            res: Any = collect_inventory(ws)
        elif args.cmd == "status":
            res = workspace_status(ws)
        elif args.cmd == "doctor":
            res = doctor_check(
                ws,
                repo=args.repo or None,
                password_file=pw,
                authorize_remote=args.authorize_remote,
            )
        elif args.cmd == "list":
            res = list_snapshots(
                args.repo,
                password_file=pw,
                authorize_remote=args.authorize_remote,
            )
        elif args.cmd == "backup":
            res = backup_workspace(
                ws,
                args.repo,
                profile=args.profile,
                password_file=pw,
                init_repo=args.init,
                include_regenerable_cache=args.include_regenerable_cache,
                authorize_remote=args.authorize_remote,
            )
        elif args.cmd == "verify":
            res = verify_repository(
                args.repo,
                password_file=pw,
                read_data=args.read_data or not args.read_data_subset,
                read_data_subset=args.read_data_subset or None,
                authorize_remote=args.authorize_remote,
            )
        elif args.cmd == "restore":
            res = restore_snapshot(
                args.repo,
                Path(args.target),
                snapshot_id=args.snapshot,
                password_file=pw,
                staging_parent=Path(args.staging_parent)
                if args.staging_parent
                else None,
                allow_revision_mismatch=args.allow_revision_mismatch,
                allow_existing_approved=args.allow_existing_approved,
                verify_repo=args.verify_repo,
                authorize_remote=args.authorize_remote,
            )
        else:
            raise ArtifactManagerError(
                "UNKNOWN_COMMAND", f"Unknown: {args.cmd}"
            )
        print(json.dumps(res, indent=2))
        return 0
    except ArtifactManagerError as exc:
        print(
            json.dumps({"error": exc.code, "message": exc.message}, indent=2),
            file=sys.stderr,
        )
        return exc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
