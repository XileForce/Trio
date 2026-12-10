"""Phase 1.27 & 2X: Windows-native Restic artifact manager for Aegis."""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ml_research.manifest import sha256_file
from ml_research.phase120.freeze_and_registry import (
    TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
    verify_research_freeze,
)

SCHEMA_VERSION = "aegis_artifact_v1"
BACKUP_CONFIG_SCHEMA = "aegis_backup_config_v1"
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
CREDENTIAL_PATTERNS = (
    "*.restic-pass",
    "*.restic-key",
    ".env",
    ".env.*",
    "*.local.json",
)
FORBIDDEN_CONFIG_KEYS = ("password", "restic_password", "passphrase", "secret")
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
LOCAL_CONFIG_CANDIDATES = (
    ".aegis_backup.local.json",
    "aegis-research/config/aegis_backup.local.json",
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


def _is_unsafe_link(path: Path) -> bool:
    """Detect POSIX symlinks and Windows junctions / reparse points."""
    if path.is_symlink():
        return True
    is_junc = getattr(path, "is_junction", None)
    if callable(is_junc) and is_junc():
        return True
    try:
        st = os.lstat(path)
        attrs = getattr(st, "st_file_attributes", 0)
        if attrs & 0x400:  # Windows FILE_ATTRIBUTE_REPARSE_POINT
            return True
    except OSError:
        pass
    return False


def _assert_no_unsafe_ancestors(path: Path) -> None:
    cur = path
    while True:
        if cur.exists() and _is_unsafe_link(cur):
            raise ArtifactManagerError(
                "UNSAFE_FILESYSTEM_LINK",
                f"Unsafe link or junction detected at: {cur.name}",
                exit_code=12,
            )
        if cur.parent == cur:
            break
        cur = cur.parent


def _is_credential_file(name: str) -> bool:
    low = name.lower()
    return any(fnmatch.fnmatch(low, pat) for pat in CREDENTIAL_PATTERNS)


def _matches_exclude(rel_posix: str, excludes: list[str]) -> bool:
    name = Path(rel_posix).name
    return any(
        fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(name, pat)
        for pat in excludes
    )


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


def load_local_config(
    config_path: Path | None, repo_root: Path
) -> dict[str, Any]:
    """Load and validate local backup config without exposing credentials."""
    chosen: Path | None = None
    if config_path is not None:
        chosen = Path(config_path)
        if not chosen.is_file():
            raise ArtifactManagerError(
                "CONFIG_NOT_FOUND",
                f"Configuration file not found: {chosen.name}",
                exit_code=22,
            )
    else:
        for rel in LOCAL_CONFIG_CANDIDATES:
            cand = repo_root / rel
            if cand.is_file():
                chosen = cand
                break
    if chosen is None:
        return {}

    raw = json.loads(chosen.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ArtifactManagerError(
            "CONFIG_INVALID", "Config must be a JSON object.", exit_code=22
        )
    if raw.get("schema_version") != BACKUP_CONFIG_SCHEMA:
        raise ArtifactManagerError(
            "CONFIG_INVALID_SCHEMA",
            f"Unsupported config schema: {raw.get('schema_version')}",
            exit_code=22,
        )
    for k, v in raw.items():
        if str(k).lower() in FORBIDDEN_CONFIG_KEYS:
            raise ArtifactManagerError(
                "PASSWORD_IN_CONFIG_FORBIDDEN",
                "Config must not contain passwords; use password_file.",
                exit_code=22,
            )
        if (
            isinstance(v, str)
            and v.strip().startswith("<")
            and v.strip().endswith(">")
        ):
            raise ArtifactManagerError(
                "CONFIG_UNRESOLVED_PLACEHOLDER",
                f"Unresolved placeholder in config key '{k}'.",
                exit_code=22,
            )
    return raw


def _build_restic_env(
    repo: str,
    password_file: Path | None = None,
    *,
    authorize_remote: bool = False,
) -> tuple[dict[str, str], str | None]:
    if not repo:
        raise ArtifactManagerError(
            "REPOSITORY_MISSING",
            "Provide --repo or configure repository_path in local config.",
            exit_code=2,
        )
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


def _source_data_rel_paths() -> list[str]:
    return [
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


def _profile_spec(
    repo_root: Path,
    profile: str,
    *,
    include_regenerable_cache: bool = False,
) -> tuple[list[str], list[str], list[str]]:
    """Return (required_paths, optional_paths, excludes) for a profile."""
    if profile not in BACKUP_PROFILES:
        raise ArtifactManagerError(
            "INVALID_PROFILE",
            f"Unknown profile '{profile}'. Expected one of {BACKUP_PROFILES}.",
            exit_code=2,
        )
    if profile == "frozen_portfolio":
        return _frozen_portfolio_rel_paths(repo_root), [], []
    if profile == "source_data":
        return (
            [],
            _source_data_rel_paths(),
            ["aegis-research/data_local/reports/phase127_*"],
        )

    req = _frozen_portfolio_rel_paths(repo_root)
    opt_set = set(_source_data_rel_paths())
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
            if rel not in req:
                opt_set.add(rel)
    excludes = [
        "aegis-research/data_local/phase127_*",
        "*.restic-pass",
        "*.restic-key",
    ]
    return req, sorted(opt_set), excludes


def resolve_profile_paths(
    repo_root: Path,
    profile: str,
    *,
    include_regenerable_cache: bool = False,
    require_all_required: bool = False,
) -> tuple[list[str], list[str]]:
    """Return (existing_selected_paths, excludes) for a backup profile."""
    req, opt, excludes = _profile_spec(
        repo_root,
        profile,
        include_regenerable_cache=include_regenerable_cache,
    )
    missing_req = [p for p in req if not (repo_root / p).exists()]
    if require_all_required and missing_req:
        raise ArtifactManagerError(
            "MISSING_REQUIRED_ARTIFACT",
            f"Missing required artifact(s): {', '.join(missing_req[:5])}",
            exit_code=9,
        )
    selected = [p for p in (*req, *opt) if (repo_root / p).exists()]
    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for p in selected:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq, excludes


def _collect_unique_files(
    repo_root: Path,
    rel_paths: list[str],
    excludes: list[str],
    *,
    strict_security: bool = False,
) -> dict[str, Path]:
    """Walk selected paths without double-counting overlaps."""
    unique_files: dict[str, Path] = {}
    for rel in rel_paths:
        p = repo_root / rel
        if not p.exists():
            continue
        if strict_security and _is_unsafe_link(p):
            raise ArtifactManagerError(
                "UNSAFE_FILESYSTEM_LINK",
                f"Unsafe link/junction in source: {rel}",
                exit_code=12,
            )
        if p.is_file():
            rpos = p.relative_to(repo_root).as_posix()
            if _matches_exclude(rpos, excludes):
                continue
            if strict_security:
                if _is_credential_file(p.name):
                    raise ArtifactManagerError(
                        "CREDENTIAL_FILE_IN_BACKUP_SCOPE",
                        f"Credential file excluded from backup: {p.name}",
                        exit_code=23,
                    )
                if any(p.name.endswith(s) for s in TEMP_SENTINEL_SUFFIXES):
                    raise ArtifactManagerError(
                        "WORKSPACE_NOT_QUIESCENT",
                        f"Active temporary/lock file detected: {rpos}",
                        exit_code=8,
                    )
            unique_files[rpos] = p
        elif p.is_dir():
            for dp, dns, fns in os.walk(p, followlinks=False):
                dp_p = Path(dp)
                if strict_security:
                    for dn in dns:
                        if _is_unsafe_link(dp_p / dn):
                            raise ArtifactManagerError(
                                "UNSAFE_FILESYSTEM_LINK",
                                f"Unsafe directory link/junction: {dn}",
                                exit_code=12,
                            )
                for fn in fns:
                    fp = dp_p / fn
                    rpos = fp.relative_to(repo_root).as_posix()
                    if _matches_exclude(rpos, excludes):
                        continue
                    if strict_security:
                        if _is_unsafe_link(fp):
                            raise ArtifactManagerError(
                                "UNSAFE_FILESYSTEM_LINK",
                                f"Unsafe file link/junction: {rpos}",
                                exit_code=12,
                            )
                        if _is_credential_file(fn):
                            raise ArtifactManagerError(
                                "CREDENTIAL_FILE_IN_BACKUP_SCOPE",
                                f"Credential file in backup scope: {fn}",
                                exit_code=23,
                            )
                        if any(fn.endswith(s) for s in TEMP_SENTINEL_SUFFIXES):
                            raise ArtifactManagerError(
                                "WORKSPACE_NOT_QUIESCENT",
                                f"Active temp/lock file detected: {rpos}",
                                exit_code=8,
                            )
                    unique_files[rpos] = fp
    return dict(sorted(unique_files.items()))


def _compute_inventory_digest(
    unique_files: dict[str, Path],
) -> tuple[str, dict[str, dict[str, Any]]]:
    records: dict[str, dict[str, Any]] = {}
    digest_rows: list[tuple[str, int, str]] = []
    for rpos, fp in unique_files.items():
        st = fp.stat()
        fsha = sha256_file(fp)
        records[rpos] = {
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "sha256": fsha,
        }
        digest_rows.append((rpos, int(st.st_size), fsha))
    inv_sha = hashlib.sha256(
        json.dumps(digest_rows, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return inv_sha, records


def collect_inventory(repo_root: Path) -> dict[str, Any]:
    """Deduplicated private artifact inventory distinguishing req/opt/cache."""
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
        ufiles = _collect_unique_files(root, [rel], [])
        total_b = sum(fp.stat().st_size for fp in ufiles.values())
        items.append(
            {
                "category": name,
                "relative_path": rel,
                "present": (root / rel).exists(),
                "classification": cls,
                "file_count": len(ufiles),
                "logical_bytes": total_b,
            }
        )

    prof_summary = {}
    for prof in BACKUP_PROFILES:
        req, opt, exc = _profile_spec(root, prof)
        missing_req = [p for p in req if not (root / p).exists()]
        sel, _ = resolve_profile_paths(root, prof, require_all_required=False)
        ufiles = _collect_unique_files(root, sel, exc)
        b_sum = sum(fp.stat().st_size for fp in ufiles.values())
        prof_summary[prof] = {
            "required_paths": len(req),
            "optional_paths": len(opt),
            "missing_required_paths": missing_req,
            "selected_root_paths": len(sel),
            "file_count": len(ufiles),
            "logical_bytes": b_sum,
            "deduplicated": True,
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
    """List Restic snapshots with parsed Aegis metadata and acceptance tags."""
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
                "status": tags.get("status", "unknown"),
                "generation": tags.get("generation", "unknown"),
                "source_rev": tags.get("source_rev", "unknown"),
                "freeze_sha256": tags.get("freeze", "unknown"),
                "inventory_sha256": tags.get("inventory_sha256", "unknown"),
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
    post_backup_hook: Callable[[], None] | None = None,
    restic_bin: Path | None = None,
) -> dict[str, Any]:
    """Create a consistent, encrypted, verified Restic snapshot."""
    root = Path(repo_root).resolve()
    _assert_no_unsafe_ancestors(root)
    if not _is_remote_repo(repo):
        repo_p = Path(repo).resolve()
        if root == repo_p or root in repo_p.parents:
            # Allow gitignored repo inside data_local/phase127_* only when
            # excluded, reject direct source-root overlap.
            if not any("phase127_" in part for part in repo_p.parts):
                raise ArtifactManagerError(
                    "UNSAFE_SOURCE_REPO_OVERLAP",
                    "Backup repo cannot reside inside active source tree.",
                    exit_code=12,
                )

    rbin = restic_bin or find_restic_binary()
    env, secret = _build_restic_env(
        repo, password_file, authorize_remote=authorize_remote
    )
    if init_repo and not (Path(repo) / "config").exists():
        _run_restic(rbin, ["init"], env, secret)

    inc, excludes = resolve_profile_paths(
        root,
        profile,
        include_regenerable_cache=include_regenerable_cache,
        require_all_required=True,
    )
    if not inc:
        raise ArtifactManagerError(
            "NOTHING_TO_BACKUP",
            f"No existing artifacts found for profile '{profile}'.",
            exit_code=9,
        )

    pre_files = _collect_unique_files(root, inc, excludes, strict_security=True)
    if not pre_files:
        raise ArtifactManagerError(
            "NOTHING_TO_BACKUP",
            f"Zero selectable files found for profile '{profile}'.",
            exit_code=9,
        )
    pre_inv_sha, pre_records = _compute_inventory_digest(pre_files)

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
            "status:pending",
            "--tag",
            f"generation:{gen}",
            "--tag",
            f"source_rev:{git_rev}",
            "--tag",
            f"freeze:{freeze_sha}",
            "--tag",
            f"inventory_sha256:{pre_inv_sha}",
        ]
        for ex in excludes:
            args.extend(["--exclude", ex])
        proc = _run_restic(rbin, args, env, secret, cwd=root)
    finally:
        ff_path.unlink(missing_ok=True)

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

    if post_backup_hook is not None:
        post_backup_hook()

    consistent = True
    failure_reason = ""
    try:
        post_inc, _ = resolve_profile_paths(
            root,
            profile,
            include_regenerable_cache=include_regenerable_cache,
            require_all_required=True,
        )
        post_files = _collect_unique_files(
            root, post_inc, excludes, strict_security=True
        )
        post_inv_sha, post_records = _compute_inventory_digest(post_files)
        if post_inv_sha != pre_inv_sha or post_records != pre_records:
            consistent = False
            failure_reason = "Source files changed during backup."
    except ArtifactManagerError as exc:
        consistent = False
        failure_reason = exc.message

    if not consistent:
        _run_restic(
            rbin,
            [
                "tag",
                snap_id,
                "--remove",
                "status:pending",
                "--add",
                "status:rejected",
            ],
            env,
            secret,
        )
        raise ArtifactManagerError(
            "BACKUP_CONSISTENCY_FAILED",
            f"Snapshot rejected and preserved as status:rejected: "
            f"{failure_reason}",
            exit_code=11,
        )

    _run_restic(
        rbin,
        [
            "tag",
            snap_id,
            "--remove",
            "status:pending",
            "--add",
            "status:accepted",
        ],
        env,
        secret,
    )
    final_id = snap_id
    for s in _list_snapshots_raw(rbin, env, secret):
        stags = _parse_tags(s.get("tags"))
        if (
            stags.get("generation") == str(gen)
            and stags.get("inventory_sha256") == pre_inv_sha
            and stags.get("status") == "accepted"
        ):
            final_id = str(s.get("id", snap_id))
            break

    return {
        "status": "BACKUP_VERIFIED",
        "acceptance_status": "accepted",
        "snapshot_id": final_id[:8],
        "full_snapshot_id": final_id,
        "profile": profile,
        "generation": gen,
        "source_rev": git_rev,
        "freeze_sha256": freeze_sha,
        "inventory_sha256": pre_inv_sha,
        "file_count": len(pre_files),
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
        "accepted_snapshots": sum(
            1 for s in snaps if s.get("status") == "accepted"
        ),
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
    _assert_no_unsafe_ancestors(dest_root)
    resolved = dest_root.resolve()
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


def _existing_probe(path: Path) -> Path:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return probe


def _check_disk_space(
    stg_base: Path,
    dest: Path,
    required_bytes: int,
    min_free_override: int | None,
) -> None:
    stg_probe = _existing_probe(stg_base)
    dst_probe = _existing_probe(dest)
    stg_free = shutil.disk_usage(stg_probe).free
    dst_free = shutil.disk_usage(dst_probe).free
    same_vol = (
        os.stat(stg_probe).st_dev == os.stat(dst_probe).st_dev
        or stg_probe.drive.lower() == dst_probe.drive.lower()
    )
    margin = 64 * 1024 * 1024
    if min_free_override is not None:
        if stg_free < min_free_override or dst_free < min_free_override:
            raise ArtifactManagerError(
                "INSUFFICIENT_DISK_SPACE",
                f"Insufficient disk space: free={min(stg_free, dst_free)} "
                f"< required={min_free_override}.",
                exit_code=14,
            )
        return
    if same_vol:
        needed = int(required_bytes * 2.15) + margin
        if dst_free < needed:
            raise ArtifactManagerError(
                "INSUFFICIENT_DISK_SPACE",
                f"Insufficient space for staging + publication on same "
                f"volume: free={dst_free} < needed={needed}.",
                exit_code=14,
            )
    else:
        needed_one = int(required_bytes * 1.15) + margin
        if stg_free < needed_one or dst_free < needed_one:
            raise ArtifactManagerError(
                "INSUFFICIENT_DISK_SPACE",
                f"Insufficient space on staging or destination volume: "
                f"stg_free={stg_free}, dst_free={dst_free} < {needed_one}.",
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
    return total_bytes, sorted(set(files))


def _select_snapshot(
    snaps: list[dict[str, Any]],
    snapshot_id: str,
    profile: str | None,
) -> tuple[dict[str, Any], dict[str, str]]:
    if not snaps:
        raise ArtifactManagerError(
            "SNAPSHOT_NOT_FOUND",
            "Repository contains no snapshots.",
            exit_code=6,
        )
    if snapshot_id == "latest":
        if profile is None:
            raise ArtifactManagerError(
                "AMBIGUOUS_LATEST_PROFILE",
                "Specify --profile when restoring --snapshot latest.",
                exit_code=24,
            )
        if profile not in BACKUP_PROFILES:
            raise ArtifactManagerError(
                "UNKNOWN_PROFILE",
                f"Unknown profile '{profile}'.",
                exit_code=2,
            )
        eligible: list[
            tuple[int, str, str, dict[str, Any], dict[str, str]]
        ] = []
        for s in snaps:
            tags = _parse_tags(s.get("tags"))
            if (
                tags.get("schema") == SCHEMA_VERSION
                and tags.get("profile") == profile
                and tags.get("status") == "accepted"
                and len(tags.get("inventory_sha256", "")) == 64
            ):
                try:
                    gen = int(tags.get("generation", "0"))
                except ValueError:
                    continue
                eligible.append(
                    (gen, str(s.get("time", "")), str(s.get("id", "")), s, tags)
                )
        if not eligible:
            raise ArtifactManagerError(
                "NO_ELIGIBLE_SNAPSHOT",
                f"No accepted snapshot found for profile '{profile}'.",
                exit_code=6,
            )
        eligible.sort(key=lambda item: (item[0], item[1], item[2]))
        return eligible[-1][3], eligible[-1][4]

    target_snap = None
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
    snap_prof = tags.get("profile", "unknown")
    if snap_prof not in BACKUP_PROFILES:
        raise ArtifactManagerError(
            "UNKNOWN_PROFILE",
            f"Snapshot has unknown profile: {snap_prof}",
            exit_code=2,
        )
    if profile is not None and snap_prof != profile:
        raise ArtifactManagerError(
            "PROFILE_MISMATCH",
            f"Snapshot profile '{snap_prof}' != requested '{profile}'.",
            exit_code=24,
        )
    if tags.get("status") != "accepted":
        raise ArtifactManagerError(
            "SNAPSHOT_NOT_ACCEPTED",
            f"Snapshot status is '{tags.get('status')}'; only accepted "
            "snapshots may be restored.",
            exit_code=25,
        )
    return target_snap, tags


def restore_snapshot(
    repo: str,
    dest_root: Path,
    *,
    snapshot_id: str = "latest",
    profile: str | None = None,
    password_file: Path | None = None,
    staging_parent: Path | None = None,
    allow_revision_mismatch: bool = False,
    allow_existing_approved: bool = False,
    verify_repo: bool = False,
    expected_receipt: str = TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
    min_free_bytes_override: int | None = None,
    authorize_remote: bool = False,
    simulate_stage_interrupt: bool = False,
    simulate_publish_interrupt_after: int | None = None,
    restic_bin: Path | None = None,
) -> dict[str, Any]:
    """Staging-first transactional restoration from an accepted snapshot."""
    rbin = restic_bin or find_restic_binary()
    env, secret = _build_restic_env(
        repo, password_file, authorize_remote=authorize_remote
    )
    dest = _validate_destination(
        dest_root, repo, allow_existing_approved=allow_existing_approved
    )
    snaps = _list_snapshots_raw(rbin, env, secret)
    target_snap, tags = _select_snapshot(snaps, snapshot_id, profile)
    snap_prof = tags["profile"]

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

    stg_base = Path(staging_parent).resolve() if staging_parent else dest.parent
    _assert_no_unsafe_ancestors(stg_base)
    _check_disk_space(stg_base, dest, total_bytes, min_free_bytes_override)

    stg_base.mkdir(parents=True, exist_ok=True)
    stg_dir = stg_base / f".aegis_restore_staging_{uuid.uuid4().hex[:8]}"
    rollback_dir = stg_base / f".aegis_restore_rollback_{uuid.uuid4().hex[:8]}"
    if not _is_remote_repo(repo):
        repo_p = Path(repo).resolve()
        if (
            stg_base == repo_p
            or repo_p in stg_base.parents
            or stg_dir == repo_p
            or repo_p in stg_dir.parents
            or stg_dir in repo_p.parents
        ):
            raise ArtifactManagerError(
                "UNSAFE_STAGING_OVERLAP",
                "Staging directory cannot overlap backup repository.",
                exit_code=12,
            )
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

        staged_map: dict[str, Path] = {}
        for rel_file in snap_files:
            src_f = stg_dir / rel_file
            if not src_f.is_file():
                raise ArtifactManagerError(
                    "MISSING_STAGED_FILE",
                    f"Expected restored file missing from staging: {rel_file}",
                    exit_code=21,
                )
            if not src_f.resolve().is_relative_to(stg_dir.resolve()):
                raise ArtifactManagerError(
                    "UNSAFE_SNAPSHOT_TRAVERSAL",
                    f"Staged file escapes staging root: {rel_file}",
                    exit_code=12,
                )
            if _is_unsafe_link(src_f):
                raise ArtifactManagerError(
                    "UNSAFE_RESTORED_SYMLINK",
                    f"Unsafe link detected in staging: {rel_file}",
                    exit_code=12,
                )
            staged_map[rel_file] = src_f

        for dp, dns, _ in os.walk(stg_dir, followlinks=False):
            for dn in dns:
                if _is_unsafe_link(Path(dp) / dn):
                    raise ArtifactManagerError(
                        "UNSAFE_RESTORED_SYMLINK",
                        f"Unsafe link detected in staging dir: {dn}",
                        exit_code=12,
                    )

        staged_inv_sha, _ = _compute_inventory_digest(staged_map)
        expected_inv_sha = tags.get("inventory_sha256", "")
        if expected_inv_sha and staged_inv_sha != expected_inv_sha:
            raise ArtifactManagerError(
                "STAGED_INVENTORY_MISMATCH",
                "Staged inventory hash mismatches snapshot inventory tag.",
                exit_code=21,
            )

        if snap_prof in ("frozen_portfolio", "complete_workspace"):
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

        staged_reg_sha = (
            sha256_file(stg_dir / EVAL_REGISTRY_REL)
            if (stg_dir / EVAL_REGISTRY_REL).is_file()
            else None
        )

        # Pre-publication destination conflict & escape checks
        for rel_file in snap_files:
            dst_f = dest / rel_file
            if not dst_f.resolve().is_relative_to(dest):
                raise ArtifactManagerError(
                    "UNSAFE_DESTINATION_PATH",
                    f"Target path escapes destination root: {rel_file}",
                    exit_code=12,
                )
            if dst_f.exists() and not allow_existing_approved:
                raise ArtifactManagerError(
                    "CONFLICTING_DESTINATION_FILES",
                    f"Refusing to overwrite existing file: {rel_file}",
                    exit_code=13,
                )

        # Transactional publication with rollback journal
        dest.mkdir(parents=True, exist_ok=True)
        published_new: list[Path] = []
        overwritten_backups: list[tuple[Path, Path]] = []
        created_dirs: list[Path] = []

        try:
            for idx, rel_file in enumerate(snap_files):
                if (
                    simulate_publish_interrupt_after is not None
                    and idx >= simulate_publish_interrupt_after
                ):
                    raise RuntimeError("Simulated mid-publication interruption")
                src_f = staged_map[rel_file]
                dst_f = dest / rel_file
                # Track newly created parent dirs
                to_make: list[Path] = []
                cur = dst_f.parent
                while cur != dest and not cur.exists():
                    to_make.append(cur)
                    cur = cur.parent
                for d in reversed(to_make):
                    d.mkdir(exist_ok=True)
                    created_dirs.append(d)

                if dst_f.exists():
                    bak_f = rollback_dir / rel_file
                    bak_f.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dst_f, bak_f)
                    overwritten_backups.append((dst_f, bak_f))
                else:
                    published_new.append(dst_f)
                shutil.copy2(src_f, dst_f)

            # Post-publication verification on destination
            dest_map = {rel: dest / rel for rel in snap_files}
            dest_inv_sha, _ = _compute_inventory_digest(dest_map)
            if dest_inv_sha != staged_inv_sha:
                raise RuntimeError("Post-publication inventory hash mismatch")
            if snap_prof in ("frozen_portfolio", "complete_workspace"):
                fv_dest = verify_research_freeze(
                    dest / "aegis-research", verify_epoch_tree=True
                )
                if (
                    not fv_dest.get("verified")
                    or fv_dest.get("freeze_receipt_sha256") != expected_receipt
                ):
                    raise RuntimeError("Post-publication freeze check failed")
            if staged_reg_sha is not None:
                if sha256_file(dest / EVAL_REGISTRY_REL) != staged_reg_sha:
                    raise RuntimeError("Post-publication registry mismatch")
        except Exception as exc:
            for pf in published_new:
                pf.unlink(missing_ok=True)
            for dst_f, bak_f in overwritten_backups:
                if bak_f.is_file():
                    shutil.copy2(bak_f, dst_f)
            for d in reversed(created_dirs):
                try:
                    if d.is_dir() and not any(d.iterdir()):
                        d.rmdir()
                except OSError:
                    pass
            raise ArtifactManagerError(
                "PUBLICATION_INTERRUPTED_ROLLED_BACK",
                f"Publication interrupted and rolled back cleanly: {exc}",
                exit_code=18,
            ) from exc

        return {
            "status": "RESTORE_VERIFIED",
            "snapshot_id": snap_full_id[:8],
            "profile": snap_prof,
            "restored_files": len(snap_files),
            "restored_bytes": total_bytes,
            "inventory_sha256": dest_inv_sha,
            "freeze_verified": snap_prof
            in ("frozen_portfolio", "complete_workspace"),
            "post_publication_verified": True,
        }
    finally:
        shutil.rmtree(stg_dir, ignore_errors=True)
        shutil.rmtree(rollback_dir, ignore_errors=True)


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
    parser.add_argument("--config", default="", help="Local config JSON path")
    parser.add_argument("--repo", default="", help="Restic repository path")
    parser.add_argument("--password-file", default="", help="Password file")
    parser.add_argument("--authorize-remote", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("inventory")
    sub.add_parser("status")
    sub.add_parser("doctor")
    sub.add_parser("list")

    p_bk = sub.add_parser("backup")
    p_bk.add_argument("--profile", default="", choices=("", *BACKUP_PROFILES))
    p_bk.add_argument("--init", action="store_true")
    p_bk.add_argument("--include-regenerable-cache", action="store_true")

    p_vf = sub.add_parser("verify")
    p_vf.add_argument("--read-data", action="store_true")
    p_vf.add_argument("--read-data-subset", default="")

    p_rs = sub.add_parser("restore")
    p_rs.add_argument("--snapshot", default="latest")
    p_rs.add_argument("--profile", default="")
    p_rs.add_argument("--target", required=True)
    p_rs.add_argument("--staging-parent", default="")
    p_rs.add_argument("--allow-revision-mismatch", action="store_true")
    p_rs.add_argument("--allow-existing-approved", action="store_true")
    p_rs.add_argument("--verify-repo", action="store_true")

    args = parser.parse_args(argv)
    ws = Path(args.workspace).resolve()
    try:
        cfg = load_local_config(Path(args.config) if args.config else None, ws)
        # Precedence: 1. CLI args > 2. Local config > 3. Safe defaults
        eff_repo = args.repo or str(cfg.get("repository_path", ""))
        eff_pw_str = args.password_file or str(cfg.get("password_file", ""))
        eff_pw = Path(eff_pw_str) if eff_pw_str else None
        eff_stg = getattr(args, "staging_parent", "") or str(
            cfg.get("staging_root", "")
        )

        if args.cmd == "inventory":
            res: Any = collect_inventory(ws)
        elif args.cmd == "status":
            res = workspace_status(ws)
        elif args.cmd == "doctor":
            res = doctor_check(
                ws,
                repo=eff_repo or None,
                password_file=eff_pw,
                authorize_remote=args.authorize_remote,
            )
        elif args.cmd == "list":
            res = list_snapshots(
                eff_repo,
                password_file=eff_pw,
                authorize_remote=args.authorize_remote,
            )
        elif args.cmd == "backup":
            eff_prof = (
                args.profile
                or str(cfg.get("default_profile", ""))
                or "frozen_portfolio"
            )
            eff_cache = bool(
                args.include_regenerable_cache
                or cfg.get("include_regenerable_cache", False)
            )
            res = backup_workspace(
                ws,
                eff_repo,
                profile=eff_prof,
                password_file=eff_pw,
                init_repo=args.init,
                include_regenerable_cache=eff_cache,
                authorize_remote=args.authorize_remote,
            )
        elif args.cmd == "verify":
            res = verify_repository(
                eff_repo,
                password_file=eff_pw,
                read_data=args.read_data or not args.read_data_subset,
                read_data_subset=args.read_data_subset or None,
                authorize_remote=args.authorize_remote,
            )
        elif args.cmd == "restore":
            eff_prof = args.profile or None
            res = restore_snapshot(
                eff_repo,
                Path(args.target),
                snapshot_id=args.snapshot,
                profile=eff_prof,
                password_file=eff_pw,
                staging_parent=Path(eff_stg) if eff_stg else None,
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
