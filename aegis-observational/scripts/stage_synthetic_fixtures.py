"""Stage and verify synthetic Core ML fixtures safely for macOS and iOS Simulator XCTests."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np
from validate_coreml_lstm import CASES

OWNERSHIP_MARKER = ".aegis_synthetic_fixture_stage.json"
OWNERSHIP_SCHEMA = "aegis_synthetic_fixture_stage_v1"
EXPECTED_REFERENCE_TENSORS_SHA256 = (
    "53e5a20c01090ea43cdd0df40b102444a78b0ef719d75be97043bf59e7c1a603"
)
EXPECTED_SYNTHETIC_WEIGHT_SHA256 = (
    "0cf3db6e2401c2282473f664bae0d9a31a5d592adda976c9a4a642cb5d433cb5"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_destination(dest: Path, repo_root: Path) -> Path:
    if "\x00" in str(dest):
        raise ValueError("Null byte in destination path")
    if dest.is_symlink():
        raise PermissionError(f"Refusing symlink destination: {dest}")

    # Check every existing component from cwd/anchor for symlinks under repo or dest parent
    raw = Path(dest)
    cursor = Path(raw.anchor) if raw.is_absolute() else Path.cwd()
    parts = raw.parts[1:] if raw.is_absolute() else raw.parts
    resolved_repo = repo_root.resolve(strict=False)
    for part in parts:
        if part in {"", "."}:
            continue
        if part == "..":
            cursor = cursor.parent
            continue
        cursor = cursor / part
        if cursor.is_symlink():
            parent_res = cursor.parent.resolve(strict=False)
            if parent_res == resolved_repo or resolved_repo in parent_res.parents:
                raise PermissionError(f"Refusing symlink component inside repo: {cursor}")
            if cursor == dest:
                raise PermissionError(f"Refusing symlink destination: {cursor}")

    resolved_dest = dest.resolve(strict=False)
    forbidden_roots = [
        resolved_repo,
        resolved_repo / "aegis-research",
        resolved_repo / "aegis-observational",
        resolved_repo / "aegis-offline-parity",
        resolved_repo / "aegis-telemetry",
        resolved_repo / "Trio",
        resolved_repo / "aegis-research" / "models_local",
        resolved_repo / "aegis-research" / "data_local",
        resolved_repo / "aegis-research" / "exports",
        resolved_repo / "aegis-research" / "apple_health_export",
    ]
    for root in forbidden_roots:
        r = root.resolve(strict=False)
        if resolved_dest == r or r in resolved_dest.parents or resolved_dest in r.parents:
            raise PermissionError(
                f"Refusing protected repository or private artifact destination: {resolved_dest}"
            )

    if resolved_dest.exists():
        if not resolved_dest.is_dir():
            raise PermissionError(f"Destination exists and is not a directory: {resolved_dest}")
        entries = list(resolved_dest.iterdir())
        if entries:
            marker_path = resolved_dest / OWNERSHIP_MARKER
            if not marker_path.is_file() or marker_path.is_symlink():
                raise PermissionError(
                    f"Refusing to overwrite non-empty directory without {OWNERSHIP_MARKER}: {resolved_dest}"
                )
            try:
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise PermissionError(f"Invalid ownership marker at {marker_path}") from exc
            if marker.get("schema") != OWNERSHIP_SCHEMA:
                raise PermissionError(f"Unexpected ownership marker schema at {marker_path}")
            owned_files = set(marker.get("owned_files", []))
            if not owned_files:
                raise PermissionError(
                    f"Ownership marker missing owned_files inventory at {marker_path}"
                )
            for item in resolved_dest.rglob("*"):
                if item == marker_path:
                    continue
                rel = item.relative_to(resolved_dest).as_posix()
                if item.is_dir():
                    if not any(f.startswith(rel + "/") for f in owned_files):
                        raise PermissionError(
                            f"Refusing to overwrite directory with unowned subdir: {item}"
                        )
                elif rel not in owned_files:
                    raise PermissionError(
                        f"Refusing to overwrite directory containing unowned file: {item}"
                    )

    return resolved_dest


def _remove_owned_backup(backup_dir: Path, owned_files: set[str]) -> None:
    """Remove only previously owned files and marker from backup_dir."""
    for rel in sorted(owned_files, reverse=True):
        target = backup_dir / rel
        if target.is_file() or target.is_symlink():
            target.unlink(missing_ok=True)
    marker = backup_dir / OWNERSHIP_MARKER
    if marker.is_file() or marker.is_symlink():
        marker.unlink(missing_ok=True)
    for root, dirs, files in os.walk(backup_dir, topdown=False):
        if not dirs and not files:
            Path(root).rmdir()


def stage_fixtures(
    dest: Path,
    *,
    simulate_failure_before_publish: bool = False,
) -> Path:
    obs_root = Path(__file__).resolve().parents[1]
    repo_root = obs_root.parent
    resolved_dest = _validate_destination(dest, repo_root)
    resolved_dest.parent.mkdir(parents=True, exist_ok=True)

    fix_src = obs_root / "Tests/Fixtures"
    evidence_dir = obs_root / "docs/phase124-native-evidence"

    lock_path = resolved_dest.parent / f".{resolved_dest.name}.stage.lock"
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(
            prefix=f".aegis_stage_{resolved_dest.name}_",
            dir=str(resolved_dest.parent),
        ) as tmp_root_str:
            tmp_root = Path(tmp_root_str)
            coreml_tmp = tmp_root / "coreml_export"
            staged_dir = tmp_root / "staged"
            staged_dir.mkdir(parents=True, exist_ok=True)

            subprocess.run(
                [sys.executable, str(obs_root / "scripts/validate_coreml_lstm.py"), str(coreml_tmp)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            src = coreml_tmp / "lstm_typed_step_v1"

            # Verify independently pinned Phase 1.24 reference tensors
            ref_tensors = src / "reference_tensors.npz"
            if _sha256(ref_tensors) != EXPECTED_REFERENCE_TENSORS_SHA256:
                raise ValueError("Independent Phase 1.24 reference_tensors.npz SHA-256 mismatch")

            ensemble = fix_src / "representative_trajectory_ensemble_v1.json"
            manifest_file = fix_src / "lightweight_fixtures_manifest_v1.json"
            light_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            if _sha256(ensemble) != light_manifest["files"][ensemble.name]["sha256"]:
                raise ValueError("representative_trajectory_ensemble_v1.json checksum mismatch")

            shutil.copy2(ensemble, staged_dir)
            shutil.copy2(manifest_file, staged_dir)

            for precision in ("fp32", "fp16"):
                pinned_manifest = json.loads(
                    (evidence_dir / f"{precision}.manifest.json").read_text(encoding="utf-8")
                )
                pkg_src = src / f"lstm_typed_step_v1_{precision}.mlpackage"
                pkg_dst = staged_dir / pkg_src.name
                shutil.copytree(pkg_src, pkg_dst)

                man_src = src / f"{precision}.manifest.json"
                man_dst = staged_dir / man_src.name
                shutil.copy2(man_src, man_dst)
                man_data = json.loads(man_dst.read_text(encoding="utf-8"))

                # Validate against independently pinned Phase 1.24 expectations
                if (
                    man_data.get("synthetic_weight_sha256") != EXPECTED_SYNTHETIC_WEIGHT_SHA256
                    or man_data.get("input_shape") != pinned_manifest["input_shape"]
                    or man_data.get("output_shape") != pinned_manifest["output_shape"]
                    or man_data.get("evidence_classification") != "synthetic_fixture"
                    or man_data.get("prohibited_for_treatment") is not True
                ):
                    raise ValueError(f"Manifest contract mismatch for {precision}")

                weight_rel = "Data/com.apple.CoreML/weights/weight.bin"
                if _sha256(pkg_dst / weight_rel) != pinned_manifest["files_sha256"][weight_rel]:
                    raise ValueError(f"Pinned weight.bin SHA-256 mismatch for {precision}")

                for rel, expected_sha in man_data["files_sha256"].items():
                    if _sha256(pkg_dst / rel) != expected_sha:
                        raise ValueError(f"Package checksum mismatch: {precision}/{rel}")

            for mode in ("unavailable", "invalid"):
                mdir = staged_dir / mode
                mdir.mkdir()
                shutil.copy2(src / "fp32.manifest.json", mdir)
                if mode == "invalid":
                    shutil.copytree(
                        src / "lstm_typed_step_v1_fp32.mlpackage",
                        mdir / "lstm_typed_step_v1_fp32.mlpackage",
                    )
                    w = (
                        mdir
                        / "lstm_typed_step_v1_fp32.mlpackage/Data/com.apple.CoreML/weights/weight.bin"
                    )
                    b = w.read_bytes()
                    w.write_bytes(bytes([b[0] ^ 1]) + b[1:])

            cases = []
            with np.load(ref_tensors, allow_pickle=False) as data:
                for name in CASES:
                    packed = data[f"{name}_input"]
                    output = data[f"{name}_output"]
                    masks = packed[..., 19:]
                    values = packed[..., :19]
                    cases.append(
                        {
                            "id": name,
                            "raw": [
                                float(v) * 4 + 2 if m else None
                                for v, m in zip(values.ravel(), masks.ravel(), strict=True)
                            ],
                            "packed": packed.ravel().tolist(),
                            "expected": output.ravel().tolist(),
                        }
                    )
            (staged_dir / "context.json").write_text(
                json.dumps(cases, allow_nan=False), encoding="utf-8"
            )
            owned_files = sorted(
                p.relative_to(staged_dir).as_posix()
                for p in staged_dir.rglob("*")
                if p.is_file()
            )
            (staged_dir / OWNERSHIP_MARKER).write_text(
                json.dumps(
                    {
                        "schema": OWNERSHIP_SCHEMA,
                        "fixtures": "synthetic_only",
                        "owned_files": owned_files,
                    }
                ),
                encoding="utf-8",
            )

            if simulate_failure_before_publish:
                raise RuntimeError("Simulated staging failure before atomic publication")

            # Re-validate destination under lock and publish atomically.
            _validate_destination(resolved_dest, repo_root)
            prior_owned: set[str] = set()
            backup_dir: Path | None = None
            if resolved_dest.exists():
                old_marker = resolved_dest / OWNERSHIP_MARKER
                if old_marker.is_file():
                    prior_owned = set(
                        json.loads(old_marker.read_text(encoding="utf-8")).get("owned_files", [])
                    )
                backup_dir = resolved_dest.parent / f".{resolved_dest.name}.bak.{uuid.uuid4().hex[:8]}"
                resolved_dest.rename(backup_dir)
            try:
                staged_dir.rename(resolved_dest)
            except Exception:
                if backup_dir is not None and backup_dir.exists() and not resolved_dest.exists():
                    backup_dir.rename(resolved_dest)
                raise
            if backup_dir is not None and backup_dir.exists():
                _remove_owned_backup(backup_dir, prior_owned)

        return resolved_dest
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("/private/tmp/aegis_synthetic_fixtures"),
        help="Destination directory (resolved against /private/tmp on macOS)",
    )
    args = parser.parse_args()
    staged = stage_fixtures(args.dest)
    print(f"AEGIS_INTEGRATED_FIXTURES={staged}")
    print(f"TEST_RUNNER_AEGIS_INTEGRATED_FIXTURES={staged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
