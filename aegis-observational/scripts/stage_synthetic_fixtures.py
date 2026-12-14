"""Stage and verify synthetic Core ML fixtures for macOS and iOS Simulator XCTests."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from validate_coreml_lstm import CASES


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_fixtures(dest: Path) -> Path:
    resolved_dest = dest.resolve()
    obs_root = Path(__file__).resolve().parents[1]
    fix_src = obs_root / "Tests/Fixtures"
    coreml_tmp = resolved_dest.parent / f".coreml_stage_{resolved_dest.name}"
    shutil.rmtree(coreml_tmp, ignore_errors=True)
    shutil.rmtree(resolved_dest, ignore_errors=True)

    try:
        subprocess.run(
            [sys.executable, str(obs_root / "scripts/validate_coreml_lstm.py"), str(coreml_tmp)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        src = coreml_tmp / "lstm_typed_step_v1"
        resolved_dest.mkdir(parents=True, exist_ok=True)

        ensemble = fix_src / "representative_trajectory_ensemble_v1.json"
        manifest_file = fix_src / "lightweight_fixtures_manifest_v1.json"
        light_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if _sha256(ensemble) != light_manifest["files"][ensemble.name]["sha256"]:
            raise ValueError("representative_trajectory_ensemble_v1.json checksum mismatch")

        shutil.copy2(ensemble, resolved_dest)
        shutil.copy2(manifest_file, resolved_dest)

        for precision in ("fp32", "fp16"):
            pkg_src = src / f"lstm_typed_step_v1_{precision}.mlpackage"
            pkg_dst = resolved_dest / pkg_src.name
            shutil.copytree(pkg_src, pkg_dst)
            man_src = src / f"{precision}.manifest.json"
            man_dst = resolved_dest / man_src.name
            shutil.copy2(man_src, man_dst)
            man_data = json.loads(man_dst.read_text(encoding="utf-8"))
            for rel, expected_sha in man_data["files_sha256"].items():
                if _sha256(pkg_dst / rel) != expected_sha:
                    raise ValueError(f"Package checksum mismatch: {precision}/{rel}")

        for mode in ("unavailable", "invalid"):
            mdir = resolved_dest / mode
            mdir.mkdir()
            shutil.copy2(src / "fp32.manifest.json", mdir)
            if mode == "invalid":
                shutil.copytree(
                    src / "lstm_typed_step_v1_fp32.mlpackage",
                    mdir / "lstm_typed_step_v1_fp32.mlpackage",
                )
                w = mdir / "lstm_typed_step_v1_fp32.mlpackage/Data/com.apple.CoreML/weights/weight.bin"
                b = w.read_bytes()
                w.write_bytes(bytes([b[0] ^ 1]) + b[1:])

        cases = []
        with np.load(src / "reference_tensors.npz", allow_pickle=False) as data:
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
        (resolved_dest / "context.json").write_text(json.dumps(cases, allow_nan=False), encoding="utf-8")
        return resolved_dest
    finally:
        shutil.rmtree(coreml_tmp, ignore_errors=True)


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
