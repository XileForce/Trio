"""Stage only the measured Phase 1.24 synthetic artifacts for Phase 1.25."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from validate_coreml_lstm import CASES, verify_package


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase124_coreml", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    evidence = root / "docs/phase124-native-evidence"
    source = args.phase124_coreml / "lstm_typed_step_v1"
    reference = source / "reference_tensors.npz"
    require(sha(reference) == "53e5a20c01090ea43cdd0df40b102444a78b0ef719d75be97043bf59e7c1a603",
            "Not the measured Phase 1.24 synthetic reference")
    packages = {}
    for precision in ("fp32", "fp16"):
        manifest = evidence / f"{precision}.manifest.json"
        package = source / f"lstm_typed_step_v1_{precision}.mlpackage"
        verify_package(package, manifest, precision,
                       "0cf3db6e2401c2282473f664bae0d9a31a5d592adda976c9a4a642cb5d433cb5")
        packages[precision] = (package, manifest)
    fixtures = root / "Tests/Fixtures"
    ensemble = fixtures / "representative_trajectory_ensemble_v1.json"
    digest = json.loads((fixtures / "lightweight_fixtures_manifest_v1.json").read_text())
    require(sha(ensemble) == digest["files"][ensemble.name]["sha256"], "Unexpected tree fixture")
    cases = []
    with np.load(reference, allow_pickle=False) as data:
        for name in CASES:
            packed = data[f"{name}_input"]
            output = data[f"{name}_output"]
            masks = packed[..., 19:]
            values = packed[..., :19]
            require(np.isin(masks, (0, 1)).all() and (values[masks == 0] == 0).all(),
                    f"Invalid masked input: {name}")
            cases.append({
                "id": name,
                "raw": [float(v) * 4 + 2 if m else None
                        for v, m in zip(values.ravel(), masks.ravel(), strict=True)],
                "packed": packed.ravel().tolist(),
                "expected": output.ravel().tolist(),
            })
    args.destination.mkdir()
    shutil.copy2(ensemble, args.destination)
    shutil.copy2(fixtures / "lightweight_fixtures_manifest_v1.json", args.destination)
    for package, manifest in packages.values():
        shutil.copytree(package, args.destination / package.name)
        shutil.copy2(manifest, args.destination)
    for mode in ("unavailable", "invalid"):
        directory = args.destination / mode
        directory.mkdir()
        package, manifest = packages["fp32"]
        shutil.copy2(manifest, directory)
        if mode == "invalid":
            shutil.copytree(package, directory / package.name)
            weights = directory / package.name / "Data/com.apple.CoreML/weights/weight.bin"
            content = weights.read_bytes()
            weights.write_bytes(bytes([content[0] ^ 1]) + content[1:])
    (args.destination / "context.json").write_text(json.dumps(cases, allow_nan=False))


if __name__ == "__main__":
    main()
