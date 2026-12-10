#!/usr/bin/env python3
"""Measure macOS Core ML parity for the frozen context-288 synthetic LSTM."""
from __future__ import annotations

import json
import math
import platform
import resource
import shutil
import statistics
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "aegis-research"))
from ml_research.manifest import sha256_file

ARCHITECTURE_ID = "lstm_typed_step_v1"
INPUT_SHAPE = (1, 288, 38)
OUTPUT_SHAPE = (1, 48, 3)
PRECISIONS = {"fp32": 0.001, "fp16": 0.05}
CASES = ("fully_observed", "missing_context", "alternate_masked", "all_missing", "boundary_pattern")
REPETITIONS = 50
MODEL_CONTRACT = {
    "architecture_id": ARCHITECTURE_ID,
    "context_length": 288,
    "rejected_context_length": 144,
    "channels": 19,
    "observation_masks": 19,
    "packed_width": 38,
    "parameters": 31177,
    "input_shape": ["batch", 288, 38],
    "output_shape": ["batch", 48, 3],
    "weights": "synthetic",
    "not_a_trained_checkpoint": True,
    "not_personal_health_data": True,
}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, body: dict) -> None:
    path.write_text(json.dumps(body, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def error(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"[:800]


def inventory(package: Path) -> dict[str, str]:
    require(package.is_dir(), f"Missing package: {package.name}")
    files = sorted(package.rglob("*"))
    require(not any(p.is_symlink() for p in files), "Unexpected symlink in model package")
    return {p.relative_to(package).as_posix(): sha256_file(p) for p in files if p.is_file()}


def verify_package(package: Path, manifest_path: Path, precision: str, weight_sha: str,
                   expected_architecture: str = ARCHITECTURE_ID) -> None:
    manifest = read(manifest_path)
    for k, value in {
        "schema_version": "aegis.synthetic_coreml_artifact.v1",
        "architecture_id": expected_architecture, "precision": precision,
        "evidence_classification": "synthetic_fixture",
        "prohibited_for_treatment": True, "synthetic_weight_sha256": weight_sha,
        "input_shape": list(INPUT_SHAPE), "output_shape": list(OUTPUT_SHAPE),
    }.items():
        require(manifest.get(k) == value, f"Artifact manifest {k} mismatch")
    package_manifest = read(package / "Manifest.json")
    root = package_manifest["rootModelIdentifier"]
    require(package_manifest["itemInfoEntries"][root]["path"] == "com.apple.CoreML/model.mlmodel",
            "Incompatible Core ML package manifest")
    actual = inventory(package)
    require({"Manifest.json", "Data/com.apple.CoreML/model.mlmodel",
             "Data/com.apple.CoreML/weights/weight.bin"} <= actual.keys(), "Incomplete package")
    require(actual == manifest.get("files_sha256"), "Model package inventory or SHA-256 mismatch")


def rejection(operation) -> dict:
    try:
        operation()
    except Exception as exc:
        return {"rejected": True, "error": error(exc)}
    return {"rejected": False}


def prediction(model, features):
    result = model.predict({"features": features})
    require(len(result) == 1, "Expected one Core ML output")
    return next(iter(result.values()))


def make_reference(destination: Path, model, selected_export):
    import numpy as np
    import torch

    fully = selected_export.example_features(1, selected_export.SYNTHETIC_SEED + 3).clone()
    # Use independently populated values so every fully observed slot has a value.
    generator = torch.Generator().manual_seed(selected_export.SYNTHETIC_SEED + 3)
    fully[..., :19] = torch.randn(1, 288, 19, generator=generator)
    fully[..., 19:] = 1
    boundary = torch.ones(INPUT_SHAPE)
    boundary[:, ::2, :19] = -1
    boundary[:, 1::4, 19:] = 0
    boundary[..., :19] *= boundary[..., 19:]
    examples = (
        fully, selected_export.example_features(1),
        selected_export.example_features(1, selected_export.SYNTHETIC_SEED + 1),
        torch.zeros(INPUT_SHAPE), boundary,
    )
    tensors = {}
    duplicate = selected_export.synthetic_lstm()
    with torch.no_grad():
        for name, example in zip(CASES, examples, strict=True):
            output = model(example).float().numpy()
            require(tuple(output.shape) == OUTPUT_SHAPE and np.isfinite(output).all()
                    and np.array_equal(output, duplicate(example).float().numpy()),
                    f"Non-deterministic or malformed eager reference: {name}")
            tensors[f"{name}_input"] = example.numpy().copy()
            tensors[f"{name}_output"] = output
    np.savez(destination / "reference_tensors.npz", **tensors)
    return tensors


def measure(package: Path, unit, tolerance: float, tensors: dict) -> tuple[dict, Any]:
    import coremltools as ct
    import numpy as np
    import psutil

    proc = psutil.Process()
    rss_before = proc.memory_info().rss
    tracemalloc.start()
    try:
        t0 = time.perf_counter()
        model = ct.models.MLModel(str(package), compute_units=unit)
        init = time.perf_counter() - t0
        inp, = model.get_spec().description.input
        out, = model.get_spec().description.output
        require(inp.name == "features" and tuple(inp.type.multiArrayType.shape) == INPUT_SHAPE,
                "Core ML package input contract mismatch")
        t0 = time.perf_counter()
        first = np.asarray(prediction(model, tensors[f"{CASES[0]}_input"]))
        first_seconds = time.perf_counter() - t0
        rows, gaps = {}, []
        for name in CASES:
            candidate = first if name == CASES[0] else np.asarray(prediction(model, tensors[f"{name}_input"]))
            nonfinite = int(candidate.size - np.isfinite(candidate).sum())
            shape = list(candidate.shape)
            row = {"output_shape": shape, "nonfinite_outputs": nonfinite}
            if tuple(shape) == OUTPUT_SHAPE and nonfinite == 0:
                gap = np.abs(candidate.astype(np.float64) - tensors[f"{name}_output"])
                gaps.append(gap)
                row.update(max_abs=float(gap.max()), mean_abs=float(gap.mean()))
            rows[name] = row
        samples = []
        for i in range(REPETITIONS):
            t0 = time.perf_counter()
            prediction(model, tensors[f"{CASES[i % len(CASES)]}_input"])
            samples.append(time.perf_counter() - t0)
        max_abs = max(float(x.max()) for x in gaps) if gaps else None
        return {
            "executed": True, "requested_compute_unit": unit.name,
            "hardware_execution": "CPU_ONLY_REQUESTED" if unit.name == "CPU_ONLY" else "NOT_ATTRIBUTED",
            "output_name": out.name, "cases": rows,
            "max_abs_vs_eager": max_abs,
            "mean_abs_vs_eager": float(np.mean(gaps)) if gaps else None,
            "within_tolerance": len(gaps) == len(CASES) and max_abs <= tolerance,
            "cold_init_seconds": init, "first_inference_seconds": first_seconds,
            "warm_median_seconds": statistics.median(samples),
            "warm_p95_seconds": sorted(samples)[math.ceil(.95 * len(samples)) - 1],
            "warm_samples": len(samples),
            "rss_before_bytes": rss_before, "rss_after_bytes": proc.memory_info().rss,
            "process_lifetime_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "python_allocator_peak_bytes": tracemalloc.get_traced_memory()[1],
        }, model
    finally:
        tracemalloc.stop()


def test_rejections(package, manifest, precision, weights, model, features) -> dict:
    import coremltools as ct
    import numpy as np

    def load(path):
        return ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)

    expected = np.asarray(prediction(model, features))
    with tempfile.TemporaryDirectory(dir=package.parent) as directory:
        tmp = Path(directory)
        tampered = tmp / "tampered.mlpackage"
        shutil.copytree(package, tampered)
        weight = tampered / "Data/com.apple.CoreML/weights/weight.bin"
        blob = bytearray(weight.read_bytes())
        blob[-4] ^= 0x80
        weight.write_bytes(blob)
        artifact = rejection(lambda: verify_package(tampered, manifest, precision, weights))
        require(artifact["rejected"] and "SHA-256 mismatch" in artifact["error"],
                "Tampered weight was not rejected by the integrity contract")
        try:
            candidate = np.asarray(prediction(load(tampered), features))
            runtime = {"disposition": "ACCEPTED_WITH_ALTERED_OUTPUT" if
                       not np.array_equal(expected, candidate) else "ACCEPTED_WITHOUT_DETECTED_OUTPUT_CHANGE"}
        except Exception as exc:
            runtime = {"disposition": "REJECTED_BY_RUNTIME", "error": error(exc)}

        broken = tmp / "broken.mlpackage"
        shutil.copytree(package, broken)
        (broken / "Manifest.json").write_text("{}")
        bad_manifest = tmp / "invalid.json"
        bad_manifest.write_text("{")
        missing = tmp / "missing.mlpackage"
        return {
            "invalid_input_shape": rejection(lambda: prediction(model, np.zeros((1, 10, 38), np.float32))),
            "rejected_context_144": rejection(lambda: prediction(model, np.zeros((1, 144, 38), np.float32))),
            "missing_package": rejection(lambda: load(missing)),
            "corrupted_package_manifest": rejection(lambda: verify_package(broken, manifest, precision, weights)),
            "corrupted_artifact_manifest": rejection(lambda: verify_package(package, bad_manifest, precision, weights)),
            "incorrect_model_identity": rejection(lambda: verify_package(package, manifest, precision, weights, "wrong_id")),
            "corrupted_weight_artifact": artifact, "corrupted_weight_runtime": runtime,
        }


def verify_validation_report(root: Path) -> None:
    report = read(root / "coreml_validation.json")
    for k, value in MODEL_CONTRACT.items():
        require(report["contract"].get(k) == value, f"Core ML architecture {k} mismatch")
    require(report["outcome"] == "NATIVE_COREML_EXECUTED_ON_MACOS"
            and report["host"]["system"] == "Darwin"
            and report["evidence_classification"] == "synthetic_fixture"
            and report["physical_iphone_execution"] == "NOT_PERFORMED"
            and report["ane_execution_claimed"] is False, "Incorrect Core ML evidence classification")
    dst = root / ARCHITECTURE_ID
    for relative, digest in report["reference_files_sha256"].items():
        require(sha256_file(dst / relative) == digest, f"Reference checksum mismatch: {relative}")
    require("reference_tensors.npz" in report["reference_files_sha256"], "Missing checked reference tensors")
    for precision, tolerance in PRECISIONS.items():
        row = report[precision]
        package = dst / f"{ARCHITECTURE_ID}_{precision}.mlpackage"
        require(row["conversion"]["ok"] is True and row["tolerance"] == tolerance,
                f"{precision} conversion or tolerance invalid")
        manifest = dst / f"{precision}.manifest.json"
        require(sha256_file(manifest) == row["artifact_manifest_sha256"],
                f"{precision} artifact manifest checksum mismatch")
        verify_package(package, manifest, precision, report["synthetic_weight_sha256"])
        cpu = row["configurations"]["CPU_ONLY"]
        require(cpu["executed"] is True and cpu["within_tolerance"] is True
                and cpu["requested_compute_unit"] == "CPU_ONLY"
                and cpu["cases"].keys() == set(CASES), f"{precision} incomplete CPU parity")
        for case in [*cpu["cases"].values(),
                     {"max_abs": cpu["max_abs_vs_eager"], "mean_abs": cpu["mean_abs_vs_eager"],
                      "output_shape": list(OUTPUT_SHAPE), "nonfinite_outputs": 0}]:
            require(case["output_shape"] == list(OUTPUT_SHAPE) and case["nonfinite_outputs"] == 0
                    and 0 <= case["mean_abs"] <= case["max_abs"] <= tolerance,
                    f"{precision} malformed or out-of-tolerance parity metrics")
        for key in ("invalid_input_shape", "rejected_context_144", "missing_package",
                    "corrupted_package_manifest", "corrupted_artifact_manifest",
                    "incorrect_model_identity", "corrupted_weight_artifact"):
            require(row["rejections"][key]["rejected"] is True, f"{precision} missing rejection: {key}")
        require(row["rejections"]["corrupted_weight_runtime"]["disposition"] in
                {"REJECTED_BY_RUNTIME", "ACCEPTED_WITH_ALTERED_OUTPUT", "ACCEPTED_WITHOUT_DETECTED_OUTPUT_CHANGE"},
                f"{precision} invalid runtime corruption result")


def validate(root: Path, report: dict) -> None:
    if platform.system() != "Darwin":
        report["reason"] = "Native Core ML MLModel.predict requires macOS."
        return
    import coremltools as ct
    import torch
    from ml_research.mobile_export import selected_lstm_export as selected

    torch.set_num_threads(1)
    facts = selected.contract_facts()
    for key, value in MODEL_CONTRACT.items():
        require(facts.get(key) == value, f"Selected export architecture {key} mismatch")
    report["contract"] = facts
    report["coremltools"] = ct.__version__
    devices = sorted(type(d).__name__ for d in ct.models.MLModel.get_available_compute_devices())
    report["runtime_advertised_compute_devices"] = devices
    destination = root / ARCHITECTURE_ID
    export = selected.export_selected_contextual_lstm(destination)
    report["onnx"] = export.get("onnx")
    report["export_status"] = export.get("status")
    weights = export["synthetic_weight_sha256"]
    model = selected.synthetic_lstm()
    require(weights == selected.synthetic_weight_sha256(model), "Export and eager weights differ")
    report["synthetic_weight_sha256"] = weights
    tensors = make_reference(destination, model, selected)
    report["reference_files_sha256"] = {
        p.name: sha256_file(p) for p in sorted(destination.iterdir())
        if p.is_file() and (p.name.endswith((".onnx", ".onnx.data", ".sidecar.json"))
                            or p.name == "reference_tensors.npz")
    }
    for precision, tolerance in PRECISIONS.items():
        package = destination / f"{ARCHITECTURE_ID}_{precision}.mlpackage"
        manifest = destination / f"{precision}.manifest.json"
        converted = export["coreml"][precision]
        conversion = {k: converted[k] for k in ("ok", "bytes", "relative_files", "error") if k in converted}
        row = {"conversion": conversion, "tolerance": tolerance, "configurations": {}}
        report[precision] = row
        if not row["conversion"].get("ok"):
            continue
        write(manifest, {
            "schema_version": "aegis.synthetic_coreml_artifact.v1",
            "architecture_id": ARCHITECTURE_ID, "precision": precision,
            "evidence_classification": "synthetic_fixture",
            "prohibited_for_treatment": True, "synthetic_weight_sha256": weights,
            "input_shape": list(INPUT_SHAPE), "output_shape": list(OUTPUT_SHAPE),
            "files_sha256": inventory(package),
        })
        verify_package(package, manifest, precision, weights)
        row["artifact_manifest_sha256"] = sha256_file(manifest)
        for unit in (ct.ComputeUnit.CPU_ONLY, ct.ComputeUnit.CPU_AND_GPU, ct.ComputeUnit.CPU_AND_NE, ct.ComputeUnit.ALL):
            if unit.name == "CPU_AND_NE" and "MLNeuralEngineComputeDevice" not in devices:
                row["configurations"][unit.name] = {"executed": False, "disposition": "UNAVAILABLE",
                                                   "reason": "Runtime does not advertise a Neural Engine device"}
                continue
            try:
                metrics, runtime = measure(package, unit, tolerance, tensors)
                row["configurations"][unit.name] = metrics
                if unit == ct.ComputeUnit.CPU_ONLY:
                    row["rejections"] = test_rejections(package, manifest, precision, weights,
                                                        runtime, tensors[f"{CASES[0]}_input"])
            except Exception as exc:
                row.setdefault("configuration_errors", {})[unit.name] = error(exc)
    report["outcome"] = "NATIVE_COREML_EXECUTED_ON_MACOS"


def main() -> int:
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    report = {
        "outcome": "NATIVE_VALIDATION_REQUIRED",
        "evidence_classification": "synthetic_fixture",
        "physical_iphone_execution": "NOT_PERFORMED",
        "ane_execution_claimed": False,
        "model_output_units": "native_model_output_units",
        "host": {"system": platform.system(), "machine": platform.machine(), "python": platform.python_version()},
    }
    try:
        validate(root, report)
        write(root / "coreml_validation.json", report)
        verify_validation_report(root)
    except Exception as exc:
        report["outcome"] = "NATIVE_VALIDATION_REQUIRED"
        report["validation_error"] = error(exc)
    write(root / "coreml_validation.json", report)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["outcome"] == "NATIVE_COREML_EXECUTED_ON_MACOS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
