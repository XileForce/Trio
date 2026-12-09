#!/usr/bin/env python3
"""Core ML FP32/FP16 check for the synthetic ``lstm_typed_step_v1`` graph.

This process does not install anything on a phone. On a host that cannot
execute Core ML it returns ``NATIVE_VALIDATION_REQUIRED`` and names the
missing capability. macOS Core ML execution is not iOS simulator execution
and is not physical iPhone execution.
"""

from __future__ import annotations

import json
import platform
import shutil
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

ARCHITECTURE_ID = "lstm_typed_step_v1"
FP32_TOLERANCE = 1e-3
FP16_TOLERANCE = 5e-2


def _host() -> dict[str, str]:
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }


def _required(
    reason: str, *, detail: dict[str, Any] | None = None
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "outcome": "NATIVE_VALIDATION_REQUIRED",
        "architecture_id": ARCHITECTURE_ID,
        "weights": "synthetic",
        "macos_coreml_execution": "NOT_RUN",
        "ios_simulator_execution": "NOT_THIS_PROCESS",
        "physical_iphone_execution": "NOT_PERFORMED",
        "iphone_compatibility_claimed": False,
        "reason": reason,
        "host": _host(),
    }
    if detail:
        body["detail"] = detail
    return body


def _percentile_median(samples: list[float]) -> float:
    ordered = sorted(samples)
    return ordered[len(ordered) // 2]


def _predict_package(
    package: Path,
    features: Any,
    bad_shape: Any,
) -> dict[str, Any]:
    import coremltools as ct

    origin = time.perf_counter()
    model = ct.models.MLModel(str(package))
    cold = time.perf_counter() - origin
    started = tracemalloc.is_tracing()
    if not started:
        tracemalloc.start()
    origin = time.perf_counter()
    first = model.predict({"features": features})
    first_seconds = time.perf_counter() - origin
    samples: list[float] = []
    output = first
    for _ in range(10):
        origin = time.perf_counter()
        output = model.predict({"features": features})
        samples.append(time.perf_counter() - origin)
    _current, peak = tracemalloc.get_traced_memory()
    if not started:
        tracemalloc.stop()
    shape_error = None
    try:
        model.predict({"features": bad_shape})
        shape_failed = False
    except Exception as exc:  # noqa: BLE001
        shape_failed = True
        shape_error = f"{type(exc).__name__}: {exc}"[:500]
    missing = package.parent / "missing-lstm.mlpackage"
    try:
        ct.models.MLModel(str(missing))
        missing_failed = False
        missing_error = None
    except Exception as exc:  # noqa: BLE001
        missing_failed = True
        missing_error = f"{type(exc).__name__}: {exc}"[:500]
    weight = next(package.rglob("weight.bin"), None)
    corrupt_failed = None
    corrupt_changed = None
    corrupt_error = None
    if weight is not None:
        corrupted = package.parent / f"corrupt-{package.name}"
        if corrupted.exists():
            shutil.rmtree(corrupted)
        shutil.copytree(package, corrupted)
        target = corrupted / weight.relative_to(package)
        blob = bytearray(target.read_bytes())
        if len(blob) > 64:
            blob[64] ^= 0xFF
        target.write_bytes(bytes(blob))
        try:
            broken = ct.models.MLModel(str(corrupted))
            try:
                other = broken.predict({"features": features})
                left = _first_array(output)
                right = _first_array(other)
                corrupt_changed = left is None or right is None or (
                    abs(float((left - right).max())) > 0
                )
                corrupt_failed = False
            except Exception as exc:  # noqa: BLE001
                corrupt_failed = True
                corrupt_error = f"{type(exc).__name__}: {exc}"[:500]
        except Exception as exc:  # noqa: BLE001
            corrupt_failed = True
            corrupt_error = f"{type(exc).__name__}: {exc}"[:500]
    values = _first_array(output)
    return {
        "cold_init_seconds": cold,
        "first_inference_seconds": first_seconds,
        "warm_inference_seconds": _percentile_median(samples),
        "warm_samples": len(samples),
        "tracemalloc_peak_bytes": int(peak),
        "output": values,
        "bad_shape_fails": shape_failed,
        "bad_shape_error": shape_error,
        "missing_package_fails": missing_failed,
        "missing_package_error": missing_error,
        "corrupted_weight_fails": corrupt_failed,
        "corrupted_weight_changes_output": corrupt_changed,
        "corrupted_weight_error": corrupt_error,
        "corrupted_weight_rejected": bool(corrupt_failed or corrupt_changed),
    }


def _first_array(prediction: dict[str, Any]) -> Any:
    import numpy as np

    for value in prediction.values():
        array = np.asarray(value)
        if array.size:
            return array
    return None


def _gap(reference: Any, candidate: Any) -> float | None:
    import numpy as np

    if candidate is None:
        return None
    return float(np.max(np.abs(np.asarray(reference) - np.asarray(candidate))))


def validate(out_dir: Path) -> dict[str, Any]:
    if platform.system() != "Darwin":
        return _required(
            "Core ML execution requires macOS. "
            "This host cannot run MLModel.predict. "
            "iOS simulator execution and physical iPhone execution "
            "are separate and were not performed."
        )
    research = Path(__file__).resolve().parents[2] / "aegis-research"
    sys.path.insert(0, str(research))
    try:
        import coremltools as ct
        import numpy as np
        import torch
    except Exception as exc:  # noqa: BLE001
        return _required(
            "macOS is present but Core ML conversion dependencies are missing",
            detail={"error": f"{type(exc).__name__}: {exc}"[:500]},
        )
    from ml_research.mobile_export.selected_lstm_export import (
        ARCHITECTURE_ID as exported_id,
    )
    from ml_research.mobile_export.selected_lstm_export import (
        example_features,
        export_selected_contextual_lstm,
        synthetic_lstm,
    )

    if exported_id != ARCHITECTURE_ID:
        return _required("architecture id drifted from lstm_typed_step_v1")
    destination = out_dir / "lstm_typed_step_v1"
    report = export_selected_contextual_lstm(destination)
    if report.get("native_execution") == "NATIVE_VALIDATION_REQUIRED" and (
        not (destination / "lstm_typed_step_v1_fp32.mlpackage").is_dir()
    ):
        blocked = _required(
            "Core ML packages were not produced on this Mac",
            detail={"export_outcome": report.get("outcome")},
        )
        blocked["export"] = {
            "outcome": report.get("outcome"),
            "native_execution": report.get("native_execution"),
        }
        return blocked
    model = synthetic_lstm()
    example = example_features(1)
    with torch.no_grad():
        reference = model(example).float().numpy()
    features = example.detach().cpu().numpy()
    bad = np.zeros((1, 10, 38), dtype=np.float32)
    checked: dict[str, Any] = {}
    precisions = (("fp32", FP32_TOLERANCE), ("fp16", FP16_TOLERANCE))
    for suffix, tolerance in precisions:
        package = destination / f"lstm_typed_step_v1_{suffix}.mlpackage"
        if not package.is_dir():
            checked[suffix] = {"present": False}
            continue
        try:
            measured = _predict_package(package, features, bad)
        except Exception as exc:  # noqa: BLE001
            checked[suffix] = {
                "present": True,
                "executed": False,
                "error": f"{type(exc).__name__}: {exc}"[:500],
            }
            continue
        gap = _gap(reference, measured.pop("output"))
        measured["present"] = True
        measured["executed"] = True
        measured["max_abs_vs_eager"] = gap
        measured["tolerance"] = tolerance
        measured["within_tolerance"] = gap is not None and gap <= tolerance
        checked[suffix] = measured
    fp32_ok = bool(checked.get("fp32", {}).get("within_tolerance"))
    fp16_ok = bool(checked.get("fp16", {}).get("within_tolerance"))
    rejection_ok = all(
        checked.get(suffix, {}).get("bad_shape_fails")
        and checked.get(suffix, {}).get("missing_package_fails")
        and checked.get(suffix, {}).get("corrupted_weight_rejected")
        for suffix in ("fp32", "fp16")
    )
    executed = fp32_ok and fp16_ok and rejection_ok
    return {
        "outcome": (
            "NATIVE_COREML_EXECUTED_ON_MACOS"
            if executed
            else "NATIVE_VALIDATION_REQUIRED"
        ),
        "architecture_id": ARCHITECTURE_ID,
        "weights": "synthetic",
        "macos_coreml_execution": "EXECUTED" if executed else "ATTEMPTED",
        "ios_simulator_execution": "NOT_THIS_PROCESS",
        "physical_iphone_execution": "NOT_PERFORMED",
        "iphone_compatibility_claimed": False,
        "coremltools": ct.__version__,
        "fp32": checked.get("fp32"),
        "fp16": checked.get("fp16"),
        "fp32_tolerance": FP32_TOLERANCE,
        "fp16_tolerance": FP16_TOLERANCE,
        "reference": "eager float32 TypedLSTM synthetic weights",
        "host": _host(),
    }


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/aegis-coreml")
    out.mkdir(parents=True, exist_ok=True)
    body = validate(out)
    text = json.dumps(body, indent=2, default=str) + "\n"
    (out / "coreml_validation.json").write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0 if body["outcome"] == "NATIVE_COREML_EXECUTED_ON_MACOS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
