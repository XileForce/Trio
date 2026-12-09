#!/usr/bin/env python3
"""Core ML FP32/FP16 check for the synthetic ``lstm_typed_step_v1`` graph.

The selected contract is Phase 1.8 context 288: 19 channels + 19
observation masks, packed width 38, output ``batch x 48 x 3``, 31,177
parameters. Context 144 is rejected. Weights are synthetic.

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
CONTEXT = 288
REJECTED_CONTEXT = 144
CHANNELS = 19
PACKED_WIDTH = 38
HORIZON = 48
PARAMETERS = 31177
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
        "context_length": CONTEXT,
        "rejected_context_length": REJECTED_CONTEXT,
        "channels": CHANNELS,
        "observation_masks": CHANNELS,
        "packed_width": PACKED_WIDTH,
        "parameters_expected": PARAMETERS,
        "output_shape": ["batch", HORIZON, 3],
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
    legacy_error = None
    try:
        import numpy as np

        legacy = np.zeros((1, REJECTED_CONTEXT, PACKED_WIDTH), dtype=np.float32)
        model.predict({"features": legacy})
        legacy_failed = False
    except Exception as exc:  # noqa: BLE001
        legacy_failed = True
        legacy_error = f"{type(exc).__name__}: {exc}"[:500]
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
                corrupt_changed = (
                    left is None
                    or right is None
                    or (abs(float((left - right).max())) > 0)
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
        "rejected_context_144_fails": legacy_failed,
        "rejected_context_144_error": legacy_error,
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


def _onnx_summary(report: dict[str, Any]) -> dict[str, Any]:
    if report.get("status") != "MEASURED":
        return {
            "status": report.get("status", "BLOCKED"),
            "ok": False,
            "reason": report.get("reason"),
            "missing_packages": report.get("missing_packages"),
        }
    onnx_report = report["onnx"]
    failures = onnx_report["load_failures"]
    latency = report["cpu_latency"]
    return {
        "status": "MEASURED",
        "input_dims": onnx_report.get("input_dims"),
        "output_shape": report.get("output_shape"),
        "parameters": report.get("parameters"),
        "onnxruntime_max_abs": onnx_report.get("onnxruntime_max_abs"),
        "onnxruntime_batch2_max_abs": onnx_report.get(
            "onnxruntime_batch2_max_abs"
        ),
        "embedded_bytes": onnx_report.get("embedded_bytes"),
        "complete_package_bytes": onnx_report.get("complete_package_bytes"),
        "rejected_context_144_fails": failures.get(
            "rejected_context_144_fails"
        ),
        "bad_input_shape_fails": failures.get("bad_input_shape_fails"),
        "corrupted_fails_or_changes": failures.get(
            "corrupted_fails_or_changes"
        ),
        "missing_external_data_fails": failures.get(
            "missing_external_data_fails"
        ),
        "truncated_external_data_fails": failures.get(
            "truncated_external_data_fails"
        ),
        "cold_initialization_seconds": latency.get(
            "cold_initialization_seconds"
        ),
        "warm_inference_seconds": latency.get("warm_inference_seconds"),
        "tracemalloc_peak_bytes": latency.get("tracemalloc_peak_bytes"),
        "eager_cpu_fp16_max_abs": report.get("eager_cpu_fp16_max_abs"),
        "eager_cpu_fp16_note": report.get("eager_cpu_fp16_note"),
    }


def _contract_matches(facts: dict[str, Any]) -> bool:
    return (
        facts.get("architecture_id") == ARCHITECTURE_ID
        and facts.get("context_length") == CONTEXT
        and facts.get("rejected_context_length") == REJECTED_CONTEXT
        and facts.get("channels") == CHANNELS
        and facts.get("observation_masks") == CHANNELS
        and facts.get("packed_width") == PACKED_WIDTH
        and facts.get("parameters") == PARAMETERS
        and facts.get("output_shape") == ["batch", HORIZON, 3]
        and facts.get("input_shape") == ["batch", CONTEXT, PACKED_WIDTH]
    )


def validate(out_dir: Path) -> dict[str, Any]:
    research = Path(__file__).resolve().parents[2] / "aegis-research"
    sys.path.insert(0, str(research))
    try:
        import numpy as np
        import torch

        from ml_research.mobile_export.selected_lstm_export import (
            ARCHITECTURE_ID as exported_id,
        )
        from ml_research.mobile_export.selected_lstm_export import (
            contract_facts,
            example_features,
            export_selected_contextual_lstm,
            synthetic_lstm,
        )
    except Exception as exc:  # noqa: BLE001
        return _required(
            "The selected LSTM contract could not be imported on this host.",
            detail={"error": f"{type(exc).__name__}: {exc}"[:500]},
        )
    facts = contract_facts()
    if exported_id != ARCHITECTURE_ID or not _contract_matches(facts):
        mismatched = _required(
            "The export contract is not the Phase 1.8 context-288 LSTM."
        )
        mismatched["outcome"] = "CONTRACT_MISMATCH"
        mismatched["contract"] = facts
        return mismatched
    destination = out_dir / "lstm_typed_step_v1"
    try:
        report = export_selected_contextual_lstm(destination)
    except Exception as exc:  # noqa: BLE001
        failed = _required(
            "Synthetic ONNX export raised before a measurement.",
            detail={"error": f"{type(exc).__name__}: {exc}"[:500]},
        )
        failed["contract"] = facts
        return failed
    onnx_summary = _onnx_summary(report)
    coreml_report = report.get("coreml") if isinstance(report, dict) else None
    if platform.system() != "Darwin":
        blocked = _required(
            "Core ML execution requires macOS. "
            "This host cannot run MLModel.predict. "
            "iOS simulator execution and physical iPhone execution "
            "are separate and were not performed."
        )
        blocked["contract"] = facts
        blocked["onnx"] = onnx_summary
        blocked["macos_coreml_execution"] = "UNAVAILABLE"
        blocked["coreml"] = coreml_report
        return blocked
    try:
        import coremltools as ct
    except Exception as exc:  # noqa: BLE001
        missing = _required(
            "macOS is present but coremltools could not be imported.",
            detail={"error": f"{type(exc).__name__}: {exc}"[:500]},
        )
        missing["contract"] = facts
        missing["onnx"] = onnx_summary
        return missing
    if not (destination / "lstm_typed_step_v1_fp32.mlpackage").is_dir():
        blocked = _required(
            "Core ML packages were not produced on this Mac.",
            detail={"export_outcome": report.get("outcome")},
        )
        blocked["contract"] = facts
        blocked["onnx"] = onnx_summary
        blocked["coreml"] = coreml_report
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
        and checked.get(suffix, {}).get("rejected_context_144_fails")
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
        "context_length": CONTEXT,
        "rejected_context_length": REJECTED_CONTEXT,
        "channels": CHANNELS,
        "observation_masks": CHANNELS,
        "packed_width": PACKED_WIDTH,
        "parameters_expected": PARAMETERS,
        "weights": "synthetic",
        "contract": facts,
        "onnx": onnx_summary,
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
