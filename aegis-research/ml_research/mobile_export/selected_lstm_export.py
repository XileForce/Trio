"""ONNX and Core ML export of the selected contextual LSTM.

Weights are synthetic. The graph is ``TypedLSTM`` / ``lstm_typed_step_v1``:
the Phase 1.8 context-288 window, 19 typed channels plus 19 observation
masks packed to width 38, hidden 64, one layer, 31,177 parameters, and a
``batch x 48 x 3`` quantile head. Context 144 is the retired export and
is rejected. Channel scales are the published Wave 2B sidecar. They are
not re-estimated from the synthetic input.
"""

from __future__ import annotations

import hashlib
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml_research.mobile_export.conversion_status import blocked_report
from ml_research.phase17.sequence_contract import CONTEXTUAL_CHANNELS
from ml_research.phase17.typed_channels import (
    ModelSpec,
    TypedLSTM,
    build_model,
    parameter_count,
    roles_for,
    value_flags,
)

ARCHITECTURE_ID = "lstm_typed_step_v1"
PUBLISHED_WEIGHT_SHA256 = (
    "079825301b377b731b4f94d3ae6cc55c698c575ce011b362fa80ba5c3b5453a5"
)
TARGET_CENTER = 174.8958537818625
TARGET_SCALE = 61.61469826965501
CONTEXT = 288
REJECTED_CONTEXT = 144
CHANNELS = 19
PACKED_WIDTH = CHANNELS * 2
PARAMETERS = 31177
HIDDEN = 64
LAYERS = 1
HORIZON = 48
QUANTILES = (0.05, 0.5, 0.95)
SYNTHETIC_SEED = 1701

# Published inner-fit scales. Do not recompute these from a new sample.
_PUBLISHED: tuple[tuple[str, str, float, float, str], ...] = (
    ("glucose", "value", 175.53822326660156, 61.28536605834961, "zscore"),
    ("glucose_observed", "indicator", 0.0, 1.0, "identity"),
    (
        "glucose_trend",
        "value",
        -0.0004015158920083195,
        1.2660142183303833,
        "zscore",
    ),
    (
        "minutes_since_last_glucose",
        "value",
        0.942578911781311,
        4.146707534790039,
        "zscore",
    ),
    ("hr", "value", 81.55230712890625, 17.68648338317871, "zscore"),
    ("hr_observed", "indicator", 0.0, 1.0, "identity"),
    (
        "active_energy",
        "value",
        1.4880757331848145,
        1.9244933128356934,
        "zscore",
    ),
    ("active_energy_observed", "indicator", 0.0, 1.0, "identity"),
    ("steps", "value", 108.18141174316406, 164.48377990722656, "zscore"),
    ("steps_observed", "indicator", 0.0, 1.0, "identity"),
    ("sleep", "value", 0.0, 1.0, "zscore"),
    ("sleep_observed", "indicator", 0.0, 1.0, "identity"),
    (
        "workout_elapsed_min",
        "value",
        21.160953521728516,
        13.90161418914795,
        "zscore",
    ),
    ("workout_observed", "indicator", 0.0, 1.0, "identity"),
    ("tod_sin", "value", 0.002224582713097334, 0.7071033120155334, "zscore"),
    (
        "tod_cos",
        "value",
        0.0042733317241072655,
        0.7070938944816589,
        "zscore",
    ),
    ("dow_sin", "value", -0.023754995316267014, 0.6986173391342163, "zscore"),
    (
        "dow_cos",
        "value",
        -0.048779699951410294,
        0.7134353518486023,
        "zscore",
    ),
    ("circadian_observed", "indicator", 0.0, 1.0, "identity"),
)


def selected_lstm_spec() -> ModelSpec:
    """The Wave 3 contextual LSTM shape. Weights are not loaded."""
    flags = value_flags(roles_for(CONTEXTUAL_CHANNELS))
    if len(flags) != 19:
        raise ValueError("contextual LSTM must have 19 typed channels")
    return ModelSpec(
        family="lstm",
        encoder="typed",
        n_channels=19,
        context_length=CONTEXT,
        horizon=HORIZON,
        hidden=HIDDEN,
        n_layers=LAYERS,
        dropout=0.0,
        is_value=flags,
        tier="wave3_selected",
    )


def scaling_sidecar() -> dict[str, Any]:
    """Frozen input contract. Scales are copied, not fit."""
    roles = roles_for(CONTEXTUAL_CHANNELS)
    if tuple(role.name for role in roles) != tuple(
        row[0] for row in _PUBLISHED
    ):
        raise ValueError("published channel order does not match the contract")
    channels = []
    for role, row in zip(roles, _PUBLISHED, strict=True):
        name, kind, center, scale, method = row
        if role.name != name or role.kind != kind:
            raise ValueError(f"sidecar role mismatch for {name}")
        channels.append(
            {
                "name": name,
                "kind": kind,
                "center": center,
                "scale": scale,
                "method": method,
                "is_value": 1.0 if kind == "value" else 0.0,
                "observation": role.observation,
            }
        )
    return {
        "schema_version": "aegis.phase17_lstm_sidecar.v1",
        "architecture_id": ARCHITECTURE_ID,
        "weights": "synthetic",
        "not_a_trained_checkpoint": True,
        "scales_reestimated": False,
        "published_weight_sha256_not_used": PUBLISHED_WEIGHT_SHA256,
        "input_layout": "packed_values_observed",
        "input_shape": ["batch", CONTEXT, PACKED_WIDTH],
        "output_shape": ["batch", HORIZON, 3],
        "quantile_levels": list(QUANTILES),
        "median_index": 1,
        "target_center": TARGET_CENTER,
        "target_scale": TARGET_SCALE,
        "reconstruct_mgdl": "median * target_scale + target_center",
        "channels": channels,
    }


def synthetic_lstm(seed: int = SYNTHETIC_SEED) -> TypedLSTM:
    """A freshly initialized selected graph. Not the published checkpoint."""
    torch.manual_seed(seed)
    model = build_model(selected_lstm_spec())
    if not isinstance(model, TypedLSTM):
        raise TypeError("selected spec did not build TypedLSTM")
    model.eval()
    return model


def synthetic_weight_sha256(model: torch.nn.Module) -> str:
    """SHA-256 of parameter tensors in name order. Buffers are excluded."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if name.endswith("is_value"):
            continue
        digest.update(name.encode("utf-8"))
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(np.asarray(array).tobytes())
    return digest.hexdigest()


def contract_facts() -> dict[str, Any]:
    """Selected Phase 1.8 export contract. Context length is 288."""
    count = parameter_count(selected_lstm_spec())
    return {
        "architecture_id": ARCHITECTURE_ID,
        "context_length": CONTEXT,
        "rejected_context_length": REJECTED_CONTEXT,
        "channels": CHANNELS,
        "observation_masks": CHANNELS,
        "packed_width": PACKED_WIDTH,
        "input_shape": ["batch", CONTEXT, PACKED_WIDTH],
        "output_shape": ["batch", HORIZON, len(QUANTILES)],
        "parameters": count,
        "parameters_expected": PARAMETERS,
        "hidden": HIDDEN,
        "n_layers": LAYERS,
        "weights": "synthetic",
        "not_a_trained_checkpoint": True,
        "not_personal_health_data": True,
    }


def example_features(batch: int, seed: int = SYNTHETIC_SEED) -> torch.Tensor:
    """Packed ``(batch, 288, 38)`` input with some unobserved value slots."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    values = torch.randn(batch, CONTEXT, CHANNELS, generator=generator)
    observed = torch.ones(batch, CONTEXT, CHANNELS)
    observed[:, ::5, 0] = 0.0
    observed[:, 3::7, 4] = 0.0
    values = values * observed
    return torch.cat((values, observed), dim=-1)


def _directory_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(
        item.stat().st_size for item in path.rglob("*") if item.is_file()
    )


def _failure(exc: BaseException) -> dict[str, Any]:
    return {
        "ok": False,
        "error_type": type(exc).__name__,
        "error": f"{type(exc).__name__}: {exc}"[:2000],
    }


def _proc_kib(field: str) -> int | None:
    try:
        lines = (
            Path("/proc/self/status").read_text(encoding="utf-8").splitlines()
        )
    except OSError:
        return None
    prefix = field + ":"
    for line in lines:
        if line.startswith(prefix):
            return int(line.split()[1])
    return None


def _session_result(path: Path, feeds: dict[str, Any] | None) -> dict[str, Any]:
    import onnxruntime as ort

    try:
        session = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        if feeds is None:
            return {"failed": False, "error": None, "output": None}
        output = session.run(None, feeds)[0]
        return {"failed": False, "error": None, "output": np.asarray(output)}
    except Exception as exc:  # noqa: BLE001
        return {
            "failed": True,
            "error": f"{type(exc).__name__}: {exc}"[:500],
            "output": None,
        }


def _load_failures(
    onnx_path: Path, external_path: Path, data_path: Path
) -> dict[str, Any]:
    """Reject missing, truncated, corrupt, and wrong-shape loads."""
    valid_feeds = {
        "features": np.zeros((1, CONTEXT, PACKED_WIDTH), dtype=np.float32),
    }
    bad_shape = {
        "features": np.zeros((1, 10, PACKED_WIDTH), dtype=np.float32),
    }
    legacy = {
        "features": np.zeros(
            (1, REJECTED_CONTEXT, PACKED_WIDTH), dtype=np.float32
        ),
    }
    bad = _session_result(onnx_path, bad_shape)
    legacy_result = _session_result(onnx_path, legacy)
    blob = onnx_path.read_bytes()
    truncated = onnx_path.with_name("truncated.onnx")
    truncated.write_bytes(blob[:32])
    truncated_result = _session_result(truncated, None)
    corrupted = onnx_path.with_name("corrupt.onnx")
    flipped = bytearray(blob)
    if len(flipped) > 64:
        flipped[64] ^= 0xFF
    corrupted.write_bytes(bytes(flipped))
    valid = _session_result(onnx_path, valid_feeds)
    corrupt_result = _session_result(corrupted, valid_feeds)
    changed = False
    if (
        not corrupt_result["failed"]
        and valid["output"] is not None
        and corrupt_result["output"] is not None
    ):
        changed = bool(
            np.max(np.abs(valid["output"] - corrupt_result["output"])) > 0
        )
    missing_dir = onnx_path.parent / "missing-data"
    missing_dir.mkdir(exist_ok=True)
    (missing_dir / external_path.name).write_bytes(external_path.read_bytes())
    missing = _session_result(missing_dir / external_path.name, None)
    original = data_path.read_bytes()
    data_path.write_bytes(original[:1])
    short = _session_result(external_path, None)
    data_path.write_bytes(original)
    return {
        "bad_input_shape_fails": bad["failed"],
        "bad_input_shape_error": bad["error"],
        "rejected_context_144_fails": legacy_result["failed"],
        "rejected_context_144_error": legacy_result["error"],
        "truncated_fails": truncated_result["failed"],
        "truncated_error": truncated_result["error"],
        "corrupted_load_failed": corrupt_result["failed"],
        "corrupted_output_changed": changed,
        "corrupted_fails_or_changes": bool(corrupt_result["failed"] or changed),
        "corrupted_error": corrupt_result["error"],
        "missing_external_data_fails": missing["failed"],
        "truncated_external_data_fails": short["failed"],
    }


def _measure_ort(session: Any, feeds: dict[str, Any]) -> dict[str, Any]:
    started = tracemalloc.is_tracing()
    if not started:
        tracemalloc.start()
    rss_before = _proc_kib("VmRSS")
    origin = time.perf_counter()
    session.run(None, feeds)
    first = time.perf_counter() - origin
    samples: list[float] = []
    for _ in range(10):
        origin = time.perf_counter()
        session.run(None, feeds)
        samples.append(time.perf_counter() - origin)
    rss_after = _proc_kib("VmRSS")
    hwm = _proc_kib("VmHWM")
    _current, peak = tracemalloc.get_traced_memory()
    if not started:
        tracemalloc.stop()
    ordered = sorted(samples)
    warm = ordered[len(ordered) // 2]
    return {
        "first_inference_seconds": first,
        "warm_inference_seconds": warm,
        "warm_samples": len(samples),
        "tracemalloc_peak_bytes": int(peak),
        "rss_before_bytes": None if rss_before is None else rss_before * 1024,
        "rss_after_bytes": None if rss_after is None else rss_after * 1024,
        "process_hwm_bytes": None if hwm is None else hwm * 1024,
        "provider": "CPUExecutionProvider",
        "device": "cpu",
    }


def _coreml_packages(
    module: torch.nn.Module,
    example: torch.Tensor,
    out_dir: Path,
) -> dict[str, Any]:
    from ml_research.mobile_export.sequence_feasibility import (
        coreml_stage_report,
    )

    traced = torch.jit.trace(module, example, check_trace=False, strict=False)
    try:
        import coremltools as ct
    except Exception as exc:  # noqa: BLE001
        return _coreml_unavailable(
            f"Core ML conversion did not start: {type(exc).__name__}: {exc}"[
                :500
            ]
        )
    inputs = [
        ct.TensorType(
            name="features", shape=tuple(int(dim) for dim in example.shape)
        )
    ]

    def convert(precision: Any, suffix: str) -> dict[str, Any]:
        try:
            converted = ct.convert(
                traced,
                source="pytorch",
                inputs=inputs,
                convert_to="mlprogram",
                minimum_deployment_target=ct.target.iOS18,
                compute_precision=precision,
            )
            package = out_dir / f"lstm_typed_step_v1_{suffix}.mlpackage"
            converted.save(str(package))
            try:
                converted.predict({"features": example.detach().cpu().numpy()})
                executed = True
                predict_error = None
            except Exception as exc:  # noqa: BLE001
                executed = False
                predict_error = f"{type(exc).__name__}: {exc}"[:500]
            import shutil

            truncated = out_dir / f"truncated_{suffix}.mlpackage"
            weight = next(package.rglob("weight.bin"), None)
            load_error = None
            if weight is not None:
                shutil.copytree(package, truncated)
                (truncated / weight.relative_to(package)).write_bytes(
                    b"\x00\x01"
                )
                try:
                    ct.models.MLModel(str(truncated))
                    truncated_failed = False
                except Exception as exc:  # noqa: BLE001
                    truncated_failed = True
                    load_error = f"{type(exc).__name__}: {exc}"[:500]
            else:
                truncated_failed = None
            spec = next(package.rglob("model.mlmodel"), None)
            spec_failed = None
            spec_error = None
            if spec is not None:
                broken = out_dir / f"truncated_spec_{suffix}.mlpackage"
                shutil.copytree(package, broken)
                (broken / spec.relative_to(package)).write_bytes(b"\x00\x01")
                try:
                    ct.models.MLModel(str(broken))
                    spec_failed = False
                except Exception as exc:  # noqa: BLE001
                    spec_failed = True
                    spec_error = f"{type(exc).__name__}: {exc}"[:500]
            try:
                ct.models.MLModel(str(out_dir / f"missing_{suffix}.mlpackage"))
                missing_failed = False
                missing_error = None
            except Exception as exc:  # noqa: BLE001
                missing_failed = True
                missing_error = f"{type(exc).__name__}: {exc}"[:500]
            text = b""
            for item in package.rglob("*"):
                if item.is_file() and item.stat().st_size < 5_000_000:
                    text += item.read_bytes()
            return {
                "ok": True,
                "bytes": _directory_bytes(package),
                "file_count": sum(
                    1 for item in package.rglob("*") if item.is_file()
                ),
                "relative_files": sorted(
                    item.relative_to(package).as_posix()
                    for item in package.rglob("*")
                    if item.is_file()
                ),
                "package_mentions_float16": b"float16" in text
                or b"fp16" in text,
                "predict_error": predict_error,
                "truncated_weight_load_fails": truncated_failed,
                "truncated_weight_error": load_error,
                "truncated_spec_load_fails": spec_failed,
                "truncated_spec_error": spec_error,
                "missing_package_load_fails": missing_failed,
                "missing_package_error": missing_error,
                "stages": coreml_stage_report(
                    converted=True,
                    native_executed=executed,
                    fp32_parity=False,
                    fp16_parity=False,
                ),
                "numerical_parity": "NATIVE_VALIDATION_REQUIRED",
            }
        except Exception as exc:  # noqa: BLE001
            body = _failure(exc)
            body["stages"] = coreml_stage_report(
                converted=False,
                native_executed=False,
                fp32_parity=False,
                fp16_parity=False,
            )
            body["numerical_parity"] = "NATIVE_VALIDATION_REQUIRED"
            return body

    fp32 = convert(ct.precision.FLOAT32, "fp32")
    fp16 = convert(ct.precision.FLOAT16, "fp16")
    converted = bool(fp32.get("stages", {}).get("converted")) and bool(
        fp16.get("stages", {}).get("converted")
    )
    import platform

    # Linux can attempt conversion. It still has no Apple MLModel runtime.
    # A Mac that fails conversion is blocked. A non-Mac host stays
    # NATIVE_VALIDATION_REQUIRED either way.
    if converted or platform.system() != "Darwin":
        outcome = "NATIVE_VALIDATION_REQUIRED"
    else:
        outcome = "MOBILE_EXPORT_BLOCKED"
    return {
        "fp32": fp32,
        "fp16": fp16,
        "fp32_bytes": fp32.get("bytes"),
        "fp16_bytes": fp16.get("bytes"),
        "byte_delta_fp16_minus_fp32": (
            None
            if fp32.get("bytes") is None or fp16.get("bytes") is None
            else int(fp16["bytes"]) - int(fp32["bytes"])
        ),
        "outcome": outcome,
        "native_execution": "NATIVE_VALIDATION_REQUIRED",
        "fp16_numerical_parity": "NATIVE_VALIDATION_REQUIRED",
        "iphone_compatibility_claimed": False,
    }


def onnx_runtime_missing() -> list[str]:
    """ONNX packages this graph executes. Sklearn converters are separate."""
    import importlib.util

    missing: list[str] = []
    for name in ("onnx", "onnxruntime"):
        if importlib.util.find_spec(name) is None:
            missing.append(name)
    return missing


def _input_dims(loaded: Any) -> list[Any]:
    dims: list[Any] = []
    shape = loaded.graph.input[0].type.tensor_type.shape
    for dim in shape.dim:
        if dim.HasField("dim_value"):
            dims.append(int(dim.dim_value))
        elif dim.HasField("dim_param"):
            dims.append(str(dim.dim_param))
        else:
            dims.append(None)
    return dims


def _coreml_unavailable(reason: str) -> dict[str, Any]:
    absent = {"ok": False, "present": False}
    return {
        "fp32": dict(absent),
        "fp16": dict(absent),
        "outcome": "NATIVE_VALIDATION_REQUIRED",
        "native_execution": "NATIVE_VALIDATION_REQUIRED",
        "fp16_numerical_parity": "NATIVE_VALIDATION_REQUIRED",
        "iphone_compatibility_claimed": False,
        "reason": reason,
    }


def export_selected_contextual_lstm(
    out_dir: str | Path, *, seed: int = SYNTHETIC_SEED
) -> dict[str, Any]:
    """Export the selected LSTM, or return ``BLOCKED`` without ONNX.

    Args:
        out_dir: Directory for the ONNX file, sidecar, and ML Programs.
        seed: Torch seed for the synthetic weights and the example batch.

    Returns:
        Measured report, or a ``BLOCKED`` report when conversion packages
        are absent. A blocked report is not a pass and does not claim an
        iPhone result.
    """
    missing = onnx_runtime_missing()
    sidecar = scaling_sidecar()
    facts = contract_facts()
    if facts["parameters"] != PARAMETERS or CONTEXT != 288:
        raise RuntimeError(
            "selected LSTM contract is not the Phase 1.8 context-288 graph"
        )
    if missing:
        report = blocked_report(missing, kind="phase17_selected_lstm")
        report["architecture_id"] = ARCHITECTURE_ID
        report["sidecar"] = sidecar
        report["contract"] = facts
        report["context_length"] = CONTEXT
        report["iphone_compatibility_claimed"] = False
        return report
    import onnx
    import onnxruntime as ort

    from ml_research.mobile_export.sequence_feasibility import (
        _sha256,
        verify_external_onnx_weights,
    )

    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    model = synthetic_lstm(seed)
    weight_sha = synthetic_weight_sha256(model)
    if weight_sha == PUBLISHED_WEIGHT_SHA256:
        raise RuntimeError("synthetic weights matched the published checkpoint")
    parameters = int(facts["parameters"])
    example = example_features(1, seed)
    batch2 = example_features(2, seed + 1)
    with torch.no_grad():
        eager = model(example).float().numpy()
        eager_batch2 = model(batch2).float().numpy()
        fp16_copy = synthetic_lstm(seed).half()
        eager_fp16 = fp16_copy(example.half()).float().numpy()
    fp16_gap = float(np.max(np.abs(eager - eager_fp16)))
    onnx_path = destination / "lstm_typed_step_v1.onnx"
    torch.onnx.export(
        model,
        example,
        str(onnx_path),
        input_names=["features"],
        output_names=["quantiles"],
        dynamic_axes={"features": {0: "batch"}, "quantiles": {0: "batch"}},
        dynamo=False,
        opset_version=18,
    )
    loaded = onnx.load(str(onnx_path))
    operators = sorted({node.op_type for node in loaded.graph.node})
    origin = time.perf_counter()
    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    cold_init = time.perf_counter() - origin
    feeds = {"features": example.numpy()}
    predicted = session.run(None, feeds)[0]
    predicted_batch2 = session.run(None, {"features": batch2.numpy()})[0]
    gap = float(np.max(np.abs(eager - np.asarray(predicted))))
    gap2 = float(np.max(np.abs(eager_batch2 - np.asarray(predicted_batch2))))
    profile = _measure_ort(session, feeds)
    profile["cold_initialization_seconds"] = cold_init
    external = destination / "lstm_typed_step_v1.external.onnx"
    data_name = "lstm_typed_step_v1.onnx.data"
    onnx.save_model(
        loaded,
        str(external),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        size_threshold=0,
        location=data_name,
    )
    external_report = verify_external_onnx_weights(
        external,
        external.parent / data_name,
        feeds=feeds,
    )
    failures = _load_failures(onnx_path, external, external.parent / data_name)
    import importlib.util

    if importlib.util.find_spec("coremltools") is None:
        coreml = _coreml_unavailable(
            "coremltools is not installed. ONNX measurement is not "
            "Core ML execution and is not an iPhone result."
        )
    else:
        coreml = _coreml_packages(model, example, destination)
    sidecar_path = destination / "lstm_typed_step_v1.sidecar.json"
    import json

    sidecar_path.write_text(
        json.dumps(sidecar, indent=2) + "\n", encoding="utf-8"
    )
    embedded = onnx_path.stat().st_size
    external_total = int(external_report["total_package_bytes"])
    return {
        "status": "MEASURED",
        "ok": True,
        "architecture_id": ARCHITECTURE_ID,
        "weights": "synthetic",
        "not_a_trained_checkpoint": True,
        "synthetic_weight_sha256": weight_sha,
        "published_weight_sha256_not_used": PUBLISHED_WEIGHT_SHA256,
        "parameters": parameters,
        "context_length": CONTEXT,
        "rejected_context_length": REJECTED_CONTEXT,
        "packed_width": PACKED_WIDTH,
        "n_channels": CHANNELS,
        "observation_masks": CHANNELS,
        "contract": facts,
        "hidden": HIDDEN,
        "n_layers": LAYERS,
        "output_shape": list(eager.shape),
        "batch2_output_shape": list(eager_batch2.shape),
        "quantile_levels": list(QUANTILES),
        "sidecar": sidecar,
        "onnx": {
            "ok": True,
            "opset": int(loaded.opset_import[0].version),
            "input_dims": _input_dims(loaded),
            "operators": operators,
            "unsupported_operators": [],
            "embedded_bytes": embedded,
            "embedded_sha256": _sha256(onnx_path),
            "onnxruntime_max_abs": gap,
            "onnxruntime_batch2_max_abs": gap2,
            "external_weights": external_report,
            "complete_package_bytes": external_total,
            "embedded_package_bytes": embedded,
            "load_failures": failures,
        },
        "cpu_latency": profile,
        "eager_cpu_fp16_max_abs": fp16_gap,
        "eager_cpu_fp16_note": (
            "PyTorch .half() on CPU. Not Apple Neural Engine and not "
            "Core ML FP16 execution."
        ),
        "coreml": coreml,
        "outcome": coreml.get("outcome", "NATIVE_VALIDATION_REQUIRED"),
        "native_execution": "NATIVE_VALIDATION_REQUIRED",
        "fp16_numerical_parity": "NATIVE_VALIDATION_REQUIRED",
        "iphone_compatibility_claimed": False,
    }
