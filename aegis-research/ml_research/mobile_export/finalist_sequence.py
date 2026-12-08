"""ONNX and Core ML export for the Wave 2 trainable finalists.

Weights are synthetic. The graphs use the selected shapes: explicit
PatchTST at context 288 and the compact LSTM at context 96. Both emit a
48-step quantile trajectory. They are not the 484-parameter and
2,628-parameter smoke nets in ``sequence_feasibility``.

``d_model`` 32 is split as 4 heads of width 8. Those two integers are
Python constants. The forward pass does not call ``int()`` on a tensor
shape and does not use ``nn.TransformerEncoder`` or
``nn.MultiheadAttention``.
"""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ml_research.mobile_export.conversion_status import (
    blocked_report,
    missing_conversion_packages,
)
from ml_research.mobile_export.sequence_feasibility import (
    _failure,
    _sha256,
    coreml_stage_report,
    verify_external_onnx_weights,
)

PRELIMINARY_SMOKE_PARAMETERS = {
    "compact_lstm": 484,
    "patchtst_explicit_attention": 2628,
}
QUANTILE_LEVELS = (0.05, 0.5, 0.95)
CGM_CHANNEL = 0
MISSINGNESS_CHANNEL = 1
FEATURE_NAMES = ("cgm", "missingness")


class _ExplicitAttentionBlock(nn.Module):
    """One pre-norm attention block. Head counts are Python ints."""

    def __init__(self) -> None:
        super().__init__()
        self.n_heads = 4
        self.d_head = 8
        self.qkv = nn.Linear(32, 96)
        self.out = nn.Linear(32, 32)
        self.ff1 = nn.Linear(32, 64)
        self.ff2 = nn.Linear(64, 32)
        self.norm1 = nn.LayerNorm(32)
        self.norm2 = nn.LayerNorm(32)
        self.scale = 8.0**-0.5

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        residual = hidden
        projected = self.qkv(self.norm1(hidden))
        heads = projected.reshape(1, 18, 3, self.n_heads, self.d_head)
        query = heads[:, :, 0].permute(0, 2, 1, 3)
        key = heads[:, :, 1].permute(0, 2, 1, 3)
        value = heads[:, :, 2].permute(0, 2, 1, 3)
        weights = torch.softmax(
            query @ key.transpose(-1, -2) * self.scale, dim=-1
        )
        mixed = (weights @ value).permute(0, 2, 1, 3).reshape(1, 18, 32)
        hidden = residual + self.out(mixed)
        return hidden + self.ff2(
            torch.nn.functional.gelu(self.ff1(self.norm2(hidden)))
        )


class ExplicitPatchTSTFinalist(nn.Module):
    """``patchtst_explicit_mha_v1``. Context 288, patch 16, depth 2.

    Channel 0 is CGM. Channel 1 is the missingness indicator. A missing
    step is multiplied by ``1 - indicator`` before the patch projection.
    ``channel_independent`` is false: both channels share one projection.
    """

    architecture_id = "patchtst_explicit_mha_v1"

    def __init__(self) -> None:
        super().__init__()
        self.context_length = 288
        self.patch_size = 16
        self.n_patches = 18
        self.d_model = 32
        self.depth = 2
        self.n_heads = 4
        self.d_head = 8
        self.channel_independent = False
        self.feature_count = 2
        self.horizon_steps = 48
        self.quantile_levels = QUANTILE_LEVELS
        self.proj = nn.Linear(32, 32)
        self.pos = nn.Parameter(torch.zeros(1, 18, 32))
        self.blocks = nn.ModuleList(
            [_ExplicitAttentionBlock() for _ in range(2)]
        )
        self.head = nn.Linear(18 * 32, 48 * 3)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        cgm = features[:, :, :1]
        missing = features[:, :, 1:2]
        observed = torch.cat((cgm * (1.0 - missing), missing), dim=-1)
        patches = observed.reshape(1, self.n_patches, self.patch_size * 2)
        hidden = self.proj(patches) + self.pos
        for block in self.blocks:
            hidden = block(hidden)
        flat = hidden.reshape(1, self.n_patches * self.d_model)
        return self.head(flat).reshape(1, self.horizon_steps, 3)


class LSTMCompactFinalist(nn.Module):
    """``lstm_compact``. Context 96, hidden 64, two layers, dropout 0.

    The last context index is the Python int 95. The head is the same
    48-step, 3-quantile layout as the PatchTST finalist.
    """

    architecture_id = "lstm_compact"

    def __init__(self) -> None:
        super().__init__()
        self.context_length = 96
        self.hidden_size = 64
        self.num_layers = 2
        self.dropout = 0.0
        self.feature_count = 2
        self.horizon_steps = 48
        self.quantile_levels = QUANTILE_LEVELS
        self.lstm = nn.LSTM(
            input_size=2,
            hidden_size=64,
            num_layers=2,
            dropout=0.0,
            batch_first=True,
        )
        self.head = nn.Linear(64, 48 * 3)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        cgm = features[:, :, :1]
        missing = features[:, :, 1:2]
        observed = torch.cat((cgm * (1.0 - missing), missing), dim=-1)
        sequence, _state = self.lstm(observed)
        last = sequence[:, 95, :]
        return self.head(last).reshape(1, self.horizon_steps, 3)


def _example(module: nn.Module, seed: int) -> torch.Tensor:
    generator = torch.Generator()
    generator.manual_seed(seed)
    features = torch.randn(
        1,
        module.context_length,
        module.feature_count,
        generator=generator,
    )
    missing = torch.zeros(1, module.context_length, 1)
    missing[:, ::7, :] = 1.0
    features = features.clone()
    features[:, :, MISSINGNESS_CHANNEL:] = missing
    features[:, :, CGM_CHANNEL : CGM_CHANNEL + 1] = features[
        :, :, CGM_CHANNEL : CGM_CHANNEL + 1
    ] * (1.0 - missing)
    return features


def _proc_kib(field: str) -> int | None:
    try:
        lines = Path("/proc/self/status").read_text().splitlines()
    except OSError:
        return None
    prefix = field + ":"
    for line in lines:
        if line.startswith(prefix):
            return int(line.split()[1])
    return None


def _profile_ort(session: Any, feeds: dict[str, Any]) -> dict[str, Any]:
    started = tracemalloc.is_tracing()
    if not started:
        tracemalloc.start()
    rss_before = _proc_kib("VmRSS")
    origin = time.perf_counter()
    session.run(None, feeds)
    cold = time.perf_counter() - origin
    origin = time.perf_counter()
    session.run(None, feeds)
    warm = time.perf_counter() - origin
    rss_after = _proc_kib("VmRSS")
    hwm = _proc_kib("VmHWM")
    _current, peak = tracemalloc.get_traced_memory()
    if not started:
        tracemalloc.stop()
    hwm_bytes = None if hwm is None else hwm * 1024
    return {
        "cold_seconds": cold,
        "warm_seconds": warm,
        "tracemalloc_peak_bytes": int(peak),
        "rss_before_bytes": None if rss_before is None else rss_before * 1024,
        "rss_after_bytes": None if rss_after is None else rss_after * 1024,
        "process_hwm_bytes": hwm_bytes,
        "peak_bytes": hwm_bytes,
        "peak_bytes_note": (
            "process VmHWM after the run, including the interpreter "
            "and libraries already loaded. tracemalloc_peak_bytes is "
            "Python-only and does not see the ONNX Runtime heap. "
            "Neither number is an iPhone measurement."
        ),
        "provider": "CPUExecutionProvider",
        "device": "cpu",
    }


def _export_one(
    module: nn.Module,
    example: torch.Tensor,
    out_dir: Path,
    stem: str,
) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort

    module.eval()
    parameters = int(sum(item.numel() for item in module.parameters()))
    if parameters in PRELIMINARY_SMOKE_PARAMETERS.values():
        raise ValueError("finalist parameter count matches a smoke net")
    onnx_path = out_dir / f"{stem}.onnx"
    with torch.no_grad():
        eager = module(example).float().numpy()
    torch.onnx.export(
        module,
        example,
        str(onnx_path),
        input_names=["features"],
        output_names=["quantiles"],
        dynamo=False,
        opset_version=18,
    )
    loaded = onnx.load(str(onnx_path))
    operators = sorted({node.op_type for node in loaded.graph.node})
    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    feeds = {"features": example.numpy()}
    profile = _profile_ort(session, feeds)
    predicted = session.run(None, feeds)[0]
    gap = float(np.max(np.abs(np.asarray(eager) - np.asarray(predicted))))
    external = out_dir / f"{stem}.external.onnx"
    data_name = f"{stem}.onnx.data"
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
    coreml = _coreml_finalist(module, example, out_dir, stem)
    fp32_converted = bool(
        coreml.get("fp32", {}).get("stages", {}).get("converted")
    )
    return {
        "architecture_id": module.architecture_id,
        "model_role": "wave2_trainable_finalist",
        "weights": "synthetic",
        "not_a_trained_checkpoint": True,
        "preliminary_smoke_parameters": PRELIMINARY_SMOKE_PARAMETERS,
        "parameters": parameters,
        "context_length": module.context_length,
        "feature_count": module.feature_count,
        "feature_names": list(FEATURE_NAMES),
        "missingness": (
            "Channel 1 is the missingness indicator. Channel 0 is "
            "multiplied by 1 minus that indicator before the recurrent "
            "or patch path."
        ),
        "horizon_steps": module.horizon_steps,
        "horizon_minutes": {
            "first": 5,
            "last": 240,
            "step_minutes": 5,
        },
        "quantile_levels": list(QUANTILE_LEVELS),
        "output_shape": list(eager.shape),
        "precision": {
            "onnx_export": "fp32",
            "eager_reference": "fp32",
            "coreml_fp32_converted": fp32_converted,
            "coreml_fp16_converted": bool(
                coreml.get("fp16", {}).get("stages", {}).get("converted")
            ),
        },
        "onnx": {
            "ok": True,
            "opset": int(loaded.opset_import[0].version),
            "operators": operators,
            "embedded_bytes": onnx_path.stat().st_size,
            "embedded_sha256": _sha256(onnx_path),
            "onnxruntime_parity_max_abs": gap,
            "external_weights": external_report,
            "total_package_bytes": external_report["total_package_bytes"],
        },
        "cpu_latency": profile,
        "coreml": coreml,
        "outcome": "NATIVE_VALIDATION_REQUIRED",
        "iphone_compatibility_claimed": False,
    }


def _coreml_finalist(
    module: nn.Module,
    example: torch.Tensor,
    out_dir: Path,
    stem: str,
) -> dict[str, Any]:
    traced = torch.jit.trace(module, example, check_trace=False, strict=False)
    try:
        import coremltools as ct
    except Exception as exc:  # noqa: BLE001
        body = _failure(exc)
        body["stages"] = coreml_stage_report(
            converted=False,
            native_executed=False,
            fp32_parity=False,
            fp16_parity=False,
        )
        return body
    inputs = [
        ct.TensorType(
            name="features",
            shape=tuple(int(dim) for dim in example.shape),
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
            package = out_dir / f"{stem}_{suffix}.mlpackage"
            converted.save(str(package))
            try:
                converted.predict({"features": example.numpy()})
                executed = True
                predict_error = None
            except Exception as exc:  # noqa: BLE001
                executed = False
                predict_error = f"{type(exc).__name__}: {exc}"[:500]
            return {
                "ok": True,
                "bytes": sum(
                    item.stat().st_size
                    for item in package.rglob("*")
                    if item.is_file()
                ),
                "predict_error": predict_error,
                "stages": coreml_stage_report(
                    converted=True,
                    native_executed=executed,
                    fp32_parity=False,
                    fp16_parity=False,
                ),
            }
        except Exception as exc:  # noqa: BLE001
            body = _failure(exc)
            body["stages"] = coreml_stage_report(
                converted=False,
                native_executed=False,
                fp32_parity=False,
                fp16_parity=False,
            )
            return body

    fp32 = convert(ct.precision.FLOAT32, "fp32")
    fp16 = convert(ct.precision.FLOAT16, "fp16")
    converted = bool(fp32.get("stages", {}).get("converted"))
    return {
        "fp32": fp32,
        "fp16": fp16,
        "outcome": (
            "NATIVE_VALIDATION_REQUIRED"
            if converted
            else "MOBILE_EXPORT_BLOCKED"
        ),
        "iphone_compatibility_claimed": False,
    }


def export_finalist_sequence_model(
    architecture: str,
    out_dir: str | Path,
    *,
    seed: int = 16,
) -> dict[str, Any]:
    """Export one selected finalist with synthetic weights.

    Args:
        architecture: ``patchtst_explicit_mha_v1`` or ``lstm_compact``.
        out_dir: Directory for the ONNX file, external weights, and
            ML Program. Not for Git.
        seed: Torch seed for the synthetic weights and the example row.

    Returns:
        A measured report, or ``BLOCKED`` when conversion packages are
        absent. iPhone compatibility is not claimed.
    """
    builders = {
        "patchtst_explicit_mha_v1": ExplicitPatchTSTFinalist,
        "lstm_compact": LSTMCompactFinalist,
    }
    if architecture not in builders:
        raise ValueError(f"unknown finalist architecture {architecture}")
    missing = missing_conversion_packages()
    if missing:
        report = blocked_report(missing, kind="wave2_finalist_conversion")
        report["architecture"] = architecture
        report["iphone_compatibility_claimed"] = False
        return report
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    module = builders[architecture]().eval()
    example = _example(module, seed)
    try:
        return _export_one(module, example, destination, architecture)
    except Exception as exc:  # noqa: BLE001
        body = _failure(exc)
        body["architecture"] = architecture
        body["outcome"] = "MOBILE_EXPORT_BLOCKED"
        body["iphone_compatibility_claimed"] = False
        return body


def run_selected_finalist_conversion(out_dir: str | Path) -> dict[str, Any]:
    """Export both Wave 2 finalists. Smoke nets are not included."""
    destination = Path(out_dir)
    models = {
        name: export_finalist_sequence_model(name, destination / name)
        for name in ("patchtst_explicit_mha_v1", "lstm_compact")
    }
    return {
        "status": "BLOCKED" if missing_conversion_packages() else "MEASURED",
        "model_role": "wave2_trainable_finalist",
        "weights": "synthetic",
        "separated_from_preliminary_smoke": True,
        "preliminary_smoke_parameters": PRELIMINARY_SMOKE_PARAMETERS,
        "models": models,
        "chronos3_mini": "MOBILE_EXPORT_BLOCKED",
        "iphone_compatibility_claimed": False,
    }
