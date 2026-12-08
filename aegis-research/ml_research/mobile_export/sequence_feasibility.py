"""ONNX and Core ML feasibility for compact LSTM and PatchTST models.

Synthetic weights only. A Linux conversion is not an iPhone result.
Core ML prediction requires the Apple MLModel runtime, which this
module records instead of inventing.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as importlib_metadata
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ml_research.mobile_export.chronos_pathways import runtime_facts
from ml_research.mobile_export.conversion_status import (
    blocked_report,
    missing_conversion_packages,
)


class CompactLSTM(nn.Module):
    """Single-layer LSTM with a direct multi-step head on the last state."""

    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(4, 8, num_layers=1, batch_first=True)
        self.head = nn.Linear(8, 4)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        sequence, _state = self.lstm(features)
        return self.head(sequence[:, -1, :])


class StockPatchTST(nn.Module):
    """Compact PatchTST built on ``nn.TransformerEncoderLayer``.

    Context 16, patch 4, d_model 16, one encoder layer, horizon 4.
    The stock encoder emits shape-to-int casts that coremltools 9 rejects.
    """

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 16)
        self.pos = nn.Parameter(torch.zeros(1, 4, 16))
        layer = nn.TransformerEncoderLayer(
            d_model=16,
            nhead=4,
            dim_feedforward=32,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(64, 4)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch = features.shape[0]
        patches = features.reshape(batch, 4, 4)
        hidden = self.encoder(self.proj(patches) + self.pos)
        return self.head(hidden.reshape(batch, 64))


class ExplicitPatchTST(nn.Module):
    """Same patch contract with attention written as matmul.

    Batch and patch count are constants, so the trace does not emit the
    ``aten::Int`` cast that stops the stock encoder. This is still a
    one-layer patch transformer, not a claim that the stock module exports.
    """

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 16)
        self.pos = nn.Parameter(torch.zeros(1, 4, 16))
        self.qkv = nn.Linear(16, 48)
        self.out = nn.Linear(16, 16)
        self.ff1 = nn.Linear(16, 32)
        self.ff2 = nn.Linear(32, 16)
        self.norm1 = nn.LayerNorm(16)
        self.norm2 = nn.LayerNorm(16)
        self.head = nn.Linear(64, 4)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        patches = features.reshape(1, 4, 4)
        hidden = self.norm1(self.proj(patches) + self.pos)
        query, key, value = self.qkv(hidden).split(16, dim=-1)
        weights = torch.softmax(query @ key.transpose(-1, -2) * 0.25, dim=-1)
        hidden = hidden + self.out(weights @ value)
        hidden = hidden + self.ff2(
            torch.nn.functional.gelu(self.ff1(self.norm2(hidden)))
        )
        return self.head(hidden.reshape(1, 64))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coreml_stage_report(
    *,
    converted: bool,
    native_executed: bool,
    fp32_parity: bool,
    fp16_parity: bool,
) -> dict[str, Any]:
    """Separate conversion from compilation and on-device parity.

    Linux can convert an ML Program. It cannot compile it with
    ``coremlcompiler`` or execute it. Those stages stay false here.
    """
    return {
        "converted": converted,
        "compiled": False,
        "compiled_reason": (
            "coremlcompiler did not run. This host has no Xcode "
            "toolchain, so an .mlpackage is not an .mlmodelc."
        ),
        "native_executed": native_executed,
        "numerical_parity_verified": {
            "fp32": fp32_parity,
            "fp16": fp16_parity,
        },
    }


def verify_external_onnx_weights(
    onnx_path: Path,
    data_path: Path,
    *,
    feeds: dict[str, Any],
) -> dict[str, Any]:
    """Load external weights, then prove a missing or truncated file fails.

    A flipped interior byte can still parse and silently change numbers.
    Truncating the data file makes the tensor byte count wrong, which
    ONNX Runtime rejects instead of returning a forecast.
    """
    import onnxruntime as ort

    data_sha = _sha256(data_path)
    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    loaded = session.run(None, feeds)[0]
    missing_error = None
    corrupt_error = None
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copy(onnx_path, root / onnx_path.name)
        try:
            ort.InferenceSession(
                str(root / onnx_path.name),
                providers=["CPUExecutionProvider"],
            )
            missing_failed = False
        except Exception as exc:  # noqa: BLE001
            missing_failed = True
            missing_error = f"{type(exc).__name__}: {exc}"[:500]
        shutil.copy(onnx_path, root / "corrupt.onnx")
        payload = data_path.read_bytes()
        (root / data_path.name).write_bytes(payload[:1])
        try:
            ort.InferenceSession(
                str(root / "corrupt.onnx"),
                providers=["CPUExecutionProvider"],
            )
            corrupt_failed = False
        except Exception as exc:  # noqa: BLE001
            corrupt_failed = True
            corrupt_error = f"{type(exc).__name__}: {exc}"[:500]
    graph_bytes = onnx_path.stat().st_size
    data_bytes = data_path.stat().st_size
    return {
        "graph_bytes": graph_bytes,
        "data_bytes": data_bytes,
        "data_sha256": data_sha,
        "total_package_bytes": graph_bytes + data_bytes,
        "external_session_ran": True,
        "external_output_shape": list(np.asarray(loaded).shape),
        "missing_file_fails": missing_failed,
        "missing_file_error": missing_error,
        "corrupted_file_fails": corrupt_failed,
        "corrupted_file_error": corrupt_error,
    }


def _failure(exc: BaseException) -> dict[str, Any]:
    return {
        "ok": False,
        "error_type": type(exc).__name__,
        "error": f"{type(exc).__name__}: {exc}"[:2000],
    }


def _outcome(converted: bool) -> str:
    if converted:
        return "NATIVE_VALIDATION_REQUIRED"
    return "MOBILE_EXPORT_BLOCKED"


def _onnx_report(
    module: nn.Module,
    example: torch.Tensor,
    path: Path,
) -> dict[str, Any]:
    try:
        torch.onnx.export(
            module,
            example,
            str(path),
            input_names=["features"],
            output_names=["forecast"],
            dynamo=False,
            opset_version=18,
        )
    except Exception as exc:  # noqa: BLE001
        return _failure(exc)
    import onnx
    import onnxruntime as ort

    loaded = onnx.load(str(path))
    ops = sorted({node.op_type for node in loaded.graph.node})
    with torch.no_grad():
        eager = module(example).float().numpy()
    session = ort.InferenceSession(
        str(path), providers=["CPUExecutionProvider"]
    )
    predicted = session.run(None, {"features": example.numpy()})[0]
    diff = np.abs(np.asarray(eager) - np.asarray(predicted))
    external = path.with_name(path.stem + ".external.onnx")
    data_name = path.stem + ".onnx.data"
    external_bytes = None
    external_error = None
    try:
        onnx.save_model(
            loaded,
            str(external),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            size_threshold=0,
            location=data_name,
        )
        data_path = external.parent / data_name
        external_bytes = verify_external_onnx_weights(
            external,
            data_path,
            feeds={"features": example.numpy()},
        )
        external_bytes["embedded_bytes"] = path.stat().st_size
        external_bytes["embedded_sha256"] = _sha256(path)
    except Exception as exc:  # noqa: BLE001
        external_error = f"{type(exc).__name__}: {exc}"[:500]
    return {
        "ok": True,
        "bytes": path.stat().st_size,
        "opset": int(loaded.opset_import[0].version),
        "operators": ops,
        "operator_count": len(loaded.graph.node),
        "onnxruntime_parity": {
            "max_abs": float(np.max(diff)),
            "provider": "CPUExecutionProvider",
        },
        "external_data": {
            "default_file_inlines_weights": external_bytes is not None
            and path.stat().st_size > 0
            and not path.with_suffix(".onnx.data").is_file(),
            "forced_external": external_bytes,
            "forced_external_error": external_error,
            "ios_note": (
                "ONNX Runtime on iOS loads external initializers only when "
                "the data file is packaged beside the model and the path "
                "resolves inside the app bundle. This host did not load "
                "either file with an iOS build."
            ),
        },
    }


def _coreml_report(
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
        body["status"] = "BLOCKED"
        return body
    shape = tuple(int(dim) for dim in example.shape)
    inputs = [ct.TensorType(name="features", shape=shape)]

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
            predict: dict[str, Any]
            try:
                converted.predict({"features": example.numpy()})
                predict = {
                    "ok": True,
                    "note": (
                        "In-process predict returned. "
                        "This is not an iPhone run."
                    ),
                }
            except Exception as exc:  # noqa: BLE001
                predict = _failure(exc)
                predict["executed"] = False
            executed = bool(predict.get("ok"))
            return {
                "ok": True,
                "bytes": sum(
                    item.stat().st_size
                    for item in package.rglob("*")
                    if item.is_file()
                ),
                "compute_precision": suffix,
                "predict": predict,
                "stages": coreml_stage_report(
                    converted=True,
                    native_executed=executed,
                    fp32_parity=False,
                    fp16_parity=False,
                ),
                "fp16_parity": None,
                "fp16_parity_note": (
                    "Core ML FP16 was not executed. Linux has no "
                    "coremltools.libcoremlpython Apple runtime, so there "
                    "is no FP16 parity number for the ML Program."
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
    return {"fp32": fp32, "fp16": fp16}


def _eager_fp16(module: nn.Module, example: torch.Tensor) -> dict[str, Any]:
    try:
        cloned = module.__class__()
        cloned.load_state_dict(module.state_dict())
        cloned = cloned.half().eval()
        with torch.no_grad():
            reference = module(example).float()
            candidate = cloned(example.half()).float()
        gap = float((reference - candidate).abs().max())
        return {
            "ok": True,
            "max_abs": gap,
            "note": (
                "Eager CPU float16 versus float32. Not Core ML and not "
                "Apple Neural Engine."
            ),
        }
    except Exception as exc:  # noqa: BLE001
        return _failure(exc)


def _linux_ort_bytes() -> int | None:
    try:
        import onnxruntime as ort
    except Exception:  # noqa: BLE001
        return None
    root = Path(ort.__file__).resolve().parent
    return sum(
        item.stat().st_size for item in root.rglob("*") if item.is_file()
    )


def ios_onnxruntime_feasibility(
    operator_sets: dict[str, list[str]],
) -> dict[str, Any]:
    """Honest iOS ONNX Runtime notes from this host's measurements.

    The Linux wheel size is not an iPhone binary size.
    """
    needed: set[str] = set()
    for ops in operator_sets.values():
        needed.update(ops)
    try:
        version = importlib_metadata.version("onnxruntime")
    except importlib_metadata.PackageNotFoundError:
        version = None
    return {
        "native_ios_execution": False,
        "iphone_compatibility_claimed": False,
        "onnxruntime_version_on_this_host": version,
        "linux_cpu_package_bytes": _linux_ort_bytes(),
        "linux_package_is_not_the_ios_binary": True,
        "ios_framework_bytes": None,
        "ios_framework_bytes_reason": (
            "No iOS SDK, Xcode, or ONNX Runtime mobile build ran here. "
            "App-size impact has to be measured from an official iOS "
            "archive or a custom operator build. This report does not "
            "substitute the Linux wheel."
        ),
        "operators_required_by_the_compact_exports": sorted(needed),
        "execution_providers_available_on_ios": [
            "CPUExecutionProvider",
            "CoreMLExecutionProvider",
        ],
        "execution_providers_not_on_ios": [
            "CUDAExecutionProvider",
            "TensorrtExecutionProvider",
        ],
        "provider_used_for_parity": "CPUExecutionProvider",
        "external_weight_packaging": (
            "Compact exports inline their weights. Forcing ONNX external "
            "data writes a sibling .onnx.data file. An iOS app must ship "
            "that file with a path ORT can open. External packaging was "
            "not validated on a device."
        ),
        "native_validation_gap": (
            "Operator lists and CPU parity are desktop evidence. They do "
            "not measure an iOS framework, Core ML execution provider, "
            "or on-device numerical parity."
        ),
    }


def _one_model(
    module: nn.Module,
    example: torch.Tensor,
    out_dir: Path,
    stem: str,
) -> dict[str, Any]:
    module.eval()
    parameters = int(sum(item.numel() for item in module.parameters()))
    onnx_body = _onnx_report(module, example, out_dir / f"{stem}.onnx")
    coreml_body = _coreml_report(module, example, out_dir, stem)
    fp32_ok = bool(coreml_body.get("fp32", {}).get("ok"))
    return {
        "model_role": "preliminary_smoke",
        "not_a_trained_finalist": True,
        "parameters": parameters,
        "input_shape": list(example.shape),
        "onnx": onnx_body,
        "coreml": coreml_body,
        "eager_cpu_fp16": _eager_fp16(module, example),
        "outcome": _outcome(fp32_ok and bool(onnx_body.get("ok"))),
        "iphone_compatibility_claimed": False,
    }


def run_sequence_export_feasibility(out_dir: str | Path) -> dict[str, Any]:
    """Export the compact LSTM and both PatchTST variants.

    Args:
        out_dir: Directory for ONNX files and ML Programs. Not for Git.

    Returns:
        Feasibility report. iPhone compatibility is never claimed.
    """
    missing = missing_conversion_packages()
    if missing:
        report = blocked_report(missing, kind="compact_sequence_onnx_coreml")
        report["runtime"] = runtime_facts()
        report["iphone_compatibility_claimed"] = False
        return report
    artifact_dir = Path(out_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(16)
    lstm = CompactLSTM().eval()
    torch.manual_seed(17)
    stock = StockPatchTST().eval()
    torch.manual_seed(18)
    explicit = ExplicitPatchTST().eval()
    lstm_input = torch.randn(1, 12, 4)
    patch_input = torch.randn(1, 16)
    models = {
        "compact_lstm": _one_model(
            lstm, lstm_input, artifact_dir, "compact_lstm"
        ),
        "patchtst_stock_encoder": _one_model(
            stock, patch_input, artifact_dir, "patchtst_stock"
        ),
        "patchtst_explicit_attention": _one_model(
            explicit, patch_input, artifact_dir, "patchtst_explicit"
        ),
    }
    operators = {
        name: body["onnx"].get("operators", [])
        for name, body in models.items()
        if body["onnx"].get("ok")
    }
    return {
        "status": "MEASURED",
        "runtime": runtime_facts(),
        "contracts": {
            "compact_lstm": {
                "layers": 1,
                "input_features": 4,
                "hidden": 8,
                "context_steps": 12,
                "horizon_steps": 4,
            },
            "patchtst": {
                "context_steps": 16,
                "patch": 4,
                "d_model": 16,
                "layers": 1,
                "heads": 4,
                "horizon_steps": 4,
                "channels": 1,
            },
        },
        "models": models,
        "ios_onnxruntime": ios_onnxruntime_feasibility(operators),
        "iphone_compatibility_claimed": False,
        "four_bit_compression": {
            "applied": False,
            "reason": (
                "Phase 1.5H measured 4-bit palettization of Chronos-3 Mini "
                "at about 2.79 mg/dL max abs. It is not repeated on these "
                "compact models and is not a parity-preserving compression."
            ),
        },
    }
