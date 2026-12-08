"""Run real Chronos-3 Mini export pathways and record blockers.

Linux can convert an ML Program only when every op has a converter.
``coremlcompiler`` and the Apple ``MLModel`` runtime are macOS-only.
This module never treats a successful ``torch.export`` as an iPhone result.
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import importlib.util
import os
import platform
import shutil
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml_research.foundation.chronos3 import (
    CHRONOS3_MINI_REPO_ID,
    CHRONOS3_MINI_REVISION,
    CHRONOS3_MINI_WEIGHTS_SHA256,
    DEFAULT_QUANTILE_LEVELS,
    Chronos3MiniForecaster,
)
from ml_research.foundation.context import _calendar_arrays
from ml_research.manifest import sha256_file
from ml_research.mobile_export.chronos_fixed import (
    FixedShapeChronos3,
    apply_research_all_nan,
    build_row_tensors,
    error_stats,
    quantile_indices,
)
from ml_research.mobile_export.export_ops import (
    export_safe_numerics,
    patch_coreml_length1_scalar_cast,
    register_coreml_arcsinh_alias,
)

PRIMARY_CONTEXT = 288
PRIMARY_HORIZON = 12
SHORT_CONTEXT = 72


def package_versions() -> dict[str, str | None]:
    """Versions of the export stack installed in this interpreter."""
    names = (
        "torch",
        "chronos-forecasting",
        "coremltools",
        "onnx",
        "onnxruntime",
        "lightgbm",
        "onnxmltools",
        "scikit-learn",
        "numpy",
    )
    found: dict[str, str | None] = {}
    for name in names:
        try:
            found[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            found[name] = None
    return found


def runtime_facts() -> dict[str, Any]:
    """Separate this machine's Linux toolchain from native Apple execution."""
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "python": platform.python_version(),
        "cuda_available": bool(torch.cuda.is_available()),
        "coremlcompiler_on_path": shutil.which("coremlcompiler") is not None,
        "libcoremlpython_importable": importlib.util.find_spec(
            "coremltools.libcoremlpython"
        )
        is not None,
        "native_macos_compilation": False,
        "native_macos_mlmodel_execution": False,
        "iphone_compatibility_claimed": False,
        "claim_boundary": (
            "PyTorch export, ONNX export, and Linux coremltools conversion "
            "are not iPhone compatibility. iPhone compatibility requires "
            "coremlcompiler or the Apple MLModel runtime on macOS, which "
            "this environment does not have."
        ),
    }


def _failure(exc: BaseException) -> dict[str, Any]:
    text = f"{type(exc).__name__}: {exc}"
    tail = traceback.format_exc().strip().splitlines()[-8:]
    return {
        "ok": False,
        "error_type": type(exc).__name__,
        "error": text[:2500],
        "traceback_tail": tail,
    }


def _success(**payload: Any) -> dict[str, Any]:
    body = {"ok": True}
    body.update(payload)
    return body


def load_pinned_pipeline(model_dir: str | Path) -> Any:
    """Load the pinned local Chronos-3 Mini checkpoint in float32.

    Args:
        model_dir: Directory containing ``model.safetensors``.

    Returns:
        A ``Chronos3Pipeline`` on CPU.

    Raises:
        FileNotFoundError: Weights are missing.
        RuntimeError: The weights hash is not the pinned digest.
    """
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("CHRONOS3_FUSED", "0")
    weights = Path(model_dir) / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"Missing Chronos-3 Mini weights at {weights}")
    digest = sha256_file(weights)
    if digest != CHRONOS3_MINI_WEIGHTS_SHA256:
        raise RuntimeError(f"Weights SHA-256 mismatch: {digest}")
    from chronos import BaseChronosPipeline

    pipeline = BaseChronosPipeline.from_pretrained(
        str(model_dir),
        local_files_only=True,
        device_map="cpu",
        dtype=torch.float32,
    )
    pipeline.model.eval()
    return pipeline


def _calendar_pair(
    context: int, horizon: int, batch: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    cutoff = 1_700_000_000
    past_t = np.arange(
        cutoff - (context - 1) * 300, cutoff + 1, 300, dtype=np.int64
    )
    fut_t = np.arange(
        cutoff + 300, cutoff + horizon * 300 + 1, 300, dtype=np.int64
    )
    past = _calendar_arrays(past_t)
    future = _calendar_arrays(fut_t)
    past_b = {
        key: np.broadcast_to(val, (batch, context)).copy()
        for key, val in past.items()
    }
    fut_b = {
        key: np.broadcast_to(val, (batch, horizon)).copy()
        for key, val in future.items()
    }
    return past_b, fut_b


def _glucose(batch: int, context: int, rng: np.random.Generator) -> np.ndarray:
    step = np.arange(context, dtype=np.float32)
    base = 130.0 + 18.0 * np.sin(2.0 * np.pi * step / 288.0)
    noise = rng.normal(0.0, 4.0, size=(batch, context)).astype(np.float32)
    return np.clip(base + noise, 45.0, 320.0).astype(np.float32)


def _pipeline_selected(
    pipeline: Any,
    inputs: list[Any],
    prediction_length: int,
    indices: list[int],
    **flags: Any,
) -> np.ndarray:
    with torch.no_grad():
        preds = pipeline.predict(
            inputs,
            prediction_length=prediction_length,
            batch_size=16,
            cross_learning=False,
            **flags,
        )
    full = np.stack([pred[0].float().cpu().numpy() for pred in preds], axis=0)
    return full[:, indices, :]


def _module_forecast(
    module: FixedShapeChronos3,
    context_rows: torch.Tensor,
    future_rows: torch.Tensor,
    *,
    rewrite: bool,
) -> np.ndarray:
    def _run() -> np.ndarray:
        with torch.no_grad():
            out = module(context_rows, future_rows)
        return out.float().cpu().numpy()

    if rewrite:
        with export_safe_numerics(module.model):
            return _run()
    return _run()


def _make_module(
    model: torch.nn.Module,
    *,
    context: int,
    horizon: int,
    n_rows: int,
    indices: list[int],
    mode: str,
    aggregation: str = "min",
) -> FixedShapeChronos3:
    module = FixedShapeChronos3(
        model,
        context_length=context,
        prediction_length=horizon,
        n_rows=n_rows,
        quantile_index=indices,
        mode=mode,
        aggregation=aggregation,
    )
    module.eval()
    return module


def _dict_inputs(
    target: np.ndarray,
    past: dict[str, np.ndarray] | None = None,
    future: dict[str, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    inputs: list[dict[str, Any]] = []
    for row in range(target.shape[0]):
        item: dict[str, Any] = {"target": target[row]}
        if past:
            item["past_covariates"] = {
                key: values[row] for key, values in past.items()
            }
        if future:
            item["future_covariates"] = {
                key: values[row] for key, values in future.items()
            }
        inputs.append(item)
    return inputs


CORE_FLAGS: dict[str, Any] = {
    "symmetric_averaging": False,
    "context_upsampling": False,
    "clip_nonnegative": False,
    "snap_integers": False,
    "trend_differencing": False,
    "nan_context_fallback": None,
}


def _parity_block(
    pipeline: Any,
    model: torch.nn.Module,
    indices: list[int],
) -> dict[str, Any]:
    rng = np.random.default_rng(7)
    context = PRIMARY_CONTEXT
    horizon = PRIMARY_HORIZON
    target = _glucose(2, context, rng)
    target_nan = target.copy()
    target_nan[:, 20:36] = np.nan
    target_nan[1, 0:8] = np.nan
    past, future = _calendar_pair(context, horizon, 2)
    heart = rng.normal(75.0, 5.0, size=(2, context)).astype(np.float32)
    heart[:, 40:48] = np.nan
    past_only = {**past, "hr": heart}

    rows_cgm, fut_cgm = build_row_tensors(target, None, None, horizon)
    rows_nan, fut_nan = build_row_tensors(target_nan, None, None, horizon)
    rows_cal, fut_cal = build_row_tensors(target, past, future, horizon)
    rows_hr, fut_hr = build_row_tensors(target, past_only, future, horizon)

    core = _make_module(
        model,
        context=context,
        horizon=horizon,
        n_rows=1,
        indices=indices,
        mode="core",
    )
    research = _make_module(
        model,
        context=context,
        horizon=horizon,
        n_rows=1,
        indices=indices,
        mode="research_default",
    )
    research_cal = _make_module(
        model,
        context=context,
        horizon=horizon,
        n_rows=rows_cal.shape[1],
        indices=indices,
        mode="research_default",
    )
    research_hr = _make_module(
        model,
        context=context,
        horizon=horizon,
        n_rows=rows_hr.shape[1],
        indices=indices,
        mode="research_default",
    )
    agg = _make_module(
        model,
        context=context,
        horizon=horizon,
        n_rows=1,
        indices=indices,
        mode="aggregation",
        aggregation="min",
    )
    short = _make_module(
        model,
        context=SHORT_CONTEXT,
        horizon=horizon,
        n_rows=1,
        indices=indices,
        mode="research_default",
    )

    core_ref = _pipeline_selected(
        pipeline,
        _dict_inputs(target),
        horizon,
        indices,
        context_length=context,
        **CORE_FLAGS,
    )
    core_out = _module_forecast(core, rows_cgm, fut_cgm, rewrite=False)
    research_ref = _pipeline_selected(
        pipeline,
        _dict_inputs(target),
        horizon,
        indices,
        context_length=context,
    )
    research_out = _module_forecast(research, rows_cgm, fut_cgm, rewrite=False)
    research_rewrite = _module_forecast(
        research, rows_cgm, fut_cgm, rewrite=True
    )
    nan_ref = _pipeline_selected(
        pipeline,
        _dict_inputs(target_nan),
        horizon,
        indices,
        context_length=context,
    )
    nan_out = _module_forecast(research, rows_nan, fut_nan, rewrite=False)
    cal_ref = _pipeline_selected(
        pipeline,
        _dict_inputs(target, past, future),
        horizon,
        indices,
        context_length=context,
    )
    cal_out = _module_forecast(research_cal, rows_cal, fut_cal, rewrite=False)
    hr_ref = _pipeline_selected(
        pipeline,
        _dict_inputs(target, past_only, future),
        horizon,
        indices,
        context_length=context,
    )
    hr_out = _module_forecast(research_hr, rows_hr, fut_hr, rewrite=False)
    cgm_vs_cal = error_stats(
        research_out, cal_out[:, :, : research_out.shape[-1]]
    )
    agg_ref = _pipeline_selected(
        pipeline,
        _dict_inputs(target),
        horizon,
        indices,
        context_length=context,
        aggregation="min",
    )
    agg_out = _module_forecast(agg, rows_cgm, fut_cgm, rewrite=False)

    short_target = target[:, -SHORT_CONTEXT:]
    short_rows, short_fut = build_row_tensors(short_target, None, None, horizon)
    short_ref = _pipeline_selected(
        pipeline,
        _dict_inputs(short_target),
        horizon,
        indices,
        context_length=SHORT_CONTEXT,
    )
    short_out = _module_forecast(short, short_rows, short_fut, rewrite=False)

    integer = np.rint(_glucose(2, context, rng)).astype(np.float32)
    int_rows, int_fut = build_row_tensors(integer, None, None, horizon)
    int_ref = _pipeline_selected(
        pipeline,
        _dict_inputs(integer),
        horizon,
        indices,
        context_length=context,
    )
    int_out = _module_forecast(research, int_rows, int_fut, rewrite=False)

    all_missing = np.full_like(target, np.nan)
    miss_rows, miss_fut = build_row_tensors(all_missing, None, None, horizon)
    miss_pipe = _module_forecast(research, miss_rows, miss_fut, rewrite=False)
    forecaster = Chronos3MiniForecaster(
        model_dir=Path("unused"),
        device="cpu",
        dtype_name="float32",
        verify_weights_hash=False,
    )
    forecaster._pipeline = pipeline
    research_inputs = [{"target": row} for row in target]
    with torch.no_grad():
        fore_q, _ = forecaster.predict_quantiles_batched(
            research_inputs, prediction_length=horizon
        )
    fore_match = error_stats(fore_q, research_out)
    miss_inputs = [{"target": row} for row in all_missing]
    with torch.no_grad():
        fore_miss, _ = forecaster.predict_quantiles_batched(
            miss_inputs, prediction_length=horizon
        )
    miss_aligned = apply_research_all_nan(miss_pipe, all_missing)

    mask_report = _mask_parity(model, target_nan, indices)

    return {
        "quantile_levels": list(DEFAULT_QUANTILE_LEVELS),
        "quantile_indices": indices,
        "core_single_forward": error_stats(core_ref, core_out),
        "research_default": error_stats(research_ref, research_out),
        "research_default_export_rewrite": error_stats(
            research_out, research_rewrite
        ),
        "missing_nan_context": error_stats(nan_ref, nan_out),
        "explicit_attention_mask": mask_report,
        "calendar_future_covariates": error_stats(cal_ref, cal_out),
        "past_only_plus_calendar": error_stats(hr_ref, hr_out),
        "covariate_changes_cgm_only_forecast": cgm_vs_cal,
        "aggregation_min": error_stats(agg_ref, agg_out),
        "context_72_not_multiple_of_16": error_stats(short_ref, short_out),
        "integer_snap": error_stats(int_ref, int_out),
        "research_forecaster_quantiles": fore_match,
        "research_forecaster_all_nan_matches": bool(
            np.isnan(fore_miss).all() and np.isnan(miss_aligned).all()
        ),
        "pipeline_all_nan_is_zero": bool(np.all(miss_pipe == 0.0)),
        "row_counts": {
            "cgm_only": int(rows_cgm.shape[1]),
            "calendar": int(rows_cal.shape[1]),
            "calendar_plus_past_hr": int(rows_hr.shape[1]),
        },
    }


def _mask_parity(
    model: torch.nn.Module, target_nan: np.ndarray, indices: list[int]
) -> dict[str, Any]:
    """NaN context versus an explicit mask that hides the same steps."""
    context = torch.from_numpy(target_nan)
    observed = torch.from_numpy((~np.isnan(target_nan)).astype(np.float32))
    filled = torch.nan_to_num(context, nan=-12345.0)
    future = torch.full((context.shape[0], 16), float("nan"))
    with torch.no_grad():
        from_nan = model(
            context=context,
            future_covariates=future,
            num_output_patches=1,
        ).quantile_preds[:, indices, :PRIMARY_HORIZON]
        from_mask = model(
            context=filled,
            context_mask=observed,
            future_covariates=future,
            num_output_patches=1,
        ).quantile_preds[:, indices, :PRIMARY_HORIZON]
    stats = error_stats(from_nan.cpu().numpy(), from_mask.cpu().numpy())
    stats["note"] = (
        "Explicit context_mask turns masked steps into NaN before the "
        "instance norm, matching a context that already contains those NaNs. "
        "This comparison is one un-upsampled forward, not the research-default "
        "pipeline."
    )
    return stats


def _export_attempts(
    module: FixedShapeChronos3,
    context_rows: torch.Tensor,
    future_rows: torch.Tensor,
    out_dir: Path,
) -> dict[str, Any]:
    example = (context_rows[:1].contiguous(), future_rows[:1].contiguous())
    report: dict[str, Any] = {}
    traced = None
    try:
        with export_safe_numerics(module.model):
            traced = torch.jit.trace(
                module, example, check_trace=False, strict=False
            )
        with torch.no_grad():
            eager = module(*example).float()
            traced_out = traced(*example).float()
        report["torch_jit_trace"] = _success(
            max_abs_vs_eager=float((eager - traced_out).abs().max()),
            baked_batch=1,
            note=(
                "Trace bakes batch 1, n_rows, context length, and the "
                "research-default control flow (upsample and symmetric "
                "average). A different row count needs a new trace."
            ),
        )
    except Exception as exc:  # noqa: BLE001
        report["torch_jit_trace"] = _failure(exc)

    exported = None
    try:
        with export_safe_numerics(module.model):
            exported = torch.export.export(module, example)
        report["torch_export"] = _success(
            dialect=str(getattr(exported, "dialect", "unknown"))
        )
    except Exception as exc:  # noqa: BLE001
        report["torch_export"] = _failure(exc)

    decomposed = None
    if exported is not None:
        try:
            decomposed = exported.run_decompositions()
            report["torch_export_decomposed"] = _success()
        except Exception as exc:  # noqa: BLE001
            report["torch_export_decomposed"] = _failure(exc)
    else:
        report["torch_export_decomposed"] = {
            "ok": False,
            "error": "Skipped because torch.export failed.",
        }

    onnx_path = out_dir / "chronos_fixed.onnx"
    try:
        with export_safe_numerics(module.model):
            torch.onnx.export(
                module,
                example,
                str(onnx_path),
                input_names=["context_rows", "future_rows"],
                output_names=["quantiles"],
                dynamo=False,
                opset_version=18,
            )
        report["onnx_torchscript"] = _success(
            bytes=onnx_path.stat().st_size,
            path=str(onnx_path),
        )
    except Exception as exc:  # noqa: BLE001
        report["onnx_torchscript"] = _failure(exc)

    try:
        with export_safe_numerics(module.model):
            torch.onnx.export(
                module,
                example,
                str(out_dir / "chronos_fixed_dynamo.onnx"),
                input_names=["context_rows", "future_rows"],
                output_names=["quantiles"],
                dynamo=True,
            )
        onnx_file = out_dir / "chronos_fixed_dynamo.onnx"
        report["onnx_dynamo"] = _success(
            bytes=onnx_file.stat().st_size,
            onnxruntime_parity=_onnxruntime_parity(onnx_file, example, module),
        )
    except Exception as exc:  # noqa: BLE001
        report["onnx_dynamo"] = _failure(exc)

    report["coreml_from_jit"] = _coreml_convert(
        traced,
        example,
        out_dir / "chronos_fixed_jit.mlpackage",
        source="jit",
    )
    report["coreml_from_decomposed_export"] = _coreml_convert(
        decomposed,
        example,
        out_dir / "chronos_fixed_export.mlpackage",
        source="export",
    )
    unmodified = _unmodified_coreml_blocker(module, example)
    report["coreml_unmodified_graph"] = unmodified
    return report


def _onnxruntime_parity(
    path: Path,
    example: tuple[torch.Tensor, torch.Tensor],
    module: FixedShapeChronos3,
) -> dict[str, Any]:
    """Compare a dynamo ONNX file with eager PyTorch on the traced window."""
    import onnxruntime as ort

    with torch.no_grad():
        eager = module(*example).float().numpy()
    session = ort.InferenceSession(
        str(path), providers=["CPUExecutionProvider"]
    )
    output = session.run(
        None,
        {
            "context_rows": example[0].numpy(),
            "future_rows": example[1].numpy(),
        },
    )[0]
    return error_stats(eager, output)


def _coreml_convert(
    model: Any,
    example: tuple[torch.Tensor, torch.Tensor],
    path: Path,
    source: str,
) -> dict[str, Any]:
    if model is None:
        return {"ok": False, "error": f"No {source} program to convert."}
    try:
        import coremltools as ct

        register_coreml_arcsinh_alias()
        patch_coreml_length1_scalar_cast()
        inputs = [
            ct.TensorType(name="context_rows", shape=tuple(example[0].shape)),
            ct.TensorType(name="future_rows", shape=tuple(example[1].shape)),
        ]
        kwargs: dict[str, Any] = {
            "convert_to": "mlprogram",
            "minimum_deployment_target": ct.target.iOS18,
            "compute_precision": ct.precision.FLOAT32,
        }
        if source == "jit":
            kwargs["inputs"] = inputs
            kwargs["source"] = "pytorch"
        mlmodel = ct.convert(model, **kwargs)
        mlmodel.save(str(path))
        fp16_status = _coreml_fp16(ct, model, kwargs, path)
        predict_status: dict[str, Any]
        try:
            mlmodel.predict(
                {
                    "context_rows": example[0].numpy(),
                    "future_rows": example[1].numpy(),
                }
            )
            predict_status = {
                "ok": True,
                "note": (
                    "In-process predict returned. "
                    "This is still not an iPhone run."
                ),
            }
        except Exception as exc:  # noqa: BLE001
            predict_status = _failure(exc)
            predict_status["note"] = (
                "Linux coremltools has no Apple MLModel runtime "
                "(coremltools.libcoremlpython). Conversion, when it succeeds, "
                "is not execution."
            )
        return _success(
            path=str(path),
            bytes=_dir_size(path),
            predict=predict_status,
            compute_precision="FLOAT32",
            minimum_deployment_target="iOS18",
            fp16_mlprogram=fp16_status,
        )
    except Exception as exc:  # noqa: BLE001
        return _failure(exc)


def _coreml_fp16(
    ct: Any,
    model: Any,
    kwargs: dict[str, Any],
    path: Path,
) -> dict[str, Any]:
    """Convert the same program at FP16 compute precision.

    Saving an FP16 ML Program is not FP16 execution. Linux still has no
    ``MLModel`` runtime, so this records whether the converter accepts the
    precision flag.
    """
    fp16_path = path.with_name(path.stem + "_fp16" + path.suffix)
    try:
        fp16_kwargs = dict(kwargs)
        fp16_kwargs["compute_precision"] = ct.precision.FLOAT16
        fp16_model = ct.convert(model, **fp16_kwargs)
        fp16_model.save(str(fp16_path))
        return _success(
            path=str(fp16_path),
            bytes=_dir_size(fp16_path),
            compute_precision="FLOAT16",
            executed=False,
            note=(
                "Package written. Not executed: this host has no "
                "coremltools.libcoremlpython / Apple MLModel runtime."
            ),
        )
    except Exception as exc:  # noqa: BLE001
        return _failure(exc)


def _unmodified_coreml_blocker(
    module: FixedShapeChronos3, example: tuple[torch.Tensor, torch.Tensor]
) -> dict[str, Any]:
    """Convert the untouched eager graph so the first missing op is recorded."""
    try:
        traced = torch.jit.trace(
            module, example, check_trace=False, strict=False
        )
        import coremltools as ct

        ct.convert(
            traced,
            source="pytorch",
            inputs=[
                ct.TensorType(
                    name="context_rows", shape=tuple(example[0].shape)
                ),
                ct.TensorType(
                    name="future_rows", shape=tuple(example[1].shape)
                ),
            ],
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.iOS18,
        )
        return _success(note="Unmodified graph converted.")
    except Exception as exc:  # noqa: BLE001
        return _failure(exc)


def _dir_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(
        item.stat().st_size for item in path.rglob("*") if item.is_file()
    )


def _fp16_parity(
    model_dir: Path,
    target: np.ndarray,
    indices: list[int],
    fp32_reference: np.ndarray,
) -> dict[str, Any]:
    try:
        from chronos import BaseChronosPipeline

        pipeline = BaseChronosPipeline.from_pretrained(
            str(model_dir),
            local_files_only=True,
            device_map="cpu",
            dtype=torch.float16,
        )
        pipeline.model.eval()
        fp16 = _pipeline_selected(
            pipeline,
            _dict_inputs(target),
            PRIMARY_HORIZON,
            indices,
            context_length=PRIMARY_CONTEXT,
        )
        stats = error_stats(fp32_reference, fp16)
        stats["dtype_loaded"] = "float16"
        stats["device"] = "cpu"
        stats["note"] = (
            "Eager CPU float16 pipeline versus the float32 research-default "
            "pipeline. This is not Apple Neural Engine FP16 execution."
        )
        return _success(**stats)
    except Exception as exc:  # noqa: BLE001
        return _failure(exc)


def _palettize(
    model: torch.nn.Module,
    module: FixedShapeChronos3,
    context_rows: torch.Tensor,
    future_rows: torch.Tensor,
    reference: np.ndarray,
) -> dict[str, Any]:
    try:
        import copy

        from coremltools.optimize.torch.palettization import (
            PostTrainingPalettizer,
            PostTrainingPalettizerConfig,
        )

        cloned = copy.deepcopy(model)
        cloned.eval()
        config = PostTrainingPalettizerConfig.from_dict(
            {"global_config": {"n_bits": 4}}
        )
        palettizer = PostTrainingPalettizer(cloned, config)
        compressed = palettizer.compress(inplace=True)
        compressed.eval()
        wrapped = _make_module(
            compressed,
            context=module.context_length,
            horizon=module.prediction_length,
            n_rows=module.n_rows,
            indices=[int(v) for v in module.quantile_index],
            mode=module.mode,
        )
        out = _module_forecast(
            wrapped, context_rows[:1], future_rows[:1], rewrite=False
        )
        stats = error_stats(reference[:1], out)
        stats["n_bits"] = 4
        stats["note"] = (
            "Post-training 4-bit palettization of supported Linear weights "
            "via coremltools.optimize.torch. Compared in eager PyTorch. "
            "Not an on-device compressed ML Program."
        )
        return _success(**stats)
    except Exception as exc:  # noqa: BLE001
        return _failure(exc)


def run_chronos_export_feasibility(
    model_dir: str | Path,
    out_dir: str | Path,
    *,
    include_palettization: bool = True,
) -> dict[str, Any]:
    """Load the pinned checkpoint and evaluate export pathways.

    Args:
        model_dir: Local ``amazon/chronos-3-mini`` directory.
        out_dir: Directory for ONNX and ``.mlpackage`` artifacts. Not for Git.
        include_palettization: Run 4-bit palettization when True.

    Returns:
        JSON-serializable feasibility report. iPhone compatibility is never
        claimed from this result.
    """
    model_path = Path(model_dir)
    artifact_dir = Path(out_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    report: dict[str, Any] = {
        "repo_id": CHRONOS3_MINI_REPO_ID,
        "revision": CHRONOS3_MINI_REVISION,
        "weights_sha256": CHRONOS3_MINI_WEIGHTS_SHA256,
        "runtime": runtime_facts(),
        "packages": package_versions(),
        "shapes": {
            "primary_context": PRIMARY_CONTEXT,
            "primary_horizon_steps": PRIMARY_HORIZON,
            "primary_horizon_minutes": PRIMARY_HORIZON * 5,
            "short_context": SHORT_CONTEXT,
            "output_patch_size": 16,
            "upsample_factor": 4,
        },
    }
    try:
        pipeline = load_pinned_pipeline(model_path)
    except Exception as exc:  # noqa: BLE001
        report["load"] = _failure(exc)
        report["elapsed_sec"] = round(time.perf_counter() - started, 3)
        return report

    model = pipeline.model
    weights = model_path / "model.safetensors"
    levels = [float(v) for v in model.quantiles.detach().cpu()]
    indices = quantile_indices(levels)
    report["load"] = _success(
        weights_bytes=weights.stat().st_size,
        n_parameters=int(sum(p.numel() for p in model.parameters())),
        trained_quantiles=len(levels),
        context_limit=int(pipeline.model_context_length),
        output_patch_size=int(pipeline.model_output_patch_size),
        dtype=str(model.dtype),
        text_config=model.text_config is not None,
    )
    report["parity"] = _parity_block(pipeline, model, indices)

    target = _glucose(2, PRIMARY_CONTEXT, np.random.default_rng(7))
    rows, future = build_row_tensors(target, None, None, PRIMARY_HORIZON)
    research = _make_module(
        model,
        context=PRIMARY_CONTEXT,
        horizon=PRIMARY_HORIZON,
        n_rows=1,
        indices=indices,
        mode="research_default",
    )
    t0 = time.perf_counter()
    with torch.no_grad():
        eager = research(rows[:1], future[:1])
    report["single_window_latency_ms"] = round(
        1000.0 * (time.perf_counter() - t0), 3
    )
    report["exports"] = _export_attempts(research, rows, future, artifact_dir)
    fp32_ref = _pipeline_selected(
        pipeline,
        _dict_inputs(target),
        PRIMARY_HORIZON,
        indices,
        context_length=PRIMARY_CONTEXT,
    )
    report["fp16_eager_cpu"] = _fp16_parity(
        model_path, target, indices, fp32_ref
    )
    if include_palettization:
        report["palettization_4bit"] = _palettize(
            model, research, rows, future, eager.float().cpu().numpy()
        )
    report["elapsed_sec"] = round(time.perf_counter() - started, 3)
    report["iphone_compatibility_claimed"] = False
    return report
