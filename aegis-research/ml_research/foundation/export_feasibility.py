"""Core ML, ONNX & mobile export feasibility inspection for Chronos-3 Mini."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml_research.foundation.chronos3 import Chronos3MiniForecaster


def inspect_chronos3_export_feasibility(
    model_dir: str | Path = "models_local/chronos-3-mini",
) -> dict[str, Any]:
    """Inspect Chronos-3 Mini graph, precision parity, and export paths."""
    f_cpu = Chronos3MiniForecaster(
        model_dir=model_dir, device="cpu", dtype_name="float32"
    )
    pipe = f_cpu._load()
    model = pipe.model
    n_params = int(sum(p.numel() for p in model.parameters()))
    weights_mb = round(
        (Path(model_dir) / "model.safetensors").stat().st_size / (1024 * 1024),
        2,
    )

    mod_types = sorted({type(m).__name__ for m in model.modules()})
    has_cross_attn = any("Attention" in t or "RoPE" in t for t in mod_types)
    coreml_avail = importlib.util.find_spec("coremltools") is not None
    onnx_avail = importlib.util.find_spec("onnx") is not None

    # Synthetic numerical parity & latency: CPU FP32 vs GPU FP32 vs GPU FP16
    rng = np.random.default_rng(7)
    synth = [
        {"target": rng.normal(130.0, 20.0, 288).astype(np.float32)}
        for _ in range(8)
    ]

    t0 = time.perf_counter()
    q_cpu, _ = f_cpu.predict_quantiles_batched(synth, prediction_length=12)
    cpu_ms_per_win = round(1000.0 * (time.perf_counter() - t0) / len(synth), 2)

    prec_results: dict[str, Any] = {
        "cpu_fp32": {
            "ms_per_window": cpu_ms_per_win,
            "max_abs_diff_vs_cpu_fp32": 0.0,
        }
    }
    if torch.cuda.is_available():
        for dt_name in ("float32", "float16", "bfloat16"):
            fg = Chronos3MiniForecaster(
                model_dir=model_dir, device="cuda", dtype_name=dt_name
            )
            # Warmup
            fg.predict_quantiles_batched(synth[:1], prediction_length=12)
            t1 = time.perf_counter()
            q_g, _ = fg.predict_quantiles_batched(synth, prediction_length=12)
            ms_w = round(1000.0 * (time.perf_counter() - t1) / len(synth), 2)
            prec_results[f"cuda_{dt_name}"] = {
                "ms_per_window": ms_w,
                "max_abs_diff_vs_cpu_fp32": round(
                    float(np.max(np.abs(q_g - q_cpu))), 5
                ),
                "mean_abs_diff_vs_cpu_fp32": round(
                    float(np.mean(np.abs(q_g - q_cpu))), 5
                ),
            }

    # Test torch.export on inner numerical model forward if feasible
    torch_export_status = "UNSUPPORTED_DYNAMIC_PATCHING"
    try:
        ctx_t = torch.randn(1, 288, dtype=torch.float32)
        torch.export.export(model, (ctx_t,))
        torch_export_status = "TORCH_EXPORT_SUPPORTED"
    except Exception as exc:  # noqa: BLE001
        torch_export_status = f"TORCH_EXPORT_BLOCKED:{type(exc).__name__}"

    return {
        "model_class": type(model).__name__,
        "n_parameters": n_params,
        "weights_mb": weights_mb,
        "module_types_count": len(mod_types),
        "has_attention_rope": has_cross_attn,
        "coremltools_installed": coreml_avail,
        "onnx_installed": onnx_avail,
        "torch_export_status": torch_export_status,
        "precision_benchmarks": prec_results,
        "export_verdict": "NATIVE_VALIDATION_REQUIRED"
        if not coreml_avail
        else "COREML_CANDIDATE",
    }
