"""Chronos-3 Mini limits read from the pinned checkpoint, not assumed."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Five-minute sampling. 30 days is 8,640 steps, under the pinned 32,768 limit.
PHASE15_CONTEXT_STEPS: dict[str, int] = {
    "6h": 72,
    "12h": 144,
    "24h": 288,
    "48h": 576,
    "3d": 864,
    "7d": 2016,
    "14d": 4032,
    "30d": 8640,
}

AGGREGATION_MODES: tuple[str, ...] = ("sum", "max", "min")


def read_chronos3_config(model_dir: str | Path) -> dict[str, Any]:
    """Load config.json for the local Chronos-3 Mini checkpoint."""
    path = Path(model_dir) / "config.json"
    if not path.exists():
        raise FileNotFoundError(f"Chronos-3 config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint_limits(model_dir: str | Path) -> dict[str, Any]:
    """Supported context, horizon, and aggregation head from config.json."""
    cfg = read_chronos3_config(model_dir)
    chrono = cfg["chronos_config"]
    context_length = int(chrono["context_length"])
    out_patch = int(chrono["output_patch_size"])
    max_patches = int(chrono["max_output_patches"])
    return {
        "pipeline_class": cfg.get("chronos_pipeline_class"),
        "architecture": (cfg.get("architectures") or ["Chronos3Model"])[0],
        "context_length": context_length,
        "input_patch_size": int(chrono["input_patch_size"]),
        "output_patch_size": out_patch,
        "max_output_patches": max_patches,
        "model_prediction_length": max_patches * out_patch,
        "use_aggregation_head": bool(cfg.get("use_aggregation_head")),
        "aggregation_modes": list(AGGREGATION_MODES),
        "dtype": cfg.get("dtype"),
        "quantiles": list(chrono.get("quantiles", [])),
    }


def describe_context_consumption(
    requested_length: int, model_context_length: int
) -> dict[str, Any]:
    """How many tail steps Chronos-3 actually reads.

    Truncation is silent aside from a warning: ``Chronos3Pipeline.predict``
    resets ``context_length`` down to ``model_context_length``,
    ``_truncated`` keeps ``context[:, -context_length:]``, and
    ``Chronos3Model._prepare_patched_context`` slices
    ``context[..., -context_length:]`` again.
    """
    if requested_length < 1:
        raise ValueError("requested_length must be >= 1")
    if model_context_length < 1:
        raise ValueError("model_context_length must be >= 1")
    consumed = min(requested_length, model_context_length)
    truncated = requested_length > model_context_length
    return {
        "requested_length": int(requested_length),
        "model_context_length": int(model_context_length),
        "consumed_length": int(consumed),
        "truncated": bool(truncated),
        "dropped_leading_steps": int(max(0, requested_length - consumed)),
        "reportable_as_requested_context": not truncated,
        "truncation_sites": [
            "chronos.chronos3.pipeline.Chronos3Pipeline.predict",
            "chronos.chronos3.pipeline._truncated",
            "chronos.chronos3.model.Chronos3Model._prepare_patched_context",
        ],
    }


def context_experiment_plan(
    model_context_length: int,
) -> list[dict[str, Any]]:
    """Prespecified Phase 1.5B lengths with truncation flags.

    A length is reportable only when the model consumes the whole series.
    """
    rows: list[dict[str, Any]] = []
    for label, steps in PHASE15_CONTEXT_STEPS.items():
        info = describe_context_consumption(steps, model_context_length)
        rows.append({"label": label, "steps": steps, **info})
    return rows
