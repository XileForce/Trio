"""Matched paired comparisons on a shared horizon.

A two-step path and a 48-step path are not the same estimand. The
comparison keeps the intersection of emitted steps and the cell mask
where the outcome and both forecasts are valid and eligible.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.phase18.paired import error_summary, time_block_ci

_SIX_HOURS = 6 * 3600


class UnequalPathComparison(ValueError):
    """The caller asked to subtract path errors of different lengths."""


def emitted_steps(values: np.ndarray) -> tuple[int, ...]:
    """Columns that contain at least one finite forecast."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("A forecast path is a row by horizon array.")
    steps = [
        index
        for index in range(array.shape[1])
        if np.any(np.isfinite(array[:, index]))
    ]
    return tuple(steps)


def refuse_unequal_path(model: np.ndarray, baseline: np.ndarray) -> None:
    """Raise when the emitted horizons are not the same set."""
    left = emitted_steps(model)
    right = emitted_steps(baseline)
    if left != right:
        raise UnequalPathComparison(
            "Refusing to compare path lengths "
            f"{len(left)} and {len(right)}."
        )


def matched_paired_comparison(
    y_true: np.ndarray,
    model: np.ndarray,
    baseline: np.ndarray,
    origins: np.ndarray,
    *,
    eligible_model: np.ndarray | None = None,
    eligible_baseline: np.ndarray | None = None,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Baseline minus model on the shared eligible horizon.

    Positive means the model has the lower error. The full-path
    difference is not returned when the emitted steps differ.
    """
    truth = np.asarray(y_true, dtype=np.float64)
    hat = np.asarray(model, dtype=np.float64)
    base = np.asarray(baseline, dtype=np.float64)
    times = np.asarray(origins, dtype=np.int64)
    if truth.shape[0] != hat.shape[0] or truth.shape[0] != base.shape[0]:
        raise ValueError("Paired forecasts do not share origins.")
    if times.shape[0] != truth.shape[0]:
        raise ValueError("Origins do not match the forecast rows.")
    model_steps = emitted_steps(hat)
    baseline_steps = emitted_steps(base)
    shared = tuple(
        step
        for step in model_steps
        if step in set(baseline_steps) and step < truth.shape[1]
    )
    unequal = model_steps != baseline_steps
    if not shared:
        return {
            "status": "NOT_COMPARABLE",
            "unequal_paths_not_compared": True,
            "model_steps": list(model_steps),
            "baseline_steps": list(baseline_steps),
            "shared_steps": [],
        }
    width = max(truth.shape[1], hat.shape[1], base.shape[1])
    mask = _shared_mask(
        truth, hat, base, shared, width, eligible_model, eligible_baseline
    )
    cell = _cell_summary(truth, hat, base, mask)
    origin = _origin_summary(truth, hat, base, mask, times, n_boot, seed)
    horizons = {
        f"step_{step}": _one_step(
            truth[:, step],
            hat[:, step],
            base[:, step],
            mask[:, step],
            times,
            n_boot,
            seed,
        )
        for step in shared
    }
    return {
        "status": "SCORED" if cell["n_cells"] else "NOT_PROVIDED",
        "unequal_paths_not_compared": unequal,
        "full_path_compared": False,
        "model_steps": list(model_steps),
        "baseline_steps": list(baseline_steps),
        "shared_steps": list(shared),
        "cell_weighted": cell,
        "origin_weighted": origin,
        "per_horizon": horizons,
        "reference_mae": origin["baseline_mae"],
        "stored_mae": origin["model_mae"],
        "paired_improvement": origin["improvement_mgdl"],
        "time_aware_ci": origin["time_aware_ci"],
    }


def _shared_mask(
    truth: np.ndarray,
    model: np.ndarray,
    baseline: np.ndarray,
    steps: tuple[int, ...],
    width: int,
    eligible_model: np.ndarray | None,
    eligible_baseline: np.ndarray | None,
) -> np.ndarray:
    rows = truth.shape[0]
    mask = np.zeros((rows, width), dtype=bool)
    model_ok = _eligible(eligible_model, rows, width)
    base_ok = _eligible(eligible_baseline, rows, width)
    for step in steps:
        truth_col = (
            np.isfinite(truth[:, step])
            if step < truth.shape[1]
            else np.zeros(rows, dtype=bool)
        )
        model_col = (
            np.isfinite(model[:, step])
            if step < model.shape[1]
            else np.zeros(rows, dtype=bool)
        )
        base_col = (
            np.isfinite(baseline[:, step])
            if step < baseline.shape[1]
            else np.zeros(rows, dtype=bool)
        )
        mask[:, step] = (
            truth_col
            & model_col
            & base_col
            & model_ok[:, step]
            & base_ok[:, step]
        )
    return mask


def _eligible(
    flags: np.ndarray | None, rows: int, width: int
) -> np.ndarray:
    if flags is None:
        return np.ones((rows, width), dtype=bool)
    array = np.asarray(flags, dtype=bool)
    if array.shape != (rows, width):
        raise ValueError("Eligibility mask shape does not match.")
    return array


def _cell_summary(
    truth: np.ndarray,
    model: np.ndarray,
    baseline: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    if not np.any(mask):
        return {"n_cells": 0, "model_mae": None, "baseline_mae": None}
    model_error = np.abs(model - truth)
    base_error = np.abs(baseline - truth)
    return {
        "n_cells": int(np.sum(mask)),
        "model_mae": _round(float(np.mean(model_error[mask]))),
        "baseline_mae": _round(float(np.mean(base_error[mask]))),
        "improvement_mgdl": _round(
            float(np.mean(base_error[mask] - model_error[mask]))
        ),
    }


def _origin_summary(
    truth: np.ndarray,
    model: np.ndarray,
    baseline: np.ndarray,
    mask: np.ndarray,
    origins: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    model_path = _row_mean(np.abs(model - truth), mask)
    base_path = _row_mean(np.abs(baseline - truth), mask)
    shared = np.isfinite(model_path) & np.isfinite(base_path)
    delta = np.full(truth.shape[0], np.nan, dtype=np.float64)
    delta[shared] = base_path[shared] - model_path[shared]
    improvement = (
        _round(float(np.mean(delta[shared]))) if np.any(shared) else None
    )
    return {
        "n_origins": int(np.sum(shared)),
        "model_mae": _round(float(np.mean(model_path[shared])))
        if np.any(shared)
        else None,
        "baseline_mae": _round(float(np.mean(base_path[shared])))
        if np.any(shared)
        else None,
        "improvement_mgdl": improvement,
        "time_aware_ci": time_block_ci(
            delta, origins, _SIX_HOURS, n_boot=n_boot, seed=seed
        ),
    }


def _one_step(
    truth: np.ndarray,
    model: np.ndarray,
    baseline: np.ndarray,
    column: np.ndarray,
    origins: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    if not np.any(column):
        return {"status": "NOT_PROVIDED", "n": 0}
    model_error = np.full(column.shape[0], np.nan, dtype=np.float64)
    base_error = np.full(column.shape[0], np.nan, dtype=np.float64)
    model_error[column] = np.abs(model[column] - truth[column])
    base_error[column] = np.abs(baseline[column] - truth[column])
    delta = np.full(column.shape[0], np.nan, dtype=np.float64)
    delta[column] = base_error[column] - model_error[column]
    summary = error_summary(
        truth[column].reshape(-1, 1), model[column].reshape(-1, 1)
    )
    reference = error_summary(
        truth[column].reshape(-1, 1), baseline[column].reshape(-1, 1)
    )
    return {
        "status": "SCORED",
        "n": int(np.sum(column)),
        "model_mae": summary["mae"],
        "baseline_mae": reference["mae"],
        "improvement_mgdl": _round(float(np.mean(delta[column]))),
        "time_aware_ci": time_block_ci(
            delta, origins, _SIX_HOURS, n_boot=n_boot, seed=seed
        ),
    }


def _row_mean(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    picked = np.where(mask, values, np.nan)
    count = np.sum(mask, axis=1)
    total = np.nansum(picked, axis=1)
    out = np.full(count.shape[0], np.nan, dtype=np.float64)
    keep = count > 0
    out[keep] = total[keep] / count[keep]
    return out


def _round(value: float) -> float | None:
    if not np.isfinite(value):
        return None
    return round(float(value), 4)
