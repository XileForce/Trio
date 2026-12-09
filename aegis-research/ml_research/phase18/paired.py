"""Paired trajectory errors and time-aware block intervals.

A model-specific score uses that model's finite outcomes. A matched
score uses the intersection. The two counts are never pooled.
Observation-count blocks and elapsed-time blocks are both reported.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

STEP_SECONDS = 300
HORIZON = 48
ENDPOINT_STEPS: dict[int, int] = {
    30: 5,
    60: 11,
    120: 23,
    180: 35,
    240: 47,
}
OBSERVATION_BLOCKS: tuple[int, ...] = (12, 24, 48, 72, 288)
ELAPSED_BLOCKS_SECONDS: tuple[int, ...] = (3600, 6 * 3600, 86400)


def _round(value: float, digits: int = 4) -> float | None:
    if not np.isfinite(value):
        return None
    return round(float(value), digits)


def finite_cells(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if truth.shape != pred.shape:
        raise ValueError("Prediction and target shapes differ.")
    return np.isfinite(truth) & np.isfinite(pred)


def row_path_mae(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Per-origin mean absolute error. Empty rows stay NaN."""
    ok = finite_cells(y_true, y_pred)
    err = np.abs(
        np.asarray(y_pred, dtype=np.float64)
        - np.asarray(y_true, dtype=np.float64)
    )
    err = np.where(ok, err, np.nan)
    count = np.sum(ok, axis=1)
    total = np.nansum(err, axis=1)
    out = np.full(count.shape[0], np.nan, dtype=np.float64)
    keep = count > 0
    out[keep] = total[keep] / count[keep]
    return out


def error_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Cell-wise errors. Non-finite pairs are left out."""
    ok = finite_cells(y_true, y_pred)
    n = int(np.sum(ok))
    if n == 0:
        return {
            "n": 0,
            "n_rows": 0,
            "mae": None,
            "rmse": None,
            "bias": None,
            "median_ae": None,
            "p90_ae": None,
            "p95_ae": None,
            "p99_ae": None,
        }
    residual = (
        np.asarray(y_pred, dtype=np.float64)[ok]
        - np.asarray(y_true, dtype=np.float64)[ok]
    )
    absolute = np.abs(residual)
    rows = np.any(ok, axis=1) if ok.ndim == 2 else ok
    return {
        "n": n,
        "n_rows": int(np.sum(rows)),
        "mae": _round(float(np.mean(absolute))),
        "rmse": _round(float(np.sqrt(np.mean(residual * residual)))),
        "bias": _round(float(np.mean(residual))),
        "median_ae": _round(float(np.median(absolute))),
        "p90_ae": _round(float(np.quantile(absolute, 0.90))),
        "p95_ae": _round(float(np.quantile(absolute, 0.95))),
        "p99_ae": _round(float(np.quantile(absolute, 0.99))),
    }


def endpoint_summary(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    for minute, step in ENDPOINT_STEPS.items():
        key = f"min_{minute}"
        if step >= truth.shape[1] or step >= pred.shape[1]:
            out[key] = {"status": "NOT_PROVIDED", "n": 0}
            continue
        scored = error_summary(
            truth[:, step : step + 1], pred[:, step : step + 1]
        )
        scored["status"] = "SCORED" if scored["n"] else "NOT_PROVIDED"
        scored["step"] = int(step)
        out[key] = scored
    return out


def step_finite_rows(
    y_true: np.ndarray, y_pred: np.ndarray, steps: tuple[int, ...]
) -> np.ndarray:
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.ones(truth.shape[0], dtype=bool)
    for step in steps:
        if step >= truth.shape[1] or step >= pred.shape[1]:
            return np.zeros(truth.shape[0], dtype=bool)
        mask &= np.isfinite(truth[:, step]) & np.isfinite(pred[:, step])
    return mask


def matched_rows(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    steps: tuple[int, ...],
) -> np.ndarray:
    """Rows where every named model and the outcome are finite."""
    if not predictions:
        raise ValueError("Matched coverage needs at least one model.")
    mask = np.ones(np.asarray(y_true).shape[0], dtype=bool)
    for values in predictions.values():
        mask &= step_finite_rows(y_true, values, steps)
    return mask


def _circular_means(
    values: np.ndarray, block: int, n_boot: int, seed: int
) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    n = int(x.shape[0])
    width = min(int(block), n)
    n_blocks = max(1, math.ceil(n / width))
    rem = n - (n_blocks - 1) * width
    extended = np.concatenate((x, x[:width]))
    prefix = np.concatenate(([0.0], np.cumsum(extended)))
    full = prefix[width : n + width] - prefix[:n]
    last = prefix[rem : n + rem] - prefix[:n]
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    if n_blocks == 1:
        totals = last[starts[:, 0]]
        counts = np.full(n_boot, rem, dtype=np.float64)
    else:
        totals = full[starts[:, :-1]].sum(axis=1) + last[starts[:, -1]]
        counts = np.full(n_boot, (n_blocks - 1) * width + rem, dtype=np.float64)
    return totals / counts


def observation_block_ci(
    values: np.ndarray,
    block_observations: int,
    *,
    n_boot: int = 1000,
    seed: int = 42,
    step_seconds: int = STEP_SECONDS,
) -> dict[str, Any]:
    """Circular block interval for the mean, in rows and elapsed time."""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = int(x.shape[0])
    if n < 20:
        return {"status": "INSUFFICIENT_DATA", "n": n}
    point = float(np.mean(x))
    draws = _circular_means(x, int(block_observations), n_boot, seed)
    lo = float(np.quantile(draws, 0.025))
    hi = float(np.quantile(draws, 0.975))
    width = min(int(block_observations), n)
    return {
        "status": "SCORED",
        "n": n,
        "mean": _round(point),
        "ci95_lo": _round(lo),
        "ci95_hi": _round(hi),
        "block_observations": int(width),
        "block_elapsed_seconds": int(width * int(step_seconds)),
        "n_boot": int(n_boot),
        "method": "circular_observation_blocks",
    }


def time_block_ci(
    values: np.ndarray,
    origins: np.ndarray,
    block_seconds: int,
    *,
    n_boot: int = 1000,
    seed: int = 42,
    step_seconds: int = STEP_SECONDS,
) -> dict[str, Any]:
    """Resample contiguous elapsed-time blocks. Gaps stay inside a block."""
    x = np.asarray(values, dtype=np.float64)
    times = np.asarray(origins, dtype=np.int64)
    if x.shape[0] != times.shape[0]:
        raise ValueError("Values and origins have different lengths.")
    ok = np.isfinite(x)
    x = x[ok]
    times = times[ok]
    n = int(x.shape[0])
    if n < 20:
        return {"status": "INSUFFICIENT_DATA", "n": n}
    if int(block_seconds) < int(step_seconds):
        raise ValueError("Elapsed block is shorter than one step.")
    block_id = times // int(block_seconds)
    order = np.argsort(block_id, kind="mergesort")
    block_id = block_id[order]
    x = x[order]
    change = np.flatnonzero(np.diff(block_id)) + 1
    starts = np.concatenate(([0], change))
    stops = np.concatenate((change, [n]))
    sums = np.add.reduceat(x, starts)
    counts = (stops - starts).astype(np.float64)
    n_blocks = int(starts.shape[0])
    if n_blocks < 8:
        return {
            "status": "INSUFFICIENT_DATA",
            "n": n,
            "n_blocks": n_blocks,
            "block_elapsed_seconds": int(block_seconds),
        }
    point = float(np.mean(x))
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    total = sums[drawn].sum(axis=1)
    count = counts[drawn].sum(axis=1)
    means = total / count
    nominal = max(1, int(round(int(block_seconds) / int(step_seconds))))
    return {
        "status": "SCORED",
        "n": n,
        "mean": _round(point),
        "ci95_lo": _round(float(np.quantile(means, 0.025))),
        "ci95_hi": _round(float(np.quantile(means, 0.975))),
        "block_elapsed_seconds": int(block_seconds),
        "block_observations_nominal": nominal,
        "block_observations_median": int(np.median(counts)),
        "n_blocks": n_blocks,
        "n_boot": int(n_boot),
        "method": "elapsed_time_blocks",
    }


def block_sensitivity(
    values: np.ndarray,
    origins: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """The same mean under several block definitions."""
    observation = [
        observation_block_ci(
            values, width, n_boot=n_boot, seed=seed
        )
        for width in OBSERVATION_BLOCKS
    ]
    elapsed = [
        time_block_ci(
            values, origins, width, n_boot=n_boot, seed=seed
        )
        for width in ELAPSED_BLOCKS_SECONDS
    ]
    return {"observation_blocks": observation, "elapsed_blocks": elapsed}


def paired_mae_improvement(
    y_true: np.ndarray,
    model: np.ndarray,
    baseline: np.ndarray,
    origins: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Baseline path MAE minus model path MAE on the shared finite rows.

    Positive means the model has the lower error. Holdout labels are
    not an input to anything except this score.
    """
    left = row_path_mae(y_true, baseline)
    right = row_path_mae(y_true, model)
    shared = np.isfinite(left) & np.isfinite(right)
    delta = np.full(left.shape[0], np.nan, dtype=np.float64)
    delta[shared] = left[shared] - right[shared]
    summary = {
        "n_paired_rows": int(np.sum(shared)),
        "baseline_mae": _round(float(np.mean(left[shared])))
        if np.any(shared)
        else None,
        "model_mae": _round(float(np.mean(right[shared])))
        if np.any(shared)
        else None,
        "improvement_mgdl": _round(float(np.mean(delta[shared])))
        if np.any(shared)
        else None,
    }
    summary["intervals"] = block_sensitivity(
        delta, origins, n_boot=n_boot, seed=seed
    )
    return summary


def paired_endpoint_improvement(
    y_true: np.ndarray,
    model: np.ndarray,
    baseline: np.ndarray,
    origins: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    truth = np.asarray(y_true, dtype=np.float64)
    hat = np.asarray(model, dtype=np.float64)
    base = np.asarray(baseline, dtype=np.float64)
    times = np.asarray(origins, dtype=np.int64)
    for minute, step in ENDPOINT_STEPS.items():
        key = f"min_{minute}"
        if min(truth.shape[1], hat.shape[1], base.shape[1]) <= step:
            out[key] = {"status": "NOT_PROVIDED"}
            continue
        err_m = np.abs(hat[:, step] - truth[:, step])
        err_b = np.abs(base[:, step] - truth[:, step])
        ok = (
            np.isfinite(err_m)
            & np.isfinite(err_b)
            & np.isfinite(truth[:, step])
        )
        delta = np.full(truth.shape[0], np.nan, dtype=np.float64)
        delta[ok] = err_b[ok] - err_m[ok]
        scored = paired_mae_improvement(
            truth[:, step : step + 1],
            hat[:, step : step + 1],
            base[:, step : step + 1],
            times,
            n_boot=n_boot,
            seed=seed,
        )
        scored["status"] = "SCORED" if int(np.sum(ok)) else "NOT_PROVIDED"
        scored["step"] = int(step)
        out[key] = scored
    return out
