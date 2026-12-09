"""Horizon-specific 48-step calibration.

Every horizon keeps its own offset and pad. The 60-minute value is one
column. It is not copied onto the other 47. Fit rows are the only rows
the parameters see. Marginal coverage is per step. Simultaneous coverage
requires every finite step of a trajectory to land inside its interval.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ml_research.phase18.paired import ENDPOINT_STEPS, finite_cells
from ml_research.uncertainty import pinball_loss, winkler_interval_score

HORIZON = 48
ALPHA = 0.10
STEP_MINUTES = 5


def _round(value: float, digits: int = 4) -> float | None:
    if not np.isfinite(value):
        return None
    return round(float(value), digits)


def selection_calibration_split(
    n_rows: int, embargo: int = 48
) -> tuple[np.ndarray, np.ndarray]:
    """Earlier rows select weights. Later rows fit intervals.

    ``embargo`` is one forecast horizon, so a selection label does not
    fall inside a calibration horizon. The two index sets are disjoint.
    """
    n = int(n_rows)
    gap = int(embargo)
    if n < gap + 16:
        raise ValueError("Calibration split is shorter than one horizon.")
    mid = n // 2
    selection = np.arange(0, max(0, mid - gap), dtype=np.int64)
    calibration = np.arange(mid, n, dtype=np.int64)
    if selection.size == 0 or calibration.size == 0:
        raise ValueError("Calibration split produced an empty piece.")
    if int(selection[-1]) >= int(calibration[0]):
        raise ValueError("Selection overlaps calibration.")
    return selection, calibration


def conformal_quantile(scores: np.ndarray, alpha: float = ALPHA) -> float:
    """Finite-sample split-conformal quantile. Empty scores stay NaN."""
    clean = np.asarray(scores, dtype=np.float64)
    clean = clean[np.isfinite(clean)]
    n = int(clean.shape[0])
    if n == 0:
        return float("nan")
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(clean, level))


def fit_residual_offsets(
    y_true: np.ndarray, y_pred: np.ndarray, rows: np.ndarray
) -> np.ndarray:
    """Per-horizon median of truth minus prediction. One number per step."""
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if truth.shape[1] != HORIZON or pred.shape[1] != HORIZON:
        raise ValueError("Residual calibration expects 48 steps.")
    chosen = np.asarray(rows, dtype=np.int64)
    offsets = np.full(HORIZON, np.nan, dtype=np.float64)
    for step in range(HORIZON):
        residual = truth[chosen, step] - pred[chosen, step]
        residual = residual[np.isfinite(residual)]
        if residual.size:
            offsets[step] = float(np.median(residual))
    return offsets


def apply_residual_offsets(
    y_pred: np.ndarray, offsets: np.ndarray
) -> np.ndarray:
    pred = np.asarray(y_pred, dtype=np.float64)
    shift = np.asarray(offsets, dtype=np.float64)
    if shift.shape != (pred.shape[1],):
        raise ValueError("Offset vector does not match the horizon.")
    out = pred + shift.reshape(1, -1)
    missing = ~np.isfinite(pred) | ~np.isfinite(shift.reshape(1, -1))
    out[missing] = np.nan
    return out


def fit_symmetric_pads(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rows: np.ndarray,
    *,
    alpha: float = ALPHA,
) -> np.ndarray:
    """Absolute-residual pad at each horizon. Pads are not tied together."""
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    chosen = np.asarray(rows, dtype=np.int64)
    pads = np.full(pred.shape[1], np.nan, dtype=np.float64)
    for step in range(pred.shape[1]):
        score = np.abs(truth[chosen, step] - pred[chosen, step])
        pads[step] = conformal_quantile(score, alpha)
    return pads


def fit_quantile_pads(
    y_true: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    rows: np.ndarray,
    *,
    alpha: float = ALPHA,
) -> np.ndarray:
    """Asymmetric conformity of an existing quantile interval, per step."""
    truth = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(low, dtype=np.float64)
    hi = np.asarray(high, dtype=np.float64)
    chosen = np.asarray(rows, dtype=np.int64)
    pads = np.full(lo.shape[1], np.nan, dtype=np.float64)
    for step in range(lo.shape[1]):
        score = np.maximum(
            lo[chosen, step] - truth[chosen, step],
            truth[chosen, step] - hi[chosen, step],
        )
        pads[step] = conformal_quantile(score, alpha)
    return pads


def apply_symmetric_interval(
    y_pred: np.ndarray, pads: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(y_pred, dtype=np.float64)
    pad = np.asarray(pads, dtype=np.float64)
    low = pred - pad.reshape(1, -1)
    high = pred + pad.reshape(1, -1)
    missing = ~np.isfinite(pred) | ~np.isfinite(pad.reshape(1, -1))
    low[missing] = np.nan
    high[missing] = np.nan
    return low, high


def apply_quantile_pads(
    low: np.ndarray, high: np.ndarray, pads: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    pad = np.asarray(pads, dtype=np.float64).reshape(1, -1)
    lo = np.asarray(low, dtype=np.float64) - pad
    hi = np.asarray(high, dtype=np.float64) + pad
    missing = ~np.isfinite(lo) | ~np.isfinite(hi)
    lo[missing] = np.nan
    hi[missing] = np.nan
    return lo, hi


def fit_trajectory_pad(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rows: np.ndarray,
    scale: np.ndarray,
    *,
    alpha: float = ALPHA,
) -> float:
    """One pad on the worst standardized residual of each trajectory."""
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    chosen = np.asarray(rows, dtype=np.int64)
    width = np.asarray(scale, dtype=np.float64).reshape(1, -1)
    width = np.maximum(width, 1e-6)
    standardized = np.abs(truth[chosen] - pred[chosen]) / width
    worst = np.nanmax(standardized, axis=1)
    return conformal_quantile(worst, alpha)


def apply_trajectory_interval(
    y_pred: np.ndarray, scale: np.ndarray, pad: float
) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(y_pred, dtype=np.float64)
    half = float(pad) * np.maximum(np.asarray(scale, dtype=np.float64), 1e-6)
    low = pred - half.reshape(1, -1)
    high = pred + half.reshape(1, -1)
    if not math.isfinite(float(pad)):
        return (
            np.full_like(pred, np.nan),
            np.full_like(pred, np.nan),
        )
    missing = ~np.isfinite(pred)
    low[missing] = np.nan
    high[missing] = np.nan
    return low, high


def missing_context_floor(
    full_pads: np.ndarray, missing_pads: np.ndarray
) -> np.ndarray:
    """A hidden wearable context cannot shrink a horizon's pad."""
    full = np.asarray(full_pads, dtype=np.float64)
    missing = np.asarray(missing_pads, dtype=np.float64)
    if full.shape != missing.shape:
        raise ValueError("Pad vectors differ.")
    return np.fmax(full, missing)


def _pair(
    y_true: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    rows: np.ndarray,
    step: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    chosen = np.asarray(rows, dtype=np.int64)
    truth = np.asarray(y_true, dtype=np.float64)[chosen, step]
    lo = np.asarray(low, dtype=np.float64)[chosen, step]
    hi = np.asarray(high, dtype=np.float64)[chosen, step]
    ok = np.isfinite(truth) & np.isfinite(lo) & np.isfinite(hi)
    return truth[ok], lo[ok], hi[ok]


def horizon_interval_table(
    y_true: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    rows: np.ndarray,
    *,
    point: np.ndarray | None = None,
    quantile: np.ndarray | None = None,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Coverage, width, interval score, and optional pinball by horizon."""
    rows_out: list[dict[str, Any]] = []
    for step in range(np.asarray(low).shape[1]):
        truth, lo, hi = _pair(y_true, low, high, rows, step)
        minute = (step + 1) * STEP_MINUTES
        if truth.size == 0:
            rows_out.append(
                {
                    "step": int(step),
                    "minute": minute,
                    "status": "NOT_PROVIDED",
                    "n": 0,
                }
            )
            continue
        covered = (truth >= lo) & (truth <= hi)
        width = hi - lo
        item: dict[str, Any] = {
            "step": int(step),
            "minute": minute,
            "status": "SCORED",
            "n": int(truth.size),
            "coverage": _round(float(np.mean(covered))),
            "nominal": round(1.0 - alpha, 4),
            "calibration_error": _round(
                abs(float(np.mean(covered)) - (1.0 - alpha))
            ),
            "mean_width": _round(float(np.mean(width))),
            "interval_score": _round(
                winkler_interval_score(truth, lo, hi, alpha)
            ),
        }
        if point is not None:
            pred = np.asarray(point, dtype=np.float64)[
                np.asarray(rows, dtype=np.int64), step
            ]
            ok = np.isfinite(pred)
            aligned = np.asarray(y_true, dtype=np.float64)[
                np.asarray(rows, dtype=np.int64), step
            ]
            both = ok & np.isfinite(aligned)
            if np.any(both) and quantile is not None:
                level = float(quantile)
                item["pinball"] = _round(
                    pinball_loss(aligned[both], pred[both], level)
                )
        rows_out.append(item)
    return {"horizons": rows_out, "alpha": alpha}


def simultaneous_coverage(
    y_true: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    rows: np.ndarray,
) -> dict[str, Any]:
    """A trajectory counts only when every finite step is inside."""
    chosen = np.asarray(rows, dtype=np.int64)
    truth = np.asarray(y_true, dtype=np.float64)[chosen]
    lo = np.asarray(low, dtype=np.float64)[chosen]
    hi = np.asarray(high, dtype=np.float64)[chosen]
    ok = finite_cells(truth, lo) & np.isfinite(hi)
    inside = (truth >= lo) & (truth <= hi)
    usable = np.any(ok, axis=1)
    if not np.any(usable):
        return {"status": "NOT_PROVIDED", "n": 0}
    covered = np.ones(truth.shape[0], dtype=bool)
    covered &= ~np.any(ok & ~inside, axis=1)
    covered &= usable
    marginal = []
    for step in range(truth.shape[1]):
        if not np.any(ok[:, step]):
            continue
        marginal.append(float(np.mean(inside[ok[:, step]])))
    return {
        "status": "SCORED",
        "n": int(np.sum(usable)),
        "simultaneous_coverage": _round(float(np.mean(covered[usable]))),
        "mean_marginal_coverage": _round(float(np.mean(marginal)))
        if marginal
        else None,
        "marginal_is_not_simultaneous": True,
    }


def endpoint_slice(table: dict[str, Any]) -> dict[str, Any]:
    """The five reported minutes, each from its own horizon row."""
    by_step = {int(row["step"]): row for row in table.get("horizons", [])}
    out: dict[str, Any] = {}
    for minute, step in ENDPOINT_STEPS.items():
        out[f"min_{minute}"] = by_step.get(
            step, {"status": "NOT_PROVIDED", "step": step}
        )
    return out


def pads_are_horizon_specific(pads: np.ndarray) -> bool:
    """False when a non-60 pad was copied from the 60-minute pad."""
    values = np.asarray(pads, dtype=np.float64)
    if values.shape != (HORIZON,):
        return False
    anchor = values[ENDPOINT_STEPS[60]]
    if not np.isfinite(anchor):
        return False
    others = [values[step] for step in range(HORIZON) if step != 11]
    finite = [value for value in others if np.isfinite(value)]
    if len(finite) < 2:
        return False
    return any(abs(value - anchor) > 1e-8 for value in finite)
