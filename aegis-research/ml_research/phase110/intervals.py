"""Interval and abstention reports. Calibration is not refit here.

Abstention is left out of the point score and the interval score.
Reversed bounds are rejected. Raw and calibrated forecasts are scored
on the same matured cells when both were stored.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.uncertainty import pinball_loss, winkler_interval_score

_ALPHA = 0.10


class MalformedInterval(ValueError):
    """An interval bound is missing, unordered, or not numeric."""


def reject_malformed_bounds(low: np.ndarray, high: np.ndarray) -> None:
    """Refuse reversed edges. A point outside an ordered interval stays."""
    lo = np.asarray(low, dtype=np.float64)
    hi = np.asarray(high, dtype=np.float64)
    if lo.shape != hi.shape:
        raise MalformedInterval("Interval edges differ in shape.")
    both = np.isfinite(lo) & np.isfinite(hi)
    if np.any(lo[both] > hi[both]):
        raise MalformedInterval("Interval bounds are reversed.")


def interval_report(
    outcome: np.ndarray,
    point: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    abstain: np.ndarray,
    *,
    alpha: float = _ALPHA,
) -> dict[str, Any]:
    """Marginal and simultaneous coverage on non-abstained matured cells."""
    truth = np.asarray(outcome, dtype=np.float64)
    forecast = np.asarray(point, dtype=np.float64)
    lo = np.asarray(low, dtype=np.float64)
    hi = np.asarray(high, dtype=np.float64)
    skipped = np.asarray(abstain, dtype=bool)
    if truth.shape != lo.shape or truth.shape != hi.shape:
        raise MalformedInterval("Interval arrays differ in shape.")
    if forecast.shape != truth.shape:
        raise MalformedInterval("Point forecast differs in shape.")
    if skipped.shape != truth.shape:
        raise MalformedInterval("Abstention mask differs in shape.")
    reject_malformed_bounds(lo, hi)
    eligible = np.isfinite(truth) & np.isfinite(lo) & np.isfinite(hi)
    scored = eligible & ~skipped
    abstained = eligible & skipped
    marginal = _marginal(truth, lo, hi, scored, alpha)
    simultaneous = _simultaneous(truth, lo, hi, scored)
    retained = _selective(truth, forecast, scored, abstained)
    return {
        "status": "SCORED" if marginal["n"] else "NOT_PROVIDED",
        "calibration_refit": False,
        "marginal": marginal,
        "simultaneous": simultaneous,
        "quantile_loss": _quantiles(truth, lo, hi, scored),
        "abstained_cells": int(np.sum(abstained)),
        "selective": retained,
    }


def _marginal(
    truth: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    scored: np.ndarray,
    alpha: float,
) -> dict[str, Any]:
    n = int(np.sum(scored))
    if n == 0:
        return {
            "n": 0,
            "coverage": None,
            "mean_width": None,
            "winkler": None,
        }
    covered = (truth[scored] >= low[scored]) & (truth[scored] <= high[scored])
    width = high[scored] - low[scored]
    score = winkler_interval_score(
        truth[scored], low[scored], high[scored], alpha
    )
    return {
        "n": n,
        "coverage": round(float(np.mean(covered)), 6),
        "mean_width": round(float(np.mean(width)), 6),
        "winkler": round(float(score), 6),
    }


def _simultaneous(
    truth: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    scored: np.ndarray,
) -> dict[str, Any]:
    if scored.ndim == 1:
        scored = scored.reshape(-1, 1)
        truth = truth.reshape(-1, 1)
        low = low.reshape(-1, 1)
        high = high.reshape(-1, 1)
    row_n = np.sum(scored, axis=1)
    keep = row_n > 0
    if not np.any(keep):
        return {"n_origins": 0, "coverage": None}
    inside = (truth >= low) & (truth <= high)
    inside = np.where(scored, inside, True)
    covered = np.all(inside, axis=1) & keep
    return {
        "n_origins": int(np.sum(keep)),
        "coverage": round(float(np.mean(covered[keep])), 6),
    }


def _quantiles(
    truth: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    scored: np.ndarray,
) -> dict[str, Any]:
    if not np.any(scored):
        return {"q05": None, "q95": None}
    return {
        "q05": round(float(pinball_loss(truth[scored], low[scored], 0.05)), 6),
        "q95": round(float(pinball_loss(truth[scored], high[scored], 0.95)), 6),
    }


def _selective(
    truth: np.ndarray,
    point: np.ndarray,
    scored: np.ndarray,
    abstained: np.ndarray,
) -> dict[str, Any]:
    matured = int(np.sum(scored) + np.sum(abstained))
    retained = int(np.sum(scored))
    if matured == 0:
        return {
            "matured_cells": 0,
            "retained_cells": 0,
            "retained_coverage": None,
            "selective_mae": None,
        }
    error = None
    if retained and np.any(np.isfinite(point[scored])):
        usable = scored & np.isfinite(point)
        error = round(
            float(np.mean(np.abs(point[usable] - truth[usable]))), 6
        )
    return {
        "matured_cells": matured,
        "retained_cells": retained,
        "retained_coverage": round(retained / matured, 6),
        "selective_mae": error,
    }
