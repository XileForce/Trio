"""Stride-1 scores for raw and calibrated trajectories.

A calibrated point is the raw point plus a per-horizon offset, then
abstained where the interval is non-finite or wider than the cap.
Comparisons use only steps both sides emit.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.phase18.calibration48 import (
    apply_residual_offsets,
    apply_symmetric_interval,
    fit_residual_offsets,
    fit_symmetric_pads,
    fit_trajectory_pad,
    horizon_interval_table,
    selection_calibration_split,
    simultaneous_coverage,
)
from ml_research.phase18.paired import (
    error_summary,
    matched_rows,
    paired_mae_improvement,
)
from ml_research.phase19.parity import numerical_parity

MINUTE_STEPS: dict[int, int] = {
    15: 2,
    30: 5,
    60: 11,
    120: 23,
    180: 35,
    240: 47,
}
WIDTH_CAPS = {5: 160.0, 11: 220.0}


def endpoint_block(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """MAE and RMSE at 15, 30, 60, 120, 180, and 240 minutes."""
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    out: dict[str, Any] = {}
    for minute, step in MINUTE_STEPS.items():
        if step >= truth.shape[1] or step >= pred.shape[1]:
            out[str(minute)] = {"status": "NOT_PROVIDED", "n": 0}
            continue
        scored = error_summary(
            truth[:, step : step + 1], pred[:, step : step + 1]
        )
        scored["status"] = "SCORED" if scored["n"] else "NOT_PROVIDED"
        out[str(minute)] = scored
    path = error_summary(truth, pred)
    path["status"] = "SCORED" if path["n"] else "NOT_PROVIDED"
    out["path"] = path
    return out


def fit_executable_calibration(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    embargo: int = 48,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Offsets and pads on the later calibration slice only.

    The earlier slice is the selection embargo. It is not used to fit
    intervals, and the holdout is not an argument of this function.
    """
    n_rows = int(np.asarray(y_pred).shape[0])
    _selection, calibration = selection_calibration_split(
        n_rows, embargo=embargo
    )
    offsets = fit_residual_offsets(y_true, y_pred, calibration)
    shifted = apply_residual_offsets(y_pred, offsets)
    pads = fit_symmetric_pads(y_true, shifted, calibration, alpha=alpha)
    low, high = apply_symmetric_interval(shifted, pads)
    scale = np.nanstd(y_true, axis=0)
    trajectory = fit_trajectory_pad(
        y_true, shifted, calibration, scale, alpha=alpha
    )
    return {
        "offsets": offsets,
        "pads": pads,
        "trajectory_pad": trajectory,
        "scale": scale,
        "alpha": alpha,
        "embargo_steps": embargo,
        "n_calibration_rows": int(calibration.size),
        "n_selection_rows_unused": int(_selection.size),
        "holdout_used_for_fit": False,
        "low": low,
        "high": high,
        "shifted": shifted,
    }


def apply_abstention(
    point: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    *,
    width_caps: dict[int, float] | None = None,
) -> dict[str, np.ndarray]:
    """Drop a step when the point, an edge, or a capped width is unusable."""
    caps = WIDTH_CAPS if width_caps is None else width_caps
    pred = np.array(np.asarray(point, dtype=np.float64), copy=True)
    lo = np.asarray(low, dtype=np.float64)
    hi = np.asarray(high, dtype=np.float64)
    emitted = np.isfinite(pred) & np.isfinite(lo) & np.isfinite(hi)
    width = hi - lo
    for step, cap in caps.items():
        if step < width.shape[1]:
            emitted[:, step] &= width[:, step] <= float(cap)
    pred[~emitted] = np.nan
    return {"point": pred, "emitted": emitted}


def common_emitted_report(
    y_true: np.ndarray,
    raw: np.ndarray,
    calibrated: np.ndarray,
) -> dict[str, Any]:
    """Score raw and calibrated only where both emit a finite step."""
    truth = np.asarray(y_true, dtype=np.float64)
    left = np.asarray(raw, dtype=np.float64)
    right = np.asarray(calibrated, dtype=np.float64)
    both = np.isfinite(left) & np.isfinite(right) & np.isfinite(truth)
    raw_view = np.where(both, left, np.nan)
    cal_view = np.where(both, right, np.nan)
    truth_view = np.where(both, truth, np.nan)
    return {
        "n_common_cells": int(np.sum(both)),
        "raw": endpoint_block(truth_view, raw_view),
        "calibrated": endpoint_block(truth_view, cal_view),
        "parity_raw_vs_calibrated_point": numerical_parity(
            raw_view, cal_view, atol=0.0
        ),
    }


def control_card(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    identity: str,
    evidence_mode: str,
) -> dict[str, Any]:
    """One raw control on the rows where that control emits a value."""
    block = endpoint_block(y_true, y_pred)
    return {
        "control": name,
        "identity": identity,
        "evidence_mode": evidence_mode,
        "metrics": block,
    }


def matched_path(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    steps: tuple[int, ...] = (5, 11, 23, 35, 47),
) -> dict[str, Any]:
    """Path MAE on origins where every named model emits the given steps."""
    rows = matched_rows(y_true, predictions, steps)
    scored = {}
    for name, values in predictions.items():
        view_y = np.asarray(y_true, dtype=np.float64)[rows]
        view_p = np.asarray(values, dtype=np.float64)[rows]
        scored[name] = error_summary(view_y, view_p)
    return {"n_rows": int(np.sum(rows)), "steps": list(steps), "models": scored}


def paired_against(
    y_true: np.ndarray,
    model: np.ndarray,
    baseline: np.ndarray,
    origins: np.ndarray,
    *,
    n_boot: int = 400,
) -> dict[str, Any]:
    """Elapsed-time and observation-block intervals on the shared rows."""
    return paired_mae_improvement(
        y_true,
        model,
        baseline,
        origins,
        n_boot=n_boot,
        seed=42,
    )


def coverage_card(
    y_true: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    rows: np.ndarray,
) -> dict[str, Any]:
    """Marginal horizon coverage and simultaneous path coverage."""
    table = horizon_interval_table(y_true, low, high, rows)
    simultaneous = simultaneous_coverage(y_true, low, high, rows)
    return {"horizons": table, "simultaneous": simultaneous}


def subset_mae(
    y_true: np.ndarray, y_pred: np.ndarray, rows: np.ndarray
) -> dict[str, Any]:
    """Path and endpoint errors on one regime or robustness mask."""
    chosen = np.asarray(rows, dtype=np.int64)
    if chosen.size == 0:
        return {"n_rows": 0, "status": "NOT_PROVIDED"}
    block = endpoint_block(
        np.asarray(y_true, dtype=np.float64)[chosen],
        np.asarray(y_pred, dtype=np.float64)[chosen],
    )
    block["n_rows"] = int(chosen.size)
    return block
