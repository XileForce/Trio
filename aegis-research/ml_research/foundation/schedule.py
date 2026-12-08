"""Prespecified 5-minute prediction schedule and opportunity accounting."""

from __future__ import annotations

from typing import Any

import numpy as np

SCHEDULE_STEP_SEC = 300


def build_prespecified_prediction_schedule(
    t_start_utc: int,
    t_end_utc: int,
    step_sec: int = SCHEDULE_STEP_SEC,
) -> np.ndarray:
    """UTC step grid on exact boundaries, independent of CGM arrival times.

    The first point is the earliest boundary at or after ``t_start_utc``.
    The last point is the latest boundary at or before ``t_end_utc``.
    Gaps in the glucose record stay on the grid so missing inputs and
    missing outcomes are counted instead of dropped.
    """
    if step_sec <= 0:
        raise ValueError("step_sec must be positive")
    if t_end_utc < t_start_utc:
        return np.empty(0, dtype=np.int64)
    start = ((int(t_start_utc) + step_sec - 1) // step_sec) * step_sec
    end = (int(t_end_utc) // step_sec) * step_sec
    if end < start:
        return np.empty(0, dtype=np.int64)
    grid = np.arange(start, end + 1, step_sec, dtype=np.int64)
    return grid


def split_selection_and_calibration(
    cutoffs_utc: np.ndarray,
    cal_mask: np.ndarray,
    purge_sec: int = 2 * 3600,
    selection_frac: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Split the calibration era into weight-selection and interval calibration.

    The two masks are chronological and disjoint. A purge of ``purge_sec``
    keeps a forecast horizon from sitting in both partitions. Fitting uses
    neither of these masks.
    """
    n = len(cutoffs_utc)
    selection = np.zeros(n, dtype=bool)
    interval_cal = np.zeros(n, dtype=bool)
    idx = np.flatnonzero(cal_mask)
    if len(idx) < 20:
        return selection, interval_cal
    t0 = int(cutoffs_utc[idx[0]])
    t1 = int(cutoffs_utc[idx[-1]])
    if t1 <= t0:
        return selection, interval_cal
    sel_end = t0 + int((t1 - t0) * selection_frac)
    cal_start = sel_end + int(purge_sec)
    if cal_start > t1:
        cal_start = sel_end + 1
    selection = cal_mask & (cutoffs_utc <= sel_end)
    interval_cal = cal_mask & (cutoffs_utc >= cal_start)
    overlap = selection & interval_cal
    if np.any(overlap):
        interval_cal = interval_cal & ~selection
    return selection, interval_cal


def account_prediction_opportunities(
    cutoffs_utc: np.ndarray,
    input_ok: np.ndarray,
    y_true: np.ndarray,
    horizon_min: int,
    data_end_utc: int,
    abstained: np.ndarray,
    failed: np.ndarray,
) -> dict[str, int]:
    """Count every scheduled cutoff exactly once.

    Categories: missing input, unmatured outcome, missing outcome,
    prediction failure, abstention, and evaluated.
    """
    cutoffs_utc = np.asarray(cutoffs_utc)
    n = int(len(cutoffs_utc))
    input_ok = np.asarray(input_ok, dtype=bool)
    abstained = np.asarray(abstained, dtype=bool)
    failed = np.asarray(failed, dtype=bool)
    y_true = np.asarray(y_true, dtype=np.float64)
    if not (
        len(input_ok) == n
        and len(abstained) == n
        and len(failed) == n
        and len(y_true) == n
    ):
        raise ValueError("Opportunity arrays must match the schedule length")
    matured = (cutoffs_utc + int(horizon_min) * 60) <= int(data_end_utc)
    missing_input = ~input_ok
    unmatured = input_ok & ~matured
    missing_outcome = input_ok & matured & np.isnan(y_true) & ~failed
    pred_fail = input_ok & failed
    eligible = input_ok & matured & ~np.isnan(y_true) & ~failed
    abst = eligible & abstained
    evaluated = eligible & ~abstained
    counts = {
        "total_scheduled": n,
        "missing_input": int(np.sum(missing_input)),
        "unmatured_outcome": int(np.sum(unmatured)),
        "missing_outcome": int(np.sum(missing_outcome)),
        "prediction_failure": int(np.sum(pred_fail)),
        "abstention": int(np.sum(abst)),
        "evaluated": int(np.sum(evaluated)),
    }
    if sum(counts[k] for k in counts if k != "total_scheduled") != n:
        raise RuntimeError(
            f"Opportunity accounting does not partition: {counts}"
        )
    return counts


def screening_indices(
    indices: np.ndarray, max_windows: int
) -> np.ndarray:
    """Stride a chronological index array down to at most ``max_windows``."""
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) == 0 or max_windows <= 0:
        return indices[:0]
    if len(indices) <= max_windows:
        return indices
    stride = int(np.ceil(len(indices) / max_windows))
    return indices[::stride][:max_windows]


def evaluation_index_sets(
    holdout_indices: np.ndarray,
    selection_indices: np.ndarray,
    calibration_indices: np.ndarray,
    evaluation_mode: str,
    max_eval_windows: int,
    screening_windows: int,
) -> dict[str, Any]:
    """Screening strides the schedule. Finalist keeps every eligible index."""
    if evaluation_mode not in {"screening", "finalist"}:
        raise ValueError(
            "evaluation_mode must be 'screening' or 'finalist'"
        )
    if evaluation_mode == "finalist":
        return {
            "mode": "finalist",
            "holdout": np.asarray(holdout_indices, dtype=np.int64),
            "selection": np.asarray(selection_indices, dtype=np.int64),
            "calibration": np.asarray(calibration_indices, dtype=np.int64),
        }
    return {
        "mode": "screening",
        "holdout": screening_indices(holdout_indices, max_eval_windows),
        "selection": screening_indices(
            selection_indices, max(screening_windows, 1)
        ),
        "calibration": screening_indices(
            calibration_indices, max(screening_windows, 1)
        ),
    }
