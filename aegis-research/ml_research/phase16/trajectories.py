"""5-minute forecast trajectory metrics through 240 minutes.

Endpoint error stays the primary comparison. A path is scored as a joint
sequence only when the model actually emitted one. Independent endpoints
are not turned into a path by interpolation or an unvalidated rollout.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.evaluation import compute_forecast_metrics
from ml_research.phase16.framework import ForecastTrajectory

TRAJECTORY_HORIZONS_MIN: tuple[int, ...] = (30, 60, 120, 180, 240)
STEP_MINUTES = 5
MAX_STEPS = 48
_UNVALIDATED_KINDS = frozenset({"recursive_rollout", "naive_interpolation"})


def _as_2d(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError("Trajectory arrays must have 1 or 2 dimensions.")
    return arr


def _finite_pair(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.isfinite(truth) & np.isfinite(pred)


def _slope(y: np.ndarray) -> float | None:
    mask = np.isfinite(y)
    if int(np.sum(mask)) < 2:
        return None
    x = np.arange(len(y), dtype=np.float64)[mask]
    coef = np.polyfit(x, y[mask], 1)
    return float(coef[0])


def _trend_label(delta: float) -> str:
    if abs(delta) < 1.0:
        return "flat"
    return "rising" if delta > 0.0 else "falling"


def _turning_point(
    truth_row: np.ndarray, pred_row: np.ndarray
) -> dict[str, Any]:
    finite = _finite_pair(truth_row, pred_row)
    if int(np.sum(finite)) < 3:
        return {"status": "INSUFFICIENT_DATA"}
    diffs = np.diff(truth_row)
    strength = np.abs(diffs)
    strength[~np.isfinite(strength)] = -1.0
    if float(np.max(strength)) < 0.0:
        return {"status": "INSUFFICIENT_DATA"}
    step = int(np.argmax(strength))
    idx = step + 1
    if not np.isfinite(pred_row[idx]) or not np.isfinite(truth_row[idx]):
        return {"status": "INSUFFICIENT_DATA"}
    pred_diffs = np.diff(pred_row)
    pred_strength = np.abs(pred_diffs)
    pred_strength[~np.isfinite(pred_strength)] = -1.0
    if np.any(pred_strength >= 0):
        pred_step = int(np.argmax(pred_strength))
    else:
        pred_step = step
    return {
        "value_abs_error": abs(float(pred_row[idx] - truth_row[idx])),
        "time_error_min": abs(pred_step - step) * STEP_MINUTES,
    }


def evaluate_forecast_trajectory(
    truth: np.ndarray,
    trajectory: ForecastTrajectory,
) -> dict[str, Any]:
    """Score one trajectory contract against matured 5-minute glucose."""
    pred = _as_2d(trajectory.point)
    y = _as_2d(truth)
    if pred.shape != y.shape:
        raise ValueError(
            f"Trajectory shape {pred.shape} does not match truth {y.shape}."
        )
    if pred.shape[1] > MAX_STEPS:
        raise ValueError("Trajectories stop at 48 steps (240 minutes).")

    kind = trajectory.kind
    claim_ok = kind not in _UNVALIDATED_KINDS
    jointly = kind == "joint_sequence" and trajectory.validated_joint
    if not claim_ok:
        return {
            "status": "UNVALIDATED",
            "kind": kind,
            "jointly_modeled": False,
            "interpolation_used": kind == "naive_interpolation",
            "detail": (
                "Recursive rollouts and naive 4-point interpolation are "
                "not accepted as trajectory forecasts."
            ),
            "primary_endpoint_metrics": None,
        }

    abstained = (
        np.asarray(trajectory.abstained, dtype=bool)
        if trajectory.abstained is not None
        else np.zeros(pred.shape[0], dtype=bool)
    )
    if abstained.shape != (pred.shape[0],):
        raise ValueError("abstained must have one flag per trajectory.")

    valid_rows = ~abstained
    err = pred - y
    finite = _finite_pair(y, pred) & valid_rows[:, None]
    n_steps = pred.shape[1]
    per_step_mae: list[float | None] = []
    per_step_rmse: list[float | None] = []
    for step in range(n_steps):
        col = finite[:, step]
        if not np.any(col):
            per_step_mae.append(None)
            per_step_rmse.append(None)
            continue
        column_err = err[col, step]
        per_step_mae.append(float(np.mean(np.abs(column_err))))
        per_step_rmse.append(float(np.sqrt(np.mean(column_err**2))))

    mae_arr = np.array(
        [np.nan if v is None else v for v in per_step_mae], dtype=np.float64
    )
    horizons: dict[str, Any] = {}
    for minutes in TRAJECTORY_HORIZONS_MIN:
        steps = minutes // STEP_MINUTES
        if steps > n_steps:
            horizons[f"min_{minutes}"] = {"status": "NOT_PROVIDED"}
            continue
        horizons[f"min_{minutes}"] = _horizon_block(
            y[:, :steps],
            pred[:, :steps],
            None if trajectory.lo is None else _as_2d(trajectory.lo)[:, :steps],
            None if trajectory.hi is None else _as_2d(trajectory.hi)[:, :steps],
            finite[:, :steps],
            valid_rows,
            jointly,
        )

    endpoint = _primary_endpoints(y, pred, trajectory, valid_rows)
    missing_frac = float(np.mean(~np.isfinite(pred))) if pred.size else 0.0
    abstention_pct = (
        float(np.mean(abstained) * 100.0) if len(abstained) else 0.0
    )
    return {
        "status": "SCORED",
        "kind": kind,
        "jointly_modeled": jointly,
        "interpolation_used": False,
        "step_minutes": STEP_MINUTES,
        "n_steps": n_steps,
        "per_step_mae": per_step_mae,
        "per_step_rmse": per_step_rmse,
        "error_growth_mae_per_step": _slope(mae_arr),
        "horizons": horizons,
        "primary_endpoint_metrics": endpoint,
        "missing_prediction_frac": round(missing_frac, 4),
        "abstention_pct": round(abstention_pct, 2),
        "interval_min_max_scope": (
            "joint_steps" if jointly else "predicted_steps_only"
        ),
    }


def _horizon_block(
    y: np.ndarray,
    pred: np.ndarray,
    lo: np.ndarray | None,
    hi: np.ndarray | None,
    finite: np.ndarray,
    valid_rows: np.ndarray,
    jointly: bool,
) -> dict[str, Any]:
    if not np.any(finite):
        return {"status": "INSUFFICIENT_DATA"}
    abs_err = np.abs(pred - y)
    bias_num = pred - y
    integrated = []
    turn_value = []
    turn_time = []
    trend_hits = []
    min_ae = []
    max_ae = []
    covered = []
    consistency = []
    for i in range(y.shape[0]):
        if not valid_rows[i] or not np.any(finite[i]):
            continue
        row_finite = finite[i]
        series_abs = np.where(row_finite, abs_err[i], np.nan)
        integrated.append(_trapz_minutes(series_abs))
        turn = _turning_point(y[i], pred[i])
        if "value_abs_error" in turn:
            turn_value.append(turn["value_abs_error"])
            turn_time.append(turn["time_error_min"])
        truth_delta = _end_delta(y[i], row_finite)
        pred_delta = _end_delta(pred[i], row_finite)
        if truth_delta is not None and pred_delta is not None:
            trend_hits.append(
                _trend_label(truth_delta) == _trend_label(pred_delta)
            )
        if np.any(row_finite):
            min_ae.append(
                abs(float(np.nanmin(pred[i])) - float(np.nanmin(y[i])))
            )
            max_ae.append(
                abs(float(np.nanmax(pred[i])) - float(np.nanmax(y[i])))
            )
        if lo is not None and hi is not None:
            inside = (
                (y[i] >= lo[i])
                & (y[i] <= hi[i])
                & row_finite
                & np.isfinite(lo[i])
                & np.isfinite(hi[i])
            )
            denom = row_finite & np.isfinite(lo[i]) & np.isfinite(hi[i])
            if np.any(denom):
                covered.append(float(np.sum(inside) / np.sum(denom)))
        consistency.append(_consistency(pred[i], row_finite))

    def _mean(vals: list[float]) -> float | None:
        return float(np.mean(vals)) if vals else None

    bias = float(np.mean(bias_num[finite])) if np.any(finite) else None
    return {
        "status": "SCORED",
        "jointly_modeled": jointly,
        "mae": _mean(
            [
                float(np.mean(abs_err[i][finite[i]]))
                for i in range(len(y))
                if np.any(finite[i])
            ]
        ),
        "rmse": _rmse(bias_num, finite),
        "horizon_bias": bias,
        "integrated_trajectory_error": _mean(integrated),
        "turning_point_value_mae": _mean(turn_value),
        "turning_point_time_error_min": _mean(turn_time),
        "trend_accuracy": _mean([1.0 if hit else 0.0 for hit in trend_hits]),
        "interval_min_mae": _mean(min_ae),
        "interval_max_mae": _mean(max_ae),
        "interval_coverage": _mean(covered),
        "trajectory_consistency": _mean(consistency),
    }


def _trapz_minutes(abs_err: np.ndarray) -> float:
    y = np.asarray(abs_err, dtype=np.float64)
    if np.sum(np.isfinite(y)) < 2:
        finite = y[np.isfinite(y)]
        return float(finite[0]) if len(finite) else float("nan")
    filled = y.copy()
    idx = np.arange(len(filled))
    good = np.isfinite(filled)
    filled[~good] = np.interp(idx[~good], idx[good], filled[good])
    return float(np.trapezoid(filled, dx=float(STEP_MINUTES)))


def _rmse(err: np.ndarray, finite: np.ndarray) -> float | None:
    if not np.any(finite):
        return None
    vals = err[finite]
    return float(np.sqrt(np.mean(vals**2)))


def _end_delta(row: np.ndarray, finite: np.ndarray) -> float | None:
    idx = np.flatnonzero(finite)
    if len(idx) < 2:
        return None
    return float(row[idx[-1]] - row[idx[0]])


def _consistency(pred: np.ndarray, finite: np.ndarray) -> float:
    if int(np.sum(finite)) < 3:
        return float("nan")
    second = np.diff(pred, n=2)
    mask = finite[:-2] & finite[1:-1] & finite[2:]
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs(second[mask])))


def _primary_endpoints(
    y: np.ndarray,
    pred: np.ndarray,
    trajectory: ForecastTrajectory,
    valid_rows: np.ndarray,
) -> dict[str, Any]:
    """30m and 60m endpoint metrics for steps that were predicted."""
    out: dict[str, Any] = {}
    lo = None if trajectory.lo is None else _as_2d(trajectory.lo)
    hi = None if trajectory.hi is None else _as_2d(trajectory.hi)
    for minutes in (30, 60):
        step = minutes // STEP_MINUTES - 1
        if step >= pred.shape[1]:
            out[f"min_{minutes}"] = {"status": "NOT_PROVIDED"}
            continue
        y_col = y[:, step].copy()
        p_col = pred[:, step].copy()
        if lo is None or hi is None:
            lo_col = p_col.copy()
            hi_col = p_col.copy()
        else:
            lo_col = lo[:, step]
            hi_col = hi[:, step]
        y_col[~valid_rows] = np.nan
        metrics = compute_forecast_metrics(
            y_col,
            p_col,
            lo_col,
            hi_col,
            ~valid_rows,
        )
        out[f"min_{minutes}"] = metrics
    return out
