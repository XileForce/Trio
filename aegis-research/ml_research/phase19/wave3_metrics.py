"""Holdout scores, the feature-intelligence gate, and subgroup errors.

Fit helpers in this module take an explicit row index. They do not
accept the historical holdout as a fitting argument.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.phase16.tier4_metrics import (
    HYPER_MGDL,
    HYPO_MGDL,
    RAPID_DELTA_MGDL,
)
from ml_research.phase18.calibration48 import (
    apply_residual_offsets,
    apply_symmetric_interval,
    apply_trajectory_interval,
    fit_residual_offsets,
    fit_symmetric_pads,
    fit_trajectory_pad,
    horizon_interval_table,
    missing_context_floor,
    simultaneous_coverage,
)
from ml_research.phase18.paired import (
    error_summary,
    paired_mae_improvement,
    row_path_mae,
)
from ml_research.phase19.events import assert_partition_isolated
from ml_research.uncertainty import pinball_loss, winkler_interval_score

HORIZON_MINUTES = (15, 30, 60, 120, 180, 240)
TAIL_P99_MARGIN = 2.0
MISSING_MAE_MARGIN = 1.0
RAPID_MAE_MARGIN = 1.0
TURN_MAGNITUDE = 10.0
DECEL_MIN_DELTA = 15.0
DECEL_RATIO = 0.5
MIN_SUBGROUP = 10


def horizon_table(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, dict[str, Any]]:
    """MAE and RMSE at the prespecified minute marks."""
    out: dict[str, dict[str, Any]] = {}
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    for minute in HORIZON_MINUTES:
        step = int(minute) // 5 - 1
        if step < 0 or step >= truth.shape[1]:
            out[str(minute)] = {"status": "NOT_PROVIDED", "n": 0}
            continue
        scored = error_summary(
            truth[:, step : step + 1], pred[:, step : step + 1]
        )
        scored["status"] = "SCORED" if scored["n"] else "NOT_PROVIDED"
        out[str(minute)] = scored
    return out


def score_path(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Path summary plus horizon MAE/RMSE, slope, turns, and extremes."""
    path = error_summary(y_true, y_pred)
    return {
        "path": path,
        "horizons": horizon_table(y_true, y_pred),
        "slope": slope_error(y_true, y_pred),
        "turning_point": turning_point_error(y_true, y_pred),
        "interval_extrema": interval_extrema(y_true, y_pred),
    }


def slope_error(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """MAE of ordinary-least-squares slopes, in mg/dL per minute."""
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    finite = np.isfinite(truth) & np.isfinite(pred)
    full = np.all(finite, axis=1)
    if int(np.sum(full)) < MIN_SUBGROUP:
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "n": int(np.sum(full)),
            "thresholds_tuned": False,
        }
    minutes = np.arange(truth.shape[1], dtype=np.float64) * 5.0
    minutes = minutes - minutes.mean()
    denom = float(np.dot(minutes, minutes))
    truth_c = truth[full] - truth[full].mean(axis=1, keepdims=True)
    pred_c = pred[full] - pred[full].mean(axis=1, keepdims=True)
    slope_t = (truth_c * minutes).sum(axis=1) / denom
    slope_p = (pred_c * minutes).sum(axis=1) / denom
    err = np.abs(slope_p - slope_t)
    return {
        "status": "SCORED",
        "n": int(np.sum(full)),
        "mae_mgdl_per_min": round(float(np.mean(err)), 4),
        "thresholds_tuned": False,
    }


def turning_point_error(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, Any]:
    """Localization where a sign change of at least 10 mg/dL exists."""
    truth_at, truth_ok = _turn_index(np.asarray(y_true, dtype=np.float64))
    pred_at, pred_ok = _turn_index(np.asarray(y_pred, dtype=np.float64))
    both = truth_ok & pred_ok
    n = int(np.sum(both))
    if n < MIN_SUBGROUP:
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "n": n,
            "n_truth_definable": int(np.sum(truth_ok)),
            "thresholds_tuned": False,
        }
    time_err = np.abs(pred_at[both] - truth_at[both]) * 5.0
    rows = np.flatnonzero(both)
    steps = truth_at[both]
    values_t = y_true[rows, steps]
    values_p = y_pred[rows, steps]
    value_ok = np.isfinite(values_t) & np.isfinite(values_p)
    value_mae = None
    if int(np.sum(value_ok)):
        value_mae = round(
            float(np.mean(np.abs(values_p[value_ok] - values_t[value_ok]))),
            4,
        )
    return {
        "status": "SCORED",
        "n": n,
        "time_error_min": round(float(np.mean(time_err)), 4),
        "value_mae": value_mae,
        "thresholds_tuned": False,
    }


def _turn_index(path: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diff = np.diff(path, axis=1)
    finite = np.isfinite(diff)
    sign = np.sign(np.where(finite, diff, 0.0))
    change = (sign[:, 1:] * sign[:, :-1] < 0) & finite[:, 1:] & finite[:, :-1]
    magnitude = np.minimum(np.abs(diff[:, 1:]), np.abs(diff[:, :-1]))
    magnitude = np.where(change, magnitude, -1.0)
    vertex = np.argmax(magnitude, axis=1) + 1
    ok = np.max(magnitude, axis=1) >= TURN_MAGNITUDE
    return vertex.astype(np.int64), ok


def interval_extrema(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, Any]:
    """Error of the path minimum and maximum. No threshold search."""
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    finite = np.isfinite(truth) & np.isfinite(pred)
    full = np.all(finite, axis=1)
    if int(np.sum(full)) < MIN_SUBGROUP:
        return {"status": "INSUFFICIENT_EVIDENCE", "n": int(np.sum(full))}
    block_t = truth[full]
    block_p = pred[full]
    return {
        "status": "SCORED",
        "n": int(np.sum(full)),
        "min_mae": round(
            float(np.mean(np.abs(block_p.min(axis=1) - block_t.min(axis=1)))),
            4,
        ),
        "max_mae": round(
            float(np.mean(np.abs(block_p.max(axis=1) - block_t.max(axis=1)))),
            4,
        ),
    }


def subgroup_masks(
    y_true: np.ndarray,
    origin_glucose: np.ndarray,
    exercise: np.ndarray,
) -> dict[str, np.ndarray]:
    """Prespecified row masks. Constants are not fit on inspected episodes."""
    truth = np.asarray(y_true, dtype=np.float64)
    origin = np.asarray(origin_glucose, dtype=np.float64)
    early = truth[:, 5]
    mid = truth[:, 11]
    delta_30 = early - origin
    delta_next = mid - early
    first_hour = truth[:, :12]
    finite_hour = np.all(np.isfinite(first_hour), axis=1)
    same_sign = np.sign(delta_30) == np.sign(delta_next)
    decelerating = (
        same_sign
        & np.isfinite(delta_30)
        & np.isfinite(delta_next)
        & (np.abs(delta_30) >= DECEL_MIN_DELTA)
        & (np.abs(delta_next) <= DECEL_RATIO * np.abs(delta_30))
    )
    _vertex, turns = _turn_index(truth)
    return {
        "rapidly_rising": np.isfinite(delta_30) & (delta_30 > RAPID_DELTA_MGDL),
        "rapidly_falling": (
            np.isfinite(delta_30) & (delta_30 < -RAPID_DELTA_MGDL)
        ),
        "trend_deceleration": decelerating,
        "turning_points": turns,
        "sustained_elevations": finite_hour
        & np.all(first_hour > HYPER_MGDL, axis=1),
        "low_glucose_intervals": finite_hour
        & (np.min(first_hour, axis=1) < HYPO_MGDL),
        "exercise_associated": np.asarray(exercise, dtype=bool),
    }


def masked_mae(
    y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray
) -> dict[str, Any]:
    use = np.asarray(mask, dtype=bool)
    n = int(np.sum(use))
    if n < MIN_SUBGROUP:
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "n": n,
            "thresholds_tuned": False,
        }
    scored = error_summary(y_true[use], y_pred[use])
    scored["status"] = "SCORED"
    scored["thresholds_tuned"] = False
    return scored


def residual_correlation(
    y_true: np.ndarray, left: np.ndarray, right: np.ndarray
) -> dict[str, Any]:
    """Pearson correlation of paired residuals at 60 minutes and on the path."""
    return {
        "minute_60": _corr_at(y_true, left, right, 11),
        "path_mean": _corr_path(y_true, left, right),
    }


def _corr_at(
    y_true: np.ndarray, left: np.ndarray, right: np.ndarray, step: int
) -> float | None:
    truth = np.asarray(y_true, dtype=np.float64)[:, step]
    a = np.asarray(left, dtype=np.float64)[:, step] - truth
    b = np.asarray(right, dtype=np.float64)[:, step] - truth
    ok = np.isfinite(a) & np.isfinite(b)
    if int(np.sum(ok)) < MIN_SUBGROUP:
        return None
    return round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 4)


def _corr_path(
    y_true: np.ndarray, left: np.ndarray, right: np.ndarray
) -> float | None:
    a = row_path_mae(y_true, left)
    b = row_path_mae(y_true, right)
    ok = np.isfinite(a) & np.isfinite(b)
    if int(np.sum(ok)) < MIN_SUBGROUP:
        return None
    return round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 4)


def error_overlap(
    y_true: np.ndarray, left: np.ndarray, right: np.ndarray
) -> dict[str, Any]:
    """Share of rows in both models' worst decile of path error."""
    a = row_path_mae(y_true, left)
    b = row_path_mae(y_true, right)
    ok = np.isfinite(a) & np.isfinite(b)
    if int(np.sum(ok)) < MIN_SUBGROUP:
        return {"status": "INSUFFICIENT_EVIDENCE", "n": int(np.sum(ok))}
    cut_a = float(np.quantile(a[ok], 0.90))
    cut_b = float(np.quantile(b[ok], 0.90))
    top_a = ok & (a >= cut_a)
    top_b = ok & (b >= cut_b)
    union = int(np.sum(top_a | top_b))
    shared = int(np.sum(top_a & top_b))
    return {
        "status": "SCORED",
        "n": int(np.sum(ok)),
        "jaccard_worst_decile": round(shared / union, 4) if union else None,
    }


def range_shrinkage(
    truth: np.ndarray,
    ensemble: np.ndarray,
    components: list[np.ndarray],
) -> dict[str, Any]:
    """Whether the blend's predicted range is narrower than its members."""
    ens = _range(ensemble)
    member = np.nanmean(np.stack([_range(item) for item in components]), axis=0)
    actual = _range(truth)
    ok = np.isfinite(ens) & np.isfinite(member) & np.isfinite(actual)
    if int(np.sum(ok)) < MIN_SUBGROUP:
        return {"status": "INSUFFICIENT_EVIDENCE", "n": int(np.sum(ok))}
    ratio = float(np.mean(ens[ok]) / max(float(np.mean(member[ok])), 1e-6))
    return {
        "status": "SCORED",
        "n": int(np.sum(ok)),
        "ensemble_range_mean": round(float(np.mean(ens[ok])), 4),
        "component_range_mean": round(float(np.mean(member[ok])), 4),
        "truth_range_mean": round(float(np.mean(actual[ok])), 4),
        "range_ratio": round(ratio, 4),
        "suppresses_range": bool(ratio < 0.95),
    }


def _range(path: np.ndarray) -> np.ndarray:
    values = np.asarray(path, dtype=np.float64)
    finite = np.isfinite(values)
    hi = np.where(finite, values, -np.inf).max(axis=1)
    lo = np.where(finite, values, np.inf).min(axis=1)
    out = hi - lo
    out[np.sum(finite, axis=1) == 0] = np.nan
    return out


def fit_calibrator(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rows: np.ndarray,
    holdout_rows: np.ndarray,
    *,
    label: str,
    missing_pred: np.ndarray | None = None,
) -> dict[str, Any]:
    """Per-horizon offset, marginal pad, and simultaneous pad.

    ``rows`` is the calibration half. The holdout is accepted only so
    this function can refuse it.
    """
    assert_partition_isolated(rows, holdout_rows, label)
    offsets = fit_residual_offsets(y_true, y_pred, rows)
    shifted = apply_residual_offsets(y_pred, offsets)
    pads = fit_symmetric_pads(y_true, shifted, rows)
    scale = np.maximum(pads, 1e-6)
    trajectory = fit_trajectory_pad(y_true, shifted, rows, scale)
    floor = pads
    if missing_pred is not None:
        missing_shift = apply_residual_offsets(missing_pred, offsets)
        missing_pads = fit_symmetric_pads(y_true, missing_shift, rows)
        floor = missing_context_floor(pads, missing_pads)
    return {
        "label": label,
        "offsets": offsets,
        "pads": pads,
        "trajectory_pad": float(trajectory),
        "floor": floor,
        "holdout_used": False,
        "n_rows": int(np.asarray(rows).size),
    }


def calibration_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    state: dict[str, Any],
    rows: np.ndarray,
) -> dict[str, Any]:
    """Raw versus calibrated point error and interval scores on ``rows``."""
    offsets = np.asarray(state["offsets"], dtype=np.float64)
    floor = np.asarray(state["floor"], dtype=np.float64)
    shifted = apply_residual_offsets(y_pred, offsets)
    low, high = apply_symmetric_interval(shifted, floor)
    scale = np.maximum(np.asarray(state["pads"], dtype=np.float64), 1e-6)
    t_low, t_high = apply_trajectory_interval(
        shifted, scale, float(state["trajectory_pad"])
    )
    raw = error_summary(y_true[rows], y_pred[rows])
    calibrated = error_summary(y_true[rows], shifted[rows])
    marginal = horizon_interval_table(
        y_true, low, high, rows, point=shifted, quantile=0.5
    )
    table = {item["minute"]: item for item in marginal["horizons"]}
    return {
        "raw_path": raw,
        "calibrated_path": calibrated,
        "marginal_30": _interval_brief(table.get(30)),
        "marginal_60": _interval_brief(table.get(60)),
        "simultaneous": simultaneous_coverage(y_true, t_low, t_high, rows),
        "interval_score_60": _winkler(y_true, low, high, rows, 11),
        "pinball_60": _pinball(y_true, shifted, rows, 11),
    }


def _interval_brief(item: dict[str, Any] | None) -> dict[str, Any]:
    if not item:
        return {"status": "NOT_PROVIDED"}
    return {
        "coverage": item.get("coverage"),
        "width": item.get("mean_width"),
        "n": item.get("n"),
        "status": item.get("status"),
    }


def _winkler(
    y_true: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    rows: np.ndarray,
    step: int,
) -> float | None:
    chosen = np.asarray(rows, dtype=np.int64)
    truth = np.asarray(y_true, dtype=np.float64)[chosen, step]
    lo = np.asarray(low, dtype=np.float64)[chosen, step]
    hi = np.asarray(high, dtype=np.float64)[chosen, step]
    ok = np.isfinite(truth) & np.isfinite(lo) & np.isfinite(hi)
    if not np.any(ok):
        return None
    score = winkler_interval_score(truth[ok], lo[ok], hi[ok], 0.1)
    return round(float(score), 4)


def _pinball(
    y_true: np.ndarray,
    pred: np.ndarray,
    rows: np.ndarray,
    step: int,
) -> float | None:
    chosen = np.asarray(rows, dtype=np.int64)
    truth = np.asarray(y_true, dtype=np.float64)[chosen, step]
    point = np.asarray(pred, dtype=np.float64)[chosen, step]
    ok = np.isfinite(truth) & np.isfinite(point)
    if not np.any(ok):
        return None
    return round(float(pinball_loss(truth[ok], point[ok], 0.5)), 4)


def feature_intelligence_gate(
    *,
    baseline_mae: float | None,
    candidate_mae: float | None,
    improvement_low: float | None,
    improvement_high: float | None,
    baseline_p99: float | None,
    candidate_p99: float | None,
    baseline_missing: float | None,
    candidate_missing: float | None,
    baseline_rapid: float | None,
    candidate_rapid: float | None,
) -> dict[str, Any]:
    """Holdout verdict. A development-only gain is not adoption."""
    reasons: list[str] = []
    if baseline_mae is None or candidate_mae is None:
        return {
            "verdict": "INCONCLUSIVE",
            "reasons": ["A path MAE was missing."],
            "adopted": False,
        }
    improved = candidate_mae < baseline_mae
    if not improved:
        reasons.append(
            "Holdout path MAE did not improve on the Phase 1.8 ensemble."
        )
        return {"verdict": "REJECT", "reasons": reasons, "adopted": False}
    ci_clear = (
        improvement_low is not None
        and improvement_high is not None
        and improvement_low > 0.0
    )
    if not ci_clear:
        reasons.append(
            "The 6-hour paired interval does not lie entirely above zero."
        )
    if (
        baseline_p99 is not None
        and candidate_p99 is not None
        and candidate_p99 > baseline_p99 + TAIL_P99_MARGIN
    ):
        reasons.append("The absolute-error p99 worsened by more than 2 mg/dL.")
    if (
        baseline_missing is not None
        and candidate_missing is not None
        and candidate_missing > baseline_missing + MISSING_MAE_MARGIN
    ):
        reasons.append(
            "Missing-context path MAE worsened by more than 1 mg/dL."
        )
    if (
        baseline_rapid is not None
        and candidate_rapid is not None
        and candidate_rapid > baseline_rapid + RAPID_MAE_MARGIN
    ):
        reasons.append("Rapid-change path MAE worsened by more than 1 mg/dL.")
    if reasons:
        return {"verdict": "INCONCLUSIVE", "reasons": reasons, "adopted": False}
    return {
        "verdict": "ADOPT",
        "reasons": [
            "Holdout path, tail, missing context, and rapid change passed."
        ],
        "adopted": True,
    }


def paired_block(
    y_true: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    origins: np.ndarray,
) -> dict[str, Any]:
    """Positive improvement means the candidate has the lower path MAE."""
    report = paired_mae_improvement(
        y_true,
        candidate,
        baseline,
        origins,
        n_boot=400,
        seed=42,
    )
    intervals = report.get("intervals") or {}
    elapsed = intervals.get("elapsed_blocks") or []
    six_hour = next(
        (
            item
            for item in elapsed
            if int(item.get("block_elapsed_seconds", 0)) == 6 * 3600
        ),
        None,
    )
    obs = intervals.get("observation_blocks") or []
    block_48 = next(
        (
            item
            for item in obs
            if int(item.get("block_observations", 0)) == 48
        ),
        None,
    )
    return {
        "improvement_mgdl": report.get("improvement_mgdl"),
        "baseline_mae": report.get("baseline_mae"),
        "model_mae": report.get("model_mae"),
        "n_paired_rows": report.get("n_paired_rows"),
        "elapsed_6h": six_hour,
        "observation_48": block_48,
    }
