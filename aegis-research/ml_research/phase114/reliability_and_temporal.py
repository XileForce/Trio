"""Horizon-conditioned reliability, calibration quality, and temporal analyses.

All evaluations operate strictly on existing frozen model predictions without
retraining, threshold tuning, or operational alerting.
"""

from __future__ import annotations

from typing import Any

import numpy as np

HORIZON_STEPS: tuple[tuple[str, int], ...] = (
    ("15m", 2),
    ("30m", 5),
    ("60m", 11),
    ("120m", 23),
    ("180m", 35),
    ("240m", 47),
)


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok], y[ok]
    if xv.size < 3 or np.std(xv) < 1e-9 or np.std(yv) < 1e-9:
        return None
    val = float(np.corrcoef(xv, yv)[0, 1])
    return round(val, 4) if np.isfinite(val) else None


def _block_bootstrap_corr_ci(
    x: np.ndarray,
    y: np.ndarray,
    *,
    block_len: int = 72,
    n_boot: int = 200,
    seed: int = 17,
) -> list[float] | None:
    """Dependence-aware moving-block bootstrap 95% CI for correlation."""
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok], y[ok]
    n = xv.size
    if n < max(20, block_len):
        return None
    rng = np.random.default_rng(seed)
    n_blocks = max(1, (n + block_len - 1) // block_len)
    max_start = max(1, n - block_len + 1)
    vals: list[float] = []
    for _ in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate(
            [np.arange(s, min(n, s + block_len)) for s in starts]
        )[:n]
        c = _safe_corr(xv[idx], yv[idx])
        if c is not None:
            vals.append(c)
    if len(vals) < 20:
        return None
    return [
        round(float(np.quantile(vals, 0.025)), 4),
        round(float(np.quantile(vals, 0.975)), 4),
    ]


def _partial_corr_over_two(
    target: np.ndarray, primary: np.ndarray, cov1: np.ndarray, cov2: np.ndarray
) -> float | None:
    """Correlation of target/primary residuals after OLS on (1, cov1, cov2)."""
    ok = (
        np.isfinite(target)
        & np.isfinite(primary)
        & np.isfinite(cov1)
        & np.isfinite(cov2)
    )
    if int(np.sum(ok)) < 10:
        return None
    X = np.column_stack([np.ones(int(np.sum(ok))), cov1[ok], cov2[ok]])
    y_res = target[ok] - X @ np.linalg.lstsq(X, target[ok], rcond=None)[0]
    p_res = primary[ok] - X @ np.linalg.lstsq(X, primary[ok], rcond=None)[0]
    return _safe_corr(p_res, y_res)


def horizon_reliability_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lgbm_pred: np.ndarray,
    lstm_pred: np.ndarray,
    volatility_60m: np.ndarray,
    abs_slope_15m: np.ndarray,
) -> dict[str, Any]:
    """Evaluate disagreement reliability within each individual horizon."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    lg = np.asarray(lgbm_pred, dtype=np.float64)
    ls = np.asarray(lstm_pred, dtype=np.float64)
    vol = np.asarray(volatility_60m, dtype=np.float64)
    trd = np.asarray(abs_slope_15m, dtype=np.float64)

    out: dict[str, Any] = {}
    for label, step in HORIZON_STEPS:
        if step >= yt.shape[1]:
            continue
        m = (
            np.isfinite(yt[:, step])
            & np.isfinite(yp[:, step])
            & np.isfinite(lg[:, step])
            & np.isfinite(ls[:, step])
        )
        n = int(np.sum(m))
        if n < 10:
            out[label] = {"n": n, "status": "INSUFFICIENT_DATA"}
            continue
        abs_err = np.abs(yp[m, step] - yt[m, step])
        dis = np.abs(lg[m, step] - ls[m, step])
        v_sub = vol[m]
        t_sub = trd[m]

        rc: list[dict[str, Any]] = []
        for req_cov in (0.25, 0.5, 0.75, 1.0):
            thresh = float(np.quantile(dis, req_cov))
            keep = dis <= thresh
            n_keep = int(np.sum(keep))
            rc.append(
                {
                    "requested_coverage": req_cov,
                    "actual_coverage": round(n_keep / n, 4),
                    "n_retained": n_keep,
                    "max_disagreement_mgdl": round(thresh, 4),
                    "selective_mae": round(float(np.mean(abs_err[keep])), 4),
                }
            )
        out[label] = {
            "n": n,
            "baseline_mae": round(float(np.mean(abs_err)), 4),
            "disagreement_corr": _safe_corr(dis, abs_err),
            "disagreement_corr_block_ci95": _block_bootstrap_corr_ci(
                dis, abs_err
            ),
            "volatility_corr": _safe_corr(v_sub, abs_err),
            "trend_corr": _safe_corr(t_sub, abs_err),
            "disagreement_partial_corr_over_vol_trend": _partial_corr_over_two(
                abs_err, dis, v_sub, t_sub
            ),
            "risk_coverage": rc,
        }
    return out


def calibration_quality_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    lgbm_pred: np.ndarray,
    lstm_pred: np.ndarray,
    origin_cgm: np.ndarray,
    *,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Measure marginal, simultaneous, and conditional calibration quality."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    lo = np.asarray(low, dtype=np.float64)
    hi = np.asarray(high, dtype=np.float64)
    dis = np.abs(
        np.asarray(lgbm_pred, dtype=np.float64)
        - np.asarray(lstm_pred, dtype=np.float64)
    )
    c0 = np.asarray(origin_cgm, dtype=np.float64).reshape(-1, 1)

    finite_cells = (
        np.isfinite(yt) & np.isfinite(yp) & np.isfinite(lo) & np.isfinite(hi)
    )
    crossed = finite_cells & (hi < lo)
    valid = finite_cells & ~crossed
    n_valid = int(np.sum(valid))
    n_crossed = int(np.sum(crossed))
    if n_valid == 0:
        return {
            "status": "EMPTY_EVALUATION",
            "n_valid_cells": 0,
            "n_crossed_intervals": n_crossed,
            "marginal_coverage": None,
            "marginal_mean_width": None,
            "marginal_interval_score": None,
            "complete_trajectory_coverage": None,
            "n_complete_trajectories": 0,
            "observed_cell_trajectory_coverage": None,
            "n_incomplete_trajectories": 0,
            "n_trajectories": 0,
            "high_disagreement_coverage": None,
            "large_movement_ge50_coverage": None,
            "by_horizon": {},
        }

    inside = valid & (yt >= lo) & (yt <= hi)
    width = hi - lo
    winkler = (
        width
        + (2.0 / alpha) * np.maximum(lo - yt, 0.0)
        + (2.0 / alpha) * np.maximum(yt - hi, 0.0)
    )

    by_h: dict[str, Any] = {}
    for label, step in HORIZON_STEPS:
        if step >= yt.shape[1]:
            continue
        m = valid[:, step]
        if not np.any(m):
            continue
        by_h[label] = {
            "n": int(np.sum(m)),
            "coverage": round(float(np.mean(inside[m, step])), 4),
            "mean_width": round(float(np.mean(width[m, step])), 4),
            "interval_score": round(float(np.mean(winkler[m, step])), 4),
            "bias": round(float(np.mean(yp[m, step] - yt[m, step])), 4),
        }

    row_has_valid = np.any(valid, axis=1)
    complete_rows = np.all(valid, axis=1)
    incomplete_rows = row_has_valid & ~complete_rows
    obs_traj_covered = np.all(np.where(valid, inside, True), axis=1)[
        row_has_valid
    ]
    comp_traj_covered = np.all(inside[complete_rows], axis=1)

    dis_valid = valid & np.isfinite(dis)
    if np.any(dis_valid):
        dis_thresh = float(np.quantile(dis[dis_valid], 0.75))
        high_dis = dis_valid & (dis >= dis_thresh)
    else:
        high_dis = np.zeros_like(valid, dtype=bool)
    large_move = valid & np.isfinite(c0) & (np.abs(yt - c0) >= 50.0)

    return {
        "status": "OK",
        "n_valid_cells": n_valid,
        "n_crossed_intervals": n_crossed,
        "marginal_coverage": round(float(np.mean(inside[valid])), 4),
        "marginal_mean_width": round(float(np.mean(width[valid])), 4),
        "marginal_interval_score": round(float(np.mean(winkler[valid])), 4),
        "complete_trajectory_coverage": (
            round(float(np.mean(comp_traj_covered)), 4)
            if np.any(complete_rows)
            else None
        ),
        "n_complete_trajectories": int(np.sum(complete_rows)),
        "observed_cell_trajectory_coverage": round(
            float(np.mean(obs_traj_covered)), 4
        ),
        "n_incomplete_trajectories": int(np.sum(incomplete_rows)),
        "n_trajectories": int(np.sum(row_has_valid)),
        "simultaneous_trajectory_coverage": (
            round(float(np.mean(comp_traj_covered)), 4)
            if np.any(complete_rows)
            else None
        ),
        "high_disagreement_coverage": (
            round(float(np.mean(inside[high_dis])), 4)
            if np.any(high_dis)
            else None
        ),
        "large_movement_ge50_coverage": (
            round(float(np.mean(inside[large_move])), 4)
            if np.any(large_move)
            else None
        ),
        "by_horizon": by_h,
    }


def circadian_horizon_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    local_hours: np.ndarray,
) -> dict[str, Any]:
    """Circadian performance broken out by horizon."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    hrs = np.asarray(local_hours, dtype=np.float64)
    buckets = {
        "morning": (hrs >= 6.0) & (hrs < 12.0),
        "afternoon": (hrs >= 12.0) & (hrs < 18.0),
        "evening": (hrs >= 18.0) & (hrs < 22.0),
        "overnight": (hrs >= 22.0) | (hrs < 6.0),
    }
    out: dict[str, Any] = {}
    for name, rmask in buckets.items():
        if not np.any(rmask):
            out[name] = {"n_origins": 0}
            continue
        by_h: dict[str, Any] = {}
        for label, step in HORIZON_STEPS:
            if step >= yt.shape[1]:
                continue
            m = rmask & np.isfinite(yt[:, step]) & np.isfinite(yp[:, step])
            if np.any(m):
                eh = yp[m, step] - yt[m, step]
                by_h[label] = {
                    "n": int(np.sum(m)),
                    "mae": round(float(np.mean(np.abs(eh))), 4),
                    "bias": round(float(np.mean(eh)), 4),
                }
        out[name] = {"n_origins": int(np.sum(rmask)), "by_horizon": by_h}
    return out


def event_clustered_turning_points(
    origins_utc: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    slope_15m: np.ndarray,
    origin_cgm: np.ndarray,
    *,
    slope_thresh: float = 0.5,
    reversal_mgdl: float = 10.0,
    min_cluster_gap_sec: int = 3600,
    max_obs_gap_sec: int = 900,
) -> dict[str, Any]:
    """Direction-consistent, contiguous-consolidated 60m reversal evaluation."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape[1] < 12 or yp.shape[1] < 12:
        raise ValueError("Turning-point evaluation requires >= 12 steps (60m).")
    origins = np.asarray(origins_utc, dtype=np.int64)
    sl = np.asarray(slope_15m, dtype=np.float64)
    c0 = np.asarray(origin_cgm, dtype=np.float64)
    step_60 = 11

    order = np.argsort(origins, kind="mergesort")
    origins = origins[order]
    yt = yt[order]
    yp = yp[order]
    sl = sl[order]
    c0 = c0[order]

    true_up = np.zeros(origins.size, dtype=bool)
    true_dn = np.zeros(origins.size, dtype=bool)
    pred_up = np.zeros(origins.size, dtype=bool)
    pred_dn = np.zeros(origins.size, dtype=bool)
    true_obs_valid = np.zeros(origins.size, dtype=bool)
    pred_obs_valid = np.zeros(origins.size, dtype=bool)

    for i in range(origins.size):
        if not (
            np.isfinite(sl[i])
            and np.isfinite(c0[i])
            and np.isfinite(yt[i, step_60])
        ):
            continue
        true_obs_valid[i] = True
        dy_true = yt[i, step_60] - c0[i]
        if sl[i] >= slope_thresh:
            true_dn[i] = dy_true <= -reversal_mgdl
        elif sl[i] <= -slope_thresh:
            true_up[i] = dy_true >= reversal_mgdl

        if np.isfinite(yp[i, step_60]):
            pred_obs_valid[i] = True
            dy_pred = yp[i, step_60] - c0[i]
            if sl[i] >= slope_thresh:
                pred_dn[i] = dy_pred <= -reversal_mgdl
            elif sl[i] <= -slope_thresh:
                pred_up[i] = dy_pred >= reversal_mgdl

    def _cluster(
        pos_mask: np.ndarray, valid_mask: np.ndarray, direction: str
    ) -> list[tuple[int, str]]:
        events: list[tuple[int, str]] = []
        last_pos_t: int | None = None
        last_valid_t: int | None = None
        for idx in range(origins.size):
            if not valid_mask[idx]:
                continue
            t_cur = int(origins[idx])
            obs_gap = (
                last_valid_t is not None
                and (t_cur - last_valid_t) > max_obs_gap_sec
            )
            last_valid_t = t_cur
            if not pos_mask[idx]:
                continue
            if (
                last_pos_t is None
                or obs_gap
                or (t_cur - last_pos_t) >= min_cluster_gap_sec
            ):
                events.append((t_cur, direction))
            last_pos_t = t_cur
        return events

    true_events = sorted(
        _cluster(true_up, true_obs_valid, "up")
        + _cluster(true_dn, true_obs_valid, "down")
    )
    pred_events = sorted(
        _cluster(pred_up, pred_obs_valid, "up")
        + _cluster(pred_dn, pred_obs_valid, "down")
    )

    matched_true: set[int] = set()
    signed_diffs: list[int] = []
    abs_errs: list[int] = []
    for pt, pdir in pred_events:
        best_idx: int | None = None
        best_abs = min_cluster_gap_sec + 1
        for idx, (tt, tdir) in enumerate(true_events):
            if idx in matched_true or tdir != pdir:
                continue
            dt = abs(pt - tt)
            if dt <= min_cluster_gap_sec and dt < best_abs:
                best_abs = dt
                best_idx = idx
        if best_idx is not None:
            matched_true.add(best_idx)
            tt, _ = true_events[best_idx]
            signed_diffs.append(pt - tt)
            abs_errs.append(abs(pt - tt))

    tp = len(matched_true)
    fp = len(pred_events) - tp
    fn = len(true_events) - tp
    return {
        "outcome_defined_retrospective": True,
        "direction_consistent": True,
        "cluster_gap_sec": min_cluster_gap_sec,
        "max_obs_gap_sec": max_obs_gap_sec,
        "true_reversal_events": len(true_events),
        "true_upward_events": sum(1 for _, d in true_events if d == "up"),
        "true_downward_events": sum(1 for _, d in true_events if d == "down"),
        "predicted_reversal_events": len(pred_events),
        "predicted_upward_events": sum(1 for _, d in pred_events if d == "up"),
        "predicted_downward_events": sum(
            1 for _, d in pred_events if d == "down"
        ),
        "matched_events": tp,
        "false_positive_events": fp,
        "missed_events": fn,
        "event_sensitivity": round(tp / len(true_events), 4)
        if true_events
        else None,
        "event_precision": round(tp / len(pred_events), 4)
        if pred_events
        else None,
        "mean_abs_timing_error_sec": (
            round(float(np.mean(abs_errs)), 2) if abs_errs else None
        ),
        "mean_signed_timing_diff_sec": (
            round(float(np.mean(signed_diffs)), 2) if signed_diffs else None
        ),
    }


def directional_reference_comparison(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    origin_cgm: np.ndarray,
    slope_15m: np.ndarray,
    *,
    horizon_step: int = 11,
    min_change_mgdl: float = 5.0,
) -> dict[str, Any]:
    """Compare directional accuracy vs trend continuation & damped linear."""
    yt = np.asarray(y_true, dtype=np.float64)[:, horizon_step]
    yp = np.asarray(y_pred, dtype=np.float64)[:, horizon_step]
    c0 = np.asarray(origin_cgm, dtype=np.float64)
    sl = np.asarray(slope_15m, dtype=np.float64)
    dt_min = (horizon_step + 1) * 5.0

    valid = (
        np.isfinite(yt) & np.isfinite(yp) & np.isfinite(c0) & np.isfinite(sl)
    )
    if not np.any(valid):
        return {"n_valid": 0}
    dy_true = yt[valid] - c0[valid]
    dy_model = yp[valid] - c0[valid]
    dy_trend = sl[valid] * dt_min
    dy_damped = 0.5 * sl[valid] * dt_min

    rising = dy_true >= min_change_mgdl
    falling = dy_true <= -min_change_mgdl
    stable = np.abs(dy_true) < min_change_mgdl
    moved = rising | falling

    def _stats(pred_dy: np.ndarray) -> dict[str, Any]:
        acc_moved = (
            float(np.mean(np.sign(pred_dy[moved]) == np.sign(dy_true[moved])))
            if np.any(moved)
            else None
        )
        acc_rise = (
            float(np.mean(pred_dy[rising] > 0)) if np.any(rising) else None
        )
        acc_fall = (
            float(np.mean(pred_dy[falling] < 0)) if np.any(falling) else None
        )
        acc_stable = (
            float(np.mean(np.abs(pred_dy[stable]) <= 10.0))
            if np.any(stable)
            else None
        )
        bal = (
            round(0.5 * (acc_rise + acc_fall), 4)
            if (acc_rise is not None and acc_fall is not None)
            else None
        )
        return {
            "moved_acc": round(acc_moved, 4) if acc_moved is not None else None,
            "rising_acc": round(acc_rise, 4) if acc_rise is not None else None,
            "falling_acc": round(acc_fall, 4) if acc_fall is not None else None,
            "stable_within_10_acc": (
                round(acc_stable, 4) if acc_stable is not None else None
            ),
            "balanced_rising_falling_acc": bal,
        }

    return {
        "horizon_min": int(dt_min),
        "n_valid": int(np.sum(valid)),
        "n_moved_ge5": int(np.sum(moved)),
        "n_rising": int(np.sum(rising)),
        "n_falling": int(np.sum(falling)),
        "n_stable": int(np.sum(stable)),
        "calibrated_ensemble": _stats(dy_model),
        "trend_continuation": _stats(dy_trend),
        "damped_linear": _stats(dy_damped),
    }
