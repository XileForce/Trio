"""Chronological splits, block-bootstrap skill scores, and episode metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class ChronologicalSplits:
    """Disjoint chronological index masks separated by >=30h purge gaps."""

    train_mask: np.ndarray
    cal_mask: np.ndarray
    holdout_mask: np.ndarray
    purge_gap_hours: float


def make_chronological_splits(
    cutoffs_utc: np.ndarray,
    purge_gap_hours: float = 30.0,
    max_lookback_hours: float = 24.0,
    max_horizon_hours: float = 4.0,
    train_frac: float = 0.60,
    cal_frac: float = 0.20,
) -> ChronologicalSplits:
    """Partition sorted cutoffs with strict purge gaps > lookback + horizon."""
    min_req = max_lookback_hours + max_horizon_hours
    if purge_gap_hours <= min_req:
        raise ValueError(
            f"purge_gap_hours ({purge_gap_hours}) must exceed "
            f"max_lookback + max_horizon ({min_req}h)"
        )
    if len(cutoffs_utc) < 10:
        raise ValueError("Not enough cutoffs to split chronologically")

    t0 = int(cutoffs_utc[0])
    t_end = int(cutoffs_utc[-1])
    total_span = t_end - t0
    purge_sec = int(purge_gap_hours * 3600)

    usable = total_span - 2 * purge_sec
    if usable <= 0:
        raise ValueError("Total time span too short for two 30h purge gaps")

    train_end = t0 + int(usable * train_frac)
    cal_start = train_end + purge_sec
    cal_end = cal_start + int(usable * cal_frac)
    hold_start = cal_end + purge_sec

    train_mask = cutoffs_utc <= train_end
    cal_mask = (cutoffs_utc >= cal_start) & (cutoffs_utc <= cal_end)
    holdout_mask = cutoffs_utc >= hold_start
    return ChronologicalSplits(
        train_mask=train_mask,
        cal_mask=cal_mask,
        holdout_mask=holdout_mask,
        purge_gap_hours=purge_gap_hours,
    )


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    abstained: np.ndarray,
) -> dict[str, Any]:
    """Compute point and interval metrics on non-abstained valid rows."""
    n_total = len(y_true)
    valid = (
        (~abstained)
        & (~np.isnan(y_true))
        & (~np.isnan(y_pred))
        & (~np.isnan(lo))
        & (~np.isnan(hi))
    )
    n_eval = int(np.sum(valid))
    abs_rate = round(100.0 * float(np.mean(abstained)), 2) if n_total else 0.0
    if n_eval == 0:
        return {
            "n_total": n_total,
            "n_eval": 0,
            "abstention_pct": abs_rate,
            "status": "INSUFFICIENT_DATA",
        }

    err = y_pred[valid] - y_true[valid]
    ae = np.abs(err)
    covered = (y_true[valid] >= lo[valid]) & (y_true[valid] <= hi[valid])
    width = hi[valid] - lo[valid]

    return {
        "n_total": n_total,
        "n_eval": n_eval,
        "abstention_pct": abs_rate,
        "mae": round(float(np.mean(ae)), 3),
        "rmse": round(float(np.sqrt(np.mean(err * err))), 3),
        "median_ae": round(float(np.median(ae)), 3),
        "bias": round(float(np.mean(err)), 3),
        "p90_ae": round(float(np.quantile(ae, 0.90)), 3),
        "p95_ae": round(float(np.quantile(ae, 0.95)), 3),
        "p99_ae": round(float(np.quantile(ae, 0.99)), 3),
        "max_ae": round(float(np.max(ae)), 3),
        "pi90_coverage_pct": round(100.0 * float(np.mean(covered)), 2),
        "pi90_mean_width": round(float(np.mean(width)), 2),
    }


def paired_skill_bootstrap(
    y_true: np.ndarray,
    pred_model: np.ndarray,
    pred_base: np.ndarray,
    common_mask: np.ndarray,
    block_size: int = 72,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired MAE skill score (1 - MAE_m/MAE_b) with Circular Block CI."""
    valid = (
        common_mask
        & (~np.isnan(y_true))
        & (~np.isnan(pred_model))
        & (~np.isnan(pred_base))
    )
    n = int(np.sum(valid))
    if n < 20:
        return {"n_common": n, "status": "INSUFFICIENT_DATA"}

    ae_m = np.abs(pred_model[valid] - y_true[valid])
    ae_b = np.abs(pred_base[valid] - y_true[valid])
    mae_m = float(np.mean(ae_m))
    mae_b = float(np.mean(ae_b))
    if mae_b <= 1e-9:
        return {"n_common": n, "status": "INSUFFICIENT_DATA"}

    skill = 1.0 - (mae_m / mae_b)
    rng = np.random.default_rng(seed)
    b_size = min(block_size, max(6, n // 6))
    n_blocks = max(1, math.ceil(n / b_size))
    rem = n - (n_blocks - 1) * b_size

    # Exact O(N) circular prefix sums: identical to gathering n wrapped indices
    ext_m = np.concatenate(([0.0], ae_m, ae_m[:b_size]))
    ext_b = np.concatenate(([0.0], ae_b, ae_b[:b_size]))
    cs_m = np.cumsum(ext_m)
    cs_b = np.cumsum(ext_b)

    blk_full_m = cs_m[b_size : n + b_size] - cs_m[:n]
    blk_full_b = cs_b[b_size : n + b_size] - cs_b[:n]
    blk_last_m = cs_m[rem : n + rem] - cs_m[:n]
    blk_last_b = cs_b[rem : n + rem] - cs_b[:n]

    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    if n_blocks > 1:
        sum_m = (
            blk_full_m[starts[:, :-1]].sum(axis=1) + blk_last_m[starts[:, -1]]
        )
        sum_b = (
            blk_full_b[starts[:, :-1]].sum(axis=1) + blk_last_b[starts[:, -1]]
        )
    else:
        sum_m = blk_last_m[starts[:, 0]]
        sum_b = blk_last_b[starts[:, 0]]

    valid_b = sum_b > 1e-9
    skills_arr = 1.0 - (sum_m[valid_b] / sum_b[valid_b])
    ci_lo = float(np.quantile(skills_arr, 0.025)) if len(skills_arr) else skill
    ci_hi = float(np.quantile(skills_arr, 0.975)) if len(skills_arr) else skill
    return {
        "n_common": n,
        "skill_pct": round(100.0 * skill, 2),
        "ci95_lo_pct": round(100.0 * ci_lo, 2),
        "ci95_hi_pct": round(100.0 * ci_hi, 2),
    }


def _cluster_episodes(
    times_utc: np.ndarray, flags: np.ndarray, merge_gap_sec: int = 1800
) -> list[tuple[int, int]]:
    """Cluster consecutive positive flags (merging gaps <= 30m)."""
    pos_idx = np.where(flags > 0.5)[0]
    if len(pos_idx) == 0:
        return []
    episodes: list[tuple[int, int]] = []
    cur_start = int(times_utc[pos_idx[0]])
    cur_end = cur_start
    for idx in pos_idx[1:]:
        t = int(times_utc[idx])
        if t - cur_end <= merge_gap_sec:
            cur_end = t
        else:
            episodes.append((cur_start, cur_end))
            cur_start = t
            cur_end = t
    episodes.append((cur_start, cur_end))
    return episodes


def evaluate_hypo_episodes(
    cutoffs_utc: np.ndarray,
    y_true: np.ndarray,
    probs: np.ndarray,
    bg_now: np.ndarray,
    horizon_min: int,
    threshold: float = 0.30,
) -> dict[str, Any]:
    """Evaluate episode-clustered hypoglycemia detection metrics."""
    valid = ~np.isnan(y_true) & ~np.isnan(probs)
    if int(np.sum(valid)) < 30:
        return {"n_episodes": 0, "status": "INSUFFICIENT_DATA"}

    t_v = cutoffs_utc[valid]
    y_v = y_true[valid].astype(int)
    p_v = probs[valid]
    bg_v = bg_now[valid]

    n_pos = int(np.sum(y_v))
    auroc = (
        round(float(roc_auc_score(y_v, p_v)), 4)
        if 0 < n_pos < len(y_v)
        else float("nan")
    )
    auprc = (
        round(float(average_precision_score(y_v, p_v)), 4)
        if n_pos > 0
        else float("nan")
    )

    true_eps = _cluster_episodes(t_v, y_v)
    alarms = (p_v >= threshold).astype(int)
    alarm_eps = _cluster_episodes(t_v, alarms)

    span_days = max(1.0 / 24.0, (int(t_v[-1]) - int(t_v[0])) / 86400.0)
    h_sec = horizon_min * 60

    detected = 0
    lead_times_min: list[float] = []
    missed_nadirs: list[float] = []

    for ep_st, ep_en in true_eps:
        # An alarm inside [ep_st - h_sec, ep_en] counts as detecting it
        hit_times = [
            int(t_v[k])
            for k in range(len(t_v))
            if alarms[k] == 1 and (ep_st - h_sec) <= t_v[k] <= ep_en
        ]
        if hit_times:
            detected += 1
            lead_times_min.append(max(0.0, (ep_st - hit_times[0]) / 60.0))
        else:
            win = (t_v >= ep_st) & (t_v <= ep_en) & (~np.isnan(bg_v))
            if np.any(win):
                missed_nadirs.append(float(np.min(bg_v[win])))

    fp_events = 0
    for al_st, al_en in alarm_eps:
        matched = any(
            not (al_en < ep_st - h_sec or al_st > ep_en)
            for ep_st, ep_en in true_eps
        )
        if not matched:
            fp_events += 1

    n_ep = len(true_eps)
    sens = round(detected / n_ep, 3) if n_ep > 0 else float("nan")
    prec = (
        round(detected / (detected + fp_events), 3)
        if (detected + fp_events) > 0
        else float("nan")
    )
    status = "INSUFFICIENT_DATA" if n_ep < 5 else "OK"

    return {
        "status": status,
        "n_episodes": n_ep,
        "event_sensitivity": sens,
        "event_precision": prec,
        "auroc": auroc,
        "auprc": auprc,
        "fp_events_per_day": round(fp_events / span_days, 2),
        "median_lead_time_min": (
            round(float(np.median(lead_times_min)), 1)
            if lead_times_min
            else float("nan")
        ),
        "missed_nadir_median_mgdl": (
            round(float(np.median(missed_nadirs)), 1)
            if missed_nadirs
            else float("nan")
        ),
    }


def evaluate_pre_onset_hypo_episodes(
    cutoffs_utc: np.ndarray,
    bg_now: np.ndarray,
    y_lookahead: np.ndarray,
    probs: np.ndarray,
    horizon_min: int,
    threshold: float = 0.20,
    bg_threshold: float = 70.0,
) -> dict[str, Any]:
    """Evaluate pre-onset hypo detection excluding cutoffs already <70."""
    valid_ep = (~np.isnan(bg_now)) & (cutoffs_utc > 0)
    if int(np.sum(valid_ep)) < 30:
        return {"n_episodes": 0, "status": "INSUFFICIENT_DATA"}

    t_all = cutoffs_utc[valid_ep]
    bg_all = bg_now[valid_ep]
    true_eps = _cluster_episodes(t_all, (bg_all < bg_threshold).astype(int))
    n_ep = len(true_eps)

    pre_mask = (
        (~np.isnan(bg_now))
        & (bg_now >= bg_threshold)
        & (~np.isnan(y_lookahead))
        & (~np.isnan(probs))
    )
    if int(np.sum(pre_mask)) < 30:
        return {"n_episodes": n_ep, "status": "INSUFFICIENT_DATA"}

    t_pre = cutoffs_utc[pre_mask]
    y_pre = y_lookahead[pre_mask].astype(int)
    p_pre = probs[pre_mask]

    n_pos = int(np.sum(y_pre))
    auroc = (
        round(float(roc_auc_score(y_pre, p_pre)), 4)
        if 0 < n_pos < len(y_pre)
        else float("nan")
    )
    auprc = (
        round(float(average_precision_score(y_pre, p_pre)), 4)
        if n_pos > 0
        else float("nan")
    )

    alarms = (p_pre >= threshold).astype(int)
    alarm_eps = _cluster_episodes(t_pre, alarms)
    span_days = max(1.0 / 24.0, (int(t_pre[-1]) - int(t_pre[0])) / 86400.0)
    h_sec = horizon_min * 60

    detected = 0
    detected_15m = 0
    lead_times_min: list[float] = []
    missed_nadirs: list[float] = []

    for ep_st, ep_en in true_eps:
        hit_times = [
            int(t_pre[k])
            for k in range(len(t_pre))
            if alarms[k] == 1 and (ep_st - h_sec) <= t_pre[k] < ep_st
        ]
        if hit_times:
            detected += 1
            lead = (ep_st - hit_times[0]) / 60.0
            lead_times_min.append(lead)
            if lead >= 15.0:
                detected_15m += 1
        else:
            win = (t_all >= ep_st) & (t_all <= ep_en)
            if np.any(win):
                missed_nadirs.append(float(np.min(bg_all[win])))

    fp_events = 0
    for al_st, al_en in alarm_eps:
        matched = any(
            not (al_en < ep_st - h_sec or al_st >= ep_st)
            for ep_st, _ in true_eps
        )
        if not matched:
            fp_events += 1

    sens = round(detected / n_ep, 3) if n_ep > 0 else float("nan")
    sens_15m = round(detected_15m / n_ep, 3) if n_ep > 0 else float("nan")
    prec = (
        round(detected / (detected + fp_events), 3)
        if (detected + fp_events) > 0
        else float("nan")
    )
    status = "INSUFFICIENT_DATA" if n_ep < 5 else "OK"

    return {
        "status": status,
        "threshold": round(threshold, 4),
        "n_episodes": n_ep,
        "event_sensitivity": sens,
        "pre_onset_15m_sens": sens_15m,
        "event_precision": prec,
        "auroc": auroc,
        "auprc": auprc,
        "fp_events_per_day": round(fp_events / span_days, 2),
        "median_lead_time_min": (
            round(float(np.median(lead_times_min)), 1)
            if lead_times_min
            else float("nan")
        ),
        "missed_nadir_median_mgdl": (
            round(float(np.median(missed_nadirs)), 1)
            if missed_nadirs
            else float("nan")
        ),
    }


def tune_pre_onset_threshold(
    cutoffs_cal: np.ndarray,
    bg_cal: np.ndarray,
    y_cal: np.ndarray,
    probs_cal: np.ndarray,
    horizon_min: int,
    max_fp_per_day: float = 0.5,
    bg_threshold: float = 70.0,
) -> float:
    """Tune pre-onset alarm threshold strictly on calibration partition."""
    best_thr = 0.30
    best_score = (-1.0, -1.0, -1.0)
    pre_p = probs_cal[~np.isnan(probs_cal) & (bg_cal >= bg_threshold)]
    if len(pre_p) == 0:
        return best_thr
    cands = sorted(
        set(
            [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
            + [float(np.quantile(pre_p, q)) for q in (0.90, 0.95, 0.98, 0.99)]
        )
    )
    for thr in cands:
        res = evaluate_pre_onset_hypo_episodes(
            cutoffs_cal,
            bg_cal,
            y_cal,
            probs_cal,
            horizon_min=horizon_min,
            threshold=thr,
            bg_threshold=bg_threshold,
        )
        fp = res.get("fp_events_per_day", 999.0)
        s15 = res.get("pre_onset_15m_sens", 0.0)
        s_any = res.get("event_sensitivity", 0.0)
        if math.isnan(s15):
            s15 = 0.0
        if math.isnan(s_any):
            s_any = 0.0
        if fp <= max_fp_per_day:
            score = (s15, s_any, -fp)
            if score > best_score:
                best_score = score
                best_thr = float(thr)
    return best_thr


def context_stratified_breakdown(
    x: np.ndarray,
    feature_names: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_base: np.ndarray,
    abstained: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Compute MAE & skill across clinical context strata."""
    idx_map = {n: i for i, n in enumerate(feature_names)}
    n = len(y_true)

    def _col(name: str, default: float = 0.0) -> np.ndarray:
        if name in idx_map:
            return np.nan_to_num(x[:, idx_map[name]], nan=default)
        return np.full(n, default)

    wk_act = _col("workout_active_flag") > 0.5
    ex_30 = _col("exercise_mins_30m")
    kcal_30 = _col("active_kcal_30m")
    hr_30 = _col("hr_mean_30m")
    active_exertion = (
        (ex_30 >= 5.0)
        | (kcal_30 >= 100.0)
        | ((hr_30 >= 105.0) & (kcal_30 >= 50.0))
    )
    mins_wk = _col("mins_since_last_workout_end", 9999.0)
    post_wk = (~wk_act) & (~active_exertion) & (mins_wk <= 180.0)
    overnight = _col("is_overnight_00_06") > 0.5
    rapid_roc = np.abs(_col("bg_roc_15m")) >= 2.0
    meal_3h = _col("carbs_g_3h") > 0.0
    alc_6h = _col("manual_alcohol_6h") > 0.5
    warm = _col("is_post_gap_warmup") > 0.5

    ordinary = (
        (~wk_act)
        & (~active_exertion)
        & (~post_wk)
        & (~overnight)
        & (~meal_3h)
        & (~warm)
    )

    strata = {
        "ordinary": ordinary,
        "active_exertion": active_exertion,
        "active_workout": wk_act,
        "post_workout_recovery_3h": post_wk,
        "overnight_00_06": overnight,
        "rapid_roc_ge_2mgdl_min": rapid_roc,
        "meal_logged_3h": meal_3h,
        "alcohol_logged": alc_6h,
        "near_cgm_gap_warmup": warm,
    }

    valid_base = (
        (~abstained)
        & (~np.isnan(y_true))
        & (~np.isnan(y_pred))
        & (~np.isnan(y_base))
    )
    out: dict[str, dict[str, Any]] = {}
    for name, mask in strata.items():
        m = mask & valid_base
        cnt = int(np.sum(m))
        if cnt < 50:
            out[name] = {
                "n": cnt,
                "status": "INSUFFICIENT_DATA",
                "mae": float("nan"),
                "base_mae": float("nan"),
                "skill_pct": float("nan"),
            }
            continue
        mae = float(np.mean(np.abs(y_pred[m] - y_true[m])))
        b_mae = float(np.mean(np.abs(y_base[m] - y_true[m])))
        skill = 100.0 * (1.0 - mae / b_mae) if b_mae > 1e-9 else 0.0
        out[name] = {
            "n": cnt,
            "status": "OK",
            "mae": round(mae, 3),
            "base_mae": round(b_mae, 3),
            "skill_pct": round(skill, 2),
        }
    return out
