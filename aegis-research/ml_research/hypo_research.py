"""Hypoglycemia episode matching, onset separation, censoring, and CIs."""

from __future__ import annotations

import bisect
import math
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from ml_research.uncertainty import expected_calibration_error


def _wilson_ci(k: int, n: int, z: float = 1.95996) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (lo, hi) for k/n."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _poisson_rate_ci(
    k: int, exposure_days: float, z: float = 1.95996
) -> tuple[float, float]:
    """Return approximate 95% CI for Poisson rate k / exposure_days."""
    if exposure_days <= 0.0:
        return float("nan"), float("nan")
    if k == 0:
        return 0.0, round(3.0 / exposure_days, 3)
    lo = max(0.0, (math.sqrt(k) - 0.5 * z) ** 2) / exposure_days
    hi = ((math.sqrt(k + 1) + 0.5 * z) ** 2) / exposure_days
    return round(lo, 3), round(hi, 3)


def cluster_clinical_episodes(
    times_utc: np.ndarray,
    is_low: np.ndarray,
    bg_vals: np.ndarray,
    merge_gap_sec: int = 900,
    min_prior_euglycemia_sec: int = 3600,
    max_internal_gap_sec: int = 1800,
) -> list[dict[str, Any]]:
    """Cluster canonical low-BG episodes, separating new vs recurrent & gaps."""
    pos_idx = np.where(is_low > 0.5)[0]
    if len(pos_idx) == 0:
        return []

    raw_eps: list[list[int]] = [[int(pos_idx[0])]]
    for idx in pos_idx[1:]:
        prev_i = raw_eps[-1][-1]
        if int(times_utc[idx]) - int(times_utc[prev_i]) <= merge_gap_sec:
            raw_eps[-1].append(int(idx))
        else:
            raw_eps.append([int(idx)])

    episodes: list[dict[str, Any]] = []
    for k, idxs in enumerate(raw_eps):
        st_idx = idxs[0]
        en_idx = idxs[-1]
        t_st = int(times_utc[st_idx])
        t_en = int(times_utc[en_idx])
        is_recurrent = (
            k > 0
            and (t_st - int(times_utc[raw_eps[k - 1][-1]]))
            < min_prior_euglycemia_sec
        )
        crosses_gap = any(
            int(times_utc[idxs[m]]) - int(times_utc[idxs[m - 1]])
            > max_internal_gap_sec
            for m in range(1, len(idxs))
        )
        valid_bgs = [
            float(bg_vals[j]) for j in idxs if not math.isnan(float(bg_vals[j]))
        ]
        nadir = min(valid_bgs) if valid_bgs else float("nan")
        episodes.append(
            {
                "start_utc": t_st,
                "end_utc": t_en,
                "is_recurrent": is_recurrent,
                "crosses_gap": crosses_gap,
                "nadir_mgdl": nadir,
            }
        )
    return episodes


def _has_pre_onset_gap(
    times_sorted: np.ndarray,
    t_on: int,
    window_sec: int,
    max_gap_sec: int = 1800,
) -> bool:
    """Return True if canonical CGM has a >max_gap_sec gap before t_on."""
    lo = int(bisect.bisect_left(times_sorted, t_on - window_sec))
    hi = int(bisect.bisect_right(times_sorted, t_on))
    if hi - lo < 2:
        return True
    diffs = np.diff(times_sorted[lo:hi])
    return bool(np.any(diffs > max_gap_sec))


def evaluate_hypo_research(
    cutoffs_utc: np.ndarray,
    bg_now: np.ndarray,
    y_lookahead: np.ndarray,
    probs: np.ndarray,
    abstained: np.ndarray,
    horizon_min: int,
    threshold: float = 0.20,
    bg_threshold: float = 70.0,
    canonical_bg: np.ndarray | None = None,
    min_episodes_for_inference: int = 10,
) -> dict[str, Any]:
    """Strict 1-to-1 pre-onset hypo evaluation with canonical separation."""
    canon = bg_now if canonical_bg is None else canonical_bg
    valid_canon = (~np.isnan(canon)) & (cutoffs_utc > 0)
    if int(np.sum(valid_canon)) < 20:
        return {"status": "INSUFFICIENT_DATA_RARE_EVENTS", "n_episodes": 0}

    t_canon = cutoffs_utc[valid_canon]
    bg_canon = canon[valid_canon]
    abs_canon = abstained[valid_canon]
    h_sec = horizon_min * 60
    hold_start = int(t_canon[0])
    hold_end = int(t_canon[-1])

    raw_eps = cluster_clinical_episodes(
        t_canon, (bg_canon < bg_threshold).astype(int), bg_canon
    )
    # Exclude episodes crossing internal gaps, pre-onset gaps, or left-censored
    episodes = [
        ep
        for ep in raw_eps
        if not ep["crosses_gap"]
        and ep["start_utc"] >= hold_start + h_sec
        and not _has_pre_onset_gap(t_canon, ep["start_utc"], h_sec)
    ]
    n_ep = len(episodes)

    pre_mask = (
        (~np.isnan(bg_now))
        & (bg_now >= bg_threshold)
        & (~np.isnan(y_lookahead))
        & (~np.isnan(probs))
        & (~abstained)
    )
    if int(np.sum(pre_mask)) < 20:
        return {"status": "INSUFFICIENT_DATA_RARE_EVENTS", "n_episodes": n_ep}

    t_pre = cutoffs_utc[pre_mask]
    y_pre = y_lookahead[pre_mask].astype(int)
    p_pre = np.clip(probs[pre_mask], 1e-6, 1.0 - 1e-6)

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
    brier = round(float(brier_score_loss(y_pre, p_pre)), 5)
    ll = (
        round(float(log_loss(y_pre, p_pre, labels=[0, 1])), 5)
        if 0 < n_pos < len(y_pre)
        else float("nan")
    )
    ece = round(expected_calibration_error(y_pre, p_pre), 5)

    alarms = (p_pre >= threshold).astype(int)
    # Cluster alarms into discrete alarm episodes (merging <=30m)
    alarm_pos = np.where(alarms == 1)[0]
    alarm_eps: list[tuple[int, int]] = []
    for idx in alarm_pos:
        t_a = int(t_pre[idx])
        if not alarm_eps or t_a - alarm_eps[-1][1] > 1800:
            alarm_eps.append((t_a, t_a))
        else:
            alarm_eps[-1] = (alarm_eps[-1][0], t_a)

    # Observed uncensored pre-onset exposure (each valid pre-onset step <=10m)
    obs_exp_days = max(1.0 / 24.0, (len(t_pre) * 300.0) / 86400.0)

    # Deterministic 1-to-1 chronological matching:
    # each alarm episode matches at most one outcome episode, and vice versa.
    matched_ep_idx: set[int] = set()
    tp_alarms = 0
    fp_alarms = 0
    censored_alarms = 0
    lead_times: list[float] = []
    detected_15m = 0

    for al_st, al_en in alarm_eps:
        best_ep: int | None = None
        for e_idx, ep in enumerate(episodes):
            if e_idx in matched_ep_idx:
                continue
            t_on = ep["start_utc"]
            # Alarm episode overlaps pre-onset window [t_on - h_sec, t_on)
            if not (al_en < t_on - h_sec or al_st >= t_on):
                best_ep = e_idx
                break
        if best_ep is not None:
            matched_ep_idx.add(best_ep)
            tp_alarms += 1
            t_on = episodes[best_ep]["start_utc"]
            # First alarm point inside [t_on - h_sec, t_on)
            first_hit = max(al_st, t_on - h_sec)
            lead = max(0.0, (t_on - first_hit) / 60.0)
            lead_times.append(lead)
            if lead >= 15.0:
                detected_15m += 1
        elif al_st > hold_end - h_sec:
            # Right-censored alarm near holdout end cannot observe full window
            censored_alarms += 1
        else:
            fp_alarms += 1

    detected = len(matched_ep_idx)
    missed_nadirs = [
        float(episodes[i]["nadir_mgdl"])
        for i in range(n_ep)
        if i not in matched_ep_idx
        and not math.isnan(float(episodes[i]["nadir_mgdl"]))
    ]

    abs_pre_pct = round(
        100.0
        * float(
            np.mean(abstained[(~np.isnan(bg_now)) & (bg_now >= bg_threshold)])
        ),
        2,
    )
    low_mask = bg_canon < bg_threshold
    abs_during_pct = (
        round(100.0 * float(np.mean(abs_canon[low_mask])), 2)
        if np.any(low_mask)
        else 0.0
    )

    sens = round(detected / n_ep, 3) if n_ep > 0 else float("nan")
    sens_15m = round(detected_15m / n_ep, 3) if n_ep > 0 else float("nan")
    total_al = tp_alarms + fp_alarms
    prec = round(tp_alarms / total_al, 3) if total_al > 0 else float("nan")
    sens_ci = _wilson_ci(detected, n_ep)
    prec_ci = _wilson_ci(tp_alarms, total_al)
    fp_rate = round(fp_alarms / obs_exp_days, 3)
    fp_ci = _poisson_rate_ci(fp_alarms, obs_exp_days)

    status = (
        "INSUFFICIENT_DATA_RARE_EVENTS"
        if n_ep < min_episodes_for_inference
        else "OK"
    )
    return {
        "status": status,
        "threshold": round(threshold, 4),
        "n_episodes": n_ep,
        "n_new_onset": sum(1 for e in episodes if not e["is_recurrent"]),
        "n_recurrent": sum(1 for e in episodes if e["is_recurrent"]),
        "tp_episodes": tp_alarms,
        "fp_episodes": fp_alarms,
        "right_censored_alarms": censored_alarms,
        "observed_exposure_days": round(obs_exp_days, 2),
        "event_sensitivity": sens,
        "sensitivity_ci95": sens_ci,
        "pre_onset_15m_sens": sens_15m,
        "event_precision": prec,
        "precision_ci95": prec_ci,
        "auroc": auroc,
        "auprc": auprc,
        "brier": brier,
        "log_loss": ll,
        "ece": ece,
        "fp_events_per_day": fp_rate,
        "fp_per_day_ci95": fp_ci,
        "lead_p25_min": round(float(np.quantile(lead_times, 0.25)), 1)
        if lead_times
        else float("nan"),
        "lead_p50_min": round(float(np.median(lead_times)), 1)
        if lead_times
        else float("nan"),
        "lead_p75_min": round(float(np.quantile(lead_times, 0.75)), 1)
        if lead_times
        else float("nan"),
        "missed_nadir_median": round(float(np.median(missed_nadirs)), 1)
        if missed_nadirs
        else float("nan"),
        "abstention_pre_pct": abs_pre_pct,
        "abstention_during_pct": abs_during_pct,
    }


def regression_to_hypo_prob(
    pt: np.ndarray, lo: np.ndarray, hi: np.ndarray, bg_threshold: float = 70.0
) -> np.ndarray:
    """Convert regression (point, q05, q95) to endpoint P(BG(t+H) < thr)."""
    sigma = np.maximum(1.0, (hi - lo) / (2.0 * 1.64485))
    z = (bg_threshold - pt) / sigma
    return np.asarray(
        [0.5 * (1.0 + math.erf(float(zi) / math.sqrt(2.0))) for zi in z],
        dtype=np.float64,
    )
