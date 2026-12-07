"""Bi-temporal causal feature engineering across 9 modular ablation groups."""

from __future__ import annotations

import bisect
import math
from typing import Any

import numpy as np

from ml_research.availability import resolve_point_in_time_cgm
from ml_research.config import Phase1Config
from ml_research.pkpd import compute_pkpd_features_at_cutoffs

FEATURE_GROUPS: tuple[str, ...] = (
    "cgm_history",
    "pkpd_iob_cob",
    "insulin_raw",
    "meals",
    "activity_hr",
    "sleep",
    "circadian_time",
    "quality_missingness",
    "manual_context",
)

STANDARD_FEATURE_GROUPS: tuple[str, ...] = (
    "cgm_history",
    "insulin_raw",
    "pkpd_estimates",
    "meals",
    "circadian_time",
    "exercise_context",
    "heart_rate",
    "energy_steps",
    "sleep",
    "hrv_rhr",
    "data_quality",
    "manual_context",
)

_STD_TO_LEGACY_GROUP: dict[str, str] = {
    "cgm_history": "cgm_history",
    "pkpd_iob_cob": "pkpd_estimates",
    "insulin_raw": "insulin_raw",
    "meals": "meals",
    "circadian_time": "circadian_time",
    "sleep": "sleep",
    "quality_missingness": "data_quality",
    "manual_context": "manual_context",
}

_ACTIVITY_STD_MAP: dict[str, str] = {
    "hr_latest": "heart_rate",
    "hr_mean_30m": "heart_rate",
    "hr_mean_2h": "heart_rate",
    "active_kcal_30m": "energy_steps",
    "active_kcal_2h": "energy_steps",
    "steps_1h": "energy_steps",
    "steps_3h": "energy_steps",
    "exercise_mins_30m": "exercise_context",
    "workout_active_flag": "exercise_context",
    "workout_elapsed_min": "exercise_context",
    "workout_kcal_so_far": "exercise_context",
    "mins_since_last_workout_end": "exercise_context",
    "hrv_latest_ms": "hrv_rhr",
    "rhr_latest_bpm": "hrv_rhr",
}

_COL_TO_LEGACY_GROUP: dict[str, str] = {
    "bg_now": "cgm_history",
    "cgm_age_sec": "cgm_history",
    "bg_delta_5m": "cgm_history",
    "bg_delta_15m": "cgm_history",
    "bg_roc_5m": "cgm_history",
    "bg_roc_15m": "cgm_history",
    "bg_accel_15m": "cgm_history",
    "bg_mean_30m": "cgm_history",
    "bg_std_30m": "cgm_history",
    "bg_min_60m": "cgm_history",
    "bg_max_60m": "cgm_history",
    "bg_mean_3h": "cgm_history",
    "bg_std_3h": "cgm_history",
    "bg_mean_24h": "cgm_history",
    "bg_std_24h": "cgm_history",
    "iob_u": "pkpd_iob_cob",
    "insulin_activity_u_min": "pkpd_iob_cob",
    "cob_g": "pkpd_iob_cob",
    "carb_activity_g_min": "pkpd_iob_cob",
    "est_bgi_5m": "pkpd_iob_cob",
    "est_bgi_15m": "pkpd_iob_cob",
    "est_bgi_30m": "pkpd_iob_cob",
    "est_bgi_60m": "pkpd_iob_cob",
    "est_pkpd_delta_15m": "pkpd_iob_cob",
    "est_pkpd_delta_30m": "pkpd_iob_cob",
    "est_pkpd_delta_60m": "pkpd_iob_cob",
    "basal_u_30m": "insulin_raw",
    "basal_u_2h": "insulin_raw",
    "basal_u_6h": "insulin_raw",
    "bolus_u_30m": "insulin_raw",
    "bolus_u_2h": "insulin_raw",
    "bolus_u_6h": "insulin_raw",
    "mins_since_last_bolus": "insulin_raw",
    "carbs_g_1h": "meals",
    "carbs_g_3h": "meals",
    "carbs_g_6h": "meals",
    "fat_g_3h": "meals",
    "protein_g_3h": "meals",
    "mins_since_last_carb": "meals",
    "sleep_mins_last_24h": "sleep",
    "hours_since_sleep_end": "sleep",
    "local_hour_sin": "circadian_time",
    "local_hour_cos": "circadian_time",
    "dow_sin": "circadian_time",
    "dow_cos": "circadian_time",
    "is_overnight_00_06": "circadian_time",
    "is_tz_shift_recent_24h": "circadian_time",
    "cgm_count_1h": "quality_missingness",
    "cgm_count_6h": "quality_missingness",
    "is_post_gap_warmup": "quality_missingness",
    "is_anomalous_jump": "quality_missingness",
    "insulin_coverage_code": "quality_missingness",
    "watch_worn_flag": "quality_missingness",
    "sleep_available_flag": "quality_missingness",
    "manual_high_fat_meal_3h": "manual_context",
    "manual_alcohol_6h": "manual_context",
    "manual_illness_24h": "manual_context",
    "manual_unknown_flag": "manual_context",
    **{k: "activity_hr" for k in _ACTIVITY_STD_MAP},
}


def select_feature_columns(
    x_all: np.ndarray,
    names_all: list[str],
    enabled_groups: tuple[str, ...] | None,
) -> tuple[np.ndarray, list[str], dict[str, list[int]]]:
    """Slice a superset feature matrix to enabled legacy/standard groups."""
    groups_set = set(enabled_groups or FEATURE_GROUPS)
    keep_idx: list[int] = []
    out_names: list[str] = []
    grp_map: dict[str, list[int]] = {}
    for i, name in enumerate(names_all):
        grp = _COL_TO_LEGACY_GROUP.get(name, "unknown")
        std_grp = (
            _ACTIVITY_STD_MAP[name]
            if grp == "activity_hr" and name in _ACTIVITY_STD_MAP
            else _STD_TO_LEGACY_GROUP.get(grp, grp)
        )
        if grp in groups_set or std_grp in groups_set:
            new_idx = len(out_names)
            keep_idx.append(i)
            out_names.append(name)
            grp_map.setdefault(grp, []).append(new_idx)
    if not keep_idx:
        return np.empty((x_all.shape[0], 0), dtype=np.float64), [], {}
    return x_all[:, keep_idx], out_names, grp_map


def _visible_cgm_slice(
    cgm_tbl: dict[str, list[Any]], t: int
) -> tuple[list[int], list[float], list[bool], list[bool]]:
    """Return CGM points strictly satisfying event_utc <= t & avail <= t."""
    events = cgm_tbl.get("event_utc", [])
    avails = cgm_tbl.get("available_utc", [])
    vals = cgm_tbl.get("glucose_mgdl", [])
    warmups = cgm_tbl.get("is_post_gap_warmup", [])
    jumps = cgm_tbl.get("is_anomalous_jump", [])

    hi = bisect.bisect_right(events, t)
    lo = bisect.bisect_left(events, t - 86400)
    out_t: list[int] = []
    out_v: list[float] = []
    out_w: list[bool] = []
    out_j: list[bool] = []
    for j in range(lo, hi):
        if avails[j] <= t:
            out_t.append(int(events[j]))
            out_v.append(float(vals[j]))
            out_w.append(bool(warmups[j]))
            out_j.append(bool(jumps[j]))
    return out_t, out_v, out_w, out_j


def _latest_before(
    times: list[int], vals: list[float], target_t: int, tol_sec: int = 180
) -> float:
    pos = bisect.bisect_right(times, target_t)
    best_val = float("nan")
    best_dt = tol_sec + 1
    for cand in (pos - 1, pos):
        if 0 <= cand < len(times):
            dt = abs(times[cand] - target_t)
            if dt < best_dt and times[cand] <= times[-1]:
                best_dt = dt
                best_val = vals[cand]
    return best_val


def _vec_latest_before(
    ev_arr: np.ndarray,
    val_arr: np.ndarray,
    lo_arr: np.ndarray,
    hi_arr: np.ndarray,
    target_t: np.ndarray,
    tol_sec: int,
) -> np.ndarray:
    """Vectorized exact match to _latest_before over [lo, hi) slices."""
    n = len(target_t)
    out = np.full(n, np.nan, dtype=np.float64)
    pos = np.searchsorted(ev_arr, target_t, side="right")
    m_len = len(ev_arr)
    for idx in range(n):
        lo = int(lo_arr[idx])
        hi = int(hi_arr[idx])
        if hi <= lo:
            continue
        p = int(pos[idx])
        t_last = int(ev_arr[hi - 1])
        tgt = int(target_t[idx])
        best_dt = tol_sec + 1
        best_v = float("nan")
        for cand in (p - 1, p):
            if lo <= cand < hi and cand < m_len:
                ev_c = int(ev_arr[cand])
                if ev_c <= t_last:
                    dt = abs(ev_c - tgt)
                    if dt < best_dt:
                        best_dt = dt
                        best_v = float(val_arr[cand])
        out[idx] = best_v
    return out


def _build_cgm_fast_path(
    cutoffs_utc: np.ndarray,
    ev_arr: np.ndarray,
    val_arr: np.ndarray,
    lh_arr: np.ndarray,
    dow_arr: np.ndarray,
    tz_arr: np.ndarray,
    lo_arr: np.ndarray,
    hi_arr: np.ndarray,
    fast_idx: np.ndarray,
    config: Phase1Config,
    cols_out: dict[str, np.ndarray],
) -> None:
    """Populate CGM, circadian, and quality columns for duplicate-free rows."""
    if len(fast_idx) == 0:
        return
    t_f = cutoffs_utc[fast_idx]
    lo_f = lo_arr[fast_idx]
    hi_f = hi_arr[fast_idx]
    non_empty = hi_f > lo_f
    if not np.any(non_empty):
        return

    fi = fast_idx[non_empty]
    tf = t_f[non_empty]
    lf = lo_f[non_empty]
    hf = hi_f[non_empty]

    last_idx = hf - 1
    last_t = ev_arr[last_idx]
    last_v = val_arr[last_idx]
    cols_out["bg_now"][fi] = last_v
    cols_out["cgm_age_sec"][fi] = (tf - last_t).astype(np.float64)

    # Warmup: gap > gap_trig within last warm_steps edges in [lf, hf)
    gap_trig = float(config.abstention.post_gap_trigger_sec)
    warm_steps = config.abstention.post_gap_warmup_steps
    gap_edge = np.zeros(len(ev_arr), dtype=np.int32)
    if len(ev_arr) > 1:
        gap_edge[1:] = (
            (ev_arr[1:] - ev_arr[:-1]).astype(np.float64) > gap_trig
        ).astype(np.int32)
    cs_gap = np.concatenate(([0], np.cumsum(gap_edge)))
    edge_start = np.maximum(lf + 1, hf - warm_steps)
    edge_start = np.minimum(edge_start, hf)
    cols_out["is_post_gap_warmup"][fi] = (
        (cs_gap[hf] - cs_gap[edge_start]) > 0
    ).astype(np.float64)

    # Anomalous jump
    has_2 = (hf - lf) >= 2
    j_idx = fi[has_2]
    if len(j_idx):
        h2 = hf[has_2]
        dt_m = (ev_arr[h2 - 1] - ev_arr[h2 - 2]) / 60.0
        ok_dt = (dt_m > 0.0) & (dt_m <= 15.0)
        dv = np.abs(val_arr[h2 - 1] - val_arr[h2 - 2])
        jmp = np.zeros(len(j_idx), dtype=np.float64)
        jmp[ok_dt] = (dv[ok_dt] / dt_m[ok_dt] > 5.0).astype(np.float64)
        cols_out["is_anomalous_jump"][fi[~has_2]] = 0.0
        cols_out["is_anomalous_jump"][j_idx] = jmp
    else:
        cols_out["is_anomalous_jump"][fi] = 0.0

    # Deltas & RoC
    v5 = _vec_latest_before(ev_arr, val_arr, lf, hf, tf - 300, 180)
    v15 = _vec_latest_before(ev_arr, val_arr, lf, hf, tf - 900, 240)
    v30 = _vec_latest_before(ev_arr, val_arr, lf, hf, tf - 1800, 300)

    ok5 = ~np.isnan(v5)
    cols_out["bg_delta_5m"][fi[ok5]] = last_v[ok5] - v5[ok5]
    cols_out["bg_roc_5m"][fi[ok5]] = (last_v[ok5] - v5[ok5]) / 5.0

    ok15 = ~np.isnan(v15)
    cols_out["bg_delta_15m"][fi[ok15]] = last_v[ok15] - v15[ok15]
    cols_out["bg_roc_15m"][fi[ok15]] = (last_v[ok15] - v15[ok15]) / 15.0
    ok30 = ok15 & (~np.isnan(v30))
    cols_out["bg_accel_15m"][fi[ok30]] = (last_v[ok30] - v15[ok30]) - (
        v15[ok30] - v30[ok30]
    )

    # Prefix sums (shifted by 150 for numerical stability) for mean/std
    v_shift = val_arr - 150.0
    cs1 = np.concatenate(([0.0], np.cumsum(v_shift)))
    cs2 = np.concatenate(([0.0], np.cumsum(v_shift * v_shift)))

    p30 = np.maximum(lf, np.searchsorted(ev_arr, tf - 1800, side="left"))
    p60 = np.maximum(lf, np.searchsorted(ev_arr, tf - 3600, side="left"))
    p3h = np.maximum(lf, np.searchsorted(ev_arr, tf - 10800, side="left"))
    p6h = np.maximum(lf, np.searchsorted(ev_arr, tf - 21600, side="left"))

    cols_out["cgm_count_1h"][fi] = (hf - p60).astype(np.float64)
    cols_out["cgm_count_6h"][fi] = (hf - p6h).astype(np.float64)

    for start_arr, m_col, s_col in (
        (p30, "bg_mean_30m", "bg_std_30m"),
        (p3h, "bg_mean_3h", "bg_std_3h"),
        (lf, "bg_mean_24h", "bg_std_24h"),
    ):
        cnt = hf - start_arr
        ok = cnt >= 1
        if np.any(ok):
            s = start_arr[ok]
            e = hf[ok]
            c_f = cnt[ok].astype(np.float64)
            mean_s = (cs1[e] - cs1[s]) / c_f
            var_s = np.maximum(0.0, (cs2[e] - cs2[s]) / c_f - mean_s * mean_s)
            cols_out[m_col][fi[ok]] = np.round(mean_s + 150.0, 9)
            cols_out[s_col][fi[ok]] = np.round(np.sqrt(var_s), 9)

    # 60m min/max
    for k in range(len(fi)):
        s60 = int(p60[k])
        e60 = int(hf[k])
        if e60 > s60:
            sl = val_arr[s60:e60]
            cols_out["bg_min_60m"][fi[k]] = float(np.min(sl))
            cols_out["bg_max_60m"][fi[k]] = float(np.max(sl))

    # Circadian time
    lh = lh_arr[last_idx] + (tf - last_t) / 3600.0
    lh_mod = np.mod(lh, 24.0)
    dow_v = dow_arr[last_idx].astype(np.float64)
    cols_out["local_hour_sin"][fi] = np.sin(2.0 * np.pi * lh_mod / 24.0)
    cols_out["local_hour_cos"][fi] = np.cos(2.0 * np.pi * lh_mod / 24.0)
    cols_out["dow_sin"][fi] = np.sin(2.0 * np.pi * dow_v / 7.0)
    cols_out["dow_cos"][fi] = np.cos(2.0 * np.pi * dow_v / 7.0)
    cols_out["is_overnight_00_06"][fi] = (
        (lh_mod >= 0.0) & (lh_mod < 6.0)
    ).astype(np.float64)
    cs_tz = np.concatenate(([0], np.cumsum(tz_arr.astype(np.int32))))
    cols_out["is_tz_shift_recent_24h"][fi] = (
        (cs_tz[hf] - cs_tz[lf]) > 0
    ).astype(np.float64)


def _fill_wearable_monotonic_hr(
    cutoffs_utc: np.ndarray,
    hr_data: tuple[list[int], list[int], list[int], list[float], list[str]],
    cols: dict[str, np.ndarray],
) -> bool:
    """Vectorized exact HR features when availability is monotonic."""
    st = np.asarray(hr_data[0], dtype=np.int64)
    av = np.asarray(hr_data[2], dtype=np.int64)
    v = np.asarray(hr_data[3], dtype=np.float64)
    if len(st) == 0 or not bool(np.all(av >= 0)):
        return False
    if not (
        bool(np.all(av[1:] >= av[:-1])) and bool(np.all(st[1:] >= st[:-1]))
    ):
        return False
    hi = np.minimum(
        np.searchsorted(st, cutoffs_utc, side="right"),
        np.searchsorted(av, cutoffs_utc, side="right"),
    )
    lo_2h = np.searchsorted(st, cutoffs_utc - 7200, side="left")
    lo_30 = np.searchsorted(st, cutoffs_utc - 1800, side="left")
    cs = np.concatenate(([0.0], np.cumsum(v)))
    has_2h = hi > lo_2h
    cols["hr_latest"][has_2h] = v[hi[has_2h] - 1]
    cols["hr_mean_2h"][has_2h] = np.round(
        (cs[hi[has_2h]] - cs[lo_2h[has_2h]]) / (hi[has_2h] - lo_2h[has_2h]), 9
    )
    cols["watch_worn_flag"][has_2h] = 1.0
    has_30 = hi > lo_30
    cols["hr_mean_30m"][has_30] = np.round(
        (cs[hi[has_30]] - cs[lo_30[has_30]]) / (hi[has_30] - lo_30[has_30]), 9
    )
    return True


def _fill_latest_wearable_monotonic(
    cutoffs_utc: np.ndarray,
    w_data: tuple[list[int], list[int], list[int], list[float], list[str]],
    out_arr: np.ndarray,
    lookback_count: int,
) -> bool:
    """Vectorized exact latest-before-cutoff for monotonic HRV/RHR."""
    st = np.asarray(w_data[0], dtype=np.int64)
    av = np.asarray(w_data[2], dtype=np.int64)
    v = np.asarray(w_data[3], dtype=np.float64)
    if len(st) == 0 or not bool(np.all(av >= 0)):
        return False
    if not (
        bool(np.all(av[1:] >= av[:-1])) and bool(np.all(st[1:] >= st[:-1]))
    ):
        return False
    hi_st = np.searchsorted(st, cutoffs_utc, side="right")
    hi_av = np.searchsorted(av, cutoffs_utc, side="right")
    idx = np.minimum(hi_st, hi_av) - 1
    ok = (idx >= 0) & (idx >= hi_st - lookback_count)
    out_arr[ok] = v[idx[ok]]
    return True


def build_feature_matrix(
    tables: dict[str, dict[str, list[Any]]],
    cutoffs_utc: np.ndarray,
    config: Phase1Config,
    baseline_basal_u_hr: float = 0.80,
    isf: float = 50.0,
    csf: float = 4.0,
    enabled_groups: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, list[str], dict[str, list[int]]]:
    """Build strictly causal bi-temporal feature matrix X at cutoffs_utc."""
    groups_set = set(enabled_groups or FEATURE_GROUPS)
    n = len(cutoffs_utc)

    cgm_raw_tbl = tables.get("cgm_raw")
    cgm_tbl = tables["cgm"]
    ins_tbl = tables["insulin"]
    meals_tbl = tables["meals"]
    manual_tbl = tables["manual_context"]
    wear_tbl = tables["wearables"]
    work_tbl = tables["workouts"]

    # Pre-compute PK/PD state & forward delta projections
    pkpd = compute_pkpd_features_at_cutoffs(
        cutoffs_utc,
        ins_tbl,
        meals_tbl,
        config,
        baseline_basal_u_hr=baseline_basal_u_hr,
        isf=isf,
        csf=csf,
        horizons_min=(5, 15, 30, 60),
    )

    # Pre-index CGM timestamps for fast lookup
    use_pit_raw = (
        cgm_raw_tbl is not None and len(cgm_raw_tbl.get("event_utc", [])) > 0
    )
    cgm_raw_avails = cgm_raw_tbl.get("available_utc", []) if cgm_raw_tbl else []
    cgm_events = cgm_tbl.get("event_utc", [])
    cgm_avails = cgm_tbl.get("available_utc", [])
    cgm_vals = cgm_tbl.get("glucose_mgdl", [])
    cgm_lh = cgm_tbl.get("local_hour", [])
    cgm_dow = cgm_tbl.get("day_of_week", [])
    cgm_tz = cgm_tbl.get("is_tz_shift", [])

    # Pre-index wearables by type
    wear_by_type: dict[
        str, tuple[list[int], list[int], list[int], list[float], list[str]]
    ] = {}
    for rt, st, en, av, val, cat in zip(
        wear_tbl.get("record_type", []),
        wear_tbl.get("start_utc", []),
        wear_tbl.get("end_utc", []),
        wear_tbl.get("available_utc", []),
        wear_tbl.get("value", []),
        wear_tbl.get("category", []),
    ):
        bucket = wear_by_type.setdefault(rt, ([], [], [], [], []))
        bucket[0].append(int(st))
        bucket[1].append(int(en))
        bucket[2].append(int(av))
        bucket[3].append(float(val))
        bucket[4].append(str(cat))

    ins_starts = ins_tbl.get("start_utc", [])
    ins_ends = ins_tbl.get("end_utc", [])
    ins_avails = ins_tbl.get("available_utc", [])
    ins_units = ins_tbl.get("units", [])
    ins_reasons = ins_tbl.get("delivery_reason", [])

    meal_ev = meals_tbl.get("event_utc", [])
    meal_av = meals_tbl.get("available_utc", [])
    meal_nt = meals_tbl.get("nutrient_type", [])
    meal_gr = meals_tbl.get("grams", [])

    man_ev = manual_tbl.get("event_utc", [])
    man_av = manual_tbl.get("available_utc", [])
    man_tag = manual_tbl.get("tag", [])
    man_val = manual_tbl.get("value", [])

    wk_st = work_tbl.get("start_utc", [])
    wk_en = work_tbl.get("end_utc", [])
    wk_av = work_tbl.get("available_utc", [])
    wk_kcal = work_tbl.get("total_kcal", [])

    cols: dict[str, np.ndarray] = {}
    col_groups: dict[str, str] = {}

    def _reg(name: str, group: str, fill: float = float("nan")) -> np.ndarray:
        arr = np.full(n, fill, dtype=np.float64)
        cols[name] = arr
        col_groups[name] = group
        return arr

    # 1. cgm_history
    bg_now = _reg("bg_now", "cgm_history")
    cgm_age_sec = _reg("cgm_age_sec", "cgm_history")
    bg_delta_5m = _reg("bg_delta_5m", "cgm_history")
    bg_delta_15m = _reg("bg_delta_15m", "cgm_history")
    bg_roc_5m = _reg("bg_roc_5m", "cgm_history")
    bg_roc_15m = _reg("bg_roc_15m", "cgm_history")
    bg_accel_15m = _reg("bg_accel_15m", "cgm_history")
    bg_mean_30m = _reg("bg_mean_30m", "cgm_history")
    bg_std_30m = _reg("bg_std_30m", "cgm_history")
    bg_min_60m = _reg("bg_min_60m", "cgm_history")
    bg_max_60m = _reg("bg_max_60m", "cgm_history")
    bg_mean_3h = _reg("bg_mean_3h", "cgm_history")
    bg_std_3h = _reg("bg_std_3h", "cgm_history")
    bg_mean_24h = _reg("bg_mean_24h", "cgm_history")
    bg_std_24h = _reg("bg_std_24h", "cgm_history")

    # 2. pkpd_iob_cob
    for k in (
        "iob_u",
        "insulin_activity_u_min",
        "cob_g",
        "carb_activity_g_min",
        "est_bgi_5m",
        "est_bgi_15m",
        "est_bgi_30m",
        "est_bgi_60m",
        "est_pkpd_delta_15m",
        "est_pkpd_delta_30m",
        "est_pkpd_delta_60m",
    ):
        cols[k] = pkpd[k]
        col_groups[k] = "pkpd_iob_cob"

    # 3. insulin_raw
    basal_u_30m = _reg("basal_u_30m", "insulin_raw")
    basal_u_2h = _reg("basal_u_2h", "insulin_raw")
    basal_u_6h = _reg("basal_u_6h", "insulin_raw")
    bolus_u_30m = _reg("bolus_u_30m", "insulin_raw")
    bolus_u_2h = _reg("bolus_u_2h", "insulin_raw")
    bolus_u_6h = _reg("bolus_u_6h", "insulin_raw")
    mins_since_bolus = _reg("mins_since_last_bolus", "insulin_raw")

    # 4. meals
    carbs_1h = _reg("carbs_g_1h", "meals", 0.0)
    carbs_3h = _reg("carbs_g_3h", "meals", 0.0)
    carbs_6h = _reg("carbs_g_6h", "meals", 0.0)
    fat_3h = _reg("fat_g_3h", "meals", 0.0)
    protein_3h = _reg("protein_g_3h", "meals", 0.0)
    mins_since_carb = _reg("mins_since_last_carb", "meals", 999.0)

    # 5. activity_hr
    hr_latest = _reg("hr_latest", "activity_hr")
    hr_mean_30m = _reg("hr_mean_30m", "activity_hr")
    hr_mean_2h = _reg("hr_mean_2h", "activity_hr")
    kcal_30m = _reg("active_kcal_30m", "activity_hr")
    kcal_2h = _reg("active_kcal_2h", "activity_hr")
    steps_1h = _reg("steps_1h", "activity_hr")
    steps_3h = _reg("steps_3h", "activity_hr")
    wk_active = _reg("workout_active_flag", "activity_hr", 0.0)
    wk_elapsed = _reg("workout_elapsed_min", "activity_hr", 0.0)
    wk_kcal_now = _reg("workout_kcal_so_far", "activity_hr", 0.0)
    mins_since_wk = _reg("mins_since_last_workout_end", "activity_hr", 9999.0)
    hrv_latest = _reg("hrv_latest_ms", "activity_hr")
    rhr_latest = _reg("rhr_latest_bpm", "activity_hr")
    ex_mins_30m = _reg("exercise_mins_30m", "activity_hr")

    # 6. sleep
    sleep_24h = _reg("sleep_mins_last_24h", "sleep")
    hrs_since_sleep = _reg("hours_since_sleep_end", "sleep")

    # 7. circadian_time
    lh_sin = _reg("local_hour_sin", "circadian_time")
    lh_cos = _reg("local_hour_cos", "circadian_time")
    dow_sin = _reg("dow_sin", "circadian_time")
    dow_cos = _reg("dow_cos", "circadian_time")
    is_overnight = _reg("is_overnight_00_06", "circadian_time", 0.0)
    is_tz_24h = _reg("is_tz_shift_recent_24h", "circadian_time", 0.0)

    # 8. quality_missingness
    cgm_cnt_1h = _reg("cgm_count_1h", "quality_missingness", 0.0)
    cgm_cnt_6h = _reg("cgm_count_6h", "quality_missingness", 0.0)
    is_warmup = _reg("is_post_gap_warmup", "quality_missingness", 0.0)
    is_jump = _reg("is_anomalous_jump", "quality_missingness", 0.0)
    cols["insulin_coverage_code"] = pkpd["insulin_coverage_code"]
    col_groups["insulin_coverage_code"] = "quality_missingness"
    watch_worn = _reg("watch_worn_flag", "quality_missingness", 0.0)
    sleep_avail = _reg("sleep_available_flag", "quality_missingness", 0.0)

    # 9. manual_context
    man_fat = _reg("manual_high_fat_meal_3h", "manual_context")
    man_alc = _reg("manual_alcohol_6h", "manual_context")
    man_ill = _reg("manual_illness_24h", "manual_context")
    man_unk = _reg("manual_unknown_flag", "manual_context", 1.0)

    hr_data = wear_by_type.get("HKQuantityTypeIdentifierHeartRate")
    ae_data = wear_by_type.get("HKQuantityTypeIdentifierActiveEnergyBurned")
    st_data = wear_by_type.get("HKQuantityTypeIdentifierStepCount")
    hrv_data = wear_by_type.get(
        "HKQuantityTypeIdentifierHeartRateVariabilitySDNN"
    )
    rhr_data = wear_by_type.get("HKQuantityTypeIdentifierRestingHeartRate")
    ex_data = wear_by_type.get("HKQuantityTypeIdentifierAppleExerciseTime")
    sl_data = wear_by_type.get("HKCategoryTypeIdentifierSleepAnalysis")

    # Vectorized CGM fast-path when monotonic & duplicate-free in [lo, hi)
    raw_src = cgm_raw_tbl if use_pit_raw else cgm_tbl
    ev_arr = np.asarray(raw_src.get("event_utc", []), dtype=np.int64)
    av_arr = np.asarray(raw_src.get("available_utc", []), dtype=np.int64)
    val_arr = np.asarray(raw_src.get("glucose_mgdl", []), dtype=np.float64)
    lh_arr = np.asarray(raw_src.get("local_hour", []), dtype=np.float64)
    dow_arr = np.asarray(raw_src.get("day_of_week", []), dtype=np.int64)
    tz_arr = np.asarray(raw_src.get("is_tz_shift", []), dtype=bool)
    is_mono_cgm = (
        len(ev_arr) > 0
        and bool(np.all(av_arr >= 0))
        and bool(np.all(av_arr[1:] >= av_arr[:-1]))
        and bool(np.all(ev_arr[1:] >= ev_arr[:-1]))
    )
    if is_mono_cgm and n > 0:
        hi_arr = np.minimum(
            np.searchsorted(ev_arr, cutoffs_utc, side="right"),
            np.searchsorted(av_arr, cutoffs_utc, side="right"),
        )
        lo_arr = np.searchsorted(ev_arr, cutoffs_utc - 86400, side="left")
        if use_pit_raw:
            has_dup = np.zeros(len(ev_arr), dtype=np.int32)
            if len(ev_arr) > 1:
                has_dup[1:] = (ev_arr[1:] - ev_arr[:-1] <= 150).astype(np.int32)
            cs_dup = np.concatenate(([0], np.cumsum(has_dup)))
            lo_edge = np.minimum(lo_arr + 1, hi_arr)
            is_fast = (hi_arr <= lo_arr + 1) | (
                (cs_dup[hi_arr] - cs_dup[lo_edge]) == 0
            )
        else:
            is_fast = np.ones(n, dtype=bool)
        fast_idx = np.where(is_fast)[0]
        slow_idx = np.where(~is_fast)[0]
        _build_cgm_fast_path(
            cutoffs_utc,
            ev_arr,
            val_arr,
            lh_arr,
            dow_arr,
            tz_arr,
            lo_arr,
            hi_arr,
            fast_idx,
            config,
            cols,
        )
    else:
        slow_idx = np.arange(n, dtype=np.int64)

    for i in slow_idx:
        t = int(cutoffs_utc[i])

        # --- CGM History & Quality (point-in-time resolved) ---
        vis_t: list[int] = []
        vis_v: list[float] = []
        last_lh = 0.0
        last_dow = 0
        tz_recent = False

        if use_pit_raw and cgm_raw_tbl is not None:
            vis_t, vis_v, _, v_lh, v_dow, v_tz = resolve_point_in_time_cgm(
                cgm_raw_tbl, cgm_raw_avails, t, window_sec=86400
            )
            if vis_t:
                last_lh = float(v_lh[-1])
                last_dow = int(v_dow[-1])
                tz_recent = any(v_tz)
        else:
            hi_c = bisect.bisect_right(cgm_events, t)
            lo_c = bisect.bisect_left(cgm_events, t - 86400)
            for j in range(lo_c, hi_c):
                av = int(cgm_avails[j])
                if 0 <= av <= t:
                    vis_t.append(int(cgm_events[j]))
                    vis_v.append(float(cgm_vals[j]))
                    last_lh = float(cgm_lh[j])
                    last_dow = int(cgm_dow[j])
                    if cgm_tz[j]:
                        tz_recent = True

        if vis_t:
            last_t = vis_t[-1]
            last_v = vis_v[-1]
            bg_now[i] = last_v
            cgm_age_sec[i] = float(t - last_t)

            # Causal warmup and anomalous jump strictly from visible slice
            gap_trig = float(config.abstention.post_gap_trigger_sec)
            warm_steps = config.abstention.post_gap_warmup_steps
            k_start = max(1, len(vis_t) - warm_steps)
            is_warmup[i] = (
                1.0
                if any(
                    float(vis_t[k] - vis_t[k - 1]) > gap_trig
                    for k in range(k_start, len(vis_t))
                )
                else 0.0
            )

            if len(vis_t) >= 2:
                dt_m = (vis_t[-1] - vis_t[-2]) / 60.0
                if 0.0 < dt_m <= 15.0:
                    is_jump[i] = (
                        1.0 if abs(vis_v[-1] - vis_v[-2]) / dt_m > 5.0 else 0.0
                    )

            v_5 = _latest_before(vis_t, vis_v, t - 300, tol_sec=180)
            v_15 = _latest_before(vis_t, vis_v, t - 900, tol_sec=240)
            v_30 = _latest_before(vis_t, vis_v, t - 1800, tol_sec=300)
            if not math.isnan(v_5):
                bg_delta_5m[i] = last_v - v_5
                bg_roc_5m[i] = (last_v - v_5) / 5.0
            if not math.isnan(v_15):
                bg_delta_15m[i] = last_v - v_15
                bg_roc_15m[i] = (last_v - v_15) / 15.0
                if not math.isnan(v_30):
                    bg_accel_15m[i] = (last_v - v_15) - (v_15 - v_30)

            p_30 = bisect.bisect_left(vis_t, t - 1800)
            p_60 = bisect.bisect_left(vis_t, t - 3600)
            p_3h = bisect.bisect_left(vis_t, t - 10800)
            p_6h = bisect.bisect_left(vis_t, t - 21600)

            cgm_cnt_1h[i] = float(len(vis_t) - p_60)
            cgm_cnt_6h[i] = float(len(vis_t) - p_6h)

            if len(vis_v) - p_30 >= 1:
                arr30 = np.asarray(vis_v[p_30:], dtype=np.float64)
                bg_mean_30m[i] = round(float(np.mean(arr30)), 9)
                bg_std_30m[i] = round(float(np.std(arr30)), 9)
            if len(vis_v) - p_60 >= 1:
                arr60 = np.asarray(vis_v[p_60:], dtype=np.float64)
                bg_min_60m[i] = float(np.min(arr60))
                bg_max_60m[i] = float(np.max(arr60))
            if len(vis_v) - p_3h >= 1:
                arr3h = np.asarray(vis_v[p_3h:], dtype=np.float64)
                bg_mean_3h[i] = round(float(np.mean(arr3h)), 9)
                bg_std_3h[i] = round(float(np.std(arr3h)), 9)
            arr24 = np.asarray(vis_v, dtype=np.float64)
            bg_mean_24h[i] = round(float(np.mean(arr24)), 9)
            bg_std_24h[i] = round(float(np.std(arr24)), 9)

            lh = last_lh + (t - last_t) / 3600.0
            lh_mod = lh % 24.0
            dow_val = last_dow
            lh_sin[i] = math.sin(2.0 * math.pi * lh_mod / 24.0)
            lh_cos[i] = math.cos(2.0 * math.pi * lh_mod / 24.0)
            dow_sin[i] = math.sin(2.0 * math.pi * dow_val / 7.0)
            dow_cos[i] = math.cos(2.0 * math.pi * dow_val / 7.0)
            is_overnight[i] = 1.0 if 0.0 <= lh_mod < 6.0 else 0.0
            is_tz_24h[i] = 1.0 if tz_recent else 0.0

    # Vectorized fast paths for monotonic HR, HRV, RHR
    hr_done = (
        _fill_wearable_monotonic_hr(cutoffs_utc, hr_data, cols)
        if hr_data is not None and n > 0
        else True
    )
    hrv_done = (
        _fill_latest_wearable_monotonic(cutoffs_utc, hrv_data, hrv_latest, 40)
        if hrv_data is not None and n > 0
        else True
    )
    rhr_done = (
        _fill_latest_wearable_monotonic(cutoffs_utc, rhr_data, rhr_latest, 20)
        if rhr_data is not None and n > 0
        else True
    )
    has_ins = len(ins_starts) > 0
    has_meals = len(meal_ev) > 0
    has_wk = len(wk_st) > 0
    has_man = len(man_ev) > 0

    for i in range(n):
        t = int(cutoffs_utc[i])

        # --- Raw Insulin (only when insulin_coverage_code > 0) ---
        if has_ins and pkpd["insulin_coverage_code"][i] > 0.0:
            hi_i = bisect.bisect_right(ins_starts, t)
            lo_i = bisect.bisect_left(ins_starts, t - 21600 - 1800)
            b_30 = b_2h = b_6h = 0.0
            bo_30 = bo_2h = bo_6h = 0.0
            last_bolus_t: int | None = None
            for j in range(lo_i, hi_i):
                if ins_avails[j] < 0 or ins_avails[j] > t:
                    continue
                st = ins_starts[j]
                en = ins_ends[j]
                u = float(ins_units[j])
                if ins_reasons[j] == "basal" and en > st:
                    eff_en = min(en, t)
                    if eff_en <= t - 21600:
                        continue
                    rate_per_s = u / (en - st)
                    for win_s, acc_name in (
                        (1800, "b_30"),
                        (7200, "b_2h"),
                        (21600, "b_6h"),
                    ):
                        ov = max(0, eff_en - max(st, t - win_s))
                        if ov > 0:
                            if acc_name == "b_30":
                                b_30 += rate_per_s * ov
                            elif acc_name == "b_2h":
                                b_2h += rate_per_s * ov
                            else:
                                b_6h += rate_per_s * ov
                elif ins_reasons[j] == "bolus":
                    if st >= t - 21600:
                        bo_6h += u
                    if st >= t - 7200:
                        bo_2h += u
                    if st >= t - 1800:
                        bo_30 += u
                    if last_bolus_t is None or st > last_bolus_t:
                        last_bolus_t = st
            basal_u_30m[i] = b_30
            basal_u_2h[i] = b_2h
            basal_u_6h[i] = b_6h
            bolus_u_30m[i] = bo_30
            bolus_u_2h[i] = bo_2h
            bolus_u_6h[i] = bo_6h
            mins_since_bolus[i] = (
                (t - last_bolus_t) / 60.0 if last_bolus_t is not None else 999.0
            )

        # --- Meals ---
        if has_meals:
            hi_m = bisect.bisect_right(meal_ev, t)
            lo_m = bisect.bisect_left(meal_ev, t - 21600)
            last_c_t: int | None = None
            for j in range(lo_m, hi_m):
                if meal_av[j] < 0 or meal_av[j] > t:
                    continue
                ev = meal_ev[j]
                nt = meal_nt[j]
                gr = float(meal_gr[j])
                if nt == "carbs_g":
                    if ev >= t - 3600:
                        carbs_1h[i] += gr
                    if ev >= t - 10800:
                        carbs_3h[i] += gr
                    carbs_6h[i] += gr
                    if gr > 0 and (last_c_t is None or ev > last_c_t):
                        last_c_t = ev
                elif nt == "fat_g" and ev >= t - 10800:
                    fat_3h[i] += gr
                elif nt == "protein_g" and ev >= t - 10800:
                    protein_3h[i] += gr
            if last_c_t is not None:
                mins_since_carb[i] = (t - last_c_t) / 60.0

        # --- Activity / HR / Workouts ---
        if not hr_done and hr_data is not None:
            hr_st, _, hr_av, hr_v, _ = hr_data
            hi_h = bisect.bisect_right(hr_st, t)
            lo_h = bisect.bisect_left(hr_st, t - 7200)
            vals_30: list[float] = []
            vals_2h: list[float] = []
            last_hr = float("nan")
            for j in range(lo_h, hi_h):
                if 0 <= hr_av[j] <= t:
                    v = hr_v[j]
                    last_hr = v
                    vals_2h.append(v)
                    if hr_st[j] >= t - 1800:
                        vals_30.append(v)
            if vals_2h:
                hr_latest[i] = last_hr
                hr_mean_2h[i] = round(float(np.mean(vals_2h)), 9)
                watch_worn[i] = 1.0
            if vals_30:
                hr_mean_30m[i] = round(float(np.mean(vals_30)), 9)

        if ae_data is not None:
            ae_st, ae_en, ae_av, ae_v, _ = ae_data
            hi_a = bisect.bisect_right(ae_st, t)
            lo_a = bisect.bisect_left(ae_st, t - 7200 - 1800)
            sum_30 = 0.0
            sum_2h = 0.0
            seen_ae = False
            for j in range(lo_a, hi_a):
                if ae_av[j] < 0 or ae_av[j] > t or ae_st[j] >= t:
                    continue
                eff_en = min(ae_en[j], t)
                dur = max(1, ae_en[j] - ae_st[j])
                ov2h = max(0, eff_en - max(ae_st[j], t - 7200))
                ov30 = max(0, eff_en - max(ae_st[j], t - 1800))
                if ov2h > 0:
                    seen_ae = True
                    sum_2h += ae_v[j] * (ov2h / dur)
                if ov30 > 0:
                    sum_30 += ae_v[j] * (ov30 / dur)
            if seen_ae:
                kcal_30m[i] = sum_30
                kcal_2h[i] = sum_2h
                watch_worn[i] = 1.0

        if st_data is not None:
            st_st, st_en, st_av, st_v, _ = st_data
            hi_s = bisect.bisect_right(st_st, t)
            lo_s = bisect.bisect_left(st_st, t - 10800 - 1800)
            s1h = 0.0
            s3h = 0.0
            seen_st = False
            for j in range(lo_s, hi_s):
                if st_av[j] < 0 or st_av[j] > t or st_st[j] >= t:
                    continue
                eff_en = min(st_en[j], t)
                dur = max(1, st_en[j] - st_st[j])
                ov3h = max(0, eff_en - max(st_st[j], t - 10800))
                ov1h = max(0, eff_en - max(st_st[j], t - 3600))
                if ov3h > 0:
                    seen_st = True
                    s3h += st_v[j] * (ov3h / dur)
                if ov1h > 0:
                    s1h += st_v[j] * (ov1h / dur)
            if seen_st:
                steps_1h[i] = s1h
                steps_3h[i] = s3h

        if ex_data is not None:
            ex_st, ex_en, ex_av, ex_v, _ = ex_data
            hi_ex = bisect.bisect_right(ex_st, t)
            lo_ex = bisect.bisect_left(ex_st, t - 3600)
            ex_30 = 0.0
            seen_ex = False
            for j in range(lo_ex, hi_ex):
                if ex_av[j] < 0 or ex_av[j] > t or ex_st[j] >= t:
                    continue
                eff_en = min(ex_en[j], t)
                dur = max(1, ex_en[j] - ex_st[j])
                ov30 = max(0, eff_en - max(ex_st[j], t - 1800))
                if ov30 > 0:
                    seen_ex = True
                    ex_30 += ex_v[j] * (ov30 / dur)
            if seen_ex:
                ex_mins_30m[i] = ex_30
                watch_worn[i] = 1.0

        if not hrv_done and hrv_data is not None:
            hv_st, _, hv_av, hv_v, _ = hrv_data
            hi_hv = bisect.bisect_right(hv_st, t)
            for j in range(hi_hv - 1, max(-1, hi_hv - 40), -1):
                if 0 <= hv_av[j] <= t:
                    hrv_latest[i] = hv_v[j]
                    break

        if not rhr_done and rhr_data is not None:
            rh_st, _, rh_av, rh_v, _ = rhr_data
            hi_rh = bisect.bisect_right(rh_st, t)
            for j in range(hi_rh - 1, max(-1, hi_rh - 20), -1):
                if 0 <= rh_av[j] <= t:
                    rhr_latest[i] = rh_v[j]
                    break

        # Workouts with strict interval truncation at t
        if has_wk:
            hi_w = bisect.bisect_right(wk_st, t)
            lo_w = bisect.bisect_left(wk_st, t - 7 * 86400)
            last_wk_end: int | None = None
            for j in range(lo_w, hi_w):
                if wk_av[j] < 0 or wk_av[j] > t or wk_st[j] >= t:
                    continue
                st = wk_st[j]
                en = wk_en[j]
                if en > t:
                    wk_active[i] = 1.0
                    wk_elapsed[i] = (t - st) / 60.0
                    if not math.isnan(wk_kcal[j]) and en > st:
                        wk_kcal_now[i] = wk_kcal[j] * ((t - st) / (en - st))
                else:
                    if last_wk_end is None or en > last_wk_end:
                        last_wk_end = en
            if wk_active[i] == 1.0:
                mins_since_wk[i] = 0.0
            elif last_wk_end is not None:
                mins_since_wk[i] = (t - last_wk_end) / 60.0

        # --- Sleep ---
        if sl_data is not None:
            sl_st, sl_en, sl_av, _, sl_cat = sl_data
            hi_sl = bisect.bisect_right(sl_st, t)
            lo_sl = bisect.bisect_left(sl_st, t - 2 * 86400)
            sl_mins = 0.0
            last_sl_end: int | None = None
            has_sl = False
            for j in range(lo_sl, hi_sl):
                if sl_av[j] < 0 or sl_av[j] > t or sl_st[j] >= t:
                    continue
                if "Asleep" not in sl_cat[j]:
                    continue
                eff_en = min(sl_en[j], t)
                ov = max(0, eff_en - max(sl_st[j], t - 86400))
                if ov > 0:
                    has_sl = True
                    sl_mins += ov / 60.0
                if last_sl_end is None or eff_en > last_sl_end:
                    last_sl_end = eff_en
            if has_sl:
                sleep_avail[i] = 1.0
                sleep_24h[i] = sl_mins
                if last_sl_end is not None:
                    hrs_since_sleep[i] = (t - last_sl_end) / 3600.0

        # --- Manual Context ---
        if has_man:
            hi_mc = bisect.bisect_right(man_ev, t)
            lo_mc = bisect.bisect_left(man_ev, t - 86400)
            seen_mc = False
            for j in range(lo_mc, hi_mc):
                if man_av[j] < 0 or man_av[j] > t:
                    continue
                seen_mc = True
                tag = man_tag[j]
                val = float(man_val[j])
                ev = man_ev[j]
                if tag == "high_fat_meal" and ev >= t - 10800:
                    man_fat[i] = val
                elif tag == "alcohol" and ev >= t - 21600:
                    man_alc[i] = val
                elif tag == "illness" and ev >= t - 86400:
                    man_ill[i] = val
            if seen_mc:
                man_unk[i] = 0.0

    # Assemble enabled feature columns in deterministic order
    feature_names: list[str] = []
    group_map: dict[str, list[int]] = {}
    arrays: list[np.ndarray] = []

    for name, arr in cols.items():
        grp = col_groups[name]
        std_grp = (
            _ACTIVITY_STD_MAP[name]
            if grp == "activity_hr" and name in _ACTIVITY_STD_MAP
            else _STD_TO_LEGACY_GROUP.get(grp, grp)
        )
        if grp in groups_set or std_grp in groups_set:
            col_idx = len(feature_names)
            feature_names.append(name)
            group_map.setdefault(grp, []).append(col_idx)
            arrays.append(arr)

    if not arrays:
        return np.empty((n, 0), dtype=np.float64), [], {}
    x_mat = np.column_stack(arrays)
    return x_mat, feature_names, group_map
