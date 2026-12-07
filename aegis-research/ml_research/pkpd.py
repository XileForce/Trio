"""Deterministic Trio ultra-rapid PK/PD physiological baseline (Lyumjev)."""

from __future__ import annotations

import bisect
import math
from typing import Any

import numpy as np

from ml_research.config import Phase1Config
from ml_research.insulin_quality import (
    InsulinHistoryState,
    assess_insulin_history_at_cutoff,
)


def insulin_curve_point(
    mins_ago: float,
    peak_min: float = 55.0,
    dia_min: float = 360.0,
) -> tuple[float, float]:
    """Return (iob_frac, activity_per_min) from Trio's exponential curve."""
    if mins_ago <= 0.0:
        return 1.0, 0.0
    if mins_ago >= dia_min:
        return 0.0, 0.0

    td = dia_min
    tp = peak_min
    tau = tp * (1.0 - tp / td) / (1.0 - 2.0 * tp / td)
    a = 2.0 * tau / td
    s_scale = 1.0 / (1.0 - a + (1.0 + a) * math.exp(-td / tau))

    exp_term = math.exp(-mins_ago / tau)
    activity = (
        (s_scale / (tau * tau)) * mins_ago * (1.0 - mins_ago / td) * exp_term
    )
    iob_frac = 1.0 - s_scale * (1.0 - a) * (
        ((mins_ago * mins_ago) / (tau * td * (1.0 - a)) - mins_ago / tau - 1.0)
        * exp_term
        + 1.0
    )
    return max(0.0, min(1.0, iob_frac)), max(0.0, activity)


def carb_curve_point(
    mins_ago: float,
    peak_min: float = 45.0,
    duration_min: float = 180.0,
) -> tuple[float, float]:
    """Return (cob_frac, absorption_per_min) using a triangle kernel."""
    if mins_ago <= 0.0:
        return 1.0, 0.0
    if mins_ago >= duration_min:
        return 0.0, 0.0

    peak_rate = 2.0 / duration_min
    if mins_ago <= peak_min:
        rate = peak_rate * (mins_ago / peak_min)
        absorbed = 0.5 * rate * mins_ago
    else:
        rem = duration_min - mins_ago
        denom = duration_min - peak_min
        rate = peak_rate * (rem / denom)
        absorbed = 1.0 - 0.5 * rate * rem
    return max(0.0, min(1.0, 1.0 - absorbed)), max(0.0, rate)


def compute_pkpd_features_at_cutoffs(
    cutoffs_utc: np.ndarray,
    insulin_tbl: dict[str, list[Any]],
    meals_tbl: dict[str, list[Any]],
    config: Phase1Config,
    baseline_basal_u_hr: float,
    isf: float,
    csf: float,
    horizons_min: tuple[int, ...] = (5, 15, 30, 60),
) -> dict[str, np.ndarray]:
    """Compute causal IOB, COB, and forward PK/PD delta at each cutoff t."""
    n = len(cutoffs_utc)
    dia_sec = int(config.pkpd.insulin_dia_min * 60.0)
    carb_dur_sec = int(config.pkpd.carb_duration_min * 60.0)
    peak_i = config.pkpd.insulin_peak_min
    dia_i = config.pkpd.insulin_dia_min
    peak_c = config.pkpd.carb_peak_min
    dur_c = config.pkpd.carb_duration_min
    base_basal_per_min = baseline_basal_u_hr / 60.0

    out: dict[str, np.ndarray] = {
        "iob_u": np.full(n, np.nan, dtype=np.float64),
        "insulin_activity_u_min": np.full(n, np.nan, dtype=np.float64),
        "cob_g": np.full(n, np.nan, dtype=np.float64),
        "carb_activity_g_min": np.full(n, np.nan, dtype=np.float64),
        "insulin_coverage_code": np.zeros(n, dtype=np.float64),
        "insulin_basal_cov_frac": np.zeros(n, dtype=np.float64),
        "insulin_longest_gap_min": np.full(n, dia_i, dtype=np.float64),
    }
    for h in horizons_min:
        out[f"est_bgi_{h}m"] = np.full(n, np.nan, dtype=np.float64)
        out[f"est_pkpd_delta_{h}m"] = np.full(n, np.nan, dtype=np.float64)

    ins_starts = insulin_tbl.get("start_utc", [])
    ins_ends = insulin_tbl.get("end_utc", [])
    ins_avails = insulin_tbl.get("available_utc", [])
    ins_units = insulin_tbl.get("units", [])
    ins_reasons = insulin_tbl.get("delivery_reason", [])

    # Pre-filter carbs only from meals table
    meal_events: list[int] = []
    meal_avails: list[int] = []
    meal_grams: list[float] = []
    for ev, av, nt, gr in zip(
        meals_tbl.get("event_utc", []),
        meals_tbl.get("available_utc", []),
        meals_tbl.get("nutrient_type", []),
        meals_tbl.get("grams", []),
    ):
        if nt == "carbs_g" and gr > 0.0:
            meal_events.append(int(ev))
            meal_avails.append(int(av))
            meal_grams.append(float(gr))

    max_h = max(horizons_min) if horizons_min else 0

    for idx in range(n):
        t = int(cutoffs_utc[idx])
        iq = assess_insulin_history_at_cutoff(
            t, insulin_tbl, required_lookback_min=dia_i
        )
        out["insulin_basal_cov_frac"][idx] = iq.basal_coverage_frac
        out["insulin_longest_gap_min"][idx] = iq.longest_unexplained_gap_min

        # Binary search for insulin records starting before or at t
        hi_i = bisect.bisect_right(ins_starts, t)
        lo_i = bisect.bisect_left(ins_starts, t - dia_sec - 1800)

        seen_ins: set[tuple[int, int, str, float]] = set()
        active_doses: list[tuple[float, float]] = []  # (mins_ago_at_t, units)

        for j in range(lo_i, hi_i):
            av = int(ins_avails[j])
            if av < 0 or av > t:
                continue
            st = ins_starts[j]
            en = ins_ends[j]
            u = float(ins_units[j])
            key = (st, en, str(ins_reasons[j]), round(u, 4))
            if key in seen_ins:
                continue
            seen_ins.add(key)

            if ins_reasons[j] == "basal" and en > st:
                if st >= t:
                    continue
                eff_en = min(en, t)
                frac = (eff_en - st) / (en - st)
                eff_u = u * frac
                net_u = eff_u - base_basal_per_min * ((eff_en - st) / 60.0)
                mid_t = 0.5 * (st + eff_en)
                mins_ago = (t - mid_t) / 60.0
                if 0.0 <= mins_ago < dia_i:
                    active_doses.append((mins_ago, net_u))
            else:
                if st > t:
                    continue
                mins_ago = (t - st) / 60.0
                if 0.0 <= mins_ago < dia_i:
                    active_doses.append((mins_ago, u))

        # Active carbs at t
        hi_m = bisect.bisect_right(meal_events, t)
        lo_m = bisect.bisect_left(meal_events, t - carb_dur_sec)
        active_meals: list[tuple[float, float]] = []
        for j in range(lo_m, hi_m):
            if 0 <= meal_avails[j] <= t:
                mins_ago = (t - meal_events[j]) / 60.0
                if 0.0 <= mins_ago < dur_c:
                    active_meals.append((mins_ago, meal_grams[j]))

        cob_now = 0.0
        carb_act_now = 0.0
        for mins_ago, grams in active_meals:
            c_frac, c_rate = carb_curve_point(mins_ago, peak_c, dur_c)
            cob_now += grams * c_frac
            carb_act_now += grams * c_rate
        out["cob_g"][idx] = cob_now
        out["carb_activity_g_min"][idx] = carb_act_now

        if iq.state == InsulinHistoryState.PARTIAL:
            out["insulin_coverage_code"][idx] = 1.0
            continue
        if iq.state not in {
            InsulinHistoryState.COMPLETE,
            InsulinHistoryState.CONFIRMED_NO_DELIVERY,
        }:
            continue

        out["insulin_coverage_code"][idx] = 2.0
        iob_now = 0.0
        ins_act_now = 0.0
        for mins_ago, net_u in active_doses:
            i_frac, i_rate = insulin_curve_point(mins_ago, peak_i, dia_i)
            iob_now += net_u * i_frac
            ins_act_now += net_u * i_rate

        out["iob_u"][idx] = iob_now
        out["insulin_activity_u_min"][idx] = ins_act_now

        # Forward PK/PD integration over (t, t + H] with existing doses/meals
        if max_h > 0:
            for h in horizons_min:
                iob_h = 0.0
                for mins_ago, net_u in active_doses:
                    i_frac_h, _ = insulin_curve_point(
                        mins_ago + h, peak_i, dia_i
                    )
                    iob_h += net_u * i_frac_h
                net_ins_absorbed = iob_now - iob_h

                cob_h = 0.0
                for mins_ago, grams in active_meals:
                    c_frac_h, _ = carb_curve_point(mins_ago + h, peak_c, dur_c)
                    cob_h += grams * c_frac_h
                carbs_absorbed = cob_now - cob_h

                bgi = -net_ins_absorbed * isf
                out[f"est_bgi_{h}m"][idx] = bgi
                out[f"est_pkpd_delta_{h}m"][idx] = bgi + carbs_absorbed * csf

    return out


def fit_pkpd_parameters(
    cutoffs_train: np.ndarray,
    bg_now_train: np.ndarray,
    y_bg_30m_train: np.ndarray,
    insulin_tbl: dict[str, list[Any]],
    meals_tbl: dict[str, list[Any]],
    config: Phase1Config,
) -> tuple[float, float, float]:
    """Fit baseline_basal_u_hr, ISF, and CSF strictly on train partition."""
    # Estimate median scheduled or delivered basal rate on train window
    sched_rates = [
        float(r)
        for st, av, r in zip(
            insulin_tbl.get("start_utc", []),
            insulin_tbl.get("available_utc", []),
            insulin_tbl.get("scheduled_basal_rate_u_hr", []),
        )
        if not math.isnan(r)
        and len(cutoffs_train) > 0
        and st <= int(cutoffs_train[-1])
        and av <= int(cutoffs_train[-1])
    ]
    if sched_rates:
        baseline_basal = float(np.median(sched_rates))
    else:
        baseline_basal = 0.80

    # Grid search ISF/CSF on valid 30m train targets
    valid = ~np.isnan(bg_now_train) & ~np.isnan(y_bg_30m_train)
    if int(np.sum(valid)) < 30:
        return (
            baseline_basal,
            config.pkpd.default_isf_mgdl_per_u,
            config.pkpd.default_csf_mgdl_per_g,
        )

    pkpd_unit = compute_pkpd_features_at_cutoffs(
        cutoffs_train[valid],
        insulin_tbl,
        meals_tbl,
        config,
        baseline_basal_u_hr=baseline_basal,
        isf=1.0,
        csf=1.0,
        horizons_min=(30,),
    )
    has_ins = pkpd_unit["insulin_coverage_code"] > 0.0
    if int(np.sum(has_ins)) < 30:
        return (
            baseline_basal,
            config.pkpd.default_isf_mgdl_per_u,
            config.pkpd.default_csf_mgdl_per_g,
        )

    actual_delta = (y_bg_30m_train[valid] - bg_now_train[valid])[has_ins]
    unit_bgi = pkpd_unit["est_bgi_30m"][has_ins]  # negative net insulin
    unit_carb = (
        pkpd_unit["est_pkpd_delta_30m"][has_ins] - unit_bgi
    )  # positive carbs

    isf_lo, isf_hi = config.pkpd.isf_bounds
    csf_lo, csf_hi = config.pkpd.csf_bounds
    best_mae = float("inf")
    best_isf = config.pkpd.default_isf_mgdl_per_u
    best_csf = config.pkpd.default_csf_mgdl_per_g

    for isf_cand in np.linspace(isf_lo, isf_hi, 15):
        for csf_cand in np.linspace(csf_lo, csf_hi, 10):
            pred = unit_bgi * isf_cand + unit_carb * csf_cand
            mae = float(np.mean(np.abs(actual_delta - pred)))
            if mae < best_mae:
                best_mae = mae
                best_isf = float(isf_cand)
                best_csf = float(csf_cand)

    return baseline_basal, best_isf, best_csf
