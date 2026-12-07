"""Aligned target construction for Tracks A, B, and C + confounding logs."""

from __future__ import annotations

import bisect
from typing import Any

import numpy as np


def _match_cgm_value(
    cgm_events: list[int],
    cgm_vals: list[float],
    target_t: int,
    tol_sec: int = 150,
) -> float:
    pos = bisect.bisect_left(cgm_events, target_t)
    best_v = float("nan")
    best_dt = tol_sec + 1
    for cand in (pos - 1, pos):
        if 0 <= cand < len(cgm_events):
            dt = abs(cgm_events[cand] - target_t)
            if dt < best_dt:
                best_dt = dt
                best_v = float(cgm_vals[cand])
    return best_v


def build_targets(
    tables: dict[str, dict[str, list[Any]]],
    cutoffs_utc: np.ndarray,
    x_mat: np.ndarray,
    feature_names: list[str],
) -> dict[str, np.ndarray]:
    """Compute aligned Track A, B, C targets and post-cutoff insulin volume."""
    n = len(cutoffs_utc)
    cgm_ev = tables["cgm"]["event_utc"]
    cgm_v = tables["cgm"]["glucose_mgdl"]
    ins_st = tables["insulin"]["start_utc"]
    ins_en = tables["insulin"]["end_utc"]
    ins_u = tables["insulin"]["units"]
    ins_r = tables["insulin"]["delivery_reason"]

    idx_map = {name: idx for idx, name in enumerate(feature_names)}
    bg_now = (
        x_mat[:, idx_map["bg_now"]]
        if "bg_now" in idx_map
        else np.full(n, np.nan)
    )
    ins_cov = (
        x_mat[:, idx_map["insulin_coverage_code"]]
        if "insulin_coverage_code" in idx_map
        else np.zeros(n)
    )

    out: dict[str, np.ndarray] = {}
    for h in (5, 15, 30, 60, 120):
        out[f"y_bg_{h}m"] = np.full(n, np.nan, dtype=np.float64)
    out["canonical_bg_at_t"] = np.full(n, np.nan, dtype=np.float64)

    for h in (15, 30, 60):
        out[f"y_pkpd_base_{h}m"] = np.full(n, np.nan, dtype=np.float64)
        out[f"y_resid_pkpd_{h}m"] = np.full(n, np.nan, dtype=np.float64)

    for h in (5, 15):
        out[f"y_unexplained_{h}m"] = np.full(n, np.nan, dtype=np.float64)

    for h in (60, 120, 240):
        out[f"hypo_lt70_{h}m"] = np.full(n, np.nan, dtype=np.float64)
        out[f"hypo_lt54_{h}m"] = np.full(n, np.nan, dtype=np.float64)
        out[f"downward_drift_{h}m"] = np.full(n, np.nan, dtype=np.float64)
    for h in (120, 240):
        out[f"delayed_hyper_{h}m"] = np.full(n, np.nan, dtype=np.float64)

    out["post_cutoff_bolus_u_60m"] = np.full(n, np.nan, dtype=np.float64)
    out["post_cutoff_basal_u_60m"] = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        t = int(cutoffs_utc[i])
        out["canonical_bg_at_t"][i] = _match_cgm_value(cgm_ev, cgm_v, t)
        for h in (5, 15, 30, 60, 120):
            out[f"y_bg_{h}m"][i] = _match_cgm_value(cgm_ev, cgm_v, t + h * 60)

        # Track A PK/PD baseline & residual
        for h in (15, 30, 60):
            col_delta = f"est_pkpd_delta_{h}m"
            if col_delta in idx_map and not np.isnan(bg_now[i]):
                d = x_mat[i, idx_map[col_delta]]
                if not np.isnan(d):
                    base_pred = bg_now[i] + d
                    out[f"y_pkpd_base_{h}m"][i] = base_pred
                    if not np.isnan(out[f"y_bg_{h}m"][i]):
                        out[f"y_resid_pkpd_{h}m"][i] = (
                            out[f"y_bg_{h}m"][i] - base_pred
                        )

        # Track B unexplained deviation
        for h in (5, 15):
            col_bgi = f"est_bgi_{h}m"
            if (
                ins_cov[i] > 0.0
                and col_bgi in idx_map
                and not np.isnan(bg_now[i])
                and not np.isnan(out[f"y_bg_{h}m"][i])
            ):
                bgi = x_mat[i, idx_map[col_bgi]]
                if not np.isnan(bgi):
                    actual_d = out[f"y_bg_{h}m"][i] - bg_now[i]
                    out[f"y_unexplained_{h}m"][i] = actual_d - bgi

        # Track C episode / regime targets (require >=75% CGM coverage)
        for h in (60, 120, 240):
            lo = bisect.bisect_right(cgm_ev, t)
            hi = bisect.bisect_right(cgm_ev, t + h * 60)
            expected = max(1, int(0.75 * (h / 5.0)))
            if hi - lo >= expected:
                win_vals = cgm_v[lo:hi]
                min_bg = min(win_vals)
                out[f"hypo_lt70_{h}m"][i] = 1.0 if min_bg < 70.0 else 0.0
                out[f"hypo_lt54_{h}m"][i] = 1.0 if min_bg < 54.0 else 0.0
                end_bg = win_vals[-1]
                drift = (
                    not np.isnan(bg_now[i]) and (end_bg - bg_now[i] <= -35.0)
                ) or (min_bg < 70.0)
                out[f"downward_drift_{h}m"][i] = 1.0 if drift else 0.0

                if h in (120, 240) and not np.isnan(bg_now[i]):
                    lo_del = bisect.bisect_left(cgm_ev, t + 3600)
                    if hi - lo_del >= 6:
                        max_del = max(cgm_v[lo_del:hi])
                        is_hyp = (max_del >= 180.0) and (
                            max_del - bg_now[i] >= 40.0
                        )
                        out[f"delayed_hyper_{h}m"][i] = 1.0 if is_hyp else 0.0

        # Post-cutoff 60m insulin confounding diagnostic (evaluation only)
        if ins_cov[i] > 0.0:
            hi_i = bisect.bisect_right(ins_st, t + 3600)
            lo_i = bisect.bisect_left(ins_st, t - 1800)
            bol_60 = 0.0
            bas_60 = 0.0
            for j in range(lo_i, hi_i):
                st = ins_st[j]
                en = ins_en[j]
                u = float(ins_u[j])
                if ins_r[j] == "bolus" and t < st <= t + 3600:
                    bol_60 += u
                elif ins_r[j] == "basal" and en > st:
                    ov = max(0, min(en, t + 3600) - max(st, t))
                    if ov > 0:
                        bas_60 += u * (ov / (en - st))
            out["post_cutoff_bolus_u_60m"][i] = bol_60
            out["post_cutoff_basal_u_60m"][i] = bas_60

    return out
