"""Controller regime provenance classification and domain-shift analysis."""

from __future__ import annotations

import bisect
from datetime import date
from typing import Any

import numpy as np


def classify_cutoffs_by_regime(
    cutoffs_utc: np.ndarray,
    tables: dict[str, dict[str, list[Any]]],
) -> np.ndarray:
    """Assign explicit provenance-backed controller regime per cutoff."""
    n = len(cutoffs_utc)
    out = np.empty(n, dtype=object)

    ins_tbl = tables.get("insulin", {})
    ins_st = ins_tbl.get("start_utc", [])
    ins_src = ins_tbl.get("source_name", [])

    cgm_tbl = tables.get("cgm", {})
    cgm_ev = cgm_tbl.get("event_utc", [])
    cgm_src = cgm_tbl.get("source_name", [])

    for i in range(n):
        t = int(cutoffs_utc[i])
        # Check insulin sources in trailing 6h
        hi_i = bisect.bisect_right(ins_st, t)
        lo_i = bisect.bisect_left(ins_st, t - 21600)
        ins_sources = {str(ins_src[j]) for j in range(lo_i, hi_i)}

        if "Trio" in ins_sources and "Loop" in ins_sources:
            out[i] = "MIXED_CONTROLLER_INSULIN"
        elif "Trio" in ins_sources:
            out[i] = "TRIO_ERA"
        elif "Loop" in ins_sources:
            out[i] = "LOOP_ERA"
        else:
            # No recorded controller insulin in trailing 6h -> check CGM sensor
            pos = bisect.bisect_right(cgm_ev, t) - 1
            src = str(cgm_src[pos]) if 0 <= pos < len(cgm_src) else ""
            if "G7" in src:
                out[i] = "UNKNOWN_CONTROLLER_DEXCOM_G7"
            elif "G6" in src:
                out[i] = "UNKNOWN_CONTROLLER_DEXCOM_G6"
            else:
                out[i] = "HISTORICAL_CGM_WEARABLE"
    return out


def compute_domain_shift_report(
    cutoffs_utc: np.ndarray,
    regimes: np.ndarray,
    x_mat: np.ndarray,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    """Compute distribution-drift statistics across controller regimes."""
    idx = {n: i for i, n in enumerate(feature_names)}
    bg = (
        x_mat[:, idx["bg_now"]]
        if "bg_now" in idx
        else np.full(len(cutoffs_utc), np.nan)
    )
    roc = (
        x_mat[:, idx["bg_roc_15m"]]
        if "bg_roc_15m" in idx
        else np.full(len(cutoffs_utc), np.nan)
    )
    watch = (
        x_mat[:, idx["watch_worn_flag"]]
        if "watch_worn_flag" in idx
        else np.zeros(len(cutoffs_utc))
    )
    sleep_av = (
        x_mat[:, idx["sleep_available_flag"]]
        if "sleep_available_flag" in idx
        else np.zeros(len(cutoffs_utc))
    )
    ins_cov = (
        x_mat[:, idx["insulin_coverage_code"]]
        if "insulin_coverage_code" in idx
        else np.zeros(len(cutoffs_utc))
    )
    ex_30 = (
        np.nan_to_num(x_mat[:, idx["exercise_mins_30m"]], nan=0.0)
        if "exercise_mins_30m" in idx
        else np.zeros(len(cutoffs_utc))
    )

    rows: list[dict[str, Any]] = []
    for reg in sorted(set(str(r) for r in regimes)):
        m = regimes == reg
        cnt = int(np.sum(m))
        if cnt == 0:
            continue
        t_sub = cutoffs_utc[m]
        bg_sub = bg[m][~np.isnan(bg[m])]
        roc_sub = roc[m][~np.isnan(roc[m])]
        tir = (
            round(
                100.0 * float(np.mean((bg_sub >= 70.0) & (bg_sub <= 180.0))), 2
            )
            if len(bg_sub) > 0
            else float("nan")
        )
        rows.append(
            {
                "regime": reg,
                "n_cutoffs": cnt,
                "span": [
                    date.fromtimestamp(int(t_sub[0])).isoformat(),
                    date.fromtimestamp(int(t_sub[-1])).isoformat(),
                ],
                "bg_mean": round(float(np.mean(bg_sub)), 1)
                if len(bg_sub)
                else float("nan"),
                "bg_std": round(float(np.std(bg_sub)), 1)
                if len(bg_sub)
                else float("nan"),
                "tir_70_180_pct": tir,
                "roc_p95_abs": round(
                    float(np.quantile(np.abs(roc_sub), 0.95)), 2
                )
                if len(roc_sub)
                else float("nan"),
                "watch_worn_pct": round(
                    100.0 * float(np.mean(watch[m] > 0.5)), 1
                ),
                "sleep_pct": round(
                    100.0 * float(np.mean(sleep_av[m] > 0.5)), 1
                ),
                "exercise_pct": round(
                    100.0 * float(np.mean(ex_30[m] > 0.0)), 1
                ),
                "insulin_complete_pct": round(
                    100.0 * float(np.mean(ins_cov[m] >= 2.0)), 1
                ),
            }
        )
    return rows
