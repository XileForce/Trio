"""Causal 5-minute sequence & covariate builder for Chronos-3 Mini."""

from __future__ import annotations

import bisect
import math
from typing import Any

import numpy as np

ALLOWED_FUTURE_COVARIATES: frozenset[str] = frozenset(
    {"tod_sin", "tod_cos", "dow_sin", "dow_cos"}
)
FORBIDDEN_FUTURE_COVARIATES: frozenset[str] = frozenset(
    {
        "future_glucose",
        "future_insulin",
        "future_hr",
        "future_workouts",
        "future_meals",
        "future_sleep",
        "future_activity",
    }
)


def _bin_latest_past(
    events: list[int],
    avails: list[int],
    vals: list[float],
    grid_t: np.ndarray,
    cutoff_t: int,
    tol_sec: int = 150,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal binning onto grid_t using only records with avail <= cutoff_t."""
    l_ctx = len(grid_t)
    out = np.full(l_ctx, np.nan, dtype=np.float32)
    mask = np.zeros(l_ctx, dtype=np.float32)
    if not events:
        return out, mask

    t_min = int(grid_t[0]) - tol_sec
    lo = bisect.bisect_left(events, t_min)
    hi = bisect.bisect_right(events, cutoff_t)
    vis_t: list[int] = []
    vis_v: list[float] = []
    for j in range(lo, hi):
        av = int(avails[j])
        if 0 <= av <= cutoff_t:
            vis_t.append(int(events[j]))
            vis_v.append(float(vals[j]))
    if not vis_t:
        return out, mask

    for k in range(l_ctx):
        tk = int(grid_t[k])
        pos = bisect.bisect_right(vis_t, tk)
        best_dt = tol_sec + 1
        best_v = float("nan")
        for cand in (pos - 1, pos):
            if 0 <= cand < len(vis_t):
                ev_c = vis_t[cand]
                if ev_c <= cutoff_t:
                    dt = abs(ev_c - tk)
                    if dt < best_dt:
                        best_dt = dt
                        best_v = vis_v[cand]
        if not math.isnan(best_v):
            out[k] = float(best_v)
            mask[k] = 1.0
    return out, mask


def _calendar_arrays(
    times_utc: np.ndarray, tz_offset_sec: int = -28800
) -> dict[str, np.ndarray]:
    """Deterministic local calendar covariates (known at any future t)."""
    local_t = times_utc + tz_offset_sec
    hour = np.mod(local_t / 3600.0, 24.0)
    # Unix epoch 1970-01-01 was Thursday (day 3)
    dow = np.mod((local_t // 86400) + 3, 7).astype(np.float32)
    return {
        "tod_sin": np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32),
        "tod_cos": np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32),
        "dow_sin": np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32),
        "dow_cos": np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32),
    }


def _preindex_wearables(
    wear: dict[str, list[Any]],
) -> dict[str, tuple[list[int], list[int], list[float]]]:
    """Pre-split wearable streams once for O(log M) batch lookup."""
    w_rt = wear.get("record_type", [])
    w_st = wear.get("start_utc", [])
    w_av = wear.get("available_utc", [])
    w_val = wear.get("value", [])
    out: dict[str, tuple[list[int], list[int], list[float]]] = {
        "hr": ([], [], []),
        "ae": ([], [], []),
        "st": ([], [], []),
    }
    key_map = {
        "HKQuantityTypeIdentifierHeartRate": "hr",
        "HKQuantityTypeIdentifierActiveEnergyBurned": "ae",
        "HKQuantityTypeIdentifierStepCount": "st",
    }
    for rt, s, a, v in zip(w_rt, w_st, w_av, w_val):
        k = key_map.get(rt)
        if k is not None and int(a) >= 0:
            out[k][0].append(int(s))
            out[k][1].append(int(a))
            out[k][2].append(float(v))
    return out


def build_chronos_input_window(
    tables: dict[str, dict[str, list[Any]]],
    cutoff_t: int,
    context_len: int = 288,
    prediction_steps: int = 12,
    covariate_mode: str = "cgm_only",
    x_tabular_row: np.ndarray | None = None,
    tab_names_idx: dict[str, int] | None = None,
    future_covariates_override: dict[str, np.ndarray] | None = None,
    preindexed_wear: dict[str, tuple[list[int], list[int], list[float]]]
    | None = None,
) -> dict[str, Any]:
    """Build strictly causal Chronos-3 dict input aligned to cutoff_t."""
    if future_covariates_override:
        bad = set(future_covariates_override.keys()) - ALLOWED_FUTURE_COVARIATES
        if bad:
            raise ValueError(
                f"Forbidden non-calendar future covariates: {sorted(bad)}"
            )

    grid_past = np.arange(
        cutoff_t - (context_len - 1) * 300,
        cutoff_t + 1,
        300,
        dtype=np.int64,
    )
    grid_fut = np.arange(
        cutoff_t + 300,
        cutoff_t + prediction_steps * 300 + 1,
        300,
        dtype=np.int64,
    )

    cgm_tbl = tables.get("cgm_raw") or tables["cgm"]
    target, cgm_mask = _bin_latest_past(
        cgm_tbl.get("event_utc", []),
        cgm_tbl.get("available_utc", []),
        cgm_tbl.get("glucose_mgdl", []),
        grid_past,
        cutoff_t,
    )

    if covariate_mode == "cgm_only":
        return {"target": target}

    past_cov: dict[str, np.ndarray] = {}
    fut_cov: dict[str, np.ndarray] = {}

    cal_p = _calendar_arrays(grid_past)
    cal_f = _calendar_arrays(grid_fut)
    for k in ("tod_sin", "tod_cos", "dow_sin", "dow_cos"):
        past_cov[k] = cal_p[k]
        fut_cov[k] = cal_f[k]

    if covariate_mode in {"circadian"}:
        return {
            "target": target,
            "past_covariates": past_cov,
            "future_covariates": fut_cov,
        }

    past_cov["cgm_avail_mask"] = cgm_mask

    if covariate_mode in {"wearables", "full_context", "insulin_context"}:
        w_idx = (
            preindexed_wear
            if preindexed_wear is not None
            else _preindex_wearables(tables.get("wearables", {}))
        )
        for out_k, w_k in (
            ("hr", "hr"),
            ("active_kcal", "ae"),
            ("steps", "st"),
        ):
            evs, avs, vals = w_idx[w_k]
            past_cov[out_k], _ = _bin_latest_past(
                evs, avs, vals, grid_past, cutoff_t, tol_sec=300
            )

    # Optional insulin covariates ONLY when explicitly requested & complete
    if (
        covariate_mode == "insulin_context"
        and x_tabular_row is not None
        and tab_names_idx is not None
    ):
        cov_code = float(
            x_tabular_row[tab_names_idx.get("insulin_coverage_code", 0)]
        )
        iob_val = (
            float(x_tabular_row[tab_names_idx["iob_u"]])
            if cov_code > 0.0 and "iob_u" in tab_names_idx
            else float("nan")
        )
        past_cov["iob_u_latest"] = np.full(
            context_len, iob_val, dtype=np.float32
        )

    return {
        "target": target,
        "past_covariates": past_cov,
        "future_covariates": fut_cov,
    }


def build_chronos_batch(
    tables: dict[str, dict[str, list[Any]]],
    cutoffs_utc: np.ndarray,
    context_len: int = 288,
    prediction_steps: int = 12,
    covariate_mode: str = "cgm_only",
    x_tabular: np.ndarray | None = None,
    tab_names_idx: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Build causal list of Chronos-3 window dicts for cutoffs_utc."""
    pre_w = (
        _preindex_wearables(tables.get("wearables", {}))
        if covariate_mode in {"wearables", "full_context", "insulin_context"}
        else None
    )
    out: list[dict[str, Any]] = []
    for i, t in enumerate(cutoffs_utc):
        row = x_tabular[i] if x_tabular is not None else None
        out.append(
            build_chronos_input_window(
                tables,
                int(t),
                context_len=context_len,
                prediction_steps=prediction_steps,
                covariate_mode=covariate_mode,
                x_tabular_row=row,
                tab_names_idx=tab_names_idx,
                preindexed_wear=pre_w,
            )
        )
    return out
