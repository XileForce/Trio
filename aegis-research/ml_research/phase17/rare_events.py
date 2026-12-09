"""Window-level rare events reconciled with independent episodes.

The 60-minute interval minimum under 70 mg/dL is the Phase 1.6 window
rule. Episodes use the established onset clustering. Window counts are
not episode counts. Fewer than 10 independent episodes stays
``INSUFFICIENT_EVIDENCE``. Thresholds are not searched.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.hypo_research import cluster_clinical_episodes
from ml_research.phase16.tier4_metrics import (
    HYPER_MGDL,
    HYPO_MGDL,
    RAPID_DELTA_MGDL,
    rare_event_table,
)

MIN_EPISODES = 10
WINDOW_STEPS = 12
STEP_SECONDS = 300


def positive_window_mask(
    labels: np.ndarray, threshold: float = HYPO_MGDL
) -> np.ndarray:
    """True when the first 60 minutes contain a value under ``threshold``."""
    y = np.asarray(labels, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] < WINDOW_STEPS:
        raise ValueError("Labels must include the first 60 minutes.")
    block = y[:, :WINDOW_STEPS]
    finite = np.all(np.isfinite(block), axis=1)
    out = np.zeros(y.shape[0], dtype=bool)
    if np.any(finite):
        out[finite] = np.min(block[finite], axis=1) < float(threshold)
    return out


def _slice_series(
    times_utc: np.ndarray,
    values: np.ndarray,
    start: int,
    end: int,
) -> tuple[np.ndarray, np.ndarray]:
    times = np.asarray(times_utc, dtype=np.int64)
    readings = np.asarray(values, dtype=np.float64)
    keep = (times >= int(start)) & (times <= int(end)) & np.isfinite(readings)
    return times[keep], readings[keep]


def reconcile_low_windows(
    origins: np.ndarray,
    labels: np.ndarray,
    cgm_times: np.ndarray,
    cgm_values: np.ndarray,
    *,
    reported_positive_windows: int | None = 32,
) -> dict[str, Any]:
    """Match positive forecast windows to clustered low-glucose episodes."""
    origin = np.asarray(origins, dtype=np.int64)
    windows = positive_window_mask(labels)
    n_windows = int(np.sum(windows))
    if origin.size == 0 or n_windows == 0:
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "n_positive_windows": n_windows,
            "n_independent_episodes": 0,
            "reported_positive_windows": reported_positive_windows,
            "windows_match_report": n_windows == reported_positive_windows,
            "reason": "no positive low-glucose windows",
        }
    span_start = int(origin[windows].min())
    span_end = int(origin[windows].max()) + WINDOW_STEPS * STEP_SECONDS
    times, values = _slice_series(
        cgm_times, cgm_values, span_start - 3600, span_end
    )
    low = (values < HYPO_MGDL).astype(np.float64)
    episodes = cluster_clinical_episodes(times, low, values)
    matched: set[int] = set()
    unmatched = 0
    for origin_i in origin[windows]:
        window_start = int(origin_i) + STEP_SECONDS
        window_end = int(origin_i) + WINDOW_STEPS * STEP_SECONDS
        hit = False
        for index, episode in enumerate(episodes):
            if episode["end_utc"] < window_start:
                continue
            if episode["start_utc"] > window_end:
                continue
            matched.add(index)
            hit = True
        if not hit:
            unmatched += 1
    n_episodes = len(matched)
    status = (
        "SCORED" if n_episodes >= MIN_EPISODES else "INSUFFICIENT_EVIDENCE"
    )
    return {
        "status": status,
        "n_positive_windows": n_windows,
        "n_rows": int(origin.size),
        "n_independent_episodes": n_episodes,
        "n_clustered_episodes_in_span": len(episodes),
        "n_windows_without_episode": unmatched,
        "windows_per_matched_episode": (
            None
            if n_episodes == 0
            else round(n_windows / n_episodes, 4)
        ),
        "reported_positive_windows": reported_positive_windows,
        "windows_match_report": (
            reported_positive_windows is None
            or n_windows == int(reported_positive_windows)
        ),
        "min_episodes_for_inference": MIN_EPISODES,
        "onset": {
            "merge_gap_sec": 900,
            "min_prior_euglycemia_sec": 3600,
            "max_internal_gap_sec": 1800,
            "threshold_mgdl": HYPO_MGDL,
        },
        "thresholds_tuned": False,
        "reason": (
            "independent episodes clear the prespecified count"
            if status == "SCORED"
            else "fewer than 10 independent episodes"
        ),
    }


def _interval_extreme(
    labels: np.ndarray,
    point: np.ndarray,
    mask: np.ndarray,
    *,
    reduce: str,
) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.float64)[:, :WINDOW_STEPS]
    hat = np.asarray(point, dtype=np.float64)[:, :WINDOW_STEPS]
    use = np.asarray(mask, dtype=bool)
    finite = (
        use
        & np.all(np.isfinite(y), axis=1)
        & np.all(np.isfinite(hat), axis=1)
    )
    if not np.any(finite):
        return {"status": "INSUFFICIENT_DATA", "n": 0}
    if reduce == "min":
        truth = np.min(y[finite], axis=1)
        pred = np.min(hat[finite], axis=1)
        event_t = truth < HYPO_MGDL
        event_p = pred < HYPO_MGDL
    else:
        truth = np.max(y[finite], axis=1)
        pred = np.max(hat[finite], axis=1)
        event_t = truth > HYPER_MGDL
        event_p = pred > HYPER_MGDL
    err = np.abs(pred - truth)
    tp = int(np.sum(event_t & event_p))
    fp = int(np.sum(~event_t & event_p))
    fn = int(np.sum(event_t & ~event_p))
    return {
        "status": "SCORED",
        "n": int(np.sum(finite)),
        "mae": round(float(np.mean(err)), 4),
        "n_positive": int(np.sum(event_t)),
        "precision": None if tp + fp == 0 else round(tp / (tp + fp), 4),
        "recall": None if tp + fn == 0 else round(tp / (tp + fn), 4),
    }


def error_distribution(
    labels: np.ndarray,
    point: np.ndarray,
    mask: np.ndarray,
    step: int = 11,
) -> dict[str, Any]:
    """Aggregate absolute-error percentiles. No per-window values."""
    y = np.asarray(labels, dtype=np.float64)
    hat = np.asarray(point, dtype=np.float64)
    use = np.asarray(mask, dtype=bool)
    if y.shape[1] <= step or hat.shape[1] <= step:
        return {"status": "NOT_PROVIDED"}
    ok = use & np.isfinite(y[:, step]) & np.isfinite(hat[:, step])
    if not np.any(ok):
        return {"status": "INSUFFICIENT_DATA", "n": 0}
    err = np.abs(hat[ok, step] - y[ok, step])
    qs = np.quantile(err, [0.5, 0.9, 0.95, 0.99])
    return {
        "status": "SCORED",
        "n": int(err.size),
        "step": int(step),
        "mae": round(float(np.mean(err)), 4),
        "p50": round(float(qs[0]), 4),
        "p90": round(float(qs[1]), 4),
        "p95": round(float(qs[2]), 4),
        "p99": round(float(qs[3]), 4),
    }


def trajectory_event_report(
    labels: np.ndarray,
    point: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Interval extremes, rapid change, and the error distribution."""
    use = (
        np.ones(labels.shape[0], dtype=bool)
        if mask is None
        else np.asarray(mask, dtype=bool)
    )
    table = rare_event_table(labels, point, use)
    rapid = None
    if isinstance(table, dict):
        rapid = table.get("rapid_change_30m")
    hypo_n = 0
    if isinstance(table, dict):
        hypo = table.get("hypoglycemia_60m") or {}
        hypo_n = int(hypo.get("n_positive") or 0)
    evidence = (
        "INSUFFICIENT_EVIDENCE" if hypo_n < MIN_EPISODES else "SCORED"
    )
    return {
        "window_events": table,
        "interval_minimum_60m": _interval_extreme(
            labels, point, use, reduce="min"
        ),
        "interval_maximum_60m": _interval_extreme(
            labels, point, use, reduce="max"
        ),
        "rapid_change_30m": rapid,
        "rapid_change_threshold_mgdl": RAPID_DELTA_MGDL,
        "error_distribution_60m": error_distribution(labels, point, use, 11),
        "window_positive_evidence": evidence,
        "thresholds_tuned": False,
    }
