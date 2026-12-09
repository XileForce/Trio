"""Low-glucose and rapid-change scores on a retrospective holdout.

Thresholds stay at the published constants. Episode counts below 10
remain ``INSUFFICIENT_EVIDENCE``. Nothing here issues an alert.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.hypo_research import cluster_clinical_episodes
from ml_research.phase16.tier4_metrics import (
    HYPER_MGDL,
    HYPO_MGDL,
    RAPID_DELTA_MGDL,
)
from ml_research.phase17.rare_events import (
    MIN_EPISODES,
    WINDOW_STEPS,
    positive_window_mask,
    reconcile_low_windows,
    trajectory_event_report,
)

STEP_SECONDS = 300
LEAD_HORIZON_SECONDS = WINDOW_STEPS * STEP_SECONDS


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return round(float(np.quantile(np.asarray(values), q)), 4)


def episode_detection(
    origins: np.ndarray,
    labels: np.ndarray,
    point: np.ndarray,
    cgm_times: np.ndarray,
    cgm_values: np.ndarray,
) -> dict[str, Any]:
    """Episode precision and sensitivity at the fixed 70 mg/dL rule.

    A predicted window is positive when its first-hour minimum is under
    70. Lead time is measured from the earliest such origin at or before
    onset. The threshold is not searched.
    """
    origin = np.asarray(origins, dtype=np.int64)
    truth_windows = positive_window_mask(labels, HYPO_MGDL)
    pred_windows = positive_window_mask(point, HYPO_MGDL)
    if origin.size == 0 or not np.any(truth_windows):
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "n_positive_windows": int(np.sum(truth_windows)),
            "n_independent_episodes": 0,
            "thresholds_tuned": False,
            "reason": "no positive low-glucose windows",
        }
    span_start = int(origin.min())
    span_end = int(origin.max()) + LEAD_HORIZON_SECONDS
    times = np.asarray(cgm_times, dtype=np.int64)
    values = np.asarray(cgm_values, dtype=np.float64)
    keep = (
        (times >= span_start - 3600)
        & (times <= span_end)
        & np.isfinite(values)
    )
    episodes = cluster_clinical_episodes(
        times[keep],
        (values[keep] < HYPO_MGDL).astype(np.float64),
        values[keep],
    )
    def _overlaps(origin_i: int, start: int, end: int) -> bool:
        return (start - LEAD_HORIZON_SECONDS) <= int(origin_i) <= end

    detected = 0
    leads: list[float] = []
    for episode in episodes:
        start = int(episode["start_utc"])
        end = int(episode["end_utc"])
        hits = [
            int(origin_i)
            for index, origin_i in enumerate(origin)
            if pred_windows[index] and _overlaps(int(origin_i), start, end)
        ]
        if hits:
            detected += 1
            leads.append(max(0.0, (start - min(hits)) / 60.0))
    pred_clusters: list[dict[str, Any]] = []
    if np.any(pred_windows):
        pred_times = origin[pred_windows]
        pred_flag = np.ones(pred_times.shape[0], dtype=np.float64)
        pred_bg = np.full(pred_times.shape[0], HYPO_MGDL - 1.0)
        pred_clusters = cluster_clinical_episodes(
            pred_times, pred_flag, pred_bg
        )
    matched_clusters = 0
    for cluster in pred_clusters:
        start = int(cluster["start_utc"])
        end = int(cluster["end_utc"])
        if any(
            _overlaps(
                start,
                int(episode["start_utc"]),
                int(episode["end_utc"]),
            )
            or _overlaps(
                end,
                int(episode["start_utc"]),
                int(episode["end_utc"]),
            )
            for episode in episodes
        ):
            matched_clusters += 1
    n_episodes = len(episodes)
    n_pred = len(pred_clusters)
    status = (
        "SCORED" if n_episodes >= MIN_EPISODES else "INSUFFICIENT_EVIDENCE"
    )
    precision = None
    sensitivity = None
    if status == "SCORED":
        sensitivity = round(detected / n_episodes, 4) if n_episodes else None
        precision = (
            None if n_pred == 0 else round(matched_clusters / n_pred, 4)
        )
    return {
        "status": status,
        "n_positive_windows": int(np.sum(truth_windows)),
        "n_predicted_positive_windows": int(np.sum(pred_windows)),
        "n_independent_episodes": n_episodes,
        "n_detected_episodes": detected if status == "SCORED" else None,
        "n_predicted_episode_clusters": n_pred,
        "episode_sensitivity": sensitivity,
        "episode_precision": precision,
        "lead_time_min": {
            "n": len(leads) if status == "SCORED" else 0,
            "p50": _percentile(leads, 0.50) if status == "SCORED" else None,
            "p90": _percentile(leads, 0.90) if status == "SCORED" else None,
        },
        "threshold_mgdl": HYPO_MGDL,
        "rapid_change_threshold_mgdl": RAPID_DELTA_MGDL,
        "hyper_threshold_mgdl": HYPER_MGDL,
        "thresholds_tuned": False,
        "live_alerts": False,
        "reason": (
            "independent episodes clear the prespecified count"
            if status == "SCORED"
            else "fewer than 10 independent episodes"
        ),
    }


def holdout_rare_report(
    origins: np.ndarray,
    labels: np.ndarray,
    point: np.ndarray,
    cgm_times: np.ndarray,
    cgm_values: np.ndarray,
) -> dict[str, Any]:
    """Window table plus the episode reconciliation. Thresholds stay fixed."""
    windows = trajectory_event_report(labels, point)
    reconciliation = reconcile_low_windows(
        origins,
        labels,
        cgm_times,
        cgm_values,
        reported_positive_windows=None,
    )
    detection = episode_detection(
        origins, labels, point, cgm_times, cgm_values
    )
    hypo = {}
    if isinstance(windows.get("window_events"), dict):
        hypo = windows["window_events"].get("hypoglycemia_60m") or {}
    return {
        "windows": windows,
        "episode_reconciliation": reconciliation,
        "episode_detection": detection,
        "window_positive_count": int(hypo.get("n_positive") or 0),
        "evidence_limit": (
            "Window positives repeat inside one episode. "
            "Inference uses the episode count. "
            "Previously inspected rows are development evidence."
        ),
        "thresholds_tuned": False,
        "live_alerts": False,
    }
