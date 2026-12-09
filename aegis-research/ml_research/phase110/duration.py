"""Evidence duration. Six-hour segments are not independent samples.

The elapsed-time block bootstrap stays the interval. This module does
not invent an effective sample size from a gap rule.
"""

from __future__ import annotations

from typing import Any

import numpy as np

GAP_SECONDS = 6 * 3600
PENDING = "PROSPECTIVE_VALIDATION_PENDING"

_DEPENDENCE = (
    "Adjacent origins share a forecast horizon, so successive rows are "
    "autocorrelated. The interval is an elapsed-time block bootstrap. "
    "A six-hour gap splits a contiguous run for description only. Those "
    "runs are not independent samples, and no effective sample size is "
    "claimed from them."
)


def evidence_duration(
    origins: np.ndarray,
    *,
    matured_targets: int = 0,
    eligible_origins: int | None = None,
) -> dict[str, Any]:
    """Count origins, days, gaps, and contiguous time."""
    times = np.unique(np.asarray(origins, dtype=np.int64))
    times.sort()
    n_origins = int(times.size)
    if eligible_origins is None:
        eligible = n_origins
    else:
        eligible = int(eligible_origins)
    if n_origins == 0:
        return _empty(matured_targets)
    gaps = np.diff(times.astype(np.int64))
    split = gaps > GAP_SECONDS
    n_gaps = int(np.sum(split))
    gap_total = int(np.sum(gaps[split])) if n_gaps else 0
    contiguous = _contiguous_seconds(times, split)
    days = {
        int(value) // 86400 for value in times.tolist()
    }
    return {
        "n_origins": n_origins,
        "n_eligible_origins": eligible,
        "n_matured_targets": int(matured_targets),
        "n_distinct_utc_days": len(days),
        "span_seconds": int(times[-1] - times[0]),
        "contiguous_duration_seconds": contiguous,
        "n_contiguous_runs": n_gaps + 1,
        "n_gaps_over_six_hours": n_gaps,
        "gap_seconds_over_six_hours": gap_total,
        "nonoverlapping_window_seconds": GAP_SECONDS,
        "six_hour_segments_are_independent_samples": False,
        "effective_sample_size": None,
        "effective_sample_size_claimed": False,
        "autocorrelation": _DEPENDENCE,
    }


def prospective_analysis_protocol() -> dict[str, Any]:
    """Later-review protocol. This does not promote a model."""
    return {
        "status": "FOR_LATER_REVIEW",
        "automatic_promotion": False,
        "study_started": False,
        "gate_1c": PENDING,
        "gate_1c_pass": False,
        "phone_export": "NOT_PERFORMED",
        "calibration_retuned_on_holdout": False,
        "dependence": _DEPENDENCE,
        "scoring_rule": (
            "Score a cell only after the outcome is available strictly "
            "after generation, on a shared eligible horizon. Abstention "
            "stays out of the point and interval scores."
        ),
    }


def _contiguous_seconds(times: np.ndarray, split: np.ndarray) -> int:
    if times.size == 1:
        return 0
    total = 0
    start = 0
    cuts = list(np.flatnonzero(split) + 1)
    cuts.append(int(times.size))
    for stop in cuts:
        total += int(times[stop - 1] - times[start])
        start = stop
    return total


def _empty(matured_targets: int) -> dict[str, Any]:
    return {
        "n_origins": 0,
        "n_eligible_origins": 0,
        "n_matured_targets": int(matured_targets),
        "n_distinct_utc_days": 0,
        "span_seconds": 0,
        "contiguous_duration_seconds": 0,
        "n_contiguous_runs": 0,
        "n_gaps_over_six_hours": 0,
        "gap_seconds_over_six_hours": 0,
        "nonoverlapping_window_seconds": GAP_SECONDS,
        "six_hour_segments_are_independent_samples": False,
        "effective_sample_size": None,
        "effective_sample_size_claimed": False,
        "autocorrelation": _DEPENDENCE,
    }
