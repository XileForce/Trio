"""Observation-level and outcome-level overlap of retained controls.

Returned summaries carry counts and day spans. They do not carry
origin timestamps.
"""

from __future__ import annotations

from typing import Any

import numpy as np

HORIZON_SECONDS = 48 * 300
LOOKBACK_SECONDS = 287 * 300

EVIDENCE_MODES = (
    "training",
    "dev_validation",
    "previously_inspected_holdout",
    "in_sample_replay",
    "post_freeze_replay",
    "genuine_prospective",
    "historical_holdout",
)


def range_summary(origins: np.ndarray, rows: np.ndarray) -> dict[str, Any]:
    """Counts and span for one row set. Times stay in the caller."""
    chosen = np.asarray(rows, dtype=np.int64)
    times = np.asarray(origins, dtype=np.int64)
    if chosen.size == 0:
        return {
            "n": 0,
            "span_days": 0.0,
            "independent_days": 0,
        }
    selected = np.sort(times[chosen])
    days = np.unique(selected // 86400)
    span = float(selected[-1] - selected[0]) / 86400.0
    return {
        "n": int(chosen.size),
        "span_days": round(span, 2),
        "independent_days": int(days.size),
    }


def observation_overlap(left: np.ndarray, right: np.ndarray) -> int:
    """Shared origin indexes. Empty inputs overlap by zero."""
    if left.size == 0 or right.size == 0:
        return 0
    return int(np.intersect1d(left, right).size)


def outcome_overlap(
    origins: np.ndarray,
    left_rows: np.ndarray,
    right_rows: np.ndarray,
    *,
    horizon_seconds: int = HORIZON_SECONDS,
) -> dict[str, int]:
    """Count left origins whose label window contains a right origin.

    The label window is ``(origin, origin + horizon]``. A purge longer
    than the horizon makes this count zero for a later split.
    """
    times = np.asarray(origins, dtype=np.int64)
    left = np.asarray(left_rows, dtype=np.int64)
    right = np.asarray(right_rows, dtype=np.int64)
    if left.size == 0 or right.size == 0:
        return {
            "left_origins_reaching_right": 0,
            "right_origins_inside_left": 0,
        }
    right_times = np.sort(times[right])
    left_times = times[left]
    start = np.searchsorted(right_times, left_times, side="right")
    stop = np.searchsorted(
        right_times, left_times + int(horizon_seconds), side="right"
    )
    reaching = int(np.sum(stop > start))
    # Right origins that sit strictly after a left origin and within horizon.
    left_sorted = np.sort(left_times)
    inside = 0
    for stamp in right_times:
        prior = int(np.searchsorted(left_sorted, stamp, side="left"))
        if prior > 0 and stamp - int(left_sorted[prior - 1]) <= int(
            horizon_seconds
        ):
            if stamp > int(left_sorted[prior - 1]):
                inside += 1
    return {
        "left_origins_reaching_right": reaching,
        "right_origins_inside_left": inside,
    }


def evidence_mode(
    *,
    in_training: bool,
    in_dev: bool,
    in_prior_holdout: bool,
    after_freeze: bool,
    forecast_recorded_before_outcome: bool,
) -> str:
    """One origin's evidence label. Training wins over later names."""
    if in_training:
        return "in_sample_replay"
    if in_dev:
        return "dev_validation"
    if after_freeze and forecast_recorded_before_outcome:
        return "genuine_prospective"
    if after_freeze:
        return "post_freeze_replay"
    if in_prior_holdout:
        return "previously_inspected_holdout"
    return "historical_holdout"


def corrected_rows(
    evaluation_rows: np.ndarray, forbidden_rows: np.ndarray
) -> np.ndarray:
    """Evaluation rows that are outside another model's train and dev sets."""
    evaluation = np.asarray(evaluation_rows, dtype=np.int64)
    forbidden = np.asarray(forbidden_rows, dtype=np.int64)
    if evaluation.size == 0 or forbidden.size == 0:
        return evaluation
    blocked = np.isin(evaluation, forbidden)
    return evaluation[~blocked]


def protocol_record(
    name: str,
    *,
    origins: np.ndarray,
    train_rows: np.ndarray,
    dev_rows: np.ndarray,
    evaluation_rows: np.ndarray,
    lookback_steps: int,
    horizon_steps: int,
    purge_seconds: int,
    embargo_steps: int,
    selection_rows: np.ndarray | None = None,
    calibration_rows: np.ndarray | None = None,
) -> dict[str, Any]:
    """Sanitized range card for one retained control."""
    selection = (
        np.asarray(selection_rows, dtype=np.int64)
        if selection_rows is not None
        else np.empty(0, dtype=np.int64)
    )
    calibration = (
        np.asarray(calibration_rows, dtype=np.int64)
        if calibration_rows is not None
        else np.empty(0, dtype=np.int64)
    )
    return {
        "control": name,
        "lookback_steps": int(lookback_steps),
        "horizon_steps": int(horizon_steps),
        "purge_seconds": int(purge_seconds),
        "embargo_steps": int(embargo_steps),
        "training": range_summary(origins, train_rows),
        "dev_validation": range_summary(origins, dev_rows),
        "model_selection": range_summary(origins, selection),
        "calibration": range_summary(origins, calibration),
        "evaluation": range_summary(origins, evaluation_rows),
        "observation_overlap_train_eval": observation_overlap(
            train_rows, evaluation_rows
        ),
        "observation_overlap_dev_eval": observation_overlap(
            dev_rows, evaluation_rows
        ),
        "outcome_overlap_train_eval": outcome_overlap(
            origins, train_rows, evaluation_rows
        ),
        "outcome_overlap_dev_eval": outcome_overlap(
            origins, dev_rows, evaluation_rows
        ),
    }
