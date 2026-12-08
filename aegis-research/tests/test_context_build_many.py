"""build_many must match independent windows under causal delay."""

from __future__ import annotations

import numpy as np

from ml_research.foundation.context import (
    CONTEXT_PREPROCESSING_VERSION,
    build_chronos_batch,
    build_chronos_input_window,
)

_HR = "HKQuantityTypeIdentifierHeartRate"
_STEPS = "HKQuantityTypeIdentifierStepCount"
_KCAL = "HKQuantityTypeIdentifierActiveEnergyBurned"
_SLEEP = "HKCategoryTypeIdentifierSleepAnalysis"


def _max_abs(left: np.ndarray, right: np.ndarray) -> float:
    both_nan = np.isnan(left) & np.isnan(right)
    delta = np.abs(np.asarray(left, dtype=np.float64) - right)
    delta[both_nan] = 0.0
    if not np.isfinite(delta).all():
        return float("inf")
    return float(np.max(delta))


def _assert_window_equal(left: dict, right: dict) -> None:
    assert np.array_equal(left["target"], right["target"], equal_nan=True)
    assert _max_abs(left["target"], right["target"]) == 0.0
    left_past = left.get("past_covariates") or {}
    right_past = right.get("past_covariates") or {}
    assert set(left_past) == set(right_past)
    for key in left_past:
        assert np.array_equal(left_past[key], right_past[key], equal_nan=True)
        assert _max_abs(left_past[key], right_past[key]) == 0.0
    left_fut = left.get("future_covariates") or {}
    right_fut = right.get("future_covariates") or {}
    assert set(left_fut) == set(right_fut)
    for key in left_fut:
        assert np.array_equal(left_fut[key], right_fut[key], equal_nan=True)
        assert _max_abs(left_fut[key], right_fut[key]) == 0.0


def _scenario_tables() -> tuple[dict, np.ndarray]:
    """256 consecutive cutoffs with delay, gaps, and a completing sleep."""
    base = 1_700_000_000
    context_len = 288
    n_cut = 256
    first = base + context_len * 300
    cutoffs = np.array(
        [first + i * 300 for i in range(n_cut)], dtype=np.int64
    )
    events: list[int] = []
    avails: list[int] = []
    values: list[float] = []
    prios: list[int] = []
    names: list[str] = []
    hours: list[float] = []
    dows: list[int] = []
    shifts: list[bool] = []
    offsets: list[int] = []
    # Off-grid readings, 60s delay, gaps, and a second source in some bins.
    for step in range(context_len + n_cut + 2):
        grid_t = base + step * 300
        if 40 <= step % 96 <= 46:
            continue
        event = grid_t - 30
        events.append(event)
        avails.append(event + 60)
        values.append(100.0 + (step % 17))
        prios.append(2)
        names.append("Dexcom")
        hours.append(float((step // 12) % 24))
        dows.append(int((step // (12 * 24)) % 7))
        shifts.append(False)
        offsets.append(-480)
        if step % 11 == 0:
            later = event + 40
            events.append(later)
            avails.append(later + 60)
            values.append(140.0 + (step % 5))
            prios.append(1)
            names.append("Trio")
            hours.append(float((step // 12) % 24))
            dows.append(int((step // (12 * 24)) % 7))
            shifts.append(False)
            offsets.append(-480)
    # A backfilled reading whose availability crosses mid-sequence.
    backfill_at = int(cutoffs[120])
    events.append(backfill_at - 18 * 300)
    avails.append(backfill_at)
    values.append(175.0)
    prios.append(1)
    names.append("Trio")
    hours.append(8.0)
    dows.append(2)
    shifts.append(False)
    offsets.append(-420)

    wear_types: list[str] = []
    wear_starts: list[int] = []
    wear_ends: list[int] = []
    wear_avails: list[int] = []
    wear_vals: list[float] = []
    for step in range(0, context_len + n_cut, 2):
        start = base + step * 300
        end = start + 60
        wear_types.append(_HR)
        wear_starts.append(start + 20)
        wear_ends.append(start + 20)
        wear_avails.append(end + 300)
        wear_vals.append(70.0 + (step % 9))
        wear_types.append(_STEPS)
        wear_starts.append(start)
        wear_ends.append(end)
        wear_avails.append(end + 300)
        wear_vals.append(12.0)
        if step % 4 == 0:
            wear_types.append(_KCAL)
            wear_starts.append(start)
            wear_ends.append(start + 120)
            wear_avails.append(start + 120 + 300)
            wear_vals.append(3.5)

    sleep_end = int(cutoffs[90])
    sleep_start = sleep_end - 6 * 3600
    wear_types.append(_SLEEP)
    wear_starts.append(sleep_start)
    wear_ends.append(sleep_end)
    wear_avails.append(sleep_end + 1800)
    wear_vals.append(360.0)

    workout_end = int(cutoffs[160])
    tables = {
        "cgm": {
            "event_utc": events,
            "available_utc": avails,
            "glucose_mgdl": values,
            "utc_offset_min": offsets,
        },
        "cgm_raw": {
            "event_utc": events,
            "available_utc": avails,
            "glucose_mgdl": values,
            "source_name": names,
            "source_priority": prios,
            "local_hour": hours,
            "day_of_week": dows,
            "is_tz_shift": shifts,
            "utc_offset_min": offsets,
        },
        "wearables": {
            "record_type": wear_types,
            "start_utc": wear_starts,
            "end_utc": wear_ends,
            "available_utc": wear_avails,
            "value": wear_vals,
        },
        "workouts": {
            "start_utc": [workout_end - 20 * 60],
            "end_utc": [workout_end],
            "available_utc": [workout_end + 300],
            "total_kcal": [80.0],
        },
        "timezone_context": {"iana": "America/Los_Angeles"},
    }
    return tables, cutoffs


def test_preprocessing_version_invalidates_the_sliding_cache() -> None:
    assert CONTEXT_PREPROCESSING_VERSION == "phase15_exact_v2"
    assert "phase15c_v1" not in CONTEXT_PREPROCESSING_VERSION


def test_build_many_matches_independent_windows_under_c1_delay() -> None:
    tables, cutoffs = _scenario_tables()
    for mode in ("cgm_only", "wearables"):
        built = build_chronos_batch(
            tables,
            cutoffs,
            context_len=288,
            prediction_steps=24,
            covariate_mode=mode,
            iana_zone="America/Los_Angeles",
        )
        assert len(built) == len(cutoffs)
        for cutoff, window in zip(cutoffs, built):
            fresh = build_chronos_input_window(
                tables,
                int(cutoff),
                context_len=288,
                prediction_steps=24,
                covariate_mode=mode,
                iana_zone="America/Los_Angeles",
            )
            _assert_window_equal(window, fresh)
    # A break in the cutoff cadence still matches, including the jump.
    jumped = np.array(
        [int(cutoffs[0]), int(cutoffs[0]) + 300, int(cutoffs[0]) + 900],
        dtype=np.int64,
    )
    jumped_built = build_chronos_batch(
        tables,
        jumped,
        context_len=288,
        prediction_steps=24,
        covariate_mode="wearables",
        iana_zone="America/Los_Angeles",
    )
    for cutoff, window in zip(jumped, jumped_built):
        fresh = build_chronos_input_window(
            tables,
            int(cutoff),
            context_len=288,
            prediction_steps=24,
            covariate_mode="wearables",
            iana_zone="America/Los_Angeles",
        )
        _assert_window_equal(window, fresh)
