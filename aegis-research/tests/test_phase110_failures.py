"""Wave 3 audits on synthetic rows. Personal series are not read."""

from __future__ import annotations

import numpy as np
import pytest

from ml_research.phase17.sequence_contract import build_causal_sequences
from ml_research.phase110.failures import (
    ENGINEERING_DEFECT,
    GENERALIZATION_FAILURE,
    UNRESOLVED,
    assert_native_scenarios_separate,
    describe_workout_flag,
    incumbent_workout_observed,
    judge_hybrid_failure,
    reference_forecasts,
    score_atlas,
    score_reference,
)

_BASE = 1_700_000_000


def _glucose(step: int, value: float = 120.0) -> dict[str, object]:
    event = _BASE + step * 300
    return {
        "event_utc": event,
        "available_utc": event,
        "glucose_mgdl": value,
        "utc_offset_min": -480,
        "local_hour": 12.0,
        "day_of_week": 2,
        "is_tz_shift": False,
        "source_priority": 3,
        "source_name": "sensor",
    }


def _tables(
    workouts: dict[str, list[object]],
    *,
    offset: int = -480,
) -> dict[str, object]:
    rows = [_glucose(step) for step in range(40)]
    for row in rows:
        row["utc_offset_min"] = offset
    cgm = {key: [row[key] for row in rows] for key in rows[0]}
    return {
        "cgm": cgm,
        "cgm_raw": {key: list(values) for key, values in cgm.items()},
        "insulin": {
            "start_utc": [],
            "end_utc": [],
            "available_utc": [],
            "units": [],
            "delivery_reason": [],
            "source_name": [],
            "is_suspend": [],
        },
        "meals": {
            "event_utc": [],
            "available_utc": [],
            "nutrient_type": [],
            "grams": [],
        },
        "manual_context": {
            "event_utc": [],
            "available_utc": [],
            "tag": [],
            "value": [],
        },
        "wearables": {
            "record_type": [],
            "start_utc": [],
            "end_utc": [],
            "available_utc": [],
            "value": [],
        },
        "workouts": workouts,
        "timezone_context": {"iana": "America/Los_Angeles"},
    }


def _empty_workouts() -> dict[str, list[object]]:
    return {
        "start_utc": [],
        "end_utc": [],
        "available_utc": [],
        "total_kcal": [],
    }


def _workouts(
    starts: list[int], ends: list[int], available: list[int]
) -> dict[str, list[object]]:
    return {
        "start_utc": starts,
        "end_utc": ends,
        "available_utc": available,
        "total_kcal": [100.0] * len(starts),
    }


def _batch(
    workouts: dict[str, list[object]],
    origins: list[int],
    offset: int = -480,
):
    tables = _tables(workouts, offset=offset)
    return build_causal_sequences(
        tables,
        np.asarray(origins, dtype=np.int64),
        contract="contextual",
        context_len=16,
    )


def _origin_pair(batch, index: int = -1) -> tuple[float, float]:
    elapsed = float(batch.channel("workout_elapsed_min")[0, index])
    since_name = "mins_since_workout_end"
    # The sequence stores the flag, not the minutes-since channel.
    del since_name
    observed = float(batch.channel("workout_observed")[0, index])
    return observed, elapsed


def test_missing_workout_is_not_inactivity() -> None:
    cutoff = _BASE + 15 * 300
    batch = _batch(_empty_workouts(), [cutoff])
    observed, elapsed = _origin_pair(batch)
    assert observed == 0.0
    assert not np.isfinite(elapsed)
    summary = describe_workout_flag(
        np.asarray([observed]), np.asarray([elapsed])
    )
    assert summary["missing_is_inactivity"] is False
    assert summary["missing_coded_as_zero_elapsed"] is False
    assert summary["incumbent_inputs_changed"] is False


def test_start_end_and_carry_forward() -> None:
    cutoff = _BASE + 20 * 300
    start = _BASE + 8 * 300
    end = _BASE + 14 * 300
    batch = _batch(_workouts([start], [end], [start]), [cutoff])
    elapsed = batch.channel("workout_elapsed_min")[0]
    observed = batch.channel("workout_observed")[0]
    grid = np.arange(cutoff - 15 * 300, cutoff + 1, 300)
    inside = int(np.flatnonzero(grid == start + 2 * 300)[0])
    assert observed[inside] == 1.0
    assert np.isfinite(elapsed[inside])
    assert np.isclose(elapsed[inside], 10.0)
    assert observed[-1] == 1.0
    assert not np.isfinite(elapsed[-1])


def test_later_workout_overwrites_overlap() -> None:
    cutoff = _BASE + 20 * 300
    grid = np.arange(cutoff - 15 * 300, cutoff + 1, 300)
    first = (int(grid[2]), int(grid[8]))
    second = (int(grid[4]), int(grid[12]))
    batch = _batch(
        _workouts(
            [first[0], second[0]],
            [first[1], second[1]],
            [first[0], second[0]],
        ),
        [cutoff],
    )
    elapsed = batch.channel("workout_elapsed_min")[0]
    overlap = int(np.flatnonzero(grid == grid[6])[0])
    assert np.isclose(elapsed[overlap], 10.0)


def test_stale_workout_keeps_the_flag_without_elapsed() -> None:
    cutoff = _BASE + 30 * 300
    end = cutoff - 20 * 300
    batch = _batch(_workouts([end - 600], [end], [end]), [cutoff])
    observed, elapsed = _origin_pair(batch)
    assert observed == 1.0
    assert not np.isfinite(elapsed)
    produced = incumbent_workout_observed(
        np.asarray([np.nan]), np.asarray([50.0])
    )
    assert produced[0] == 1.0


def test_retrospective_entry_stays_hidden_until_available() -> None:
    early = _BASE + 20 * 300
    start = early - 8 * 300
    end = early - 4 * 300
    available = early + 300
    workouts = _workouts([start], [end], [available])
    hidden = _batch(workouts, [early])
    visible = _batch(workouts, [available + 300])
    hidden_flag, hidden_elapsed = _origin_pair(hidden)
    visible_flag, visible_elapsed = _origin_pair(visible)
    assert hidden_flag == 0.0
    assert not np.isfinite(hidden_elapsed)
    assert visible_flag == 1.0
    assert not np.isfinite(visible_elapsed)


def test_future_workout_does_not_leak() -> None:
    cutoff = _BASE + 20 * 300
    start = cutoff + 600
    workouts = _workouts([start], [start + 1800], [cutoff - 300])
    batch = _batch(workouts, [cutoff])
    observed, elapsed = _origin_pair(batch)
    assert observed == 0.0
    assert not np.isfinite(elapsed)


def test_timezone_offset_does_not_move_the_utc_workout() -> None:
    cutoff = _BASE + 20 * 300
    start = cutoff - 6 * 300
    workouts = _workouts([start], [cutoff + 600], [start])
    west = _batch(workouts, [cutoff], offset=-480)
    east = _batch(workouts, [cutoff], offset=-300)
    assert np.allclose(
        west.channel("workout_elapsed_min"),
        east.channel("workout_elapsed_min"),
        equal_nan=True,
    )
    assert np.array_equal(
        west.channel("workout_observed"),
        east.channel("workout_observed"),
    )


def test_holdout_pattern_does_not_change_incumbent_inputs() -> None:
    observed = np.ones(8)
    elapsed = np.full(8, np.nan)
    summary = describe_workout_flag(observed, elapsed)
    assert summary["fraction_true"] == 1.0
    assert summary["fraction_true_with_elapsed_missing"] == 1.0
    assert summary["incumbent_inputs_changed"] is False
    assert "contextual LSTM channel workout_observed" in summary[
        "dependents"
    ]


def _evidence(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "cache_max_abs": 0.0,
        "sentinel_center": 999.0,
        "sentinel_scale": 1.0,
        "real_minutes_mae": 167.7595,
        "sentinel_row_mae": 72.9873,
        "stored_probe_mae": 271.1071,
        "tabular_missing_mae": 34.3337,
        "peer_mae": 25.9378,
        "peer_in_glucose_range": True,
        "predictions_in_glucose_range": False,
    }
    base.update(overrides)
    return base


def test_collapsed_sentinel_is_an_engineering_defect() -> None:
    judged = judge_hybrid_failure(_evidence())
    assert judged["verdict"] == ENGINEERING_DEFECT
    assert judged["reason"] == "collapsed_sentinel_scale"
    assert judged["promoted"] is False
    assert judged["retrained"] is False
    assert "hybrid_lstm point and quantile caches" in judged["invalidates"]
    assert "equal_weight_baseline" in judged["does_not_invalidate"]
    assert "phase19_baseline_epoch" in judged["does_not_invalidate"]


def test_glucose_range_shift_is_generalization() -> None:
    judged = judge_hybrid_failure(
        _evidence(
            sentinel_center=40.0,
            sentinel_scale=12.0,
            real_minutes_mae=40.0,
            sentinel_row_mae=30.0,
            stored_probe_mae=40.0,
            tabular_missing_mae=39.0,
            predictions_in_glucose_range=True,
        )
    )
    assert judged["verdict"] == GENERALIZATION_FAILURE
    assert judged["invalidates"] == []


def test_incomplete_evidence_stays_unresolved() -> None:
    evidence = _evidence()
    del evidence["tabular_missing_mae"]
    judged = judge_hybrid_failure(evidence)
    assert judged["verdict"] == UNRESOLVED
    assert "tabular_missing_mae" in judged["missing"]


def test_atlas_refuses_inferred_labels_and_scores_a_mask() -> None:
    truth = np.tile(np.linspace(100, 140, 8), (24, 1))
    pred = truth + 5.0
    origins = np.arange(24, dtype=np.int64) * 300 + _BASE
    with pytest.raises(ValueError, match="inferred"):
        score_atlas(
            truth,
            pred,
            origins,
            {"alcohol_effect": np.ones(24, dtype=bool)},
        )
    scored = score_atlas(
        truth,
        pred,
        origins,
        {"rapidly_rising": np.ones(24, dtype=bool)},
    )
    group = scored["groups"]["rapidly_rising"]
    assert group["n_origins"] == 24
    assert group["path"]["mae"] == 5.0
    assert scored["concentration"]["share_of_absolute_error"] == 1.0


def test_references_do_not_pool_a_short_path() -> None:
    history = np.tile(np.linspace(90, 120, 16), (24, 1))
    observed = np.ones_like(history)
    forecasts = reference_forecasts(history, observed, 8)
    assert forecasts["persistence"].shape == (24, 8)
    assert np.allclose(forecasts["persistence"][:, 0], 120.0)
    truth = np.tile(np.linspace(120, 150, 8), (24, 1))
    origins = np.arange(24, dtype=np.int64) * 300 + _BASE
    short = np.full_like(truth, np.nan)
    short[:, 1] = truth[:, 1]
    short[:, 3] = truth[:, 3] + 4.0
    scored = score_reference(truth, short, origins)
    assert scored["pooled_with_full_horizon"] is False
    assert scored["emitted_steps"] == [1, 3]
    assert scored["path"]["mae"] == 2.0
    full = score_reference(truth, forecasts["persistence"], origins)
    assert full["pooled_with_full_horizon"] is True


def test_native_scenarios_stay_separate() -> None:
    assert_native_scenarios_separate(reconstructed=False, pooled=False)
    with pytest.raises(RuntimeError, match="separate"):
        assert_native_scenarios_separate(reconstructed=True, pooled=False)
