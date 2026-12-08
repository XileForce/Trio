"""Causal sequence channels, leakage, and non-empty cohorts."""

from __future__ import annotations

import numpy as np
import torch

from ml_research.phase16.sequence_challengers import (
    CompactLSTM,
    ExplicitPatchTST,
    build_multivariate_sequence,
)
from ml_research.phase17.provenance_cache import (
    ProvenanceCache,
    current_dependency_versions,
)
from ml_research.phase17.sequence_contract import (
    CGM_CHANNELS,
    build_causal_sequences,
    build_or_load_shared_sequence_cache,
    verify_cohorts,
)

_HR = "HKQuantityTypeIdentifierHeartRate"
_BASE = 1_700_000_000


def _glucose(start: int, steps: int, value: float = 110.0) -> dict:
    events = [start + step * 300 for step in range(steps)]
    return {
        "event_utc": events,
        "available_utc": list(events),
        "glucose_mgdl": [value + step for step in range(steps)],
        "utc_offset_min": [-480] * steps,
        "local_hour": [12.0] * steps,
        "day_of_week": [2] * steps,
        "is_tz_shift": [False] * steps,
    }


def _basal(start: int, steps: int) -> dict:
    starts = [start + step * 300 for step in range(steps)]
    return {
        "start_utc": starts,
        "end_utc": [item + 300 for item in starts],
        "available_utc": list(starts),
        "units": [0.08] * steps,
        "delivery_reason": ["basal"] * steps,
        "source_name": ["Trio"] * steps,
        "is_suspend": [0] * steps,
    }


def _tables() -> tuple[dict, int, int]:
    partial = _BASE
    complete = _BASE + 86400
    glucose = _glucose(partial - 20 * 300, 40, 100.0)
    later = _glucose(complete - 20 * 300, 40, 140.0)
    for key, values in later.items():
        glucose[key].extend(values)
    hidden_at = complete - 900
    glucose["event_utc"].append(hidden_at)
    glucose["available_utc"].append(complete + 30)
    glucose["glucose_mgdl"].append(321.0)
    glucose["utc_offset_min"].append(-480)
    glucose["local_hour"].append(12.0)
    glucose["day_of_week"].append(2)
    glucose["is_tz_shift"].append(False)
    insulin = _basal(complete - 6 * 3600, 72)
    insulin["start_utc"].append(complete - 600)
    insulin["end_utc"].append(complete - 600)
    insulin["available_utc"].append(complete - 600)
    insulin["units"].append(2.0)
    insulin["delivery_reason"].append("bolus")
    insulin["source_name"].append("Trio")
    insulin["is_suspend"].append(0)
    insulin["start_utc"].append(partial - 600)
    insulin["end_utc"].append(partial - 600)
    insulin["available_utc"].append(partial - 600)
    insulin["units"].append(1.5)
    insulin["delivery_reason"].append("bolus")
    insulin["source_name"].append("Trio")
    insulin["is_suspend"].append(0)
    tables = {
        "cgm": glucose,
        "insulin": insulin,
        "meals": {
            "event_utc": [complete - 900, complete + 600],
            "available_utc": [complete - 900, complete + 600],
            "nutrient_type": ["carbs_g", "carbs_g"],
            "grams": [30.0, 80.0],
        },
        "manual_context": {
            "event_utc": [],
            "available_utc": [],
            "tag": [],
            "value": [],
        },
        "wearables": {
            "record_type": [_HR],
            "start_utc": [complete - 300],
            "end_utc": [complete - 300],
            "available_utc": [complete - 300],
            "value": [88.0],
        },
        "workouts": {
            "start_utc": [],
            "end_utc": [],
            "available_utc": [],
            "total_kcal": [],
        },
        "timezone_context": {"iana": "America/Los_Angeles"},
    }
    return tables, partial, complete


def test_cohorts_are_nonempty_and_channels_stay_distinct() -> None:
    tables, partial, complete = _tables()
    origins = np.asarray([partial, complete], dtype=np.int64)
    report = verify_cohorts(tables, origins, context_len=16)
    assert report["cgm_only_n"] == 2
    assert report["contextual_n"] == 1
    assert report["cgm_only_channels"] == list(CGM_CHANNELS)
    assert "hr" not in report["cgm_only_channels"]
    assert "hr" in report["contextual_channels"]
    contextual = build_causal_sequences(
        tables, origins, contract="contextual", context_len=16
    )
    assert contextual.cgm_only_mask.tolist() == [True, True]
    assert contextual.contextual_mask.tolist() == [False, True]
    hr = contextual.channel("hr")
    assert np.all(np.isnan(hr[0]))
    assert np.any(np.isfinite(hr[1]))


def test_future_and_delayed_inputs_do_not_enter_the_sequence() -> None:
    tables, _partial, complete = _tables()
    origins = np.asarray([complete], dtype=np.int64)
    before = build_causal_sequences(
        tables, origins, contract="contextual_treatment", context_len=16
    )
    leaked = {}
    for key, columns in tables.items():
        if key == "timezone_context":
            leaked[key] = dict(columns)
            continue
        leaked[key] = {
            col: list(values) for col, values in columns.items()
        }
    leaked["cgm"]["event_utc"].append(complete + 300)
    leaked["cgm"]["available_utc"].append(complete + 300)
    leaked["cgm"]["glucose_mgdl"].append(999.0)
    leaked["cgm"]["utc_offset_min"].append(-480)
    leaked["cgm"]["local_hour"].append(12.0)
    leaked["cgm"]["day_of_week"].append(2)
    leaked["cgm"]["is_tz_shift"].append(False)
    leaked["insulin"]["start_utc"].append(complete + 300)
    leaked["insulin"]["end_utc"].append(complete + 300)
    leaked["insulin"]["available_utc"].append(complete + 300)
    leaked["insulin"]["units"].append(9.0)
    leaked["insulin"]["delivery_reason"].append("bolus")
    leaked["insulin"]["source_name"].append("Trio")
    leaked["insulin"]["is_suspend"].append(0)
    leaked["wearables"]["record_type"].append(_HR)
    leaked["wearables"]["start_utc"].append(complete + 300)
    leaked["wearables"]["end_utc"].append(complete + 300)
    leaked["wearables"]["available_utc"].append(complete + 300)
    leaked["wearables"]["value"].append(140.0)
    after = build_causal_sequences(
        leaked, origins, contract="contextual_treatment", context_len=16
    )
    assert np.array_equal(before.values, after.values, equal_nan=True)
    glucose = before.channel("glucose")
    assert 321.0 not in set(np.round(glucose[np.isfinite(glucose)], 3))
    assert 999.0 not in glucose
    assert np.any(np.isnan(before.values))


def test_missing_treatment_is_not_zero_and_native_fields_are_absent() -> None:
    tables, partial, complete = _tables()
    origins = np.asarray([partial, complete], dtype=np.int64)
    batch = build_multivariate_sequence(
        tables, origins, contract="contextual_treatment", context_len=16
    )
    assert batch.treatment_eligible_mask.tolist() == [False, True]
    insulin = batch.channel("insulin_units")
    meals = batch.channel("meal_carbs")
    assert np.all(np.isnan(insulin[0]))
    assert not np.any(insulin[0] == 0.0)
    assert np.all(batch.channel("insulin_withheld")[0] == 1.0)
    assert np.all(np.isnan(meals[0]))
    assert np.all(batch.channel("insulin_withheld")[1] == 0.0)
    assert np.all(batch.channel("insulin_observed")[1] == 1.0)
    assert float(np.nanmax(insulin[1])) > float(np.nanmin(insulin[1]))
    observed_meals = meals[1][batch.channel("meal_observed")[1] > 0]
    assert observed_meals.tolist() == [30.0]
    missing_meals = meals[1][batch.channel("meal_missing")[1] > 0]
    assert np.all(np.isnan(missing_meals))
    joined = " ".join(batch.channel_names)
    for banned in ("iob_u", "cob_g", "est_bgi", "est_pkpd"):
        assert banned not in joined


def test_shared_cache_hits_and_models_accept_the_layout(tmp_path) -> None:
    tables, partial, complete = _tables()
    origins = np.asarray([partial, complete], dtype=np.int64)
    cache = ProvenanceCache(tmp_path / "seq")
    versions = current_dependency_versions()
    hashes = {"sequence": "v1"}
    first, hit = build_or_load_shared_sequence_cache(
        cache,
        tables,
        origins,
        contract="cgm_only",
        context_len=16,
        availability_scenario="A_ORACLE",
        dependency_versions=versions,
        config_hashes=hashes,
    )
    second, hit_again = build_or_load_shared_sequence_cache(
        cache,
        tables,
        origins,
        contract="cgm_only",
        context_len=16,
        availability_scenario="A_ORACLE",
        dependency_versions=versions,
        config_hashes=hashes,
    )
    assert hit is False
    assert hit_again is True
    assert np.array_equal(first.values, second.values, equal_nan=True)
    _changed, changed_hit = build_or_load_shared_sequence_cache(
        cache,
        tables,
        origins,
        contract="cgm_only",
        context_len=16,
        availability_scenario="A_ORACLE",
        dependency_versions=versions,
        config_hashes=hashes,
        preprocessing_version="phase17_sequence_v2",
    )
    assert changed_hit is False
    stored = first.values
    assert np.any(np.isnan(stored))
    probe = np.where(np.isfinite(stored[:1]), stored[:1], 0.0).astype(
        np.float32
    )
    assert not np.array_equal(probe, stored[:1])
    channels = probe.shape[-1]
    lstm = CompactLSTM(
        n_channels=channels, hidden=8, n_layers=1, horizon=4
    )
    patch = ExplicitPatchTST(
        n_channels=channels,
        context_length=16,
        patch_size=4,
        d_model=8,
        n_heads=2,
        n_layers=1,
        horizon=4,
        channel_independent=True,
    )
    with torch.no_grad():
        lstm_out = lstm(torch.from_numpy(probe))
        patch_out = patch(torch.from_numpy(probe))
    assert lstm_out.shape == (1, 4, 3)
    assert patch_out.shape == (1, 4, 3)
