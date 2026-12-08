"""Causal sequence exactness and deliberate leakage injection."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.foundation.context import (
    build_chronos_batch,
    build_chronos_input_window,
)
from ml_research.ingest import ingest_export, load_processed_tables
from ml_research.phase16.native_obs import (
    MISSINGNESS_STATES,
    Measurement,
    NativeCgmPoint,
    NativeTrajectory,
    NativeTrioObservation,
    observed,
    project_native_view,
)
from ml_research.synthetic import generate_synthetic_export_xml


def _tables(
    events: list[int],
    avails: list[int],
    values: list[float],
    priorities: list[int] | None = None,
    offsets: list[int] | None = None,
    shifts: list[bool] | None = None,
) -> dict:
    n = len(events)
    order = sorted(range(n), key=lambda i: events[i])
    events = [events[i] for i in order]
    avails = [avails[i] for i in order]
    values = [values[i] for i in order]
    priorities = [1 if priorities is None else priorities[i] for i in order]
    offsets = [-480 if offsets is None else offsets[i] for i in order]
    shifts = [False if shifts is None else shifts[i] for i in order]
    raw = {
        "event_utc": list(events),
        "available_utc": list(avails),
        "glucose_mgdl": list(values),
        "source_name": ["Dexcom"] * n,
        "source_priority": list(priorities),
        "local_hour": [12.0] * n,
        "day_of_week": [2] * n,
        "is_tz_shift": list(shifts),
        "utc_offset_min": list(offsets),
    }
    return {
        "cgm": {
            "event_utc": list(events),
            "available_utc": list(avails),
            "glucose_mgdl": list(values),
            "utc_offset_min": list(offsets),
        },
        "cgm_raw": raw,
        "timezone_context": {"iana": "America/Los_Angeles"},
    }


def _equal(left: dict, right: dict) -> None:
    assert np.array_equal(left["target"], right["target"], equal_nan=True)
    for key in ("past_covariates", "future_covariates"):
        left_map = left.get(key) or {}
        right_map = right.get(key) or {}
        assert set(left_map) == set(right_map)
        for name in left_map:
            assert np.array_equal(
                left_map[name], right_map[name], equal_nan=True
            )


def test_incremental_matches_fresh_across_delay_duplicates_and_chunks() -> None:
    base = 1_700_000_000
    context = 64
    events: list[int] = []
    avails: list[int] = []
    values: list[float] = []
    priorities: list[int] = []
    for step in range(context + 12):
        if step % 17 == 0:
            continue
        event = base + step * 300
        events.append(event)
        avails.append(event + 90)
        values.append(100.0 + step)
        priorities.append(2)
        if step % 9 == 0:
            events.append(event + 20)
            avails.append(event + 20)
            values.append(140.0)
            priorities.append(1)
    delayed_event = base + 20 * 300
    events.append(delayed_event)
    avails.append(base + (context + 4) * 300)
    values.append(180.0)
    priorities.append(1)
    tables = _tables(events, avails, values, priorities)
    first = base + context * 300
    cutoffs = np.array([first + i * 300 for i in range(8)], dtype=np.int64)
    built = build_chronos_batch(
        tables, cutoffs, context_len=context, covariate_mode="cgm_only"
    )
    for cutoff, window in zip(cutoffs, built):
        fresh = build_chronos_input_window(
            tables, int(cutoff), context_len=context, covariate_mode="cgm_only"
        )
        _equal(window, fresh)
    left = build_chronos_batch(
        tables, cutoffs[:4], context_len=context, covariate_mode="cgm_only"
    )
    right = build_chronos_batch(
        tables, cutoffs[4:], context_len=context, covariate_mode="cgm_only"
    )
    _equal(left[-1], built[3])
    _equal(right[0], built[4])
    early = build_chronos_input_window(
        tables, int(cutoffs[0]), context_len=context, covariate_mode="cgm_only"
    )
    assert not np.any(np.nan_to_num(early["target"], nan=-1.0) == 180.0)
    later = build_chronos_input_window(
        tables, int(cutoffs[6]), context_len=context, covariate_mode="cgm_only"
    )
    assert np.any(np.isclose(later["target"], 180.0))


def test_missing_samples_stay_missing_and_future_rows_do_not_leak() -> None:
    base = 1_700_000_000
    events = [base + step * 300 for step in range(30) if step != 20]
    tables = _tables(events, events, [110.0] * len(events))
    cutoff = base + 24 * 300
    window = build_chronos_input_window(
        tables, cutoff, context_len=16, covariate_mode="cgm_only"
    )
    assert np.isnan(window["target"]).any()
    present = window["target"][np.isfinite(window["target"])]
    assert not np.any(np.isclose(present, 0.0))
    spiked = copy.deepcopy(tables)
    future = cutoff + 300
    spiked["cgm"]["event_utc"].append(future)
    spiked["cgm"]["available_utc"].append(future)
    spiked["cgm"]["glucose_mgdl"].append(400.0)
    spiked["cgm"]["utc_offset_min"].append(-480)
    for key, value in (
        ("event_utc", future),
        ("available_utc", future),
        ("glucose_mgdl", 400.0),
        ("source_name", "Dexcom"),
        ("source_priority", 1),
        ("local_hour", 12.0),
        ("day_of_week", 2),
        ("is_tz_shift", False),
        ("utc_offset_min", -480),
    ):
        spiked["cgm_raw"][key].append(value)
    order = sorted(
        range(len(spiked["cgm"]["event_utc"])),
        key=lambda i: spiked["cgm"]["event_utc"][i],
    )
    for table in (spiked["cgm"], spiked["cgm_raw"]):
        for key, values in list(table.items()):
            table[key] = [values[i] for i in order]
    again = build_chronos_input_window(
        spiked, cutoff, context_len=16, covariate_mode="cgm_only"
    )
    assert np.array_equal(window["target"], again["target"], equal_nan=True)


def test_workout_interval_appears_only_after_it_is_available() -> None:
    base = 1_700_000_000
    events = [base + step * 300 for step in range(40)]
    tables = _tables(events, events, [120.0] * len(events))
    end = base + 30 * 300
    start = end - 1200
    tables["workouts"] = {
        "start_utc": [start],
        "end_utc": [end],
        "available_utc": [end + 600],
        "total_kcal": [90.0],
    }
    hidden = build_chronos_input_window(
        tables, end, context_len=12, covariate_mode="workout"
    )
    shown = build_chronos_input_window(
        tables, end + 900, context_len=12, covariate_mode="workout"
    )
    assert np.all(np.isnan(hidden["past_covariates"]["workout_kcal"]))
    assert np.nanmax(shown["past_covariates"]["workout_kcal"]) > 0.0
    assert "future_glucose" not in shown.get("future_covariates", {})


def test_timezone_transition_keeps_future_covariates_on_the_calendar() -> None:
    base = 1_700_000_000
    events = [base + step * 300 for step in range(20)]
    offsets = [-480] * 10 + [-420] * 10
    shifts = [False] * 10 + [True] + [False] * 9
    tables = _tables(
        events, events, [115.0] * 20, offsets=offsets, shifts=shifts
    )
    window = build_chronos_input_window(
        tables,
        events[-1],
        context_len=12,
        prediction_steps=6,
        covariate_mode="circadian",
        iana_zone="America/Los_Angeles",
    )
    future = window["future_covariates"]
    assert set(future) <= {"tod_sin", "tod_cos", "dow_sin", "dow_cos"}
    # The offset change does not match one IANA zone, so the future
    # calendar stays missing instead of inventing a zone.
    assert np.isnan(future["tod_sin"]).all()
    past = window["past_covariates"]["tod_sin"]
    assert np.isfinite(past).any()


def test_native_contract_hides_future_points_and_missing_zeros() -> None:
    assert len(MISSINGNESS_STATES) == 6
    missing = Measurement("missing")
    assert missing.causal_value(0) is None
    zero = observed(0.0, availability_utc=10)
    assert zero.causal_value(9) is None
    assert zero.causal_value(10) == 0.0
    late = Measurement("delayed", 2.5, availability_utc=50)
    assert late.causal_value(49) is None
    assert late.causal_value(50) == 2.5
    withheld = Measurement("explicitly_withheld")
    assert withheld.causal_value(10_000) is None
    origin = 1_700_000_000
    record = NativeTrioObservation(
        record_id="n1",
        origin_timestamp_utc=origin,
        availability_timestamp_utc=origin,
        contract_version="aegis.native_obs.v1",
        cgm=(
            NativeCgmPoint(origin - 300, 110.0, "ok", origin - 300),
            NativeCgmPoint(origin + 300, 250.0, "ok", origin + 300),
        ),
        confirmed_insulin=Measurement("missing"),
        iob=Measurement("unknown_history"),
        cob=Measurement("unsupported"),
        sensitivity=Measurement("explicitly_withheld"),
        native_trajectories=(
            NativeTrajectory(
                "f1",
                "trio_iob",
                origin,
                5,
                (110.0, 112.0),
                True,
                origin,
            ),
        ),
        controller_provenance="synthetic",
        controller_state="observed",
    )
    view = project_native_view((record,), origin)
    assert [point["value_mg_dl"] for point in view[0]["cgm"]] == [110.0]
    assert view[0]["confirmed_insulin"] is None
    assert view[0]["insulin_state"] == "missing"
    hidden = project_native_view((record,), origin - 1)
    assert hidden == []


def test_feature_matrix_ignores_a_future_glucose_spike(tmp_path: Path) -> None:
    xml_path = tmp_path / "export.xml"
    manual = tmp_path / "manual.csv"
    out = tmp_path / "processed"
    generate_synthetic_export_xml(
        xml_path, days=3, seed=3, manual_csv_path=manual
    )
    cfg = Phase1Config()
    ingest_export(xml_path, out, cfg, manual_csv_path=manual)
    tables = load_processed_tables(out)
    cgm_events = tables["cgm"]["event_utc"]
    cutoff = np.array([int(cgm_events[len(cgm_events) // 2])], dtype=np.int64)
    base, _, _ = build_feature_matrix(tables, cutoff, cfg)
    spiked = copy.deepcopy(tables)
    t = int(cutoff[0])
    for idx, event in enumerate(spiked["cgm"]["event_utc"]):
        if event > t:
            spiked["cgm"]["glucose_mgdl"][idx] = 390.0
    again, _, _ = build_feature_matrix(spiked, cutoff, cfg)
    assert np.array_equal(base, again, equal_nan=True)
