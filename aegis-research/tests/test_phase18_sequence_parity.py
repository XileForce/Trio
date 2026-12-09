"""Optimized sequences match the reference, including bitemporal cases."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from ml_research.foundation.context import _preindex_wearables
from ml_research.phase17.provenance_cache import ProvenanceCache
from ml_research.phase17.sequence_contract import build_causal_sequences
from ml_research.phase18.materialize import write_chunked_sequences
from ml_research.phase18.sequence_builder import (
    build_optimized_sequences,
    fast_preindex_wearables,
)
from ml_research.phase18.sequence_profile import (
    STAGE_NAMES,
    profile_sequence_construction,
)

_HR = "HKQuantityTypeIdentifierHeartRate"
_STEPS = "HKQuantityTypeIdentifierStepCount"
_BASE = 1_700_000_000


def _column(rows: int, value: object) -> list:
    return [value for _ in range(rows)]


def _glucose_row(
    event: int,
    value: float,
    *,
    available: int | None = None,
    offset: int = -480,
    shift: bool = False,
) -> dict[str, object]:
    return {
        "event_utc": event,
        "available_utc": event if available is None else available,
        "glucose_mgdl": value,
        "utc_offset_min": offset,
        "local_hour": 12.0,
        "day_of_week": 2,
        "is_tz_shift": shift,
        "source_priority": 3,
        "source_name": "sensor",
    }


def _tables() -> dict:
    rows = []
    for step in range(40):
        event = _BASE + step * 300
        offset = -420 if step >= 20 else -480
        rows.append(
            _glucose_row(
                event,
                float("nan") if step == 7 else 100.0 + step,
                offset=offset,
                shift=step == 20,
            )
        )
    hidden = _BASE + 30 * 300
    rows.append(
        _glucose_row(hidden, 321.0, available=hidden + 900, offset=-420)
    )
    rows.append(_glucose_row(_BASE + 10 * 300, 80.0, offset=-480))
    rows[-1]["source_priority"] = 1
    cgm = {key: [row[key] for row in rows] for key in rows[0]}
    raw_rows = list(rows)
    raw_rows.append(
        _glucose_row(_BASE + 10 * 300, 80.0, offset=-480)
    )
    raw_rows[-1]["source_priority"] = 9
    raw_rows[-1]["source_name"] = "revision"
    cgm_raw = {key: [row[key] for row in raw_rows] for key in raw_rows[0]}
    wear_start = [
        _BASE + 4 * 300,
        _BASE + 12 * 300,
        _BASE + 18 * 300,
    ]
    return {
        "cgm": cgm,
        "cgm_raw": cgm_raw,
        "insulin": {
            "start_utc": [_BASE + 8 * 300],
            "end_utc": [_BASE + 9 * 300],
            "available_utc": [_BASE + 8 * 300],
            "units": [0.4],
            "delivery_reason": ["basal"],
            "source_name": ["Trio"],
            "is_suspend": [0],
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
            "record_type": [_HR, _STEPS, _HR],
            "start_utc": wear_start,
            "end_utc": [item + 300 for item in wear_start],
            "available_utc": [
                wear_start[0],
                wear_start[1] + 5000,
                wear_start[2],
            ],
            "value": [70.0, 400.0, 66.0],
        },
        "workouts": {
            "start_utc": [_BASE + 6 * 300],
            "end_utc": [_BASE + 14 * 300],
            "available_utc": [_BASE + 20 * 300],
            "total_kcal": [120.0],
        },
        "timezone_context": {"iana": "America/Los_Angeles"},
    }


def _assert_match(
    tables: dict, origins: np.ndarray, contract: str, context_len: int
) -> None:
    reference = build_causal_sequences(
        tables, origins, contract=contract, context_len=context_len
    )
    optimized = build_optimized_sequences(
        tables, origins, contract=contract, context_len=context_len
    )
    assert optimized.values.shape == reference.values.shape
    assert optimized.channel_names == reference.channel_names
    assert np.array_equal(
        optimized.values, reference.values, equal_nan=True
    )


def test_fast_preindex_matches_the_reference_order() -> None:
    wear = {
        "record_type": [_STEPS, _HR, "ignored", _HR, _STEPS],
        "start_utc": [30, 10, 15, 5, 20],
        "end_utc": [40, 10, 15, 9, 18],
        "available_utc": [30, 10, 15, -1, 25],
        "value": [1.5, 60.0, 3.0, 50.0, 2.5],
    }
    assert fast_preindex_wearables(wear) == _preindex_wearables(wear)


def test_adversarial_windows_match_the_reference() -> None:
    tables = _tables()
    origins = np.array(
        [_BASE + 15 * 300, _BASE + 24 * 300, _BASE + 36 * 300],
        dtype=np.int64,
    )
    for contract in ("cgm_only", "contextual", "contextual_treatment"):
        _assert_match(tables, origins, contract, 16)
    _assert_match(tables, origins[:1], "contextual", 32)
    shared_cgm = build_optimized_sequences(
        tables, origins, contract="cgm_only", context_len=16
    )
    shared_context = build_optimized_sequences(
        tables, origins, contract="contextual", context_len=16
    )
    assert np.array_equal(
        shared_cgm.values[:, :, 0],
        shared_context.values[:, :, 0],
        equal_nan=True,
    )


def test_shorter_context_is_not_a_slice_of_the_longer_window() -> None:
    cutoff = _BASE + 20_000
    rows = [
        _glucose_row(cutoff - 3100, 101.0),
        _glucose_row(cutoff - 2950, 222.0),
    ]
    rows[0]["source_priority"] = 1
    rows[1]["source_priority"] = 9
    for step in range(8):
        rows.append(_glucose_row(cutoff - (8 - step) * 300, 110.0 + step))
    cgm = {key: [row[key] for row in rows] for key in rows[0]}
    tables = _tables()
    tables["cgm"] = cgm
    tables["cgm_raw"] = cgm
    origins = np.array([cutoff], dtype=np.int64)
    short = build_optimized_sequences(
        tables, origins, contract="cgm_only", context_len=8
    )
    long = build_optimized_sequences(
        tables, origins, contract="cgm_only", context_len=16
    )
    reference = build_causal_sequences(
        tables, origins, contract="cgm_only", context_len=8
    )
    assert np.array_equal(short.values, reference.values, equal_nan=True)
    assert not np.array_equal(
        short.values[0], long.values[0, -8:, :], equal_nan=True
    )


def test_origin_order_and_incremental_extension_stay_causal() -> None:
    tables = _tables()
    origins = np.array(
        [_BASE + 18 * 300, _BASE + 28 * 300, _BASE + 34 * 300],
        dtype=np.int64,
    )
    ordered = build_optimized_sequences(
        tables, origins, contract="contextual", context_len=12
    )
    permutation = np.array([2, 0, 1])
    shuffled = build_optimized_sequences(
        tables,
        origins[permutation],
        contract="contextual",
        context_len=12,
    )
    assert np.array_equal(
        ordered.values[permutation], shuffled.values, equal_nan=True
    )
    extended = _tables()
    for name in ("cgm", "cgm_raw"):
        order = np.argsort(
            np.asarray(extended[name]["event_utc"], dtype=np.int64),
            kind="mergesort",
        )
        for key, values in list(extended[name].items()):
            extended[name][key] = [values[int(i)] for i in order]
    before = build_optimized_sequences(
        extended, origins[:2], contract="cgm_only", context_len=12
    )
    visible_at = int(origins[1])
    late = _glucose_row(
        visible_at - 300,
        250.0,
        available=int(origins[0]) + 300,
        offset=-420,
    )
    late["source_priority"] = 1
    late["source_name"] = "late"
    for name in ("cgm", "cgm_raw"):
        events = extended[name]["event_utc"]
        index = 0
        while index < len(events) and int(events[index]) <= late["event_utc"]:
            index += 1
        for key, value in late.items():
            extended[name][key].insert(index, value)
    after = build_optimized_sequences(
        extended, origins[:2], contract="cgm_only", context_len=12
    )
    reference = build_causal_sequences(
        extended, origins[:2], contract="cgm_only", context_len=12
    )
    assert np.array_equal(before.values[0], after.values[0], equal_nan=True)
    assert not np.array_equal(
        before.values[1], after.values[1], equal_nan=True
    )
    assert np.array_equal(after.values, reference.values, equal_nan=True)


def test_chunk_boundaries_resume_and_match_one_shot(tmp_path: Path) -> None:
    tables = _tables()
    origins = np.array(
        [_BASE + step * 300 for step in (16, 20, 24, 28, 32, 36, 38)],
        dtype=np.int64,
    )
    written = write_chunked_sequences(
        tables,
        origins,
        tmp_path / "seq",
        contract="contextual",
        context_len=12,
        chunk_rows=3,
    )
    assert written["resumed_complete"] is False
    stored = np.load(tmp_path / "seq" / f"{written['cache_key']}.mmap")
    one_shot = build_optimized_sequences(
        tables, origins, contract="contextual", context_len=12
    )
    assert np.array_equal(stored, one_shot.values, equal_nan=True)
    again = write_chunked_sequences(
        tables,
        origins,
        tmp_path / "seq",
        contract="contextual",
        context_len=12,
        chunk_rows=3,
    )
    assert again["resumed_complete"] is True
    profile = profile_sequence_construction(
        tables,
        origins[:2],
        ProvenanceCache(tmp_path / "profile"),
        contract="contextual",
        context_len=12,
    )
    assert profile["parity_max_abs_diff"] == 0.0
    for side in ("cold", "warm"):
        stages = profile[side]["optimized_stages"]
        assert list(stages) == list(STAGE_NAMES)


def test_local_history_sample_matches_the_reference() -> None:
    root = Path(__file__).resolve().parents[1]
    processed = root / "data_local" / "processed" / "cgm.parquet"
    if not processed.is_file():
        pytest.skip("Local processed history is not in this workspace.")
    from ml_research.ingest import load_processed_tables

    tables = load_processed_tables(processed.parent)
    events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    positions = np.linspace(800, events.size - 80, 6).astype(np.int64)
    origins = events[positions]
    _assert_match(tables, origins, "contextual", 32)
    _assert_match(tables, origins[:1], "cgm_only", 96)
    wear = tables.get("wearables") or {}
    if wear.get("record_type"):
        left = fast_preindex_wearables(wear)
        right = _preindex_wearables(wear)

        def _digest(index: dict) -> str:
            digest = hashlib.sha256()
            for key in sorted(index):
                packed = index[key]
                if not isinstance(packed, tuple) or len(packed) != 5:
                    continue
                starts, ends, avails, values, lookback = packed
                digest.update(key.encode("utf-8"))
                digest.update(np.asarray(starts, dtype=np.int64).tobytes())
                digest.update(np.asarray(ends, dtype=np.int64).tobytes())
                digest.update(np.asarray(avails, dtype=np.int64).tobytes())
                digest.update(np.asarray(values, dtype=np.float64).tobytes())
                digest.update(str(int(lookback)).encode("utf-8"))
            return digest.hexdigest()

        assert _digest(left) == _digest(right)
        assert list(left.get("sl_category") or []) == list(
            right.get("sl_category") or []
        )
