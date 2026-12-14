"""Phase 1.51: Historical edge-case, acceptance, and provenance tests."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.phase18.sequence_builder import IndexedSequenceBuilder
from ml_research.phase129.reference_kit_builder import _empty_tables
from ml_research.phase147.run_owner_authorized_parity import (
    evaluate_preprocessing_acceptance,
)
from tests.test_phase150_historical_feature_preparation import (
    UNSUPPORTED_RAW_TREATMENT_FEATURES,
    _parity_binary,
    _to_swift_preparation,
)


def _edge_case_tables(base_ts: int = 1_800_100_000) -> dict[str, Any]:
    tbl = _empty_tables()
    # Irregular CGM sampling, gap (>2h), TZ shift, duplicate, conflicting prio
    offsets_sec = [
        -18_000,
        -17_640,  # 6m
        -17_400,  # 4m
        -9_000,   # >2h gap before this point -> warmup
        -8_700,
        -8_400,
        -1_800,
        -1_500,
        -1_200,
        -900,
        -600,
        -300,
        0,
    ]
    rows = []
    for idx, off in enumerate(offsets_sec):
        ev = base_ts + off
        avail = ev + (1_200 if idx == 9 else 20)  # idx 9 delayed beyond base_ts
        rows.append(
            {
                "event_utc": ev,
                "event_end_utc": ev,
                "hk_creation_utc": avail,
                "record_created_utc": avail,
                "first_observed_utc": avail,
                "available_utc": avail,
                "availability_source": "synthetic",
                "availability_confidence": "high",
                "availability_assumption": "synthetic",
                "record_revision": 1,
                "creation_delay_sec": avail - ev,
                "glucose_mgdl": 105.0 + idx * 3.0,
                "source_name": "synthetic_cgm",
                "source_priority": 2,
                "local_hour": (8.0 + (ev - (base_ts - 18_000)) / 3600.0) % 24.0,
                "day_of_week": 4,
                "utc_offset_min": -480 if idx < 6 else -420,
                "is_tz_shift": idx == 6,
                "prev_gap_sec": 300,
                "is_sensor_gap": False,
                "is_post_gap_warmup": False,
                "is_anomalous_jump": False,
            }
        )
    # Conflicting priority duplicate at base_ts - 600 (priority 0 wins over 2)
    dup = dict(rows[10])
    dup["source_priority"] = 0
    dup["glucose_mgdl"] = 142.0
    dup["available_utc"] = dup["event_utc"] + 25
    rows.append(dup)
    # Out-of-order insertion, then canonicalize cgm/cgm_raw
    rows.sort(key=lambda r: (r["event_utc"], -r["source_priority"]))

    for r in rows:
        for k in tbl["cgm"]:
            tbl["cgm"][k].append(r[k])
            tbl["cgm_canonical"][k].append(r[k])
        for k in tbl["cgm_raw"]:
            tbl["cgm_raw"][k].append(r[k])

    # Overlapping sleep intervals (AsleepCore + AsleepDeep) & InBed
    wear_rows = [
        (
            "HKCategoryTypeIdentifierSleepAnalysis",
            base_ts - 14_400,
            base_ts - 10_800,
            base_ts - 10_700,
            0.0,
            "AsleepCore",
        ),
        (
            "HKCategoryTypeIdentifierSleepAnalysis",
            base_ts - 12_600,
            base_ts - 9_000,
            base_ts - 8_900,
            0.0,
            "AsleepDeep",
        ),
        (
            "HKCategoryTypeIdentifierSleepAnalysis",
            base_ts - 14_400,
            base_ts - 9_000,
            base_ts - 8_900,
            0.0,
            "InBed",
        ),
    ]
    for rtype, s, e, av, val, cat in wear_rows:
        row = {
            "record_type": rtype,
            "start_utc": s,
            "end_utc": e,
            "event_end_utc": e,
            "hk_creation_utc": av,
            "record_created_utc": av,
            "first_observed_utc": av,
            "available_utc": av,
            "availability_source": "synthetic",
            "availability_confidence": "high",
            "availability_assumption": "synthetic",
            "record_revision": 1,
            "value": val,
            "category": cat,
            "source_name": "synthetic_watch",
        }
        for k in tbl["wearables"]:
            tbl["wearables"][k].append(row[k])

    # Workout boundary: ends exactly at base_ts (not active at base_ts)
    wk_row = {
        "start_utc": base_ts - 1_800,
        "end_utc": base_ts,
        "event_end_utc": base_ts,
        "hk_creation_utc": base_ts - 1_750,
        "record_created_utc": base_ts - 1_750,
        "first_observed_utc": base_ts - 1_750,
        "available_utc": base_ts - 1_750,
        "availability_source": "synthetic",
        "availability_confidence": "high",
        "availability_assumption": "synthetic",
        "record_revision": 1,
        "activity_type": "Cycling",
        "duration_min": 30.0,
        "total_kcal": 210.0,
        "source_name": "synthetic_watch",
    }
    for k in tbl["workouts"]:
        tbl["workouts"][k].append(wk_row[k])
    return tbl


def test_historical_edge_cases_differential() -> None:
    exe = _parity_binary()
    base_ts = 1_800_100_000
    tbl = _edge_case_tables(base_ts)
    cutoffs = np.array([base_ts, base_ts - 300], dtype=np.int64)

    mat, py_names, _ = build_feature_matrix(tbl, cutoffs, Phase1Config())
    seq = IndexedSequenceBuilder(tbl).build(
        cutoffs, contract="contextual", context_len=288
    )

    with tempfile.TemporaryDirectory() as td:
        req_path = Path(td) / "edge_req.json"
        req_path.write_text(
            json.dumps(
                {
                    "preparation": _to_swift_preparation(tbl),
                    "cutoffs": cutoffs.tolist(),
                }
            ),
            encoding="utf-8",
        )
        res = subprocess.run(
            [str(exe), "--prepare-offline", str(req_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    out = json.loads(res.stdout)
    supported = set(out["supportedRawFeatures"])
    for row_idx in range(len(cutoffs)):
        sw_row = out["featureRows"][row_idx]
        for col_idx, name in enumerate(py_names):
            if name in UNSUPPORTED_RAW_TREATMENT_FEATURES:
                continue
            assert name in supported
            py_val = float(mat[row_idx, col_idx])
            if np.isnan(py_val):
                assert name not in sw_row, f"Expected nil for {name}"
            else:
                assert abs(float(sw_row[name]) - py_val) <= 1e-5, name

    raw_swift = np.array(
        [
            [[np.nan if v is None else float(v) for v in row] for row in win]
            for win in out["rawContextWindows"]
        ],
        dtype=np.float64,
    )
    raw_py = seq.values.astype(np.float64)
    assert np.array_equal(np.isnan(raw_swift), np.isnan(raw_py))
    assert float(np.nanmax(np.abs(raw_swift - raw_py))) <= 1e-4


def test_preprocessing_acceptance_binary_mask_and_origin_guards() -> None:
    good = np.zeros((2, 288, 38), dtype=np.float64)
    good[:, :, 19:] = 1.0
    assert (
        evaluate_preprocessing_acceptance(
            good, good.copy(), expected_origins=2
        )["status"]
        == "PREPROCESSING_PARITY_PASS"
    )

    bad_origins = evaluate_preprocessing_acceptance(
        good, good.copy(), expected_origins=0
    )
    assert bad_origins["status"] == "PREPROCESSING_PARITY_FAIL"
    assert any("INVALID_EXPECTED_ORIGINS" in r for r in bad_origins["reasons"])

    nonbinary = good.copy()
    nonbinary[0, 0, 19] = 0.5
    res_nb = evaluate_preprocessing_acceptance(
        nonbinary, nonbinary.copy(), expected_origins=2
    )
    assert res_nb["status"] == "PREPROCESSING_PARITY_FAIL"
    assert "NONBINARY_SWIFT_OBSERVATION_MASK" in res_nb["reasons"]
    assert "NONBINARY_PYTHON_OBSERVATION_MASK" in res_nb["reasons"]
