"""Phase 1.58A: Evaluation maturity-gate & origin-grid integrity tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ml_research.phase120.freeze_and_registry import (
    EvaluationHistoryRegistry,
    load_research_freeze_manifest,
)
from ml_research.phase120.new_export_eval import run_new_export_evaluation
from ml_research.phase147.trio_devicestatus_import import (
    audit_origin_grid_and_blocks,
    parse_trio_devicestatus_records,
)


def test_insufficient_maturity_blocks_independent_evaluation(
    tmp_path: Path,
) -> None:
    aegis_root = Path(__file__).resolve().parents[1]
    freeze = load_research_freeze_manifest(aegis_root)
    reg = EvaluationHistoryRegistry.initialize_from_workspace(aegis_root)
    min_o = reg.min_independent_origin_utc

    # Build synthetic snapshot with 2 days of 5-min CGM (>300 steps -> matured)
    n_pts = 2 * 288 + 60
    ev = [min_o - 288 * 300 + i * 300 for i in range(n_pts)]
    tbl_cgm = {
        "event_utc": ev,
        "available_utc": [t + 15 for t in ev],
        "glucose_mgdl": [120.0] * n_pts,
        "local_hour": [12.0] * n_pts,
        "day_of_week": [1] * n_pts,
        "utc_offset_min": [-480] * n_pts,
        "is_tz_shift": [False] * n_pts,
        "is_post_gap_warmup": [False] * n_pts,
        "is_anomalous_jump": [False] * n_pts,
    }
    import pyarrow as pa
    import pyarrow.parquet as pq

    snap = tmp_path / "snap_2d"
    snap.mkdir()
    pq.write_table(pa.table(tbl_cgm), snap / "cgm.parquet")
    pq.write_table(pa.table(tbl_cgm), snap / "cgm_canonical.parquet")
    pq.write_table(pa.table(tbl_cgm), snap / "cgm_raw.parquet")
    for empty_name, cols in (
        (
            "insulin.parquet",
            {
                "start_utc": pa.array([], pa.int64()),
                "end_utc": pa.array([], pa.int64()),
                "available_utc": pa.array([], pa.int64()),
                "units": pa.array([], pa.float64()),
                "delivery_reason": pa.array([], pa.string()),
            },
        ),
        (
            "meals.parquet",
            {
                "event_utc": pa.array([], pa.int64()),
                "available_utc": pa.array([], pa.int64()),
                "nutrient_type": pa.array([], pa.string()),
                "grams": pa.array([], pa.float64()),
            },
        ),
        (
            "manual_context.parquet",
            {
                "event_utc": pa.array([], pa.int64()),
                "available_utc": pa.array([], pa.int64()),
                "tag": pa.array([], pa.string()),
                "value": pa.array([], pa.float64()),
            },
        ),
        (
            "wearables.parquet",
            {
                "record_type": pa.array([], pa.string()),
                "start_utc": pa.array([], pa.int64()),
                "end_utc": pa.array([], pa.int64()),
                "available_utc": pa.array([], pa.int64()),
                "value": pa.array([], pa.float64()),
                "category": pa.array([], pa.string()),
            },
        ),
        (
            "workouts.parquet",
            {
                "start_utc": pa.array([], pa.int64()),
                "end_utc": pa.array([], pa.int64()),
                "available_utc": pa.array([], pa.int64()),
                "activity_type": pa.array([], pa.string()),
                "total_kcal": pa.array([], pa.float64()),
            },
        ),
    ):
        pq.write_table(pa.table(cols), snap / empty_name)

    reg_copy = EvaluationHistoryRegistry(
        dict(reg.state), tmp_path / "reg.json"
    )
    res = run_new_export_evaluation(
        aegis_root,
        snapshot_dir=snap,
        mode="evaluate",
        registry=reg_copy,
        is_synthetic=False,
        persist_registry=True,
        reproduce_mode=False,
    )
    assert res["status"] == "NEW_OBSERVATIONS_INSUFFICIENT_MATURITY"
    assert res["fits"] == 0
    assert res["recalibrations"] == 0
    assert res["inference_calls"] == 0
    assert res["maturity"]["n_matured_60m_origins"] > 0
    assert res["maturity"]["meets_retro_14d_20blocks"] is False
    assert not (tmp_path / "reg.json").exists()
    assert freeze["freeze_receipt_sha256"]


def test_audit_origin_grid_and_blocks_synthetic(tmp_path: Path) -> None:
    # CGM at t0 and t0+3600; forecast created at t0+7s
    entries = [
        {"dateString": "2026-12-14T10:00:00Z", "sgv": 120},
        {"dateString": "2026-12-14T11:00:00Z", "sgv": 125},
    ]
    epath = tmp_path / "entries.json"
    epath.write_text(json.dumps(entries), encoding="utf-8")

    records = [
        {
            "_id": "ns1",
            "created_at": "2026-12-14T10:00:15Z",
            "openaps": {
                "version": "1.0.2",
                "suggested": {
                    "id": "det-s1",
                    "timestamp": "2026-12-14T10:00:07Z",
                    "predBGs": {"IOB": [120, 121]},
                },
                "enacted": {
                    "id": "det-e1",
                    "timestamp": "2026-12-14T10:00:09Z",
                    "deliverAt": "2026-12-14T10:00:09Z",
                    "predBGs": {"IOB": [120, 121]},
                },
            },
        }
    ]
    parsed = parse_trio_devicestatus_records(records)
    meta_e = parsed["by_determination_type"]["enacted"]["metadata"][0]
    assert meta_e["determination_id"] == "det-e1"
    assert meta_e["raw_timestamp_str"] == "2026-12-14T10:00:09Z"

    audit = audit_origin_grid_and_blocks(parsed, epath)
    sug = audit["by_determination_type"]["suggested"]
    assert sug["exact_cgm_timestamp_matches"] == 0
    assert sug["cgm_lag_0_to_300s_matches"] == 1
    assert sug["cgm_to_forecast_lag_sec"] == {
        "min": 7,
        "median": 7.0,
        "max": 7,
    }
    assert sug["comparable_paired_6h_blocks"] == 1
    assert audit["suggested_vs_enacted"]["identical_curves"] == 1
    assert audit["suggested_vs_enacted"]["enacted_minus_suggested_sec"] == {
        "min": 2,
        "median": 2.0,
        "max": 2,
    }
    assert np.isfinite(1.0)
