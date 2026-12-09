"""Tests for Phase 1.16 Glooko ingestion, alignment, and reconciliation."""

from __future__ import annotations

import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from ml_research.phase116.glooko_ingest import (
    align_glooko_timestamps,
    build_apple_health_glooko_v1,
    discover_glooko_archive,
    parse_glooko_zip,
    reconcile_bolus_cross_source,
)


def _write_synth_glooko_zip(zpath: Path) -> None:
    cgm_csv = (
        "Name:Synthetic\n"
        "Timestamp,CGM Glucose Value (mg/dl),Serial Number\n"
        "2025-11-01 08:00,120,SN1\n"
        "2025-11-01 08:00,120,SN1\n"  # exact duplicate
        "2025-11-01 08:05,125,SN1\n"
        "2025-11-01 08:05,127,SN1\n"  # same ts/dev, different value
        "2025-11-02 01:30,130,SN1\n"  # DST fall-back ambiguous hour
        "2025-11-03 08:00,140,SN1\n"  # zero insulin day (missing period)
    )
    bolus_csv = (
        "Name:Synthetic\n"
        "Timestamp,Insulin Type,Blood Glucose Input (mg/dl),Carbs Input (g),"
        "Carbs Ratio,Insulin Delivered (U),Initial Delivery (U),"
        "Extended Delivery (U),Serial Number\n"
        "2025-11-01 08:00,Normal,120,30,10,3.0,,,SN1\n"
        "2025-11-01 08:00,Normal,120,0,10,1.0,,,SN1\n"  # simultaneous bolus
    )
    basal_csv = (
        "Name:Synthetic\n"
        "Timestamp,Insulin Type,Duration (minutes),Percentage (%),Rate,"
        "Insulin Delivered (U),Serial Number\n"
        "2025-11-01 00:00,Scheduled,60,100,0.8,,SN1\n"
        "2025-11-01 08:30,Suspend,30,0,0.0,,SN1\n"
    )
    daily_csv = (
        "Name:Synthetic\n"
        "Date,Total Bolus (U),Total Basal (U),Total Insulin (U),Serial Number\n"
        "2025-11-01,4.0,10.0,14.0,SN1\n"
    )
    empty_csv = "Name:Synthetic\nTimestamp,Notes\n"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("cgm_data_1.csv", cgm_csv)
        zf.writestr("Insulin data/bolus_data_1.csv", bolus_csv)
        zf.writestr("Insulin data/basal_data_1.csv", basal_csv)
        zf.writestr("Insulin data/insulin_data_1.csv", daily_csv)
        zf.writestr("Manual data/notes_data_1.csv", empty_csv)


def test_glooko_parse_dedup_basal_semantics_and_cache(tmp_path: Path) -> None:
    zp = tmp_path / "glooko_export" / "synth.zip"
    zp.parent.mkdir(parents=True)
    _write_synth_glooko_zip(zp)

    assert discover_glooko_archive(tmp_path, "synth.zip") == zp.resolve()

    cdir = tmp_path / "cache"
    res1 = parse_glooko_zip(zp, cache_dir=cdir)
    man = res1["manifest"]
    assert res1["cached"] is False
    assert man["inventory"]["cgm_data_1.csv"]["raw_rows"] == 6
    assert man["inventory"]["cgm_data_1.csv"]["exact_duplicates_removed"] == 1
    assert man["inventory"]["cgm_data_1.csv"]["canonical_rows"] == 5
    assert (
        man["inventory"]["cgm_data_1.csv"]["same_timestamp_additional_rows"]
        == 1
    )
    assert man["bolus_count"] == 2
    assert man["basal_scheduled_count"] == 1
    assert man["basal_suspend_count"] == 1
    assert man["daily_reconciliation"]["complete_bolus_days"] == 1
    assert man["missing_insulin_gaps"]["cgm_only_no_insulin_days_count"] == 2
    assert (
        res1["tables"]["basal_scheduled"]["is_schedule_proxy_only"][0] is True
    )

    # Second run on unchanged ZIP hits content-addressed cache
    res2 = parse_glooko_zip(zp, cache_dir=cdir)
    assert res2["cached"] is True


def test_glooko_timezone_dst_and_cross_source_reconciliation(
    tmp_path: Path,
) -> None:
    zp = tmp_path / "synth.zip"
    _write_synth_glooko_zip(zp)
    parsed = parse_glooko_zip(zp)

    tz_la = ZoneInfo("America/Los_Angeles")
    # Build Apple Health CGM matching 2025-11-01 08:00..08:05 LA time
    t_a = [
        int(datetime(2025, 11, 1, 8, 0, tzinfo=tz_la).timestamp()),
        int(datetime(2025, 11, 1, 8, 5, tzinfo=tz_la).timestamp()),
        int(datetime(2025, 11, 3, 8, 0, tzinfo=tz_la).timestamp()),
    ]
    align = align_glooko_timestamps(
        parsed["tables"]["cgm"]["naive_ts"].to_list(),
        parsed["tables"]["cgm"]["glucose_mgdl"].to_numpy(),
        np.array(t_a, dtype=np.int64),
        np.array([120.0, 125.0, 140.0]),
    )
    assert align["best_tz"] == "America/Los_Angeles"
    assert align["ambiguous_count"] == 1  # 2025-11-02 01:30 masked!
    assert align["aligned_utc"][3] == -1

    # Cross-source bolus deduplication: 3.0 U matches Apple, 1.0 U added
    rec = reconcile_bolus_cross_source(
        np.array([t_a[0]], dtype=np.int64),
        np.array([3.0]),
        np.array([t_a[0], t_a[0]], dtype=np.int64),
        np.array([3.0, 1.0]),
    )
    assert rec["matched_count"] == 1
    assert list(rec["glooko_only_mask"]) == [False, True]

    ap_dir = tmp_path / "apple_v2"
    ap_dir.mkdir()
    pl.DataFrame(
        {"event_utc": t_a, "glucose_mgdl": [120.0, 125.0, 140.0]}
    ).write_parquet(ap_dir / "cgm.parquet")
    pl.DataFrame(
        {
            "event_utc": [t_a[0]],
            "available_utc": [t_a[0]],
            "units": [3.0],
            "delivery_reason": ["bolus"],
            "source_name": ["Trio"],
        }
    ).write_parquet(ap_dir / "insulin.parquet")

    out_dir = tmp_path / "apple_health_glooko_v1"
    manifest = build_apple_health_glooko_v1(ap_dir, parsed, out_dir)
    assert manifest["glooko_bolus_added_count"] == 1
    assert (out_dir / "insulin_unified.parquet").is_file()
    assert (out_dir / "reconciliation_manifest.json").is_file()
