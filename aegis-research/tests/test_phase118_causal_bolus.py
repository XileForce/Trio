"""Adversarial causal tests for Phase 1.18 Glooko v3 bolus semantics."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

from ml_research.phase116.glooko_ingest import parse_glooko_zip
from ml_research.phase118.glooko_v3_causal import (
    _sha256_file,
    build_apple_health_glooko_v3,
    compute_causal_bolus_features_v3,
    convert_naive_ts_with_segment_tz,
    verify_glooko_cache_integrity_v3,
)
from tests.test_phase116_glooko_ingest import _write_synth_glooko_zip


def test_future_bolus_and_delayed_availability_and_event_elapsed_time() -> None:
    # 2025-11-01 08:00..20:00 LA time
    tz = ZoneInfo("America/Los_Angeles")
    t_08 = int(datetime(2025, 11, 1, 8, 0, tzinfo=tz).timestamp())
    t_10 = t_08 + 7200
    t_14 = t_08 + 6 * 3600
    cov = [(t_08 - 7 * 3600, t_14 + 3600)]

    # Bolus 1 at 08:00 (2.0 U), delayed available_utc = 08:10 (+600s)
    # Bolus 2 at 14:00 (5.0 U, same-day future relative to 10:00)
    bol_1 = pl.DataFrame(
        {
            "event_utc": [t_08],
            "available_utc": [t_08 + 600],
            "units": [2.0],
        }
    )
    bol_12 = pl.DataFrame(
        {
            "event_utc": [t_08, t_14],
            "available_utc": [t_08 + 600, t_14],
            "units": [2.0, 5.0],
        }
    )
    origins = np.array([t_08 + 300, t_08 + 900, t_10], dtype=np.int64)

    f1, _ = compute_causal_bolus_features_v3(origins, bol_1, cov, delay_sec=0)
    f12, _ = compute_causal_bolus_features_v3(origins, bol_12, cov, delay_sec=0)

    # 1. Future same-day bolus at 14:00 must NOT alter 08:05..10:00 features
    assert np.allclose(f1, f12, equal_nan=True)

    # 2. Delayed bolus at 08:00 (avail=08:10) is excluded at 08:05
    assert f1[0, 0] == 0.0
    assert np.isnan(f1[0, 3])

    # 3. At 08:15 (avail=08:10 <= 08:15), elapsed uses event_utc (15m)
    assert f1[1, 0] == pytest.approx(2.0)
    assert f1[1, 3] == pytest.approx(15.0)

    # 4. At 10:00, 08:00 bolus is outside 30m (0.0), inside 2h (2.0)
    assert f1[2, 0] == 0.0
    assert f1[2, 1] == pytest.approx(2.0)


def test_dst_spring_forward_fallback_and_midnight_crossing() -> None:
    # Spring forward nonexistent 2025-03-09 02:30 in America/Los_Angeles
    u_none, st_none = convert_naive_ts_with_segment_tz(
        "2025-03-09 02:30", "America/Los_Angeles"
    )
    assert u_none is None and st_none == "dst_spring_nonexistent"

    # Fall back ambiguous 2025-11-02 01:30 in America/Los_Angeles
    u_amb, st_amb = convert_naive_ts_with_segment_tz(
        "2025-11-02 01:30", "America/Los_Angeles"
    )
    assert u_amb is None and st_amb == "dst_fallback_ambiguous"

    # Midnight crossing: bolus at 23:50 on Nov 1, origin at 00:10 on Nov 2
    tz = ZoneInfo("America/Los_Angeles")
    t_b = int(datetime(2025, 11, 1, 23, 50, tzinfo=tz).timestamp())
    t_o = t_b + 1200
    bol = pl.DataFrame(
        {"event_utc": [t_b], "available_utc": [t_b], "units": [1.5]}
    )
    cov = [(t_b - 7 * 3600, t_o + 3600)]
    f, _ = compute_causal_bolus_features_v3(
        np.array([t_o], dtype=np.int64), bol, cov
    )
    assert f[0, 0] == pytest.approx(1.5)
    assert f[0, 3] == pytest.approx(20.0)


def test_same_row_count_tampering_and_gap_masking(tmp_path: Path) -> None:
    zp = tmp_path / "synth.zip"
    _write_synth_glooko_zip(zp)
    parsed = parse_glooko_zip(zp, cache_dir=tmp_path / "gcache")
    cdir = Path(parsed["cache_dir"])

    # Record hashes in manifest, then tamper bolus.parquet with same row count
    man_p = cdir / "glooko_source_manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    man["table_parquet_sha256"] = {
        t: _sha256_file(cdir / f"{t}.parquet")
        for t in (
            "cgm",
            "bolus",
            "basal_scheduled",
            "basal_suspend",
            "daily_totals",
        )
        if (cdir / f"{t}.parquet").is_file()
    }
    man_p.write_text(json.dumps(man), encoding="utf-8")
    assert (
        verify_glooko_cache_integrity_v3(cdir)["manifest"]["status"]
        == "PROCESSED"
    )

    bol_df = pl.read_parquet(cdir / "bolus.parquet").with_columns(
        (pl.col("insulin_delivered_u") + 1.0).alias("insulin_delivered_u")
    )
    bol_df.write_parquet(cdir / "bolus.parquet")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_glooko_cache_integrity_v3(cdir)

    # Gap day produces NaN & avail=0 even when bolus exists before gap
    tz = ZoneInfo("America/Los_Angeles")
    t_gap = int(datetime(2025, 4, 15, 12, 0, tzinfo=tz).timestamp())
    cov = [(t_gap - 40 * 86400, t_gap - 30 * 86400)]
    f_gap, _ = compute_causal_bolus_features_v3(
        np.array([t_gap], dtype=np.int64), pl.DataFrame(), cov
    )
    assert np.isnan(f_gap[0, 0]) and f_gap[0, 4] == 0.0


def test_v3_builder_simultaneous_boluses_and_missing_basal(
    tmp_path: Path,
) -> None:
    zp = tmp_path / "synth.zip"
    _write_synth_glooko_zip(zp)
    parsed = parse_glooko_zip(zp, cache_dir=tmp_path / "gcache")
    cdir = Path(parsed["cache_dir"])
    ap_dir = tmp_path / "ap"
    ap_dir.mkdir()
    tz = ZoneInfo("America/Los_Angeles")
    t0 = int(datetime(2025, 11, 1, 8, 0, tzinfo=tz).timestamp())
    pl.DataFrame({"event_utc": [t0], "glucose_mgdl": [120.0]}).write_parquet(
        ap_dir / "cgm.parquet"
    )
    pl.DataFrame(
        {
            "start_utc": [t0],
            "available_utc": [t0],
            "units": [3.0],
            "delivery_reason": ["bolus"],
            "source_name": ["Trio"],
        }
    ).write_parquet(ap_dir / "insulin.parquet")

    out_v3 = tmp_path / "v3"
    man = build_apple_health_glooko_v3(ap_dir, cdir, out_v3)
    assert (
        man["actual_automated_basal_completeness"] == "PARTIAL_UNKNOWN_OMNIPOD5"
    )
    assert (out_v3 / "bolus_unified_v3.parquet").is_file()
