"""Phase 1.19 Wave 3 tests: full-path Glooko v4 coverage & fail-closed cache."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

from ml_research.phase118.glooko_v3_causal import (
    compute_causal_bolus_features_v3,
)
from ml_research.phase119.glooko_v4_causal import (
    _build_causal_coverage_intervals_v4,
    verify_glooko_cache_integrity_v4,
)


def _epoch_block_for_dt(dt: datetime) -> str:
    d = (dt.replace(tzinfo=None) - datetime(2022, 1, 1)).days
    return f"block_{d // 30:03d}"


def test_full_path_empty_day_future_bolus_does_not_alter_earlier_coverage() -> (
    None
):
    tz = ZoneInfo("America/Los_Angeles")
    dt_08 = datetime(2024, 7, 15, 8, 0, tzinfo=tz)
    dt_14 = datetime(2024, 7, 15, 14, 0, tzinfo=tz)
    t_08 = int(dt_08.timestamp())
    t_14 = int(dt_14.timestamp())

    seg_audit = {
        "segments": [
            {
                "segment": _epoch_block_for_dt(dt_08),
                "status": "ALIGNED_ELIGIBLE",
                "best_tz": "America/Los_Angeles",
            }
        ]
    }
    cov_empty, _, _ = _build_causal_coverage_intervals_v4(seg_audit)
    cov_after, _, _ = _build_causal_coverage_intervals_v4(seg_audit)
    assert cov_empty == cov_after

    bol_empty = pl.DataFrame(
        {
            "event_utc": pl.Series([], dtype=pl.Int64),
            "available_utc": pl.Series([], dtype=pl.Int64),
            "units": pl.Series([], dtype=pl.Float64),
        }
    )
    bol_later = pl.DataFrame(
        {"event_utc": [t_14], "available_utc": [t_14], "units": [3.5]}
    )
    origins = np.array([t_08, t_08 + 1800], dtype=np.int64)
    f_before, names = compute_causal_bolus_features_v3(
        origins, bol_empty, cov_empty, delay_sec=0
    )
    f_after, _ = compute_causal_bolus_features_v3(
        origins, bol_later, cov_after, delay_sec=0
    )
    assert len(names) == 7
    assert np.array_equal(f_before, f_after, equal_nan=True)


def test_90_day_gap_and_gap_boundary_lookback_masking() -> None:
    tz = ZoneInfo("America/Los_Angeles")
    # Block covering March-June 2025
    segs = [
        {
            "segment": _epoch_block_for_dt(datetime(2025, m, 15, 12, 0)),
            "status": "ALIGNED_ELIGIBLE",
            "best_tz": "America/Los_Angeles",
        }
        for m in (3, 4, 5, 6)
    ]
    cov, _, _ = _build_causal_coverage_intervals_v4({"segments": segs})

    # Inside gap (2025-04-15 12:00) -> avail_30m/2h/6h all 0.0
    t_gap = int(datetime(2025, 4, 15, 12, 0, tzinfo=tz).timestamp())
    # Gap boundary (2025-06-06 02:00, 2h after gap end): 6h overlaps gap
    t_edge = int(datetime(2025, 6, 6, 2, 0, tzinfo=tz).timestamp())
    # Well after gap (2025-06-06 08:00, 8h after gap end): 6h fully covered
    t_ok = int(datetime(2025, 6, 6, 8, 0, tzinfo=tz).timestamp())

    bol = pl.DataFrame(
        {
            "event_utc": [t_edge - 600],
            "available_utc": [t_edge - 600],
            "units": [2.0],
        }
    )
    f, _ = compute_causal_bolus_features_v3(
        np.array([t_gap, t_edge, t_ok], dtype=np.int64), bol, cov
    )
    assert f[0, 4] == 0.0 and f[0, 5] == 0.0 and f[0, 6] == 0.0
    assert f[1, 6] == 0.0  # 6h lookback crosses gap
    assert f[2, 6] == 1.0  # 6h lookback completely outside gap


def test_fail_closed_missing_table_parquet_sha256_rejected(
    tmp_path: Path,
) -> None:
    cdir = tmp_path / "gcache"
    cdir.mkdir()
    for name, df in (
        (
            "cgm",
            pl.DataFrame(
                {"naive_ts": ["2024-01-01 00:00"], "glucose_mgdl": [120.0]}
            ),
        ),
        (
            "bolus",
            pl.DataFrame(
                {"naive_ts": ["2024-01-01 00:00"], "insulin_delivered_u": [1.0]}
            ),
        ),
        (
            "basal_scheduled",
            pl.DataFrame({"naive_ts": pl.Series([], dtype=pl.Utf8)}),
        ),
        (
            "basal_suspend",
            pl.DataFrame({"naive_ts": pl.Series([], dtype=pl.Utf8)}),
        ),
        (
            "daily_totals",
            pl.DataFrame({"source_day": pl.Series([], dtype=pl.Utf8)}),
        ),
        ("alarms", pl.DataFrame({"naive_ts": pl.Series([], dtype=pl.Utf8)})),
        ("bg", pl.DataFrame({"naive_ts": pl.Series([], dtype=pl.Utf8)})),
    ):
        df.write_parquet(cdir / f"{name}.parquet")
    (cdir / "glooko_source_manifest.json").write_text(
        json.dumps(
            {
                "archive_sha256": "abc",
                "parser_version": "v4",
                "cgm_canonical_count": 1,
                "bolus_count": 1,
                "basal_scheduled_count": 0,
                "basal_suspend_count": 0,
                "daily_insulin_count": 0,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="table_parquet_sha256"):
        verify_glooko_cache_integrity_v4(cdir)
