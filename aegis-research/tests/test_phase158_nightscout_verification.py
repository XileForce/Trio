"""Phase 1.58: Nightscout importer integrity, pagination, and block tests."""

from __future__ import annotations

import numpy as np

from ml_research.phase147.trio_devicestatus_import import (
    align_trio_forecasts_for_evaluation,
    check_devicestatus_pagination,
    parse_trio_devicestatus_records,
    summarize_devicestatus_coverage,
)


def test_upload_fallback_excluded_and_earliest_availability_preserved() -> None:
    records = [
        # Later upload timestamp appears first
        {
            "created_at": "2026-12-14T18:05:00Z",
            "openaps": {
                "version": "0.7.1",
                "enacted": {
                    "timestamp": "2026-12-14T18:00:37Z",  # off-5m grid
                    "predBGs": {"IOB": [120, 118, 116]},
                },
            },
        },
        # Identical forecast with earlier upload timestamp appears second
        {
            "created_at": "2026-12-14T18:01:00Z",
            "openaps": {
                "version": "0.7.1",
                "enacted": {
                    "timestamp": "2026-12-14T18:00:37Z",
                    "predBGs": {"IOB": [120, 118, 116]},
                },
            },
        },
        # Upload-time-only fallback in a separate 6h block (00:00Z next day)
        {
            "created_at": "2026-12-15T00:05:00Z",
            "openaps": {
                "version": "0.7.1",
                "enacted": {
                    "predBGs": {"IOB": [130, 129]},
                },
            },
        },
    ]
    parsed = parse_trio_devicestatus_records(records)
    ena = parsed["by_determination_type"]["enacted"]
    assert ena["deduplicated_count"] == 1
    # Preserved off-5m-grid timestamp (37s) and earliest upload_utc (18:01)
    assert ena["origins_utc"][0] % 300 == 37
    meta0 = ena["metadata"][0]
    assert meta0["upload_utc"] - meta0["origin_utc"] == 23

    cov = summarize_devicestatus_coverage(parsed)
    ecov = cov["by_determination_type"]["enacted"]
    assert ecov["n_blocks_6h"] == 2
    assert ecov["n_eligible_blocks_6h"] == 1
    assert ecov["upload_fallback_count"] == 1
    assert ecov["upload_delay_sec"] == {"min": 23, "median": 23.0, "max": 23}
    assert ecov["per_family_horizon_steps"]["IOB"]["max_steps"] == 2

    # Primary paired evaluation excludes upload fallback & off-grid exact match
    eval_o = np.array(
        [int(ena["origins_utc"][0]), int(ena["origins_utc"][1])],
        dtype=np.int64,
    )
    aligned = align_trio_forecasts_for_evaluation(
        parsed, eval_o, determination_type="enacted", max_lag_sec=0
    )
    assert aligned["excluded_upload_fallback_count"] == 1
    assert list(aligned["matched_origin_mask"]) == [True, False]


def test_devicestatus_pagination_flag() -> None:
    assert (
        check_devicestatus_pagination([{}, {}], requested_count=2)[
            "possibly_truncated"
        ]
        is True
    )
    assert (
        check_devicestatus_pagination([{}], requested_count=2)[
            "possibly_truncated"
        ]
        is False
    )


def test_top_level_iob_and_pump_quarantined_on_backfill() -> None:
    rec = {
        "created_at": "2026-12-14T20:00:00Z",
        "pump": {"reservoir": 99.0, "clock": "2026-12-14T20:00:00Z"},
        "openaps": {
            "version": "1.0.2",
            "iob": {"iob": 9.99, "timestamp": "2026-12-14T20:00:00Z"},
            "suggested": {
                "timestamp": "2026-12-14T10:00:00Z",
                "predBGs": {"IOB": [120, 118]},
            },
        },
    }
    parsed = parse_trio_devicestatus_records([rec])
    assert parsed["quarantined_top_level_state_records"] == 1
    meta = parsed["by_determination_type"]["suggested"]["metadata"][0]
    assert "iob" not in meta and "pump" not in meta
    cov = summarize_devicestatus_coverage(parsed)
    sug = cov["by_determination_type"]["suggested"]
    assert sug["backfilled_delay_gt_300s_count"] == 1
    assert sug["total_future_cells"] == 1
