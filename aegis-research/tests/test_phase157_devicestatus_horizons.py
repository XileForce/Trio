"""Phase 1.57: Trio horizon convention, suggested/enacted, timestamp tests."""

from __future__ import annotations

import numpy as np
import pytest

from ml_research.phase147.trio_devicestatus_import import (
    align_trio_forecasts_for_evaluation,
    parse_trio_devicestatus_records,
    summarize_devicestatus_coverage,
)


def test_five_minute_horizon_convention_and_suggested_enacted_split() -> None:
    # Single devicestatus entry with both suggested and enacted at different ts
    rec = {
        "created_at": "2026-12-12T10:02:00Z",
        "device": "iPhone-Trio",
        "openaps": {
            "version": "0.7.1",
            "suggested": {
                "timestamp": "2026-12-12T10:00:00Z",
                "bg": 130,
                "predBGs": {
                    # index 0 = t+0 (130), index 1 = +5m (128), index 2 = +10m
                    "IOB": [130, 128, 125],
                },
            },
            "enacted": {
                "timestamp": "2026-12-12T10:00:30Z",
                "deliverAt": "2026-12-12T10:00:31Z",
                "bg": 130,
                "predBGs": {
                    "IOB": [130, 127, 123],
                },
            },
        },
    }
    parsed = parse_trio_devicestatus_records([rec])
    sug = parsed["by_determination_type"]["suggested"]
    ena = parsed["by_determination_type"]["enacted"]

    assert sug["n_origins"] == 1
    assert ena["n_origins"] == 1
    assert sug["origins_utc"][0] != ena["origins_utc"][0]
    assert ena["origins_utc"][0] - sug["origins_utc"][0] == 30

    # Verify index 0 (t+0) is NOT placed at +5m (step 0)
    assert sug["curves"]["IOB"][0, 0] == 128.0
    assert sug["curves"]["IOB"][0, 1] == 125.0
    assert np.isnan(sug["curves"]["IOB"][0, 2])
    assert ena["curves"]["IOB"][0, 0] == 127.0
    assert ena["curves"]["IOB"][0, 1] == 123.0

    # Timestamp classification preserved separately from upload created_at
    meta_e = ena["metadata"][0]
    assert meta_e["timestamp_source"] == "creation_timestamp"
    assert meta_e["creation_utc"] == int(ena["origins_utc"][0])
    assert meta_e["deliver_at_utc"] == int(ena["origins_utc"][0]) + 1
    assert meta_e["upload_utc"] > meta_e["creation_utc"]
    assert meta_e["device"] == "iPhone-Trio"


def test_upload_timestamp_fallback_and_malformed() -> None:
    rec_fallback = {
        "created_at": "2026-12-12T10:05:00Z",
        "openaps": {
            "suggested": {
                "predBGs": {"ZT": [110, 108]},
            }
        },
    }
    parsed = parse_trio_devicestatus_records([rec_fallback])
    sug = parsed["by_determination_type"]["suggested"]
    assert sug["timestamp_sources"] == ["upload_created_at_fallback"]
    assert sug["curves"]["ZT"][0, 0] == 108.0

    # Empty curve rejected
    with pytest.raises(ValueError, match="Malformed/empty"):
        parse_trio_devicestatus_records(
            [
                {
                    "openaps": {
                        "enacted": {
                            "timestamp": "2026-12-12T10:00:00Z",
                            "predBGs": {"IOB": []},
                        }
                    }
                }
            ]
        )


def test_exact_vs_lagged_alignment() -> None:
    rec = {
        "openaps": {
            "enacted": {
                "timestamp": "2026-12-12T10:00:00Z",
                "predBGs": {"IOB": [120, 118]},
            }
        }
    }
    parsed = parse_trio_devicestatus_records([rec])
    o0 = int(parsed["by_determination_type"]["enacted"]["origins_utc"][0])
    eval_o = np.array([o0, o0 + 60], dtype=np.int64)

    exact = align_trio_forecasts_for_evaluation(
        parsed, eval_o, determination_type="enacted", max_lag_sec=0
    )
    assert list(exact["matched_origin_mask"]) == [True, False]
    assert list(exact["lag_sec"]) == [0, -1]

    lagged = align_trio_forecasts_for_evaluation(
        parsed, eval_o, determination_type="enacted", max_lag_sec=120
    )
    assert list(lagged["matched_origin_mask"]) == [True, True]
    assert list(lagged["lag_sec"]) == [0, 60]


def test_devicestatus_coverage_summary_and_maturity_dates() -> None:
    rec = {
        "openaps": {
            "version": "0.7.1",
            "enacted": {
                "timestamp": "2026-12-14T18:00:00Z",
                "predBGs": {
                    "IOB": [120, 118],
                    "COB": [120, 122],
                },
            },
        }
    }
    parsed = parse_trio_devicestatus_records([rec])
    cov = summarize_devicestatus_coverage(parsed)
    enacted = cov["by_determination_type"]["enacted"]
    assert enacted["n_origins_post_boundary"] == 1
    assert enacted["available_families"] == ["IOB", "COB"]
    assert enacted["earliest_origin_iso"] == "2026-12-14T18:00:00Z"
    assert enacted["earliest_14d_retro_iso"] == "2026-12-28T18:00:00Z"
    assert enacted["earliest_28d_prosp_iso"] == "2027-01-11T18:00:00Z"
