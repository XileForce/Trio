"""Phase 1.56: Nightscout Trio devicestatus import & Priority 5 tests."""

from __future__ import annotations

import numpy as np
import pytest

from ml_research.phase129.reference_kit_builder import EXTENDED_72_FEATURE_NAMES
from ml_research.phase147.treatment_input_compatibility import _exact_order_ok
from ml_research.phase147.trio_devicestatus_import import (
    align_trio_forecasts_for_evaluation,
    parse_trio_devicestatus_records,
)


def test_devicestatus_parser_and_alignment_synthetic() -> None:
    records = [
        {
            "created_at": "2026-12-01T12:01:00Z",
            "device": "Trio",
            "openaps": {
                "version": "0.7.1",
                "enacted": {
                    "timestamp": "2026-12-01T12:00:00Z",
                    "bg": 120,
                    "predBGs": {
                        "IOB": [120, 118, 0, 114],
                        "ZT": [120, 119, 117],
                    },
                },
            },
        },
        {
            "openaps": {
                "version": "0.7.1",
                "suggested": {
                    "deliverAt": "2026-12-01T12:05:00+00:00",
                    "bg": 124,
                    "predBGs": {
                        "IOB": [124, 122, 120],
                        "UAM": [124, 125, 126],
                    },
                },
            }
        },
    ]
    parsed = parse_trio_devicestatus_records(records)
    assert parsed["horizon_convention"] == "index0_t0_index1_5m"
    assert parsed["versions"] == ["0.7.1"]
    enacted = parsed["by_determination_type"]["enacted"]
    suggested = parsed["by_determination_type"]["suggested"]
    assert enacted["n_origins"] == 1
    assert suggested["n_origins"] == 1
    assert enacted["curves"]["IOB"][0, 0] == 118.0  # +5m
    assert enacted["curves"]["IOB"][0, 1] == 0.0    # +10m numeric zero
    assert np.isnan(enacted["curves"]["IOB"][0, 3])  # truncated -> NaN
    assert np.isnan(enacted["curves"]["COB"][0, 0])  # missing family -> NaN

    eval_o = np.array(
        [
            int(enacted["origins_utc"][0]),
            int(enacted["origins_utc"][0]) + 180,
        ],
        dtype=np.int64,
    )
    aligned = align_trio_forecasts_for_evaluation(
        parsed, eval_o, determination_type="enacted", max_lag_sec=0
    )
    assert aligned["n_matched_origins"] == 1
    assert list(aligned["matched_origin_mask"]) == [True, False]
    assert (
        aligned["availability_by_family"]["IOB"]["n_origins_with_any_step"]
        == 1
    )
    assert (
        aligned["availability_by_family"]["COB"]["n_origins_with_any_step"]
        == 0
    )


def test_devicestatus_parser_rejects_conflicts_and_bad_timestamps() -> None:
    rec = {
        "openaps": {
            "enacted": {
                "timestamp": "2026-12-01T12:00:00Z",
                "predBGs": {"IOB": [120, 118]},
            }
        }
    }
    parsed = parse_trio_devicestatus_records([rec, rec])
    assert parsed["by_determination_type"]["enacted"]["deduplicated_count"] == 1

    conflict = {
        "openaps": {
            "enacted": {
                "timestamp": "2026-12-01T12:00:00Z",
                "predBGs": {"IOB": [120, 115]},
            }
        }
    }
    with pytest.raises(ValueError, match="Conflicting"):
        parse_trio_devicestatus_records([rec, conflict])

    bad_ts = {
        "openaps": {
            "enacted": {
                "timestamp": "2026-12-01T12:00:00",  # missing tz
                "predBGs": {"IOB": [120]},
            }
        }
    }
    with pytest.raises(ValueError, match="timezone"):
        parse_trio_devicestatus_records([bad_ts])


def test_exact_feature_order_enforcement() -> None:
    expected = EXTENDED_72_FEATURE_NAMES
    assert _exact_order_ok(list(expected), expected) is True
    assert _exact_order_ok(list(expected[:-1]), expected) is False
    swapped = list(expected)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    assert _exact_order_ok(swapped, expected) is False
