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
            "openaps": {
                "version": "0.7.1",
                "enacted": {
                    "timestamp": "2026-12-01T12:00:00Z",
                    "bg": 120,
                    "predBGs": {
                        "IOB": [118, 0, 114],
                        "ZT": [119, 117],
                        # COB and UAM absent -> NaN
                    },
                },
            }
        },
        {
            "openaps": {
                "version": "0.7.1",
                "suggested": {
                    "deliverAt": "2026-12-01T12:05:00+00:00",
                    "bg": 124,
                    "predBGs": {
                        "IOB": [122, 120],
                        "UAM": [125, 126],
                    },
                },
            }
        },
    ]
    parsed = parse_trio_devicestatus_records(records)
    assert parsed["n_origins"] == 2
    assert parsed["versions"] == ["0.7.1"]
    assert parsed["curves"]["IOB"][0, 1] == 0.0  # numeric zero preserved
    assert np.isnan(parsed["curves"]["IOB"][0, 3])  # missing step -> NaN
    assert np.isnan(parsed["curves"]["COB"][0, 0])  # missing family -> NaN

    eval_o = np.array(
        [
            int(parsed["origins_utc"][0]),
            int(parsed["origins_utc"][0]) + 180,  # unmatched at max_lag=0
            int(parsed["origins_utc"][1]),
        ],
        dtype=np.int64,
    )
    aligned = align_trio_forecasts_for_evaluation(parsed, eval_o, max_lag_sec=0)
    assert aligned["n_matched_origins"] == 2
    assert list(aligned["matched_origin_mask"]) == [True, False, True]
    assert (
        aligned["availability_by_family"]["IOB"]["n_origins_with_any_step"]
        == 2
    )
    assert (
        aligned["availability_by_family"]["COB"]["n_origins_with_any_step"]
        == 0
    )


def test_devicestatus_parser_rejects_duplicates_and_bad_timestamps() -> None:
    rec = {
        "openaps": {
            "enacted": {
                "timestamp": "2026-12-01T12:00:00Z",
                "predBGs": {"IOB": [120, 118]},
            }
        }
    }
    with pytest.raises(ValueError, match="Duplicate"):
        parse_trio_devicestatus_records([rec, rec])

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
    # Subset preserving relative order must fail exact check
    assert _exact_order_ok(list(expected[:-1]), expected) is False
    # Swapped order must fail
    swapped = list(expected)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    assert _exact_order_ok(swapped, expected) is False
