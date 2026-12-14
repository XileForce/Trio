"""Phase 1.52: Final desktop historical acceptance & fail-closed tests."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from ml_research.phase129.reference_kit_builder import _empty_tables
from ml_research.phase147.personalized_historical_acceptance import (
    EXPECTED_19_CONTEXT_CHANNELS,
    EXPECTED_47_NATIVE_FEATURES,
    TREATMENT_25_FEATURES,
    _slice_tables_for_swift,
    evaluate_historical_preparation_acceptance,
)


def _valid_summary() -> dict[str, Any]:
    return {
        "origin_count": 32,
        "origin_source_verified": True,
        "historical_features": {
            "supported_count": 47,
            "supported_feature_identities": sorted(EXPECTED_47_NATIVE_FEATURES),
            "unsupported_count": 25,
            "unsupported_feature_identities": list(TREATMENT_25_FEATURES),
            "expected_cells": 32 * 47,
            "compared_available_cells": 1382,
            "missing_cells": 122,
            "missingness_mismatches": 0,
            "max_abs_diff": 5e-14,
            "mean_abs_diff": 5e-16,
        },
        "contextual_sequence": {
            "channel_order_verified": True,
            "channel_identities": list(EXPECTED_19_CONTEXT_CHANNELS),
            "raw_shape": [32, 288, 19],
            "expected_raw_cells": 32 * 288 * 19,
            "compared_valid_raw_cells": 148838,
            "raw_nan_mismatches": 0,
            "raw_max_abs_diff": 4.1e-6,
            "packed_acceptance": {
                "status": "PREPROCESSING_PARITY_PASS",
                "total_cells": 32 * 288 * 38,
                "max_abs_error": 0.0,
                "mask_mismatches": 0,
                "reasons": [],
            },
        },
        "treatment_boundary": {
            "mask_prepared_mismatches_72cols": 0,
        },
    }


def test_historical_preparation_acceptance_pass_and_rejections() -> None:
    good = _valid_summary()
    res = evaluate_historical_preparation_acceptance(good)
    assert res["status"] == "HISTORICAL_PREPARATION_PASS"
    assert res["reasons"] == []

    # Unverified origin source
    s1 = copy.deepcopy(good)
    s1["origin_source_verified"] = False
    assert (
        evaluate_historical_preparation_acceptance(s1)["status"]
        == "HISTORICAL_PREPARATION_FAIL"
    )

    # Zero available historical feature cells
    s2 = copy.deepcopy(good)
    s2["historical_features"]["compared_available_cells"] = 0
    s2["historical_features"]["missing_cells"] = 32 * 47
    r2 = evaluate_historical_preparation_acceptance(s2)
    assert r2["status"] == "HISTORICAL_PREPARATION_FAIL"
    assert "HISTORICAL_CELL_ACCOUNTING_INCOMPLETE" in r2["reasons"]

    # Substituted feature count
    s3 = copy.deepcopy(good)
    s3["historical_features"]["supported_count"] = 46
    assert (
        evaluate_historical_preparation_acceptance(s3)["status"]
        == "HISTORICAL_PREPARATION_FAIL"
    )

    # Contextual channel order mismatch
    s4 = copy.deepcopy(good)
    s4["contextual_sequence"]["channel_order_verified"] = False
    r4 = evaluate_historical_preparation_acceptance(s4)
    assert r4["status"] == "HISTORICAL_PREPARATION_FAIL"
    assert "CONTEXTUAL_CHANNEL_ORDER_MISMATCH" in r4["reasons"]

    # Nonfinite metric
    s5 = copy.deepcopy(good)
    s5["historical_features"]["max_abs_diff"] = float("nan")
    r5 = evaluate_historical_preparation_acceptance(s5)
    assert r5["status"] == "HISTORICAL_PREPARATION_FAIL"
    assert "INVALID_HISTORICAL_FEATURE_METRICS" in r5["reasons"]

    # Packed preprocessing failure propagates
    s6 = copy.deepcopy(good)
    s6["contextual_sequence"]["packed_acceptance"]["status"] = (
        "PREPROCESSING_PARITY_FAIL"
    )
    assert (
        evaluate_historical_preparation_acceptance(s6)["status"]
        == "HISTORICAL_PREPARATION_FAIL"
    )

    # maskPrepared mismatch propagates
    s7 = copy.deepcopy(good)
    s7["treatment_boundary"]["mask_prepared_mismatches_72cols"] = 1
    assert (
        evaluate_historical_preparation_acceptance(s7)["status"]
        == "HISTORICAL_PREPARATION_FAIL"
    )


def test_slice_tables_rejects_nonfinite_workout_kcal() -> None:
    tbl = _empty_tables()
    tbl["workouts"]["start_utc"].append(1_800_000_000)
    tbl["workouts"]["end_utc"].append(1_800_000_600)
    tbl["workouts"]["available_utc"].append(1_800_000_000)
    tbl["workouts"]["activity_type"].append("Running")
    tbl["workouts"]["total_kcal"].append(float("nan"))
    with pytest.raises(ValueError, match="Non-finite workout total_kcal"):
        _slice_tables_for_swift(
            tbl, min_ts=1_799_900_000, max_ts=1_800_100_000
        )
