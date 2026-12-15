"""Phase 1.55: Treatment input compatibility & evaluation readiness tests."""

from __future__ import annotations

import numpy as np

from ml_research.phase18.masking import mask_unobserved_treatments
from ml_research.phase112.real_pipeline import persistence_baseline
from ml_research.phase114.reliability_and_temporal import (
    calibration_quality_analysis,
)
from ml_research.phase119.run_phase119 import _score_full
from ml_research.phase129.reference_kit_builder import EXTENDED_72_FEATURE_NAMES
from ml_research.phase147.personalized_historical_acceptance import (
    TREATMENT_25_FEATURES,
)
from ml_research.phase147.treatment_input_compatibility import (
    contract_inventory,
)


def test_treatment_25_inventory_marks_unsupported_and_unverified() -> None:
    rows = contract_inventory()
    assert len(rows) == 25
    assert [r["feature"] for r in rows] == list(TREATMENT_25_FEATURES)
    for row in rows:
        assert row["native_extraction"] == "UNSUPPORTED"
        assert row["equivalence_established"] is False
        assert row["unit"]
        assert row["source_dependency"]


def test_treatment_masking_preserves_observed_zero_vs_missing() -> None:
    names = list(EXTENDED_72_FEATURE_NAMES)
    mat = np.zeros((3, len(names)), dtype=np.float64)
    idx_cov = names.index("insulin_coverage_code")
    idx_carb_t = names.index("mins_since_last_carb")
    idx_bolus = names.index("bolus_u_30m")
    idx_carbs = names.index("carbs_g_1h")

    # Row 0: coverage=2, recent carb (30m), observed zero bolus & carbs
    mat[0, idx_cov] = 2.0
    mat[0, idx_carb_t] = 30.0
    # Row 1: coverage=1 (partial), recent carb -> insulin columns masked
    mat[1, idx_cov] = 1.0
    mat[1, idx_carb_t] = 30.0
    # Row 2: coverage=2, no carb sentinel (999) -> meal columns masked
    mat[2, idx_cov] = 2.0
    mat[2, idx_carb_t] = 999.0

    masked = mask_unobserved_treatments(mat, names)
    assert masked[0, idx_bolus] == 0.0
    assert masked[0, idx_carbs] == 0.0
    assert np.isnan(masked[1, idx_bolus])
    assert masked[1, idx_carbs] == 0.0
    assert masked[2, idx_bolus] == 0.0
    assert np.isnan(masked[2, idx_carbs])


def test_evaluation_scorecard_and_persistence_baseline_synthetic() -> None:
    tbl = {
        "cgm": {
            "event_utc": [1_800_000_000, 1_800_000_300],
            "glucose_mgdl": [120.0, 125.0],
        }
    }
    origins = np.array([1_800_000_300, 1_800_001_200], dtype=np.int64)
    pers = persistence_baseline(tbl, origins, horizon=48)
    assert pers.shape == (2, 48)
    assert pers[0, 0] == 125.0
    assert np.isnan(pers[1, 0])  # >10 min stale

    y_true = np.array([[130.0, 140.0], [110.0, 100.0]], dtype=np.float64)
    y_pred = np.array([[132.0, 138.0], [112.0, np.nan]], dtype=np.float64)
    bg_now = np.array([120.0, 115.0], dtype=np.float64)

    s = _score_full(y_true[:, 0], y_pred[:, 0], bg_now)
    assert s["mae"] == 2.0
    assert s["bias"] == 2.0
    assert s["directional_accuracy_pct"] == 100.0
    assert s["abstention_pct"] == 0.0

    s_abs = _score_full(y_true[:, 1], y_pred[:, 1], bg_now)
    assert s_abs["abstention_pct"] == 50.0

    cal = calibration_quality_analysis(
        y_true,
        np.where(np.isfinite(y_pred), y_pred, 102.0),
        np.array([[120.0, 125.0], [100.0, 95.0]]),
        np.array([[140.0, 150.0], [120.0, 115.0]]),
        np.zeros((2, 2)),
        np.zeros((2, 2)),
        bg_now,
    )
    assert cal["status"] == "OK"
    assert cal["marginal_coverage"] == 1.0
    assert cal["marginal_interval_score"] is not None
