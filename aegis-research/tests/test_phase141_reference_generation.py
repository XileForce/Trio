"""Synthetic unit tests for Phase 1.41 independent reference tooling."""

from __future__ import annotations

import numpy as np
import pytest

from ml_research.phase115.reliability_estimator import (
    DisagreementReliabilityArtifact,
)
from ml_research.phase141.reference_generator import (
    NEWLY_GENERATED_PROVENANCE,
    compute_method_c_reference_arrays,
)


def _synthetic_method_c_artifact() -> DisagreementReliabilityArtifact:
    return DisagreementReliabilityArtifact(
        intercepts=[3.0] * 48,
        disagreement_slopes=[0.5] * 48,
        conformal_multipliers=[1.5] * 48,
        horizon=48,
        alpha=0.1,
        forecast_component_ids={
            "lgbm": "lgbm_parent",
            "lstm": "contextual_lstm",
        },
        point_forecast_id="raw_equal_blend",
        normalization_id="sealed_epoch_sidecar",
        fit_population_id="synthetic_fit",
        cal_population_id="synthetic_cal",
        training_data_fingerprint="synthetic_fp",
    )


def test_method_c_reference_generation_synthetic_and_missingness() -> None:
    art = _synthetic_method_c_artifact()
    parent = np.full((2, 48), 110.0, dtype=np.float64)
    lstm = np.full((2, 48), 114.0, dtype=np.float64)
    cal = np.full((2, 48), 112.0, dtype=np.float64)
    # Introduce missing cell on second origin, last horizon
    lstm[1, 47] = np.nan

    res = compute_method_c_reference_arrays(
        artifact=art,
        parent_48=parent,
        lstm_48=lstm,
        calibrated_48=cal,
    )
    assert res["provenance"] == NEWLY_GENERATED_PROVENANCE
    assert res["n_origins"] == 2
    assert res["n_horizons"] == 48
    assert res["valid_cells"] == 95
    assert res["ordered_bounds"] is True
    assert bool(res["valid_mask"][1, 47]) is False


def test_method_c_reference_rejects_bad_shape_and_wrong_dependency() -> None:
    art = _synthetic_method_c_artifact()
    parent = np.full((2, 48), 110.0, dtype=np.float64)
    lstm = np.full((2, 47), 114.0, dtype=np.float64)
    cal = np.full((2, 48), 112.0, dtype=np.float64)
    with pytest.raises(ValueError):
        compute_method_c_reference_arrays(
            artifact=art,
            parent_48=parent,
            lstm_48=lstm,
            calibrated_48=cal,
        )

    with pytest.raises(ValueError):
        compute_method_c_reference_arrays(
            artifact=art,
            parent_48=parent,
            lstm_48=np.full((2, 48), 114.0, dtype=np.float64),
            calibrated_48=cal,
            normalization_id="wrong_norm_id",
        )
