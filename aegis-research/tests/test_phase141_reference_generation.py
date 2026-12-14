"""Synthetic unit tests for Phase 1.41A independent reference tooling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml_research.phase115.reliability_estimator import (
    DisagreementReliabilityArtifact,
)
from ml_research.phase141.reference_generator import (
    NEWLY_GENERATED_PROVENANCE,
    REFERENCE_MANIFEST_SCHEMA,
    build_reference_manifest,
    compute_method_c_reference_arrays,
    publish_reference_bundle_transactionally,
    validate_short_horizon_repeat_and_quantiles,
    verify_reference_bundle,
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


def test_method_c_reference_rejects_bad_shape_nonfinite_and_wrong_dep() -> None:
    art = _synthetic_method_c_artifact()
    parent = np.full((2, 48), 110.0, dtype=np.float64)
    lstm_bad = np.full((2, 47), 114.0, dtype=np.float64)
    cal = np.full((2, 48), 112.0, dtype=np.float64)
    with pytest.raises(ValueError):
        compute_method_c_reference_arrays(
            artifact=art,
            parent_48=parent,
            lstm_48=lstm_bad,
            calibrated_48=cal,
        )

    # Nonfinite calibrated point on a valid cell must fail
    cal_nan = cal.copy()
    cal_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        compute_method_c_reference_arrays(
            artifact=art,
            parent_48=parent,
            lstm_48=np.full((2, 48), 114.0, dtype=np.float64),
            calibrated_48=cal_nan,
        )

    with pytest.raises(ValueError):
        compute_method_c_reference_arrays(
            artifact=art,
            parent_48=parent,
            lstm_48=np.full((2, 48), 114.0, dtype=np.float64),
            calibrated_48=cal,
            normalization_id="wrong_norm_id",
        )


def test_short_horizon_repeat_verifies_bounds_and_rejects_drift() -> None:
    x = np.ones((3, 4), dtype=np.float64)

    def stable_predict(arr: np.ndarray):
        n = arr.shape[0]
        pt = np.array([100.0, 110.0, 120.0])[:n]
        lo = pt - 5.0
        hi = pt + 5.0
        abst = np.array([False, False, True])[:n]
        return pt, lo, hi, abst, ["ok", "ok", "abstain"][:n]

    res = validate_short_horizon_repeat_and_quantiles(
        stable_predict, x, expected_origins=3, label="synth_30m"
    )
    assert res["n_origins"] == 3
    assert res["n_valid"] == 2
    assert res["n_abstained"] == 1
    assert res["deterministic_repeat_max_abs_diff"] == 0.0

    # Non-deterministic upper bound on second call must fail
    calls = {"n": 0}

    def drifting_hi_predict(arr: np.ndarray):
        calls["n"] += 1
        pt = np.array([100.0, 110.0, 120.0])
        lo = pt - 5.0
        hi = pt + (5.0 if calls["n"] == 1 else 5.1)
        abst = np.array([False, False, False])
        return pt, lo, hi, abst, ["ok"] * 3

    with pytest.raises(ValueError, match="Non-deterministic high"):
        validate_short_horizon_repeat_and_quantiles(
            drifting_hi_predict, x, expected_origins=3, label="drift_30m"
        )


def test_reference_manifest_binds_origins_and_provenance() -> None:
    origins = np.array([1700000000, 1700000300], dtype=np.int64)
    manifest = build_reference_manifest(
        sample_id="synth_sample_v1",
        origin_ids=origins,
        freeze_receipt_sha256="a" * 64,
        short_summary={"phase1_3_30m": {"n_origins": 2}},
        method_c_summary={"valid_cells": 96},
    )
    assert manifest["schema_version"] == REFERENCE_MANIFEST_SCHEMA
    assert manifest["provenance"] == NEWLY_GENERATED_PROVENANCE
    assert manifest["n_origins"] == 2
    assert len(manifest["origin_binding_sha256"]) == 64


def test_transactional_publication_and_corruption_detection(
    tmp_path: Path,
) -> None:
    dest = tmp_path / "ref_bundle"
    origins = np.array([1700000000, 1700000300], dtype=np.int64)
    arrays = {
        "phase1_3_30m_point": np.array([105.0, 112.0], dtype=np.float64),
        "phase1_3_30m_low": np.array([95.0, 102.0], dtype=np.float64),
        "phase1_3_30m_high": np.array([115.0, 122.0], dtype=np.float64),
        "phase1_3_30m_valid": np.array([True, True], dtype=bool),
        "method_c_valid_mask": np.ones((2, 48), dtype=bool),
    }
    receipt = "b" * 64
    short_summary = {
        "phase1_3_30m": {"n_origins": 2, "horizon_minutes": 30},
    }
    mc_summary = {"valid_cells": 96, "horizons": list(range(5, 245, 5))}

    # Interrupted publication must not create dest
    with pytest.raises(RuntimeError, match="Simulated reference publication"):
        publish_reference_bundle_transactionally(
            dest,
            arrays=arrays,
            sample_id="synth_sample_v2",
            origin_ids=origins,
            freeze_receipt_sha256=receipt,
            short_summary=short_summary,
            method_c_summary=mc_summary,
            simulate_failure_before_publish=True,
        )
    assert not dest.exists()

    # Valid transactional publication + independent verification
    publish_reference_bundle_transactionally(
        dest,
        arrays=arrays,
        sample_id="synth_sample_v2",
        origin_ids=origins,
        freeze_receipt_sha256=receipt,
        short_summary=short_summary,
        method_c_summary=mc_summary,
    )
    npz_path = dest / "frozen_references_32_origins.npz"
    meta_path = dest / "reference_metadata.json"
    ver = verify_reference_bundle(
        npz_path, meta_path, expected_freeze_receipt=receipt
    )
    assert ver["verified"] is True
    assert ver["n_origins"] == 2

    # Silent overwrite must be refused
    with pytest.raises(FileExistsError):
        publish_reference_bundle_transactionally(
            dest,
            arrays=arrays,
            sample_id="synth_sample_v2",
            origin_ids=origins,
            freeze_receipt_sha256=receipt,
            short_summary=short_summary,
            method_c_summary=mc_summary,
        )

    # Wrong freeze receipt must fail verification
    with pytest.raises(ValueError, match="Frozen receipt mismatch"):
        verify_reference_bundle(
            npz_path, meta_path, expected_freeze_receipt="c" * 64
        )

    # Modified archive bytes must fail verification
    npz_path.write_bytes(npz_path.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="Reference archive SHA-256 mismatch"):
        verify_reference_bundle(
            npz_path, meta_path, expected_freeze_receipt=receipt
        )
