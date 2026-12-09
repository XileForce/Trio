"""Phase 1.15 Wave 1 integrity tests: reuse, recovery, epoch trust, metrics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from ml_research.phase110.prediction_cache import (
    PredictionCache,
    PredictionIdentity,
    make_identity,
)
from ml_research.phase111.trio_complementarity import (
    NOT_MEASURED_STATUS,
    ComparativeForecastRecord,
    compute_archive_sha256,
    evaluate_complementarity,
    validate_record_provenance,
)
from ml_research.phase112.real_pipeline import (
    EpochContractError,
    PersonalizedAegisHooks,
    verify_sealed_epoch,
)
from ml_research.phase114.reliability_and_temporal import (
    calibration_quality_analysis,
    event_clustered_turning_points,
    horizon_reliability_analysis,
)


def _make_fake_eval_dir(
    eval_dir: Path,
    *,
    origins: np.ndarray,
    features: np.ndarray,
    pred: np.ndarray,
    model_id: str = "phase19_baseline_epoch:lgbm_broad:abc",
    norm: str = "sealed_epoch_sidecar",
) -> PredictionIdentity:
    (eval_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    feat_p = eval_dir / "artifacts" / "features_sequences.npz"
    np.savez(
        feat_p,
        origins=origins,
        features=features,
        windows=np.zeros((origins.size, 2, 2), dtype=np.float32),
    )
    feat_sha = hashlib.sha256(feat_p.read_bytes()).hexdigest()
    ident = make_identity(
        model_identity=model_id,
        architecture="lgbm_parent_v1",
        ordered_contract=("f0", "f1"),
        data_fingerprint=feat_sha,
        preprocessing_id="phase18_masked_feature_matrix_v1",
        normalization=norm,
        ordered_origins=origins,
        partition="new_window",
        missing_context_scenario="observed_actual",
        precision="float32",
        dependency_versions={"numpy": np.__version__},
        horizon=4,
        quantiles=(0.05, 0.5, 0.95),
        allow_missing=False,
        median_is_calibrated_point=True,
        uncertainty_kind="point_only",
    )
    cache = PredictionCache(eval_dir / "prediction_cache")
    q_nan = np.full(pred.shape + (3,), np.nan, dtype=np.float32)
    cache.store(ident, pred.astype(np.float32), q_nan)
    (eval_dir / "artifacts" / "predictions_incumbent.json").write_text(
        json.dumps({"cache_keys": {"broad": ident.cache_key()}}),
        encoding="utf-8",
    )
    return ident


def test_cross_export_reuse_verifies_identity_bundle_and_inputs(
    tmp_path: Path,
) -> None:
    origins = np.array([1000, 1300, 1600, 1900], dtype=np.int64)
    feats = np.arange(8, dtype=np.float32).reshape(4, 2)
    prev_pred = np.full((4, 4), 110.0, dtype=np.float32)

    prev_dir = tmp_path / "prev_eval"
    prev_id = _make_fake_eval_dir(
        prev_dir, origins=origins, features=feats, pred=prev_pred
    )

    (tmp_path / "cgm.parquet").touch()
    (tmp_path / "freeze_manifest.json").touch()
    cur_dir = tmp_path / "cur_eval"
    hooks = PersonalizedAegisHooks(
        cur_dir,
        processed_dir=tmp_path,
        epoch_dir=tmp_path,
        previous_eval_dir=prev_dir,
        invalidation={"invalid_origins": []},
        allow_synthetic_epoch=True,
    )

    def _recompute(sub_o: np.ndarray) -> np.ndarray:
        return np.full((sub_o.size, 4), 222.0, dtype=np.float32)

    # 1. Historical correction on row 1 without invalidation -> recompute row 1
    feats_mod = feats.copy()
    feats_mod[1, 0] = 999.0
    out_corr = hooks._predict_with_incremental_reuse(
        "broad", prev_id, "features", feats_mod, origins, _recompute
    )
    assert np.allclose(out_corr[0], 110.0)
    assert np.allclose(out_corr[1], 222.0)
    assert np.allclose(out_corr[2:], 110.0)

    # 2. Reordered origins with matching rows -> safely reuses without error
    rev_o = origins[::-1]
    rev_f = feats[::-1]
    out_rev = hooks._predict_with_incremental_reuse(
        "broad", prev_id, "features", rev_f, rev_o, _recompute
    )
    assert np.allclose(out_rev, 110.0)

    # 3. Changed model weights -> disables reuse completely
    diff_weights_id = make_identity(
        model_identity="phase19_baseline_epoch:lgbm_broad:NEW_WEIGHTS",
        architecture="lgbm_parent_v1",
        ordered_contract=("f0", "f1"),
        data_fingerprint=prev_id.data_fingerprint,
        preprocessing_id="phase18_masked_feature_matrix_v1",
        normalization="sealed_epoch_sidecar",
        ordered_origins=origins,
        partition="new_window",
        missing_context_scenario="observed_actual",
        precision="float32",
        dependency_versions={"numpy": np.__version__},
        horizon=4,
        quantiles=(0.05, 0.5, 0.95),
        allow_missing=False,
        median_is_calibrated_point=True,
        uncertainty_kind="point_only",
    )
    out_w = hooks._predict_with_incremental_reuse(
        "broad", diff_weights_id, "features", feats, origins, _recompute
    )
    assert np.allclose(out_w, 222.0)

    # 4. Changed normalization -> disables reuse completely
    diff_norm_id = make_identity(
        model_identity=prev_id.model_identity,
        architecture="lgbm_parent_v1",
        ordered_contract=("f0", "f1"),
        data_fingerprint=prev_id.data_fingerprint,
        preprocessing_id="phase18_masked_feature_matrix_v1",
        normalization="new_norm_v2",
        ordered_origins=origins,
        partition="new_window",
        missing_context_scenario="observed_actual",
        precision="float32",
        dependency_versions={"numpy": np.__version__},
        horizon=4,
        quantiles=(0.05, 0.5, 0.95),
        allow_missing=False,
        median_is_calibrated_point=True,
        uncertainty_kind="point_only",
    )
    out_n = hooks._predict_with_incremental_reuse(
        "broad", diff_norm_id, "features", feats, origins, _recompute
    )
    assert np.allclose(out_n, 222.0)

    # 5. Tamper features_sequences.npz with valid bundle -> disables reuse
    np.savez(
        prev_dir / "artifacts" / "features_sequences.npz",
        origins=origins,
        features=feats + 0.0,
        windows=np.zeros((origins.size, 2, 2), dtype=np.float32),
    )
    # Force different zip mtime/bytes if identical, or alter windows
    np.savez(
        prev_dir / "artifacts" / "features_sequences.npz",
        origins=origins,
        features=feats,
        windows=np.ones((origins.size, 2, 2), dtype=np.float32),
    )
    out_feat_tamper = hooks._predict_with_incremental_reuse(
        "broad", prev_id, "features", feats, origins, _recompute
    )
    assert np.allclose(out_feat_tamper, 222.0)

    # 6. Altered prior median.npy -> bundle checksum fails -> disables reuse
    med_p = prev_dir / "prediction_cache" / prev_id.cache_key() / "median.npy"
    np.save(med_p, np.full((4, 4), 777.0, dtype=np.float32))
    out_bad = hooks._predict_with_incremental_reuse(
        "broad", prev_id, "features", feats, origins, _recompute
    )
    assert np.allclose(out_bad, 222.0)


def test_trusted_epoch_manifest_digest_rejects_rewritten_manifest(
    tmp_path: Path,
) -> None:
    epoch = tmp_path / "epoch"
    (epoch / "calibration").mkdir(parents=True)
    (epoch / "ensemble").mkdir(parents=True)
    (epoch / "lstm").mkdir(parents=True)
    (epoch / "lightgbm" / "broad_full_s6").mkdir(parents=True)
    (epoch / "lightgbm" / "recent_60d_s1").mkdir(parents=True)

    files = {
        "portfolio_identity.json": b'{"ok":true}',
        "feature_schema.json": b'{"names":["a"]}',
        "calibration.json": b"{}",
        "eligibility.json": b"{}",
        "calibration/equal_weight_baseline.npz": b"cal",
        "ensemble/parent_blend_weights.npy": b"w",
        "lstm/model.pt": b"pt",
        "lstm/model.sidecar.json": b'{"spec":{"context_length":288}}',
        "lightgbm/broad_full_s6/graph.json": b"{}",
        "lightgbm/recent_60d_s1/graph.json": b"{}",
    }
    hashes = {}
    for rel, raw in files.items():
        (epoch / rel).write_bytes(raw)
        hashes[rel] = hashlib.sha256(raw).hexdigest()

    manifest = {
        "epoch_id": "phase19_baseline_epoch",
        "retained_portfolio": True,
        "prohibited_for_treatment": True,
        "weight_class": "synthetic_test",
        "files": hashes,
    }
    m_bytes = json.dumps(manifest).encode("utf-8")
    (epoch / "freeze_manifest.json").write_bytes(m_bytes)
    trusted_sha = hashlib.sha256(m_bytes).hexdigest()

    assert (
        verify_sealed_epoch(
            epoch, allow_synthetic=True, trusted_manifest_sha256=trusted_sha
        )["epoch_id"]
        == "phase19_baseline_epoch"
    )

    # Rewriting freeze_manifest.json alongside altered weights must fail
    (epoch / "lstm" / "model.pt").write_bytes(b"TAMPERED")
    hashes["lstm/model.pt"] = hashlib.sha256(b"TAMPERED").hexdigest()
    manifest["files"] = hashes
    (epoch / "freeze_manifest.json").write_bytes(
        json.dumps(manifest).encode("utf-8")
    )
    with pytest.raises(EpochContractError, match="trusted receipt"):
        verify_sealed_epoch(
            epoch, allow_synthetic=True, trusted_manifest_sha256=trusted_sha
        )


def test_calibration_quality_handles_crossed_empty_and_complete_trajs() -> None:
    # Empty population
    empty = calibration_quality_analysis(
        np.full((3, 48), np.nan),
        np.full((3, 48), np.nan),
        np.full((3, 48), np.nan),
        np.full((3, 48), np.nan),
        np.full((3, 48), np.nan),
        np.full((3, 48), np.nan),
        np.full(3, 120.0),
    )
    assert empty["status"] == "EMPTY_EVALUATION"
    assert empty["n_valid_cells"] == 0

    # 2 rows: row 0 complete, row 1 has NaN at step 47 and crossed at step 2
    yt = np.full((2, 48), 120.0)
    yp = np.full((2, 48), 120.0)
    lo = np.full((2, 48), 100.0)
    hi = np.full((2, 48), 140.0)
    lo[1, 2], hi[1, 2] = 150.0, 100.0  # crossed
    yt[1, 47] = np.nan  # incomplete trajectory
    lg = np.full((2, 48), np.nan)  # missing disagreement
    ls = np.full((2, 48), np.nan)

    res = calibration_quality_analysis(
        yt, yp, lo, hi, lg, ls, np.array([120.0, 120.0])
    )
    assert res["status"] == "OK"
    assert res["n_crossed_intervals"] == 1
    assert res["n_complete_trajectories"] == 1
    assert res["n_incomplete_trajectories"] == 1
    assert res["complete_trajectory_coverage"] == 1.0
    assert res["high_disagreement_coverage"] is None

    rel = horizon_reliability_analysis(
        np.full((5, 48), np.nan),
        np.full((5, 48), np.nan),
        np.full((5, 48), np.nan),
        np.full((5, 48), np.nan),
        np.full(5, np.nan),
        np.full(5, np.nan),
    )
    assert rel["15m"]["status"] == "INSUFFICIENT_DATA"


def test_event_clustered_turning_points_consolidation_gaps_direction() -> None:
    # 12 origins at 5-min spacing (0..3300), then gap, then 5000..8300
    origins = np.array(
        [i * 300 for i in range(15)] + [10000 + i * 300 for i in range(5)],
        dtype=np.int64,
    )
    yt = np.full((origins.size, 12), 120.0)
    yp = np.full((origins.size, 12), 120.0)
    c0 = np.full(origins.size, 120.0)
    sl = np.zeros(origins.size)

    # Sustained downward reversal (0..4200 > 3600s) -> consolidate to 1 event
    sl[:15] = 1.0
    yt[:15, 11] = 100.0  # -20 mg/dL
    yp[:15, 11] = 100.0
    # Shift predicted cluster by +300s (start at idx 1) -> signed diff = +300
    yp[0, 11] = 120.0

    # After gap at t=10000..11200: upward reversal, y_pred=NaN (missed retained)
    sl[15:] = -1.0
    yt[15:, 11] = 140.0  # +20 mg/dL
    yp[15:, 11] = np.nan

    res = event_clustered_turning_points(origins, yt, yp, sl, c0)
    assert res["true_reversal_events"] == 2
    assert res["true_downward_events"] == 1
    assert res["true_upward_events"] == 1
    assert res["predicted_reversal_events"] == 1
    assert res["matched_events"] == 1
    assert res["missed_events"] == 1
    assert res["mean_abs_timing_error_sec"] == 300.0
    assert res["mean_signed_timing_diff_sec"] == 300.0


def test_complementarity_rejects_self_signoff_and_synthetic_post_target() -> (
    None
):
    bad_syn = ComparativeForecastRecord(
        origin_utc=1000,
        forecast_generated_utc=1900,  # >= last target 1900!
        forecast_available_utc=1900,
        native_software_id="trio",
        native_scenario="IOB",
        native_available=(True, True),
        aegis_model_id="aegis",
        target_utc=(1300, 1900),
        native_target_utc=(1300, 1900),
        aegis_point=(120.0, 121.0),
        aegis_q05=(100.0, 100.0),
        aegis_q95=(140.0, 140.0),
        native_point=(122.0, 123.0),
        observed_outcome=(120.0, 122.0),
        matured_mask=(True, True),
        evidence_class="synthetic_engineering",
        aegis_abstain=(False, False),
        synthetic=True,
    )
    ok, reason = validate_record_provenance(bad_syn)
    assert not ok and reason == "forecast_generated_after_targets"

    personal = ComparativeForecastRecord(
        origin_utc=1000,
        forecast_generated_utc=1010,
        forecast_available_utc=1010,
        native_software_id="trio",
        native_scenario="IOB",
        native_available=(True, True),
        aegis_model_id="aegis",
        target_utc=(1300, 1900),
        native_target_utc=(1300, 1900),
        aegis_point=(120.0, 121.0),
        aegis_q05=(100.0, 100.0),
        aegis_q95=(140.0, 140.0),
        native_point=(122.0, 123.0),
        observed_outcome=(120.0, 122.0),
        matured_mask=(True, True),
        evidence_class="genuine_prospective",
        aegis_abstain=(False, False),
        synthetic=False,
        artifact_sha256="abc",
        native_forecast_generated_utc=1005,
        native_forecast_available_utc=1005,
        outcome_available_utc=(1305, 1905),
    )
    arch_sha = compute_archive_sha256([personal])
    # Self-declared signoff without valid receipt must stay NOT_MEASURED_STATUS
    res = evaluate_complementarity(
        [personal],
        is_real_authorized_archive=True,
        authorization_manifest={
            "study_id": "s1",
            "archive_sha256": arch_sha,
            "consent": "granted_for_observational_research_only",
            "independent_review_signoff": "verified",
        },
    )
    assert res["status"] == NOT_MEASURED_STATUS
