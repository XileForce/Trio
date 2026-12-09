"""Phase 1.13 tests: epoch, reuse, intelligence, and complementarity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml_research.phase17.freeze import hash_tree
from ml_research.phase19.epochs import EpochContractError
from ml_research.phase111.trio_complementarity import (
    NOT_MEASURED_STATUS,
    ComparativeForecastRecord,
    compute_archive_sha256,
    evaluate_complementarity,
)
from ml_research.phase112.incremental_ingest import incremental_reuse_arrays
from ml_research.phase112.real_pipeline import verify_sealed_epoch
from ml_research.phase113.intelligence import (
    circadian_breakdown,
    internal_complementarity,
    scorecard_summary,
    turning_point_analysis,
    uncertainty_reliability,
)


def _make_synthetic_epoch(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in (
        ("portfolio_identity.json", '{"context_steps": 288}'),
        ("feature_schema.json", '{"names": ["f0"]}'),
        ("calibration.json", '{"offsets": [0.0], "floor": [1.0]}'),
        ("eligibility.json", '{"ok": true}'),
        ("calibration/equal_weight_baseline.npz", "stub"),
        ("ensemble/parent_blend_weights.npy", "stub"),
        ("lstm/model.pt", "stub"),
        ("lstm/model.sidecar.json", '{"spec": {"context_length": 288}}'),
        ("lightgbm/broad_full_s6/graph.json", '{"ok": true}'),
        ("lightgbm/recent_60d_s1/graph.json", '{"ok": true}'),
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    manifest = {
        "epoch_id": "phase19_baseline_epoch",
        "retained_portfolio": True,
        "prohibited_for_treatment": True,
        "weight_class": "synthetic_engineering",
        "files": hash_tree(root),
    }
    (root / "freeze_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return root


def test_verify_sealed_epoch_fails_closed_on_missing_or_tampered(
    tmp_path: Path,
) -> None:
    epoch = _make_synthetic_epoch(tmp_path / "epoch")
    with pytest.raises(EpochContractError, match="allow_synthetic"):
        verify_sealed_epoch(epoch)
    assert (
        verify_sealed_epoch(epoch, allow_synthetic=True)["epoch_id"]
        == "phase19_baseline_epoch"
    )

    # Tamper weight file -> fail closed
    (epoch / "lstm/model.pt").write_text("tampered", encoding="utf-8")
    with pytest.raises(EpochContractError, match="integrity"):
        verify_sealed_epoch(epoch, allow_synthetic=True)

    # Empty files dict -> fail closed
    man = json.loads(
        (epoch / "freeze_manifest.json").read_text(encoding="utf-8")
    )
    man["files"] = {}
    (epoch / "freeze_manifest.json").write_text(
        json.dumps(man), encoding="utf-8"
    )
    with pytest.raises(EpochContractError, match="non-empty files"):
        verify_sealed_epoch(epoch, allow_synthetic=True)


def test_incremental_reuse_arrays_exact_parity() -> None:
    prev_origins = np.arange(10, dtype=np.int64) * 300 + 1_700_000_000
    prev_vals = np.arange(20, dtype=np.float32).reshape(10, 2)
    curr_origins = np.arange(12, dtype=np.int64) * 300 + 1_700_000_000
    inv = {
        "input_feature_invalidation": {
            "cgm_history": {
                "min_origin_utc": int(curr_origins[8]),
                "max_origin_utc": int(curr_origins[11]),
            }
        }
    }

    def _recompute(subset: np.ndarray) -> np.ndarray:
        idx = (subset - 1_700_000_000) // 300
        return np.stack([idx * 2, idx * 2 + 1], axis=1).astype(np.float32)

    out, counts = incremental_reuse_arrays(
        prev_origins, prev_vals, curr_origins, _recompute, inv
    )
    assert counts["reused_origins"] == 8
    assert counts["recomputed_origins"] == 4
    np.testing.assert_array_equal(out, _recompute(curr_origins))


def test_predictive_intelligence_metrics_smoke() -> None:
    rng = np.random.default_rng(9)
    n, h = 40, 48
    origin_cgm = np.full(n, 120.0)
    y_true = 120.0 + rng.normal(0.0, 15.0, size=(n, h))
    lgbm = y_true + rng.normal(0.0, 6.0, size=(n, h))
    lstm = y_true + rng.normal(0.0, 6.0, size=(n, h))
    ens = 0.5 * (lgbm + lstm)
    sc = scorecard_summary(
        y_true, ens, origin_cgm, low=ens - 20, high=ens + 20
    )
    assert sc["n_cells"] == n * h
    assert "30m" in sc["horizons"]
    circ = circadian_breakdown(
        y_true, ens, lgbm, lstm, np.linspace(0.0, 23.0, n)
    )
    assert set(circ.keys()) == {"morning", "afternoon", "evening", "overnight"}
    tp = turning_point_analysis(
        y_true, ens, rng.normal(0.0, 1.0, size=n), origin_cgm
    )
    assert tp["outcome_defined_retrospective"] is True
    rel = uncertainty_reliability(y_true, ens, lgbm, lstm)
    assert len(rel["risk_coverage"]) == 4
    ic = internal_complementarity(y_true, lgbm, lstm, ens)
    assert "240m" in ic["horizons"]


def test_complementarity_digest_and_mixed_class_refusal() -> None:
    t0 = 1_720_000_000
    r1 = ComparativeForecastRecord(
        origin_utc=t0,
        forecast_generated_utc=t0 + 10,
        forecast_available_utc=t0 + 15,
        native_software_id="trio_v1",
        native_scenario="IOB",
        native_available=(True, True),
        aegis_model_id="aegis_v1",
        target_utc=(t0 + 300, t0 + 600),
        native_target_utc=(t0 + 300, t0 + 600),
        aegis_point=(110.0, 115.0),
        aegis_q05=(95.0, 100.0),
        aegis_q95=(125.0, 130.0),
        native_point=(112.0, 118.0),
        observed_outcome=(111.0, 116.0),
        matured_mask=(True, True),
        evidence_class="genuine_prospective",
        aegis_abstain=(False, False),
        synthetic=False,
        artifact_sha256="a" * 64,
        native_forecast_generated_utc=t0 + 5,
        native_forecast_available_utc=t0 + 10,
        outcome_available_utc=(
            t0 + 305,
            t0 + 650,
        ),
    )
    r2 = ComparativeForecastRecord(
        **{
            **r1.__dict__,
            "origin_utc": t0 + 3600,
            "forecast_generated_utc": t0 + 3610,
            "forecast_available_utc": t0 + 3615,
            "native_forecast_generated_utc": t0 + 3605,
            "native_forecast_available_utc": t0 + 3610,
            "target_utc": (t0 + 3900, t0 + 4200),
            "native_target_utc": (t0 + 3900, t0 + 4200),
            "outcome_available_utc": (t0 + 3905, t0 + 4250),
            "evidence_class": "previously_inspected_historical_replay",
        }
    )
    bad_auth = {
        "study_id": "obs_1",
        "consent": "granted_for_observational_research_only",
        "archive_sha256": "wrong_digest",
    }
    assert (
        evaluate_complementarity(
            [r1],
            is_real_authorized_archive=True,
            authorization_manifest=bad_auth,
        )["status"]
        == NOT_MEASURED_STATUS
    )

    from ml_research.phase111.trio_complementarity import (
        _expected_review_receipt_sha256,
    )

    arch_sha = compute_archive_sha256([r1, r2])
    good_auth = {
        "study_id": "obs_1",
        "consent": "granted_for_observational_research_only",
        "independent_review_signoff": "verified",
        "reviewer_id": "ind_rev_1",
        "review_timestamp_utc": 1700000100,
        "independent_review_receipt_sha256": _expected_review_receipt_sha256(
            "obs_1", arch_sha, "ind_rev_1", 1700000100
        ),
        "archive_sha256": arch_sha,
    }
    mixed = evaluate_complementarity(
        [r1, r2],
        is_real_authorized_archive=True,
        authorization_manifest=good_auth,
    )
    assert mixed["status"] == NOT_MEASURED_STATUS
    assert mixed["reason"] == "mixed_evidence_classes_refused"

    # Single-class with per-target availability: only step 1 is matched (1 cell)
    r1_partial = ComparativeForecastRecord(
        **{
            **r1.__dict__,
            "forecast_generated_utc": t0 + 320,
            "forecast_available_utc": t0 + 325,
            "outcome_available_utc": (t0 + 305, t0 + 650),
        }
    )
    arch_single = compute_archive_sha256([r1_partial])
    auth_single = {
        "study_id": "obs_1",
        "consent": "granted_for_observational_research_only",
        "independent_review_signoff": "verified",
        "reviewer_id": "ind_rev_1",
        "review_timestamp_utc": 1700000100,
        "independent_review_receipt_sha256": _expected_review_receipt_sha256(
            "obs_1", arch_single, "ind_rev_1", 1700000100
        ),
        "archive_sha256": arch_single,
    }
    single = evaluate_complementarity(
        [r1_partial],
        is_real_authorized_archive=True,
        authorization_manifest=auth_single,
    )
    assert single["scenarios"]["IOB"]["shared_cell_count"] == 1
