"""Phase 1.14 tests: uncertainty, reliability, temporal, complementarity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml_research.phase110.prediction_cache import (
    PredictionCache,
    make_identity,
)
from ml_research.phase111.trio_complementarity import (
    NOT_MEASURED_STATUS,
    ComparativeForecastRecord,
    compute_archive_sha256,
    evaluate_complementarity,
    validate_record_provenance,
)
from ml_research.phase114.reliability_and_temporal import (
    calibration_quality_analysis,
    circadian_horizon_analysis,
    directional_reference_comparison,
    event_clustered_turning_points,
    horizon_reliability_analysis,
)


def test_point_only_uncertainty_and_quarantine(tmp_path: Path) -> None:
    cache = PredictionCache(tmp_path / "pcache")
    origins = np.arange(4, dtype=np.int64) * 300
    ident = make_identity(
        model_identity="m_point",
        architecture="lgbm_parent_v1",
        ordered_contract=("f0",),
        data_fingerprint="fp",
        preprocessing_id="p1",
        normalization="none",
        ordered_origins=origins,
        partition="holdout",
        missing_context_scenario="full",
        precision="float32",
        dependency_versions={"numpy": "2"},
        horizon=3,
        quantiles=(0.05, 0.5, 0.95),
        uncertainty_kind="point_only",
    )
    pt = np.full((4, 3), 120.0, dtype=np.float32)
    q_nan = np.full((4, 3, 3), np.nan, dtype=np.float32)
    stored = cache.store(ident, pt, q_nan)
    assert np.all(np.isnan(stored.quantiles))
    assert cache.quarantine(ident.cache_key()) is not None
    assert cache.load(ident) is None


def test_reliability_and_temporal_suite() -> None:
    rng = np.random.default_rng(14)
    n, h = 60, 48
    origins = np.arange(n, dtype=np.int64) * 300 + 1_720_000_000
    c0 = np.full(n, 120.0)
    y_true = 120.0 + rng.normal(0.0, 12.0, size=(n, h))
    lgbm = y_true + rng.normal(0.0, 5.0, size=(n, h))
    lstm = y_true + rng.normal(0.0, 5.0, size=(n, h))
    ens = 0.5 * (lgbm + lstm)
    lo, hi = ens - 25.0, ens + 25.0
    vol = np.full(n, 8.0)
    slope = rng.normal(0.0, 0.8, size=n)
    hrs = np.linspace(0.0, 23.0, n)

    hr = horizon_reliability_analysis(
        y_true, ens, lgbm, lstm, vol, np.abs(slope)
    )
    assert "15m" in hr and "240m" in hr
    cal = calibration_quality_analysis(y_true, ens, lo, hi, lgbm, lstm, c0)
    assert 0.0 <= cal["simultaneous_trajectory_coverage"] <= 1.0
    circ = circadian_horizon_analysis(y_true, ens, hrs)
    assert set(circ.keys()) == {"morning", "afternoon", "evening", "overnight"}

    # Short < 12-step forecast refused for 60m turning-point evaluation
    with pytest.raises(ValueError, match=">= 12"):
        event_clustered_turning_points(
            origins, y_true[:, :6], ens[:, :6], slope, c0
        )

    # Overlapping 5-minute origins cluster into discrete events
    sl_cluster = np.zeros(n)
    sl_cluster[10:14] = 1.0
    yt_cluster = np.full((n, h), 120.0)
    yt_cluster[10:14, 11] = 100.0  # -20 mg/dL reversal across 4 adjacent steps
    tp = event_clustered_turning_points(
        origins, yt_cluster, yt_cluster, sl_cluster, c0
    )
    assert tp["true_reversal_events"] == 1
    assert tp["matched_events"] == 1

    dr = directional_reference_comparison(y_true, ens, c0, slope)
    assert dr["n_valid"] == n


def test_complementarity_adversarial_provenance_cases() -> None:
    t0 = 1_720_000_000

    def _mk(**kw: object) -> ComparativeForecastRecord:
        base = dict(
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
            outcome_available_utc=(t0 + 305, t0 + 605),
        )
        base.update(kw)
        return ComparativeForecastRecord(**base)  # type: ignore[arg-type]

    assert validate_record_provenance(
        _mk(native_forecast_available_utc=None)
    ) == (False, "missing_native_forecast_available_utc")
    assert validate_record_provenance(
        _mk(outcome_available_utc=(t0 + 250, t0 + 605))
    ) == (False, "outcome_available_before_target")
    assert validate_record_provenance(
        _mk(forecast_generated_utc=t0 + 600, forecast_available_utc=t0 + 605)
    ) == (False, "forecast_generated_after_targets")
    assert validate_record_provenance(_mk(outcome_available_utc=None)) == (
        False,
        "missing_per_target_outcome_availability",
    )
    assert validate_record_provenance(_mk(aegis_q05=(np.nan, 100.0))) == (
        False,
        "missing_or_malformed_uncertainty",
    )
    assert validate_record_provenance(
        _mk(evidence_class="fabricated_class")
    ) == (False, "invalid_evidence_class:fabricated_class")

    # Caller-created auth without independent_review_signoff fails closed
    rec = _mk()
    caller_auth = {
        "study_id": "self",
        "consent": "granted_for_observational_research_only",
        "archive_sha256": compute_archive_sha256([rec]),
    }
    res = evaluate_complementarity(
        [rec],
        is_real_authorized_archive=True,
        authorization_manifest=caller_auth,
    )
    assert res["status"] == NOT_MEASURED_STATUS
