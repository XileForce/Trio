"""Sampling, coverage, and Chronos-3 support for the Wave 2A screen."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml_research.phase16.chronos2_fit import LoRAGuardError, assert_lora_model
from ml_research.phase17.chronos_personalization import (
    ADAPTATION_MODE,
    CONTEXT_LADDER,
    PREPROCESSING_VERSION,
    SAMPLER,
    SIZE_LADDER,
    STEP_LADDER,
    choose_weight_winner,
    chronos2_library_support,
    chronos3_training_support,
    consumed_context_report,
    coverage_report,
    fit_horizon_residual,
    forecast_provenance_fields,
    horizon_scores,
    improved,
    nested_stage_samples,
    promotion_size,
    recent_history,
    rows_ok,
    split_fit_validation,
    stage_is_complete,
    stratified_temporal_sample,
    wave2a_protocol,
)
from ml_research.phase17.protocol import (
    PHASE16_STRIDE6_HISTORICAL,
    PREVIOUSLY_INSPECTED_DEVELOPMENT,
    LabeledAbsoluteError,
    side_by_side,
)
from ml_research.phase17.provenance_cache import (
    ProvenanceCache,
    ProvenanceRecord,
)


def test_stratified_sample_is_not_the_earliest_segment() -> None:
    origins = np.arange(0, 20_000, dtype=np.int64)
    picked = stratified_temporal_sample(origins, 256)
    assert picked.shape == (256,)
    assert int(picked[0]) == int(origins[0])
    assert int(picked[-1]) == int(origins[-1])
    assert not np.array_equal(picked, origins[:256])
    assert np.all(np.diff(picked) > 0)


def test_size_stages_are_nested_across_the_span() -> None:
    origins = np.arange(0, 40_000, 30, dtype=np.int64)
    stages = nested_stage_samples(origins, SIZE_LADDER)
    assert set(stages) == set(SIZE_LADDER)
    for smaller, larger in zip(SIZE_LADDER, SIZE_LADDER[1:]):
        assert set(stages[smaller].tolist()).issubset(
            set(stages[larger].tolist())
        )
    assert int(stages[16384][0]) == int(origins[0])
    assert int(stages[16384][-1]) == int(origins[-1])
    assert not np.array_equal(stages[256], origins[:256])


def test_fit_validation_gap_is_at_least_thirty_hours() -> None:
    step = 1800
    origins = np.arange(0, 200 * 86400, step, dtype=np.int64)
    fit, val = split_fit_validation(origins)
    assert fit.size > 10
    assert val.size > 10
    assert int(val[0]) - int(fit[-1]) >= 30 * 3600
    assert int(fit[-1]) < int(val[0])


def test_recent_history_is_the_latest_tail() -> None:
    origins = np.arange(0, 400 * 86400, 1800, dtype=np.int64)
    recent = recent_history(origins, days=90)
    assert recent.size > 0
    assert int(recent[0]) >= int(origins[-1]) - 90 * 86400
    assert int(recent[-1]) == int(origins[-1])
    assert int(recent[0]) > int(origins[0])


def test_coverage_counts_overlap_without_timestamps() -> None:
    origins = np.array([0, 3600, 10_000_000], dtype=np.int64)
    report = coverage_report(origins, context_steps=2, step_seconds=300)
    assert report["n_windows"] == 3
    assert report["n_overlapping_windows"] == 0
    assert report["independent_days"] == 2
    assert report["unique_covered_days"] == 0.01
    assert report["sampler"] == SAMPLER
    assert "1970" not in json_dump(report)


def test_context_ladder_matches_five_minute_steps() -> None:
    expected = {
        "12h": 144,
        "24h": 288,
        "48h": 576,
        "3d": 864,
        "7d": 2016,
        "14d": 4032,
    }
    assert dict(CONTEXT_LADDER) == expected
    short = consumed_context_report(4032, 8192)
    assert short["truncated"] is False
    assert short["consumed_length"] == 4032
    assert short["truncation_sites"] == [
        "chronos.chronos2.pipeline.Chronos2Pipeline.predict",
        "chronos.chronos2.model.Chronos2Model._prepare_patched_context",
    ]
    long = consumed_context_report(4032, 100, "Resetting context_length to 100")
    assert long["truncated"] is True
    assert long["reportable_as_requested_context"] is False
    assert long["predict_warned_truncation"] is True


def test_wave2a_scores_are_not_a_phase16_delta() -> None:
    protocol = wave2a_protocol(
        "phase17_wave2a_stride6_ctx288", "stratified_temporal_v1"
    )
    ours = LabeledAbsoluteError(
        mae=20.0, n_eval=256, label="wave2a", protocol=protocol
    )
    phase16 = LabeledAbsoluteError(
        mae=24.71,
        n_eval=256,
        label="phase16",
        protocol=PHASE16_STRIDE6_HISTORICAL,
    )
    parent = LabeledAbsoluteError(
        mae=20.0,
        n_eval=256,
        label="unspecified_dev",
        protocol=PREVIOUSLY_INSPECTED_DEVELOPMENT,
    )
    assert side_by_side(ours, phase16)["comparable"] is False
    assert side_by_side(ours, parent)["comparable"] is False
    assert protocol.protocol_id == "previously_inspected_development"


def test_residual_is_per_step_not_one_bias() -> None:
    point = np.full((8, 48), 100.0)
    drift = np.arange(48, dtype=np.float64)
    labels = point + drift
    residual = fit_horizon_residual(labels, point)
    assert residual.shape == (48,)
    assert np.allclose(residual, drift)
    assert len(set(np.round(residual, 6))) > 1
    corrected = point + residual
    assert np.allclose(corrected, labels)


def test_promotion_stops_when_validation_stops_improving() -> None:
    assert improved(20.0, 19.7, 0.25) is True
    assert improved(20.0, 19.8, 0.25) is False
    rows = (
        {"status": "complete", "n_train": 256, "val_mae_60": 20.0},
        {"status": "complete", "n_train": 1024, "val_mae_60": 19.6},
        {"status": "complete", "n_train": 4096, "val_mae_60": 19.5},
    )
    assert promotion_size(rows) == 1024
    assert STEP_LADDER == (100, 300, 1000, 3000)


def test_winner_uses_validation_and_ignores_holdout() -> None:
    rows = (
        {
            "status": "complete",
            "weight_update": True,
            "mode": "lora",
            "val_mae_60": 18.0,
            "holdout_mae_60": 50.0,
        },
        {
            "status": "complete",
            "weight_update": True,
            "mode": "full",
            "val_mae_60": 17.5,
            "holdout_mae_60": 10.0,
        },
        {
            "status": "complete",
            "weight_update": False,
            "mode": "personal_residual",
            "val_mae_60": 1.0,
        },
        {
            "status": "complete",
            "weight_update": True,
            "mode": ADAPTATION_MODE,
            "val_mae_60": 19.0,
        },
    )
    winner = choose_weight_winner(rows)
    assert winner is not None
    assert winner["mode"] == "full"
    assert winner["val_mae_60"] == 17.5


def test_chronos3_fit_is_unsupported_and_does_not_load_base() -> None:
    report = chronos3_training_support()
    assert report["version"] == "3.0.0"
    assert report["fit_supported"] is False
    assert report["decision"] == "UNSUPPORTED_NO_TRAINING"
    assert report["base_loaded"] is False
    assert report["large_loaded"] is False
    assert report["fit_source_declares_not_implemented"] is True


def test_chronos2_fit_defaults_and_lora_fallback_guard() -> None:
    report = chronos2_library_support()
    assert report["version"] == "3.0.0"
    assert report["learning_rate_default"] == pytest.approx(1e-6)
    assert report["batch_size_default"] == 256
    assert report["finetune_modes"] == ["full", "lora"]
    assert report["lora_default"]["r"] == 8
    assert report["silent_lora_fallback_is_failure"] is True
    assert report["validation_enables_eval_and_best_checkpoint"] is True
    with pytest.raises(LoRAGuardError):
        assert_lora_model(object())


def test_stage_manifest_resume_requires_the_same_config(tmp_path: Path) -> None:
    path = tmp_path / "stages" / "lora.json"
    from ml_research.phase17.chronos_personalization import atomic_json

    atomic_json(
        path,
        {"status": "complete", "config_hash": "abc", "val_mae_60": 1.0},
    )
    assert stage_is_complete(path, "abc") is True
    assert stage_is_complete(path, "def") is False


def test_forecast_provenance_changes_with_context(tmp_path: Path) -> None:
    origins = np.arange(4, dtype=np.int64)
    cache = ProvenanceCache(tmp_path / "cache")
    base = forecast_provenance_fields(
        source_fingerprint="src",
        origins=origins,
        model_hash="weights",
        revision="rev",
        context_length=288,
        config={"mode": "lora", "steps": 100},
    )
    assert base["preprocessing_version"] == PREPROCESSING_VERSION
    record = ProvenanceRecord(**base)
    values = np.zeros((4, 48, 3), dtype=np.float32)
    cache.put_array(record, values, immutable=True)
    other = ProvenanceRecord(
        **forecast_provenance_fields(
            source_fingerprint="src",
            origins=origins,
            model_hash="weights",
            revision="rev",
            context_length=576,
            config={"mode": "lora", "steps": 100},
        )
    )
    assert cache.get_array(other) is None
    assert cache.get_array(record) is not None


def test_rows_ok_requires_recent_glucose_and_primary_labels() -> None:
    observed = np.ones((3, 16), dtype=np.float32)
    observed[1, -12:] = 0.0
    labels = np.ones((3, 48), dtype=np.float32)
    labels[2, 11] = np.nan
    keep = rows_ok(observed, labels)
    assert keep.tolist() == [True, False, False]


def test_horizon_scores_include_fifteen_minutes_and_the_path() -> None:
    labels = np.arange(48, dtype=np.float64).reshape(1, 48)
    point = labels + 2.0
    scores = horizon_scores(labels, point)
    assert scores["min_15"]["mae"] == pytest.approx(2.0)
    assert scores["min_60"]["mae"] == pytest.approx(2.0)
    assert scores["path"]["mae"] == pytest.approx(2.0)


def json_dump(payload: dict) -> str:
    import json

    return json.dumps(payload)
