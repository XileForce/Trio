"""Wave 2 history, mask, selection, and provenance checks.

These tests use synthetic arrays. They do not read a personal history.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ml_research.phase17.neural_data import (
    channel_stats,
    last_observed_glucose,
    observation_mask,
)
from ml_research.phase17.neural_trainer import TrainConfig
from ml_research.phase17.provenance_cache import ProvenanceRecord
from ml_research.phase17.sequence_contract import CGM_CHANNELS
from ml_research.phase17.typed_channels import (
    build_model,
    parameter_count,
    roles_for,
)
from ml_research.phase18.artifacts import read_prediction, write_prediction
from ml_research.phase18.cache_contract import CorruptArtifactError
from ml_research.phase18.cohorts import (
    cohort_from_origins,
    history_rows,
    inner_fit_validation,
    rows_overlap,
)
from ml_research.phase18.labels import (
    assert_matches_reference,
    trajectory_targets,
)
from ml_research.phase18.lightgbm_broad import fit_retained_ensemble
from ml_research.phase18.masking import (
    apply_scenario,
    mask_unobserved_treatments,
)
from ml_research.phase18.metrics import (
    dropout_helps_missingness,
    promote_sensitivity,
    select_eligible,
)
from ml_research.phase18.plan import lightgbm_jobs, neural_jobs, patchtst_jobs
from ml_research.phase18.public_report import public_summary, render_report
from ml_research.phase18.specs import (
    assert_retained,
    cgm_lstm_spec,
    contextual_lstm_spec,
    lstm_control_spec,
    patchtst_challenger_spec,
    short_delta_spec,
)
from ml_research.phase18.train_loop import (
    channel_stats_chunked,
    fit_windows,
    last_glucose,
    pack_rows,
)
from ml_research.privacy import scan_staged_or_file
from ml_research.targets import _match_cgm_value

DOC = "aegis-research/docs/29_PHASE1_8CD_BROADER_TRAINING_AND_ROBUSTNESS.md"


def _origins() -> np.ndarray:
    start = 1_700_000_000
    return start + np.arange(200 * 288, dtype=np.int64) * 300


def test_histories_share_one_holdout() -> None:
    origins = _origins()
    cohort = cohort_from_origins(origins)
    holdout = cohort.holdout_rows
    recent = history_rows(cohort, "recent_60d", 1)
    older = history_rows(cohort, "pretrain_older_60d", 1)
    assert rows_overlap(recent, holdout) == 0
    assert rows_overlap(older, holdout) == 0
    assert rows_overlap(history_rows(cohort, "full", 1), holdout) == 0
    assert set(recent.tolist()).isdisjoint(older.tolist())
    assert set(recent.tolist()) | set(older.tolist()) == set(
        cohort.train_rows.tolist()
    )
    assert np.array_equal(cohort.holdout_rows, holdout)


def test_stride_is_a_subset_and_purge_separates_fit() -> None:
    origins = _origins()
    cohort = cohort_from_origins(origins)
    dense = history_rows(cohort, "recent_6m", 1)
    sparse = history_rows(cohort, "recent_6m", 6)
    assert set(sparse.tolist()) <= set(dense.tolist())
    assert sparse.size < dense.size
    fit, val = inner_fit_validation(history_rows(cohort, "full", 1), origins)
    assert rows_overlap(fit, val) == 0
    assert int(origins[fit].max()) <= int(origins[val].min()) - 30 * 3600


def test_trajectory_matcher_keeps_the_earlier_tie() -> None:
    events = np.array([0, 100, 200], dtype=np.int64)
    values = np.array([1.0, 2.0, 3.0])
    origins = np.array([150 - 300], dtype=np.int64)
    got = trajectory_targets(events, values, origins, horizon=1)
    expected = _match_cgm_value(
        events.tolist(), values.tolist(), 150
    )
    assert got[0, 0] == pytest.approx(2.0)
    assert expected == pytest.approx(2.0)
    assert_matches_reference(events, values, origins, horizon=1)


def test_last_glucose_and_chunked_stats_match() -> None:
    names = CGM_CHANNELS
    roles = roles_for(names)
    raw = np.full((4, 8, 4), np.nan, dtype=np.float64)
    raw[:, :, 1] = 0.0
    raw[0, 2, 0] = 90.0
    raw[0, 2, 1] = 1.0
    raw[0, 6, 0] = 110.0
    raw[0, 6, 1] = 1.0
    assert last_glucose(raw, names)[0] == pytest.approx(110.0)
    assert last_observed_glucose(raw, names, 8)[0] == pytest.approx(110.0)
    rng = np.random.default_rng(0)
    sample = rng.normal(size=(12, 8, 4)).astype(np.float64)
    sample[:, :, 1] = 1.0
    rows = np.arange(sample.shape[0])
    observed = observation_mask(sample, roles)
    reference = channel_stats(sample, observed, rows, roles, "zscore")
    got = channel_stats_chunked(sample, rows, roles, sample.shape[1])
    for left, right in zip(reference, got, strict=True):
        assert left["center"] == pytest.approx(right["center"], abs=1e-5)
        assert left["scale"] == pytest.approx(right["scale"], abs=1e-5)


def test_pack_rows_refuses_a_shorter_context() -> None:
    names = CGM_CHANNELS
    roles = roles_for(names)
    source = np.zeros((2, 10, 4), dtype=np.float32)
    stats = channel_stats_chunked(source, np.array([0]), roles, 10)
    with pytest.raises(ValueError):
        pack_rows(source, np.array([0]), names, roles, stats, 8)


def test_wearable_scenario_keeps_value_slots() -> None:
    names = (
        "glucose",
        "glucose_observed",
        "hr",
        "hr_observed",
    )
    packed = np.ones((2, 6, 8), dtype=np.float32)
    packed[:, :, 0] = 120.0
    packed[:, :, 2] = 70.0
    after = apply_scenario(packed, names, "missing_heart_rate")
    assert np.array_equal(after[:, :, 0], packed[:, :, 0])
    assert np.array_equal(after[:, :, 2], packed[:, :, 2])
    assert np.all(after[:, :, 4 + 2] == 0.0)
    assert np.all(after[:, :, 4 + 0] == 1.0)
    assert np.all(after[:, :, 1] == 1.0)
    assert np.all(after[:, :, 3] == 0.0)


def test_cgm_only_input_refuses_a_dose_channel() -> None:
    names = ("glucose", "insulin_units")
    packed = np.zeros((1, 2, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        apply_scenario(packed, names, "cgm_only_input")


def test_unlogged_treatments_stay_missing() -> None:
    names = [
        "mins_since_last_carb",
        "carbs_g_1h",
        "insulin_coverage_code",
        "basal_u_30m",
    ]
    matrix = np.array(
        [
            [999.0, 0.0, 0.0, 0.0],
            [10.0, 25.0, 2.0, 0.0],
        ],
        dtype=np.float64,
    )
    out = mask_unobserved_treatments(matrix, names)
    assert np.isnan(out[0, 1])
    assert np.isnan(out[0, 3])
    assert out[1, 1] == pytest.approx(25.0)
    assert out[1, 3] == pytest.approx(0.0)


def _run(
    label: str,
    mae: float,
    *,
    eligible: bool,
    strategy: str = "recent_60d",
    holdout: float = 99.0,
) -> dict:
    return {
        "family": "lstm_contextual",
        "role": "history" if eligible else "optimization",
        "strategy": strategy,
        "stride": 1,
        "eligible": eligible,
        "run_label": label,
        "calibration": {"path": {"mae": mae}},
        "holdout": {"path": {"mae": holdout}},
    }


def test_selection_ignores_a_better_holdout() -> None:
    runs = [
        _run("control", 12.0, eligible=True, holdout=5.0),
        _run("wider-history", 11.0, eligible=True, strategy="recent_6m"),
        _run("ineligible", 5.0, eligible=False, holdout=1.0),
    ]
    chosen = select_eligible(runs, "lstm_contextual")
    assert chosen is not None
    assert chosen["run_label"] == "wider-history"
    promoted = promote_sensitivity(runs[0], runs)
    assert promoted["run_label"] == "ineligible"
    assert promote_sensitivity(runs[0], [runs[1]])["run_label"] == "control"
    close = _run("close", 11.5, eligible=False)
    assert promote_sensitivity(runs[0], [close])["run_label"] == "control"


def test_dropout_rule() -> None:
    full = {
        "full": 10.0,
        "cgm_only_input": 14.0,
        "missing_all_wearables": 13.0,
    }
    dropped = {
        "full": 10.5,
        "cgm_only_input": 12.0,
        "missing_all_wearables": 11.0,
    }
    assert dropout_helps_missingness(
        full,
        dropped,
        full_context_full=10.0,
        full_context_dropout=10.5,
    )
    dropped["full"] = 12.0
    assert not dropout_helps_missingness(
        full,
        dropped,
        full_context_full=10.0,
        full_context_dropout=12.0,
    )


def test_job_ids_and_retained_graphs() -> None:
    jobs = neural_jobs() + patchtst_jobs() + lightgbm_jobs()
    ids = [job["run_id"] for job in jobs]
    assert len(ids) == len(set(ids))
    assert any(job["eligible"] for job in jobs if job["role"] == "history")
    assert all(
        job["eligible"] is False
        for job in neural_jobs()
        if job["role"] == "optimization"
    )
    assert parameter_count(contextual_lstm_spec(288)) == 31177
    assert parameter_count(contextual_lstm_spec(144)) == 31177
    assert parameter_count(patchtst_challenger_spec()) == 323024
    assert parameter_count(cgm_lstm_spec()) < 31177
    assert parameter_count(short_delta_spec()) < 31177
    wide = replace(
        lstm_control_spec(context_length=16, n_channels=4, horizon=4),
        hidden=128,
    )
    with pytest.raises(ValueError):
        assert_retained(wide)


def test_tiny_fit_counts_train_augmentation_only() -> None:
    names = CGM_CHANNELS
    roles = roles_for(names)
    spec = lstm_control_spec(
        context_length=16, n_channels=4, horizon=4, names=names
    )
    source = np.zeros((40, 16, 4), dtype=np.float32)
    source[:, :, 0] = 100.0
    source[:, :, 1] = 1.0
    targets = np.full((40, 4), 100.0, dtype=np.float32)
    calls = {"n": 0}

    def _augment(packed: np.ndarray, _names: tuple[str, ...], _rng: object):
        calls["n"] += 1
        return packed

    import torch

    fit_windows(
        build_model(spec),
        source,
        names,
        roles,
        channel_stats_chunked(source, np.arange(20), roles, 16),
        targets,
        np.arange(20),
        np.arange(20, 28),
        TrainConfig(max_epochs=1, patience=1, batch_size=8, seed=1),
        np.ones(4, dtype=np.float32),
        16,
        device=torch.device("cpu"),
        amp="fp32",
        augment=_augment,
    )
    assert calls["n"] == 3


def test_prediction_checksum_detects_a_changed_byte(tmp_path: Path) -> None:
    record = ProvenanceRecord(
        source_data_fingerprint="synthetic-wave2",
        ordered_origins_sha256="a" * 64,
        ordered_origins_count=4,
        preprocessing_version="phase18_sequence_v1",
        availability_scenario="unit",
        input_feature_contract="cgm_only",
        model_artifact_hash="unit-weight",
        checkpoint_revision="phase18_wave2_v1",
        context_length=16,
        forecast_horizon_steps=4,
        forecast_horizon_minutes=20,
        numerical_precision="float32",
        dependency_versions={"numpy": "test"},
        config_hashes={
            "run_id": "unit",
            "strategy": "recent_60d",
            "stride": "1",
            "seed": "1",
            "scenario": "unit",
            "role": "phase18_wave2_prediction",
        },
        artifact_role="phase18_wave2_prediction",
    )
    values = np.arange(4, dtype=np.float32)
    key = write_prediction(tmp_path, record, values)
    path = tmp_path / f"{key}.npy"
    payload = bytearray(path.read_bytes())
    payload[-1] ^= 0xFF
    path.write_bytes(payload)
    with pytest.raises(CorruptArtifactError):
        read_prediction(tmp_path, record)


def test_blend_weight_rows_must_be_unseen() -> None:
    features = np.ones((20, 3), dtype=np.float64)
    targets = np.ones((20, 48), dtype=np.float64)
    with pytest.raises(ValueError, match="overlap"):
        fit_retained_ensemble(
            features,
            targets,
            np.arange(10),
            np.array([9, 10, 11]),
        )


def test_public_report_passes_the_privacy_scan() -> None:
    text = render_report(
        public_summary(
            {
                "n_parent": 10,
                "n_train": 6,
                "n_calibration": 2,
                "n_holdout": 2,
                "notes": ["Holdout is fixed for every history."],
                "selected": {"lstm_contextual": "control"},
                "runs": [
                    _run("control", 11.0, eligible=True),
                ],
            }
        )
    )
    assert "C:\\Users" not in text
    assert "/Users/" not in text
    assert "not used to choose" in text
    assert scan_staged_or_file(DOC, text) == []
