"""Wave 3 ensembles, rare events, distillation, and freeze restoration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml_research.phase17.distillation import fit_dev_students
from ml_research.phase17.e2e_restoration import (
    run_frozen_e2e,
    seal_synthetic_epoch,
)
from ml_research.phase17.ensembles import (
    fit_schemes,
    leave_one_out_names,
    retention_decision,
    select_scheme,
)
from ml_research.phase17.freeze import (
    canonical_config_hash,
    prospective_status,
    verify_phase17_manifest,
    write_phase17_epoch,
)
from ml_research.phase17.historical_eval import (
    assert_cgm_only_nonempty,
    cohort_masks,
    coverage_record,
    shift_delayed_context,
)
from ml_research.phase17.rare_events import (
    positive_window_mask,
    reconcile_low_windows,
)
from ml_research.phase17.teacher_registry import (
    eligibility_from_metadata,
    ensemble_license,
    license_for_teacher_name,
)


def test_chronos3_tiny_is_eligible_from_checkpoint_metadata() -> None:
    decision = license_for_teacher_name("chronos3_tiny")
    assert decision["eligible"] is True
    assert decision["status"] == "ELIGIBLE"
    assert decision["license"] == "apache-2.0"
    assert decision["repo"] == "amazon/chronos-3-tiny"
    members = ensemble_license(
        ["lightgbm_only_ensemble", "chronos3_tiny", "patchtst_compact"]
    )
    assert members["eligible"] is True


def test_missing_or_noncommercial_metadata_is_not_eligible() -> None:
    missing = eligibility_from_metadata({"revision": "abc"})
    assert missing["eligible"] is False
    assert missing["status"] == "UNVERIFIED_LICENSE"
    refused = eligibility_from_metadata(
        {
            "revision": "abc",
            "license": "timesfm-non-commercial-license-v1.0",
        }
    )
    assert refused["eligible"] is False
    mismatch = eligibility_from_metadata(
        {"revision": "other", "license": "apache-2.0"},
        expected_revision="abc",
    )
    assert mismatch["status"] == "REVISION_MISMATCH"
    unknown = license_for_teacher_name("not_a_registered_teacher")
    assert unknown["eligible"] is False


def test_ensemble_weights_ignore_holdout_labels() -> None:
    generator = np.random.default_rng(4)
    y = generator.normal(size=60)
    columns = {
        "lightgbm": y + generator.normal(scale=0.2, size=60),
        "lstm": y + generator.normal(scale=1.0, size=60),
    }
    dev = np.zeros(60, dtype=bool)
    dev[:30] = True
    first = fit_schemes(y, columns, dev)
    scrambled = y.copy()
    scrambled[30:] += 40.0
    second = fit_schemes(scrambled, columns, dev)
    assert first["mse"]["weights"] == second["mse"]["weights"]
    assert first["equal"]["weights"] == second["equal"]["weights"]
    assert first["dev_rows_only"] is True


def test_leave_one_out_and_retention_use_development_margin() -> None:
    kept = leave_one_out_names(
        ["lightgbm", "lstm", "chronos2_14d_lora"], "lstm"
    )
    assert kept == ["lightgbm", "chronos2_14d_lora"]
    small = retention_decision(10.0, 10.2, "lstm")
    assert small["retain"] is False
    clear = retention_decision(10.0, 11.2, "chronos2_14d_lora")
    assert clear["retain"] is True
    assert clear["margin_mgdl"] == 1.0
    assert select_scheme({"equal": 3.0, "regularized": 2.0, "mse": 2.5}) == (
        "regularized"
    )


def test_thirty_two_windows_are_not_thirty_two_episodes() -> None:
    step = 300
    n = 140
    times = np.arange(n, dtype=np.int64) * step
    values = np.full(n, 120.0)
    values[50:90] = 55.0
    origin_index = np.arange(40, 72)
    origins = times[origin_index]
    labels = np.full((32, 48), 120.0)
    for row, index in enumerate(origin_index):
        for col in range(48):
            future = int(index) + col + 1
            if future < n:
                labels[row, col] = values[future]
    windows = positive_window_mask(labels)
    assert int(np.sum(windows)) == 32
    report = reconcile_low_windows(
        origins, labels, times, values, reported_positive_windows=32
    )
    assert report["windows_match_report"] is True
    assert report["n_positive_windows"] == 32
    assert report["n_independent_episodes"] == 1
    assert report["status"] == "INSUFFICIENT_EVIDENCE"
    assert report["thresholds_tuned"] is False


def test_sampling_is_not_called_exhaustive() -> None:
    sampled = coverage_record(
        n_eligible_stride1=1000,
        n_scored=100,
        stride_steps=6,
        protocol_id="phase16_stride6_historical",
    )
    assert sampled["sampling"] == "sampled"
    assert sampled["described_as_exhaustive"] is False
    assert sampled["coverage"] == 0.1
    full = coverage_record(
        n_eligible_stride1=1000,
        n_scored=1000,
        stride_steps=1,
        protocol_id="phase15_exhaustive_historical",
    )
    assert full["sampling"] == "exhaustive_stride_1"
    masks = cohort_masks(
        np.array(["TRIO_ERA", "HISTORICAL_CGM_WEARABLE"]),
        contextual=np.array([True, False]),
        cgm_only_inputs=np.array([True, True]),
        missing_context=np.array([True, True]),
        delayed_input=np.array([True, True]),
    )
    assert_cgm_only_nonempty(masks)
    empty = dict(masks)
    empty["cgm_only_inputs"] = np.array([False, False])
    with pytest.raises(RuntimeError):
        assert_cgm_only_nonempty(empty)


def test_delayed_context_uses_older_values_only() -> None:
    values = np.zeros((1, 8, 3), dtype=np.float32)
    values[0, :, 0] = np.arange(8)
    values[0, :, 1] = 1.0
    values[0, :, 2] = np.arange(10, 18)
    delayed = shift_delayed_context(
        values,
        ("glucose", "glucose_observed", "hr"),
        delay_steps=2,
    )
    assert np.array_equal(delayed[0, :, 0], values[0, :, 0])
    assert np.isnan(delayed[0, 0, 2]) and np.isnan(delayed[0, 1, 2])
    assert delayed[0, 2, 2] == 10.0
    assert delayed[0, -1, 2] == 15.0


def test_students_fit_on_development_and_score_observed_glucose() -> None:
    generator = np.random.default_rng(5)
    n = 40
    features = generator.normal(size=(n, 3))
    observed = features[:, 0] * 2.0 + 0.1 * generator.normal(size=n)
    teacher = observed + 0.5
    dev = np.zeros(n, dtype=bool)
    hold = np.zeros(n, dtype=bool)
    dev[:24] = True
    hold[24:] = True
    first = fit_dev_students(features, observed, teacher, dev, hold)
    shifted = teacher.copy()
    shifted[hold] += 25.0
    second = fit_dev_students(features, observed, shifted, dev, hold)
    assert first["students"]["teacher_only"]["mae"] == (
        second["students"]["teacher_only"]["mae"]
    )
    observed = first["students"]["observed_outcome_only"]
    assert observed["holdout_used_for_fit"] is False
    assert first["students"]["combined_objective"]["eval_target"] == (
        "observed_glucose"
    )


def test_phase17_epoch_does_not_replace_phase16(tmp_path: Path) -> None:
    epoch = tmp_path / "phase17_epoch"
    epoch.mkdir()
    note = epoch / "note.txt"
    note.write_text("frozen", encoding="utf-8")
    from ml_research.manifest import sha256_file

    digest = sha256_file(note)
    write_phase17_epoch(
        epoch,
        {
            "files": {"note.txt": digest},
            "external_hashes": {},
            "config_hashes": {"note": canonical_config_hash({"a": 1})},
        },
        allow_public_synthetic=True,
    )
    assert verify_phase17_manifest(epoch)["passed"] is True
    with pytest.raises(FileExistsError):
        write_phase17_epoch(
            epoch,
            {
                "files": {"note.txt": digest},
                "config_hashes": {"note": "x"},
            },
            allow_public_synthetic=True,
        )
    with pytest.raises(FileExistsError):
        write_phase17_epoch(
            tmp_path / "phase16_epoch",
            {
                "epoch_id": "phase16_epoch",
                "files": {},
                "config_hashes": {"note": "x"},
            },
            allow_public_synthetic=True,
        )
    status = prospective_status(
        engineering_ready=True,
        synthetic_e2e_ready=True,
        historical_replay_available=True,
        n_post_freeze_cutoffs=0,
    )
    assert status["prospective_evidence"] == "PROSPECTIVE_VALIDATION_PENDING"
    assert status["gate_1c_pass"] is False
    assert status["engineering_freeze_readiness"] == "READY"
    assert status["synthetic_e2e_readiness"] == "READY"
    assert status["historical_replay"] == "AVAILABLE"
    assert canonical_config_hash({"a": 1}) != canonical_config_hash({"a": 2})


def test_synthetic_e2e_restoration_runs_frozen_models(tmp_path: Path) -> None:
    epoch = tmp_path / "phase17_epoch"
    seal_synthetic_epoch(epoch)
    result = run_frozen_e2e(epoch)
    assert result["passed"] is True
    assert result["inference"] == "frozen_forward"
    assert result["persistence_only"] is False
    assert result["neural_reload_max_abs"] < 1e-4
    assert result["lightgbm_reload_max_abs"] < 1e-4
    assert result["n_matured"] > 0
    assert "frozen_neural_inference" in result["stages"]
    assert "matured_outcome" in result["stages"]
    assert result["holdout_used_for_weights"] is False
