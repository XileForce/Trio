"""Wave 3 tests: robust normalization, workout semantics, hybrid repair."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ml_research.phase17.sequence_contract import channel_names_for
from ml_research.phase19.sequence_channels import CONTEXT_STEPS
from ml_research.phase111.hybrid_repair import run_focused_hybrid_repair
from ml_research.phase111.robust_inputs import (
    RobustNormalizationContract,
    WorkoutRecord,
    compute_workout_semantics,
)


def test_robust_normalization_handles_sentinels_constants_missing_and_ood() -> (
    None
):
    names = (
        "mins_since_last_carb",  # all sentinel 999 -> ineligible
        "constant_feat",  # constant 5.0 -> constant_clipped
        "all_missing",  # all NaN -> ineligible
        "normal_feat",  # normal measured feature + zero
    )
    x_train = np.array(
        [
            [999.0, 5.0, np.nan, 0.0],
            [999.0, 5.0, np.nan, 10.0],
            [999.0, 5.0, np.nan, 20.0],
            [999.0, 5.0, np.nan, 30.0],
        ],
        dtype=np.float64,
    )
    contract = RobustNormalizationContract.fit(x_train, names, clip_z=6.0)
    assert contract.specs[0].eligible is False
    assert contract.specs[1].is_constant is True
    assert contract.specs[2].eligible is False
    assert contract.specs[3].eligible is True

    x_holdout = np.array(
        [
            [
                30.0,
                50.0,
                12.0,
                0.0,
            ],  # unseen carb, OOD constant, unseen missing, observed zero
            [999.0, np.inf, np.nan, np.nan],
        ],
        dtype=np.float64,
    )
    packed, diag = contract.transform(x_holdout)
    assert np.all(np.isfinite(packed))
    vals = packed[:, :4]
    masks = packed[:, 4:]

    # Ineligible columns stay 0 with mask=0 even when holdout has finite values
    assert masks[0, 0] == 0.0 and vals[0, 0] == 0.0
    assert masks[0, 2] == 0.0 and vals[0, 2] == 0.0

    # OOD shift on constant column is clipped to clip_z=6.0, not 45.0
    assert vals[0, 1] == pytest.approx(6.0)
    assert masks[0, 1] == 1.0
    assert diag["ood_clipped"] == 1

    # Observed zero in normal_feat is distinct from missing NaN in row 1
    assert masks[0, 3] == 1.0
    assert masks[1, 3] == 0.0
    assert diag["nonfinite_masked"] == 3


def test_workout_semantics_causality_overlaps_and_missingness() -> None:
    t0 = 1_720_000_000
    workouts = [
        # Completed workout
        WorkoutRecord(
            start_utc=t0 - 3600, end_utc=t0 - 1800, available_utc=t0 - 1800
        ),
        # Overlapping workout (30m overlap -> merged 45m, not 60m)
        WorkoutRecord(
            start_utc=t0 - 2700, end_utc=t0 - 900, available_utc=t0 - 900
        ),
        # Retrospectively entered workout: available_utc > t0
        WorkoutRecord(
            start_utc=t0 - 600, end_utc=t0 - 300, available_utc=t0 + 600
        ),
        # Ongoing active workout known causally at t0 + 300
        WorkoutRecord(
            start_utc=t0 + 100, end_utc=t0 + 1000, available_utc=t0 + 100
        ),
    ]
    cuts = np.array([t0, t0 + 300, t0 + 10 * 86400], dtype=np.int64)
    out = compute_workout_semantics(cuts, workouts, history_available=True)

    # At t0: retrospective excluded; last completed ended at t0-900 (15m)
    assert out["workout_history_available"][0] == 1.0
    assert out["workout_active_causal"][0] == 0.0
    assert out["mins_since_last_workout"][0] == pytest.approx(15.0)
    assert out["recent_exercise_duration_min"][0] == pytest.approx(45.0)

    # At t0+300: ongoing workout is active (200s elapsed -> +3.333m)
    assert out["workout_active_causal"][1] == 1.0
    assert out["recent_exercise_duration_min"][1] == pytest.approx(
        45.0 + 200.0 / 60.0, abs=1e-3
    )

    # At t0+10d: stale (>7d) -> mins_since is NaN
    assert np.isnan(out["mins_since_last_workout"][2])

    # Missing history
    missing = compute_workout_semantics(
        cuts, workouts, history_available=False
    )
    assert np.all(missing["workout_history_missing"] == 1.0)
    assert np.all(np.isnan(missing["mins_since_last_workout"]))


def test_focused_hybrid_repair_synthetic_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    n_rows = 40
    n_seq = len(channel_names_for("contextual"))
    windows = rng.normal(
        120.0, 15.0, size=(n_rows, CONTEXT_STEPS, n_seq)
    ).astype(np.float32)
    tab_names = ("mins_since_last_carb", "cgm_slope", "hr_mean")
    tabular = np.column_stack(
        [
            np.full(n_rows, 999.0),
            rng.normal(0.0, 1.5, size=n_rows),
            rng.normal(70.0, 8.0, size=n_rows),
        ]
    ).astype(np.float32)
    tabular[-8:, 0] = 25.0  # holdout sees real carb value after all-999 train
    targets = rng.normal(120.0, 12.0, size=(n_rows, 48)).astype(np.float32)

    summary = run_focused_hybrid_repair(
        tmp_path / "models_local" / "repair",
        windows=windows,
        tabular=tabular,
        tabular_names=tab_names,
        targets=targets,
        pretrain_fit=np.arange(0, 20),
        pretrain_val=np.arange(20, 28),
        adapt_fit=np.arange(28, 32),
        adapt_val=np.arange(32, 34),
        eval_rows=np.arange(34, 40),
        device=torch.device("cpu"),
        max_epochs_override=1,
    )
    assert summary["promoted"] is False
    assert "mins_since_last_carb" in summary["ineligible_features"]
    assert summary["metrics"]["nonfinite_preds"] == 0
    assert summary["metrics"]["mae"] is not None
