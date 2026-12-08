"""48-step LightGBM trajectories are direct predictions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml_research.phase17.lightgbm_trajectories import (
    HORIZON_STEPS,
    KIND_INDEPENDENT,
    REPORT_MINUTES,
    TrajectoryTrainConfig,
    _fit_independent,
    _fit_residual,
    _predict_independent,
    _predict_residual,
    _wave1_protocol,
    assert_direct_trajectory,
    compare_lightgbm_trajectories,
)
from ml_research.phase17.protocol import (
    PHASE15_EXHAUSTIVE_HISTORICAL,
    PHASE16_STRIDE6_HISTORICAL,
    LabeledAbsoluteError,
    ProtocolMismatch,
)


def _bundle() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    n_rows = 90
    cgm = rng.normal(size=(n_rows, 4))
    contextual = np.column_stack(
        [cgm, rng.normal(size=(n_rows, 3))]
    )
    targets = np.empty((n_rows, HORIZON_STEPS), dtype=np.float64)
    for step in range(HORIZON_STEPS):
        targets[:, step] = (
            120.0
            + 4.0 * cgm[:, 0]
            + 6.0 * np.sin(step / 2.0)
            + 0.4 * rng.normal(size=n_rows)
        )
    return {"cgm_only": cgm, "contextual": contextual}, targets, np.arange(
        n_rows
    )


def test_four_architectures_cover_every_five_minute_step(
    tmp_path: Path,
) -> None:
    features, targets, origins = _bundle()
    train = np.zeros(90, dtype=bool)
    dev = np.zeros(90, dtype=bool)
    hold = np.zeros(90, dtype=bool)
    train[:50] = True
    dev[50:70] = True
    hold[70:] = True
    config = TrajectoryTrainConfig(
        n_estimators=3,
        num_leaves=4,
        residual_estimators=2,
        min_train_rows=20,
    )
    report = compare_lightgbm_trajectories(
        features,
        targets,
        origins.astype(np.int64),
        train,
        dev,
        hold,
        config=config,
        model_dir=tmp_path / "models",
    )
    assert report["interpolation_used"] is False
    assert report["horizon_steps"] == 48
    for contract in ("cgm_only", "contextual"):
        for kind, metrics in report["metrics"][contract].items():
            assert metrics["n_finite_steps"] == 48
            assert metrics["artifact_bytes"] > 0
            assert metrics["holdout_predict_ms"] >= 0.0
            for minutes in REPORT_MINUTES:
                point = metrics["holdout"][str(minutes)]
                assert point["n_eval"] > 0
                assert point["protocol_id"] == (
                    "previously_inspected_development"
                )
            dev_fp = metrics["dev"]["60"]["origin_fingerprint"]
            hold_fp = metrics["holdout"]["60"]["origin_fingerprint"]
            assert dev_fp != hold_fp
            assert kind
    with pytest.raises(ValueError):
        assert_direct_trajectory(
            np.zeros((2, 48)), "naive_interpolation"
        )


def test_a_missing_horizon_stays_missing() -> None:
    features, targets, _origins = _bundle()
    targets[:, 3] = np.nan
    train = np.zeros(len(targets), dtype=bool)
    train[:50] = True
    config = TrajectoryTrainConfig(
        n_estimators=2, num_leaves=4, min_train_rows=20
    )
    models = _fit_independent(features["cgm_only"], targets, train, config)
    assert models[3] is None
    assert models[2] is not None
    predicted = _predict_independent(models, features["cgm_only"][:5])
    assert predicted.shape == (5, 48)
    assert np.all(np.isnan(predicted[:, 3]))
    assert np.all(np.isfinite(predicted[:, 2]))
    assert np.all(np.isfinite(predicted[:, 4]))


def test_residual_ignores_columns_missing_on_every_training_row() -> None:
    rng = np.random.default_rng(3)
    features = rng.normal(size=(50, 3))
    features = np.column_stack([features, np.full(50, np.nan)])
    targets = np.full((50, HORIZON_STEPS), np.nan)
    targets[:, 0] = 110.0 + features[:, 0]
    train = np.ones(50, dtype=bool)
    config = TrajectoryTrainConfig(
        n_estimators=2,
        num_leaves=4,
        residual_estimators=2,
        min_train_rows=20,
    )
    models, keep = _fit_residual(features, targets, train, config)
    assert keep.tolist() == [True, True, True, False]
    assert models[0] is not None
    assert models[1] is None
    predicted = _predict_residual(models, features[:2], keep)
    assert np.all(np.isfinite(predicted[:, 0]))
    assert np.all(np.isnan(predicted[:, 1]))


def test_wave1_scores_are_not_phase15_or_phase16_errors() -> None:
    wave = LabeledAbsoluteError(
        mae=8.0,
        n_eval=20,
        label="wave1",
        protocol=_wave1_protocol("cgm_only", "holdout", "bounded"),
    )
    phase15 = LabeledAbsoluteError(
        mae=9.0,
        n_eval=20,
        label="phase15",
        protocol=PHASE15_EXHAUSTIVE_HISTORICAL,
    )
    phase16 = LabeledAbsoluteError(
        mae=7.0,
        n_eval=20,
        label="phase16",
        protocol=PHASE16_STRIDE6_HISTORICAL,
    )
    with pytest.raises(ProtocolMismatch):
        wave.delta(phase15)
    with pytest.raises(ProtocolMismatch):
        wave.delta(phase16)
    assert KIND_INDEPENDENT == "independent_horizon"
