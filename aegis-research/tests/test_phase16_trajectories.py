"""Joint sequences and independent endpoints stay distinct."""

from __future__ import annotations

import numpy as np

from ml_research.phase16.framework import ForecastTrajectory
from ml_research.phase16.trajectories import evaluate_forecast_trajectory


def _path(kind: str, point: np.ndarray, validated: bool) -> ForecastTrajectory:
    return ForecastTrajectory(
        model_id="probe",
        step_minutes=5,
        kind=kind,
        point=point,
        lo=point - 10,
        hi=point + 10,
        validated_joint=validated,
    )


def test_joint_sequence_reports_step_and_endpoint_metrics() -> None:
    truth = np.vstack(
        [
            np.linspace(100.0, 148.0, 48),
            np.linspace(180.0, 100.0, 48),
        ]
    )
    pred = truth + 2.0
    scored = evaluate_forecast_trajectory(
        truth, _path("joint_sequence", pred, True)
    )
    assert scored["status"] == "SCORED"
    assert scored["jointly_modeled"] is True
    assert scored["interpolation_used"] is False
    assert len(scored["per_step_mae"]) == 48
    assert scored["horizons"]["min_240"]["status"] == "SCORED"
    assert scored["horizons"]["min_30"]["trend_accuracy"] == 1.0
    assert scored["primary_endpoint_metrics"]["min_30"]["n_eval"] == 2
    assert scored["error_growth_mae_per_step"] is not None


def test_independent_endpoints_do_not_claim_a_filled_path() -> None:
    truth = np.array([[100.0, 110.0, 120.0, 130.0, 140.0, 150.0]])
    pred = np.array([[100.0, np.nan, np.nan, np.nan, np.nan, 152.0]])
    scored = evaluate_forecast_trajectory(
        truth, _path("independent_endpoints", pred, False)
    )
    assert scored["jointly_modeled"] is False
    assert scored["interval_min_max_scope"] == "predicted_steps_only"
    assert scored["per_step_mae"][1] is None
    assert scored["per_step_mae"][0] == 0.0


def test_abstention_is_excluded_from_the_scored_rows() -> None:
    truth = np.array([[100.0, 110.0, 120.0, 130.0, 140.0, 150.0]])
    pred = truth + 20.0
    path = ForecastTrajectory(
        model_id="probe",
        step_minutes=5,
        kind="joint_sequence",
        point=pred,
        validated_joint=True,
        abstained=np.array([True]),
    )
    scored = evaluate_forecast_trajectory(truth, path)
    assert scored["abstention_pct"] == 100.0
    assert scored["horizons"]["min_30"]["status"] == "INSUFFICIENT_DATA"
