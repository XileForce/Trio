"""Shared registry, incumbent wrappers, and challenger registration."""

from __future__ import annotations

import numpy as np

from ml_research.phase16.framework import (
    BLOCKED_OR_DEFERRED_MODELS,
    REGISTRY_METADATA_FIELDS,
    TIER_A_SCHEMA_IDS,
    ForecastTrajectory,
    ResearchModelSpec,
    ResearchTrainingConfig,
)
from ml_research.phase16.incumbents import build_incumbent_registry
from ml_research.phase16.trajectories import evaluate_forecast_trajectory

INCUMBENTS = (
    "persistence",
    "damped_linear_trend",
    "ridge_ar",
    "lightgbm_direct",
    "lightgbm_hybrid",
    "ensemble_lgb_fitted",
    "ensemble_lgb_equal",
    "chronos3_mini_zeroshot_cgm",
    "chronos3_mini_zeroshot_contextual",
    "ensemble_lgb_chronos_fitted",
    "ensemble_lgb_chronos_equal",
)


def test_registry_records_thirteen_fields_for_every_incumbent() -> None:
    assert len(REGISTRY_METADATA_FIELDS) == 13
    registry = build_incumbent_registry()
    for model_id in INCUMBENTS:
        spec = registry.spec(model_id)
        meta = spec.metadata()
        assert tuple(meta) == REGISTRY_METADATA_FIELDS
        assert meta["model_id_family"]["model_id"] == model_id
        assert "prohibited_for_treatment" in spec.research_only_restrictions
        assert spec.incumbent


def test_persistence_and_equal_weight_ensemble_delegate() -> None:
    registry = build_incumbent_registry()
    training = ResearchTrainingConfig(n_estimators=5)
    model = registry.build("persistence", training)
    x = np.array([[110.0, 0.0], [140.0, 1.0]])
    y = np.array([110.0, 140.0])
    model.fit(x, y)
    dist = model.predict_distribution(x)
    assert np.allclose(dist.point, [110.0, 140.0])
    ensemble = registry.build("ensemble_lgb_equal", training)
    columns = {
        "LightGBM_Direct": np.array([100.0, 130.0]),
        "LightGBM_Hybrid": np.array([120.0, 150.0]),
    }
    ensemble.fit_columns(np.array([110.0, 140.0]), columns)
    blended = ensemble.predict_distribution(columns)
    assert np.allclose(blended.point, [110.0, 140.0])


def test_challenger_evaluates_without_a_new_engine_branch() -> None:
    registry = build_incumbent_registry()
    base = registry.spec("persistence")
    challenger = ResearchModelSpec(
        model_id="tier_a_probe",
        family="Probe",
        architecture_version="probe_v1",
        checkpoint_revision="none",
        training_state="untrained",
        input_schema=base.input_schema,
        feature_groups=base.feature_groups,
        context_length=base.context_length,
        horizon=base.horizon,
        personalization_method="none",
        artifact_format="in_memory",
        runtime_requirements=("numpy",),
        research_only_restrictions=base.research_only_restrictions,
        mobile_export_contract="DESKTOP_RESEARCH_ONLY",
        tier="A",
        incumbent=False,
        input_contract=base.input_contract,
    )

    def factory(spec: ResearchModelSpec, training: ResearchTrainingConfig):
        del spec, training
        return object()

    registry.register_challenger(challenger, factory)
    y = np.array([100.0, 110.0, 120.0])
    pred = np.array([101.0, 109.0, 121.0])
    result = registry.evaluate_endpoints(
        "tier_a_probe",
        y,
        pred,
        pred - 5,
        pred + 5,
        np.zeros(3, dtype=bool),
    )
    assert result.endpoint_metrics["n_eval"] == 3
    assert result.family == "Probe"


def test_blocked_models_stay_untrainable_and_schema_slots_fill() -> None:
    registry = build_incumbent_registry()
    for model_id, (status, reason) in BLOCKED_OR_DEFERRED_MODELS.items():
        spec = registry.spec(model_id)
        assert spec.availability_status == status
        assert spec.blocker_reason == reason
        assert spec.trainable is False
        assert len(spec.metadata()) == 13
        try:
            registry.build(model_id)
        except RuntimeError as exc:
            assert status in str(exc)
        else:
            raise AssertionError(f"{model_id} was trainable")
    for model_id in TIER_A_SCHEMA_IDS:
        spec = registry.spec(model_id)
        assert spec.tier == "A"
        assert spec.availability_status == "DEFERRED"
        assert spec.trainable is False
    base = registry.spec("chronos_2_base_120m")
    assert 120 in base.horizon
    filled = ResearchModelSpec(
        model_id="chronos_2_small",
        family="Chronos2",
        architecture_version="chronos2_small_v1",
        checkpoint_revision="unverified",
        training_state="not_run",
        input_schema=base.input_schema,
        feature_groups=base.feature_groups,
        context_length=base.context_length,
        horizon=(30, 60),
        personalization_method="none",
        artifact_format="in_memory",
        runtime_requirements=("torch",),
        research_only_restrictions=base.research_only_restrictions,
        mobile_export_contract="DESKTOP_RESEARCH_ONLY",
        tier="A",
        incumbent=False,
        input_contract=base.input_contract,
    )
    registry.register_challenger(filled, lambda spec, training: object())
    assert registry.spec("chronos_2_small").trainable is True
    blocked = registry.spec("cgm_lsm")
    try:
        registry.register_challenger(
            ResearchModelSpec(
                model_id="cgm_lsm",
                family="CGMLSM",
                architecture_version="blocked",
                checkpoint_revision="none",
                training_state="not_trainable",
                input_schema=blocked.input_schema,
                feature_groups=blocked.feature_groups,
                context_length=blocked.context_length,
                horizon=blocked.horizon,
                personalization_method="none",
                artifact_format="in_memory",
                runtime_requirements=("torch",),
                research_only_restrictions=blocked.research_only_restrictions,
                mobile_export_contract="DESKTOP_RESEARCH_ONLY",
                tier="B",
                input_contract=blocked.input_contract,
            ),
            lambda spec, training: object(),
        )
    except ValueError as exc:
        assert "BLOCKED" in str(exc)
    else:
        raise AssertionError("cgm_lsm accepted a training factory")


def test_unvalidated_rollout_is_not_scored_as_a_joint_path() -> None:
    truth = np.linspace(100.0, 130.0, 12)
    path = ForecastTrajectory(
        model_id="probe",
        step_minutes=5,
        kind="naive_interpolation",
        point=truth,
        validated_joint=False,
    )
    scored = evaluate_forecast_trajectory(truth, path)
    assert scored["status"] == "UNVALIDATED"
    assert scored["jointly_modeled"] is False
