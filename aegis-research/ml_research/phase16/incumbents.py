"""Registry entries that call the existing incumbent implementations."""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.foundation.chronos3 import (
    CHRONOS3_MINI_REVISION,
    Chronos3MiniForecaster,
)
from ml_research.foundation.ensembles import (
    combine_points,
    equal_weight_control,
    fit_convex_weights,
)
from ml_research.models import (
    DampedLinearTrendModel,
    LightGBMForecaster,
    PersistenceModel,
    ResidualOverStatisticalModel,
    RidgeARModel,
)
from ml_research.phase16.framework import (
    BLOCKED_OR_DEFERRED_MODELS,
    RESEARCH_ONLY,
    TIER_A_SCHEMA_IDS,
    ForecastDistribution,
    ResearchInputContract,
    ResearchModelRegistry,
    ResearchModelSpec,
    ResearchTrainingConfig,
)
from ml_research.sequence_models import (
    CausalTCNForecaster,
    CompactGRUForecaster,
)

TABULAR_GROUPS: tuple[str, ...] = (
    "cgm",
    "insulin",
    "meals",
    "wearables",
    "quality_missingness",
)
CHRONOS_GROUPS: tuple[str, ...] = ("cgm_sequence", "known_future_calendar")


def _dist_from_quantiles(
    pt: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> ForecastDistribution:
    point = np.asarray(pt, dtype=np.float64)
    abstained = np.zeros(point.shape[0], dtype=bool)
    return ForecastDistribution(
        point=point,
        quantiles={
            0.05: np.asarray(lo, dtype=np.float64),
            0.5: point.copy(),
            0.95: np.asarray(hi, dtype=np.float64),
        },
        abstained=abstained,
    )


class TabularQuantileModel:
    """Fit/predict adapter over an existing ``predict_quantiles`` model."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def fit(self, x: np.ndarray, y: np.ndarray) -> TabularQuantileModel:
        self.model.fit(x, y)
        return self

    def predict_distribution(self, x: np.ndarray) -> ForecastDistribution:
        pt, lo, hi = self.model.predict_quantiles(x)
        return _dist_from_quantiles(pt, lo, hi)


class ConvexEnsembleModel:
    """Fitted or equal-weight convex combination of existing columns."""

    def __init__(self, keys: tuple[str, ...], source: str) -> None:
        if source not in {"fitted", "equal"}:
            raise ValueError("Ensemble source must be fitted or equal.")
        self.keys = keys
        self.source = source
        self.state: dict[str, Any] | None = None

    def fit_columns(
        self, y: np.ndarray, columns: dict[str, np.ndarray]
    ) -> ConvexEnsembleModel:
        used = {key: columns[key] for key in self.keys}
        if self.source == "equal":
            self.state = equal_weight_control(list(self.keys))
        else:
            self.state = fit_convex_weights(y, used)
        return self

    def predict_distribution(
        self, columns: dict[str, np.ndarray]
    ) -> ForecastDistribution:
        if self.state is None:
            raise RuntimeError("Ensemble weights have not been fit.")
        used = {key: columns[key] for key in self.keys}
        point = combine_points(self.state, used)
        return _dist_from_quantiles(point, point, point)


def _contract(
    schema_id: str,
    groups: tuple[str, ...],
    horizons: tuple[int, ...],
    context_length: int | None,
) -> ResearchInputContract:
    return ResearchInputContract(
        schema_id=schema_id,
        feature_groups=groups,
        context_length=context_length,
        horizon_minutes=horizons,
        native_contract_version="aegis.native_obs.v1",
        column_index=(("bg_now", 0), ("roc_15m", 1)),
    )


def _spec(**kwargs: Any) -> ResearchModelSpec:
    contract = kwargs.pop("input_contract")
    return ResearchModelSpec(
        input_schema=contract.schema_id,
        feature_groups=contract.feature_groups,
        context_length=contract.context_length,
        input_contract=contract,
        research_only_restrictions=RESEARCH_ONLY,
        **kwargs,
    )


def _persistence(
    spec: ResearchModelSpec, training: ResearchTrainingConfig
) -> TabularQuantileModel:
    del training
    contract = spec.input_contract
    idx = None if contract is None else contract.column("bg_now")
    return TabularQuantileModel(PersistenceModel(idx if idx is not None else 0))


def _trend(
    spec: ResearchModelSpec, training: ResearchTrainingConfig
) -> TabularQuantileModel:
    del training
    contract = spec.input_contract
    bg = 0 if contract is None else (contract.column("bg_now") or 0)
    roc = 1 if contract is None else (contract.column("roc_15m") or 1)
    horizon = int(spec.horizon[0])
    return TabularQuantileModel(DampedLinearTrendModel(bg, roc, horizon))


def _ridge(
    spec: ResearchModelSpec, training: ResearchTrainingConfig
) -> TabularQuantileModel:
    del spec
    return TabularQuantileModel(RidgeARModel(alpha=training.ridge_alpha))


def _lgb_direct(
    spec: ResearchModelSpec, training: ResearchTrainingConfig
) -> TabularQuantileModel:
    del spec
    model = LightGBMForecaster(
        name="LightGBM_Direct",
        n_estimators=training.n_estimators,
        learning_rate=training.learning_rate,
        num_leaves=training.num_leaves,
    )
    return TabularQuantileModel(model)


def _lgb_hybrid(
    spec: ResearchModelSpec, training: ResearchTrainingConfig
) -> TabularQuantileModel:
    del spec
    model = ResidualOverStatisticalModel(n_estimators=training.n_estimators)
    return TabularQuantileModel(model)


def _ensemble(keys: tuple[str, ...], source: str):
    def factory(
        spec: ResearchModelSpec, training: ResearchTrainingConfig
    ) -> ConvexEnsembleModel:
        del spec, training
        return ConvexEnsembleModel(keys, source)

    return factory


def _chronos(
    spec: ResearchModelSpec, training: ResearchTrainingConfig
) -> Chronos3MiniForecaster:
    del spec, training
    return Chronos3MiniForecaster()


def _tcn(
    spec: ResearchModelSpec, training: ResearchTrainingConfig
) -> CausalTCNForecaster:
    del spec
    return CausalTCNForecaster(epochs=training.max_epochs or 1)


def _gru(
    spec: ResearchModelSpec, training: ResearchTrainingConfig
) -> CompactGRUForecaster:
    del spec
    return CompactGRUForecaster(epochs=training.max_epochs or 1)


def build_incumbent_registry() -> ResearchModelRegistry:
    """Register Phase 1.5 incumbents and optional sequence references."""
    registry = ResearchModelRegistry()
    horizons = (30, 60)
    tabular = _contract("tabular_v3", TABULAR_GROUPS, horizons, None)
    sequence = _contract(
        "chronos_window_v2", CHRONOS_GROUPS, horizons, context_length=2016
    )
    entries: tuple[tuple[ResearchModelSpec, Any], ...] = (
        (
            _spec(
                model_id="persistence",
                family="Persistence",
                architecture_version="persistence_v1",
                checkpoint_revision="none",
                training_state="stateless",
                horizon=horizons,
                personalization_method="none",
                artifact_format="in_memory",
                runtime_requirements=("numpy",),
                mobile_export_contract="NATIVE_VALIDATION_REQUIRED",
                incumbent=True,
                input_contract=tabular,
            ),
            _persistence,
        ),
        (
            _spec(
                model_id="damped_linear_trend",
                family="DampedLinearTrend",
                architecture_version="damped_linear_v1",
                checkpoint_revision="none",
                training_state="stateless",
                horizon=horizons,
                personalization_method="none",
                artifact_format="in_memory",
                runtime_requirements=("numpy",),
                mobile_export_contract="NATIVE_VALIDATION_REQUIRED",
                incumbent=True,
                input_contract=tabular,
            ),
            _trend,
        ),
        (
            _spec(
                model_id="ridge_ar",
                family="RidgeAR",
                architecture_version="ridge_ar_v2",
                checkpoint_revision="none",
                training_state="trained_local",
                horizon=horizons,
                personalization_method="full_fit",
                artifact_format="aegis_ridge_ar_bundle_v2",
                runtime_requirements=("numpy", "scikit-learn"),
                mobile_export_contract="NATIVE_VALIDATION_REQUIRED",
                incumbent=True,
                input_contract=tabular,
            ),
            _ridge,
        ),
        (
            _spec(
                model_id="lightgbm_direct",
                family="LightGBM",
                architecture_version="lightgbm_direct_v2",
                checkpoint_revision="none",
                training_state="trained_local",
                horizon=horizons,
                personalization_method="full_fit",
                artifact_format="aegis_lightgbm_bundle_v2",
                runtime_requirements=("lightgbm", "numpy"),
                mobile_export_contract="NATIVE_VALIDATION_REQUIRED",
                incumbent=True,
                input_contract=tabular,
            ),
            _lgb_direct,
        ),
        (
            _spec(
                model_id="lightgbm_hybrid",
                family="LightGBM",
                architecture_version="lightgbm_over_ridge_v2",
                checkpoint_revision="none",
                training_state="trained_local",
                horizon=horizons,
                personalization_method="residual_over_ridge",
                artifact_format="aegis_lgbm_over_ridge_bundle_v2",
                runtime_requirements=("lightgbm", "scikit-learn", "numpy"),
                mobile_export_contract="NATIVE_VALIDATION_REQUIRED",
                incumbent=True,
                input_contract=tabular,
            ),
            _lgb_hybrid,
        ),
        (
            _spec(
                model_id="ensemble_lgb_fitted",
                family="LightGBMEnsemble",
                architecture_version="convex_mse_v1",
                checkpoint_revision="phase15_weights",
                training_state="weights_fit_on_dev_only",
                horizon=horizons,
                personalization_method="convex_combination",
                artifact_format="phase15_research_manifest",
                runtime_requirements=("numpy",),
                mobile_export_contract="DESKTOP_RESEARCH_ONLY",
                incumbent=True,
                input_contract=tabular,
            ),
            _ensemble(("LightGBM_Direct", "LightGBM_Hybrid"), "fitted"),
        ),
        (
            _spec(
                model_id="ensemble_lgb_equal",
                family="LightGBMEnsemble",
                architecture_version="equal_weight_v1",
                checkpoint_revision="none",
                training_state="stateless",
                horizon=horizons,
                personalization_method="equal_weight",
                artifact_format="phase15_research_manifest",
                runtime_requirements=("numpy",),
                mobile_export_contract="DESKTOP_RESEARCH_ONLY",
                incumbent=True,
                input_contract=tabular,
            ),
            _ensemble(("LightGBM_Direct", "LightGBM_Hybrid"), "equal"),
        ),
        (
            _spec(
                model_id="chronos3_mini_zeroshot_cgm",
                family="Chronos3Mini",
                architecture_version="chronos3_mini_cgm_only",
                checkpoint_revision=CHRONOS3_MINI_REVISION,
                training_state="zero_shot_pretrained",
                horizon=horizons,
                personalization_method="none",
                artifact_format="safetensors",
                runtime_requirements=("torch", "chronos-forecasting"),
                mobile_export_contract="DESKTOP_RESEARCH_ONLY",
                incumbent=True,
                trajectory_kind="joint_sequence",
                input_contract=_contract(
                    "chronos_cgm_only_v2",
                    ("cgm_sequence",),
                    horizons,
                    2016,
                ),
            ),
            _chronos,
        ),
        (
            _spec(
                model_id="chronos3_mini_zeroshot_contextual",
                family="Chronos3Mini",
                architecture_version="chronos3_mini_contextual",
                checkpoint_revision=CHRONOS3_MINI_REVISION,
                training_state="zero_shot_pretrained",
                horizon=horizons,
                personalization_method="none",
                artifact_format="safetensors",
                runtime_requirements=("torch", "chronos-forecasting"),
                mobile_export_contract="DESKTOP_RESEARCH_ONLY",
                incumbent=True,
                trajectory_kind="joint_sequence",
                input_contract=sequence,
            ),
            _chronos,
        ),
        (
            _spec(
                model_id="ensemble_lgb_chronos_fitted",
                family="HybridEnsemble",
                architecture_version="convex_mse_v1",
                checkpoint_revision="phase15_weights",
                training_state="weights_fit_on_dev_only",
                horizon=horizons,
                personalization_method="convex_combination",
                artifact_format="phase15_research_manifest",
                runtime_requirements=("numpy",),
                mobile_export_contract="DESKTOP_RESEARCH_ONLY",
                incumbent=True,
                input_contract=tabular,
            ),
            _ensemble(
                (
                    "LightGBM_Direct",
                    "LightGBM_Hybrid",
                    "Chronos3_Contextual",
                ),
                "fitted",
            ),
        ),
        (
            _spec(
                model_id="ensemble_lgb_chronos_equal",
                family="HybridEnsemble",
                architecture_version="equal_weight_v1",
                checkpoint_revision="none",
                training_state="stateless",
                horizon=horizons,
                personalization_method="equal_weight",
                artifact_format="in_memory",
                runtime_requirements=("numpy",),
                mobile_export_contract="DESKTOP_RESEARCH_ONLY",
                incumbent=True,
                input_contract=tabular,
            ),
            _ensemble(
                (
                    "LightGBM_Direct",
                    "LightGBM_Hybrid",
                    "Chronos3_Contextual",
                ),
                "equal",
            ),
        ),
    )
    for spec, factory in entries:
        registry.register(spec, factory)

    optional_sequence = _contract(
        "sequence_reference_v1",
        ("cgm_sequence",),
        horizons,
        context_length=36,
    )
    registry.register(
        _spec(
            model_id="causal_tcn_reference",
            family="CausalTCN",
            architecture_version="tcn_reference_v1",
            checkpoint_revision="none",
            training_state="optional_reference",
            horizon=horizons,
            personalization_method="full_fit",
            artifact_format="torch_state_dict",
            runtime_requirements=("torch",),
            mobile_export_contract="DESKTOP_RESEARCH_ONLY",
            incumbent=False,
            trajectory_kind="joint_sequence",
            input_contract=optional_sequence,
        ),
        _tcn,
    )
    registry.register(
        _spec(
            model_id="compact_gru_reference",
            family="CompactGRU",
            architecture_version="gru_reference_v1",
            checkpoint_revision="none",
            training_state="optional_reference",
            horizon=horizons,
            personalization_method="full_fit",
            artifact_format="torch_state_dict",
            runtime_requirements=("torch",),
            mobile_export_contract="DESKTOP_RESEARCH_ONLY",
            incumbent=False,
            trajectory_kind="joint_sequence",
            input_contract=optional_sequence,
        ),
        _gru,
    )
    _register_tracked_external(registry, horizons)
    return registry


_TIER_A_FAMILY: dict[str, str] = {
    "chronos_3_tiny": "Chronos3",
    "chronos_3_small": "Chronos3",
    "chronos_3_base": "Chronos3",
    "chronos_2_small": "Chronos2",
    "chronos_2_base_120m": "Chronos2",
    "lstm_compact": "LSTM",
    "patchtst_compact": "PatchTST",
}

_RESERVED_REASON = (
    "Reserved schema slot. No local checkpoint or training entry point "
    "is registered yet."
)


def _register_tracked_external(
    registry: ResearchModelRegistry, horizons: tuple[int, ...]
) -> None:
    """Record models that are visible to Wave 2 and are not trainable yet."""
    reserved = _contract(
        "reserved_v1",
        ("unspecified_until_registration",),
        horizons,
        None,
    )
    for model_id, (status, reason) in BLOCKED_OR_DEFERRED_MODELS.items():
        registry.register_unavailable(
            _spec(
                model_id=model_id,
                family=model_id,
                architecture_version="unverified",
                checkpoint_revision="unverified",
                training_state="not_trainable",
                horizon=horizons,
                personalization_method="none",
                artifact_format="not_registered",
                runtime_requirements=("unverified",),
                mobile_export_contract="DESKTOP_RESEARCH_ONLY",
                tier="B",
                incumbent=False,
                availability_status=status,
                blocker_reason=reason,
                input_contract=reserved,
            )
        )
    for model_id in TIER_A_SCHEMA_IDS:
        slot_horizons = (30, 60, 120) if model_id.endswith("120m") else horizons
        contract = _contract(
            "reserved_v1",
            ("unspecified_until_registration",),
            slot_horizons,
            None,
        )
        registry.register_unavailable(
            _spec(
                model_id=model_id,
                family=_TIER_A_FAMILY[model_id],
                architecture_version="reserved",
                checkpoint_revision="unverified",
                training_state="not_trainable",
                horizon=slot_horizons,
                personalization_method="none",
                artifact_format="not_registered",
                runtime_requirements=("unverified",),
                mobile_export_contract="DESKTOP_RESEARCH_ONLY",
                tier="A",
                incumbent=False,
                availability_status="DEFERRED",
                blocker_reason=_RESERVED_REASON,
                trajectory_kind="joint_sequence",
                input_contract=contract,
            )
        )
