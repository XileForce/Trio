"""Register Wave 2 challengers on the incumbent registry.

Chronos-3 Base stays deferred until a dev screen shows a scaling gain.
CGM-LSM stays blocked. Factories do not download weights at registration.
"""

from __future__ import annotations

from typing import Any

from ml_research.phase16.framework import (
    RESEARCH_ONLY,
    ResearchInputContract,
    ResearchModelRegistry,
    ResearchModelSpec,
    ResearchTrainingConfig,
)
from ml_research.phase16.sequence_challengers import (
    register_sequence_challengers,
)

CHRONOS3_TINY_REVISION = "2e83f1493447bff4ff28c9e810298afca3d52273"
CHRONOS3_SMALL_REVISION = "807c03969daac1d7048aa2af2b7dadcee11d4747"
CHRONOS3_BASE_REVISION = "82143e8cca0640097599f53020829e66423e1f20"
CHRONOS2_SMALL_REVISION = "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a"
CHRONOS2_120M_REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
HORIZONS = (30, 60, 120, 180, 240)


class LazyFoundationModel:
    """A registry object. Weights load only when a screen calls ``load``."""

    def __init__(self, repo_id: str, revision: str) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.loaded = False

    def fit(self, *_args: Any, **_kwargs: Any) -> LazyFoundationModel:
        raise RuntimeError(
            f"{self.repo_id} is not fit through the tabular registry path."
        )


def _contract(context: int | None) -> ResearchInputContract:
    return ResearchInputContract(
        schema_id="causal_sequence_v1",
        feature_groups=(
            "cgm_sequence",
            "past_covariates",
            "known_future_calendar",
        ),
        context_length=context,
        horizon_minutes=HORIZONS,
        native_contract_version="aegis.native_obs.v1",
    )


def _spec(
    model_id: str,
    family: str,
    architecture: str,
    revision: str,
    personalization: str,
    artifact: str,
    mobile: str,
    context: int | None,
) -> ResearchModelSpec:
    contract = _contract(context)
    return ResearchModelSpec(
        model_id=model_id,
        family=family,
        architecture_version=architecture,
        checkpoint_revision=revision,
        training_state="pretrained_control_retained",
        input_schema=contract.schema_id,
        feature_groups=contract.feature_groups,
        context_length=context,
        horizon=HORIZONS,
        personalization_method=personalization,
        artifact_format=artifact,
        runtime_requirements=("torch", "chronos-forecasting==3.0.0"),
        research_only_restrictions=RESEARCH_ONLY,
        mobile_export_contract=mobile,
        tier="A",
        incumbent=False,
        trajectory_kind="joint_sequence",
        input_contract=contract,
    )


def _factory(repo_id: str, revision: str):
    def build(
        spec: ResearchModelSpec, training: ResearchTrainingConfig
    ) -> LazyFoundationModel:
        del spec, training
        return LazyFoundationModel(repo_id, revision)

    return build


def register_foundation_challengers(registry: ResearchModelRegistry) -> None:
    """Tiny, Small, and both Chronos-2 checkpoints. Base is not included."""
    rows = (
        (
            "chronos_3_tiny",
            "Chronos3",
            "chronos3_tiny_zeroshot_v1",
            "amazon/chronos-3-tiny",
            CHRONOS3_TINY_REVISION,
            "zero_shot",
            "safetensors",
            "MOBILE_EXPORT_BLOCKED",
            32768,
        ),
        (
            "chronos_3_small",
            "Chronos3",
            "chronos3_small_zeroshot_v1",
            "amazon/chronos-3-small",
            CHRONOS3_SMALL_REVISION,
            "zero_shot",
            "safetensors",
            "MOBILE_EXPORT_BLOCKED",
            32768,
        ),
        (
            "chronos_2_small",
            "Chronos2",
            "chronos2_small_v1",
            "autogluon/chronos-2-small",
            CHRONOS2_SMALL_REVISION,
            "zero_shot_calibration_lora_full",
            "chronos_pipeline",
            "DESKTOP_RESEARCH_ONLY",
            8192,
        ),
        (
            "chronos_2_base_120m",
            "Chronos2",
            "chronos2_120m_v1",
            "amazon/chronos-2",
            CHRONOS2_120M_REVISION,
            "zero_shot_lora",
            "chronos_pipeline",
            "DESKTOP_RESEARCH_ONLY",
            8192,
        ),
    )
    for row in rows:
        (
            model_id,
            family,
            architecture,
            repo,
            revision,
            personalization,
            artifact,
            mobile,
            context,
        ) = row
        registry.register_challenger(
            _spec(
                model_id,
                family,
                architecture,
                revision,
                personalization,
                artifact,
                mobile,
                context,
            ),
            _factory(repo, revision),
        )


def register_chronos3_base(registry: ResearchModelRegistry) -> None:
    """Call only after Small beats Tiny by the prespecified margin."""
    registry.register_challenger(
        _spec(
            "chronos_3_base",
            "Chronos3",
            "chronos3_base_zeroshot_v1",
            CHRONOS3_BASE_REVISION,
            "zero_shot",
            "safetensors",
            "DESKTOP_RESEARCH_ONLY",
            32768,
        ),
        _factory("amazon/chronos-3-base", CHRONOS3_BASE_REVISION),
    )


def register_wave2_challengers(
    registry: ResearchModelRegistry,
) -> ResearchModelRegistry:
    register_sequence_challengers(registry)
    register_foundation_challengers(registry)
    return registry


BASE_SCALING_MARGIN_MGDL = 1.0


def small_shows_scaling_gain(
    tiny: dict[str, Any], small: dict[str, Any]
) -> bool:
    """True when Small improves both primary endpoints by at least 1 mg/dL."""
    for key in ("min_30", "min_60"):
        tiny_row = tiny.get(key) or {}
        small_row = small.get(key) or {}
        if (
            tiny_row.get("status") != "SCORED"
            or small_row.get("status") != "SCORED"
        ):
            return False
        if tiny_row["mae"] - small_row["mae"] < BASE_SCALING_MARGIN_MGDL:
            return False
    return True
