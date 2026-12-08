"""Model-independent research contracts for Phase 1.6.

Wave 2 registers a challenger with ``register_challenger`` and reuses
``evaluate_endpoints`` / ``evaluate_trajectories``. The evaluation engine
does not branch on model family.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ml_research.evaluation import compute_forecast_metrics

# Section 7 list. ``model_id_family`` holds both the id and the family.
REGISTRY_METADATA_FIELDS: tuple[str, ...] = (
    "model_id_family",
    "architecture_version",
    "checkpoint_revision",
    "training_state",
    "input_schema",
    "feature_groups",
    "context_length",
    "horizon",
    "personalization_method",
    "artifact_format",
    "runtime_requirements",
    "research_only_restrictions",
    "mobile_export_contract",
)

RESEARCH_ONLY = (
    "offline_observational_research_only",
    "prohibited_for_treatment",
    "no_automatic_promotion",
)

AVAILABILITY_STATUSES: tuple[str, ...] = ("TRAINABLE", "BLOCKED", "DEFERRED")

# Tracked, not trainable, until a later reconsideration supplies evidence.
BLOCKED_OR_DEFERRED_MODELS: dict[str, tuple[str, str]] = {
    "cgm_lsm": (
        "BLOCKED",
        "No verified pretrained CGM-LSM checkpoint is registered. "
        "A randomly initialized GPT-2 must not be called CGM-LSM.",
    ),
    "gluformer_nature": (
        "DEFERRED",
        "Task compatibility, weights, license, and offline "
        "personalization are unverified.",
    ),
    "glucofm_google": (
        "DEFERRED",
        "Task compatibility, weights, license, and offline "
        "personalization are unverified.",
    ),
    "timesfm_3_0": (
        "DEFERRED",
        "TimesFM 3.0 checkpoint access, license, and glucose-forecast "
        "task compatibility are unverified.",
    ),
}

# Wave 2 may register these ids. The schema reserves them now.
TIER_A_SCHEMA_IDS: tuple[str, ...] = (
    "chronos_3_tiny",
    "chronos_3_small",
    "chronos_3_base",
    "chronos_2_small",
    "chronos_2_base_120m",
    "lstm_compact",
    "patchtst_compact",
)


@dataclass(frozen=True)
class ResearchInputContract:
    """Causal inputs a model may see. Missingness is explicit."""

    schema_id: str
    feature_groups: tuple[str, ...]
    context_length: int | None
    horizon_minutes: tuple[int, ...]
    step_minutes: int = 5
    missingness: tuple[str, ...] = (
        "observed_zero",
        "missing",
        "unknown_history",
        "unsupported",
        "delayed",
        "explicitly_withheld",
    )
    known_future_only: tuple[str, ...] = (
        "tod_sin",
        "tod_cos",
        "dow_sin",
        "dow_cos",
    )
    native_contract_version: str | None = None
    column_index: tuple[tuple[str, int], ...] = ()

    def column(self, name: str) -> int | None:
        for key, idx in self.column_index:
            if key == name:
                return idx
        return None


@dataclass(frozen=True)
class ResearchTrainingConfig:
    """Local training knobs. Personalization never leaves the machine."""

    seed: int = 42
    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 31
    local_only: bool = True
    personalization_method: str = "none"
    objective: str = "regression"
    early_stopping: bool = True
    max_epochs: int | None = None
    ridge_alpha: float = 10.0

    def __post_init__(self) -> None:
        if not self.local_only:
            raise ValueError("Research training is local only.")


@dataclass(frozen=True)
class ForecastDistribution:
    """Point and quantile forecasts. Quantile keys are levels in (0, 1)."""

    point: np.ndarray
    quantiles: Mapping[float, np.ndarray]
    abstained: np.ndarray
    abstention_reasons: tuple[str, ...] = ()

    def level(self, q: float) -> np.ndarray:
        return np.asarray(self.quantiles[q], dtype=np.float64)

    @property
    def lo(self) -> np.ndarray:
        if 0.05 in self.quantiles:
            return self.level(0.05)
        return np.asarray(self.point, dtype=np.float64).copy()

    @property
    def hi(self) -> np.ndarray:
        if 0.95 in self.quantiles:
            return self.level(0.95)
        return np.asarray(self.point, dtype=np.float64).copy()


@dataclass(frozen=True)
class ForecastTrajectory:
    """A 5-minute path, or independent endpoints, with an explicit kind.

    ``joint_sequence`` is a path the model emitted together.
    ``independent_endpoints`` are separate horizon fits.
    Recursive rollouts and 4-point interpolation are not valid claims.
    """

    model_id: str
    step_minutes: int
    kind: str
    point: np.ndarray
    lo: np.ndarray | None = None
    hi: np.ndarray | None = None
    abstained: np.ndarray | None = None
    validated_joint: bool = False

    def __post_init__(self) -> None:
        allowed = {
            "joint_sequence",
            "independent_endpoints",
            "recursive_rollout",
            "naive_interpolation",
        }
        if self.kind not in allowed:
            raise ValueError(f"Unknown trajectory kind: {self.kind}")
        if self.step_minutes != 5:
            raise ValueError("Forecast trajectories are 5-minute steps.")
        point = np.asarray(self.point, dtype=np.float64)
        if point.ndim not in {1, 2}:
            raise ValueError("Trajectory point must be (steps,) or (n, steps).")
        if self.kind == "joint_sequence" and not self.validated_joint:
            raise ValueError(
                "A joint sequence must be marked validated_joint. "
                "Do not claim a path from a rollout or interpolation."
            )


@dataclass(frozen=True)
class ResearchEvaluationResult:
    """Endpoint metrics plus optional trajectory metrics for one model."""

    model_id: str
    family: str
    endpoint_metrics: dict[str, Any]
    trajectory_metrics: dict[str, Any] | None = None
    limitations: tuple[str, ...] = ()


@dataclass(frozen=True)
class FrozenModelArtifact:
    """Pointer at an existing private bundle. Restoration uses artifacts.py."""

    model_id: str
    artifact_format: str
    artifact_path: str | None
    manifest_path: str | None
    artifact_sha256: str
    prohibited_for_treatment: bool = True

    def __post_init__(self) -> None:
        if self.prohibited_for_treatment is not True:
            raise ValueError("Frozen research artifacts are not for treatment.")

    def restore(self, config: Any) -> Any:
        if not self.artifact_path or not self.manifest_path:
            raise FileNotFoundError(
                f"No frozen bundle paths recorded for {self.model_id}."
            )
        from ml_research.artifacts import load_frozen_bundle

        return load_frozen_bundle(
            self.artifact_path,
            self.manifest_path,
            config,
        )


@dataclass(frozen=True)
class ResearchModelSpec:
    """The 13 registry metadata fields, plus a stable model id."""

    model_id: str
    family: str
    architecture_version: str
    checkpoint_revision: str
    training_state: str
    input_schema: str
    feature_groups: tuple[str, ...]
    context_length: int | None
    horizon: tuple[int, ...]
    personalization_method: str
    artifact_format: str
    runtime_requirements: tuple[str, ...]
    research_only_restrictions: tuple[str, ...]
    mobile_export_contract: str
    tier: str | None = None
    incumbent: bool = False
    trajectory_kind: str = "independent_endpoints"
    input_contract: ResearchInputContract | None = None
    availability_status: str = "TRAINABLE"
    blocker_reason: str | None = None

    def metadata(self) -> dict[str, Any]:
        model_id_family = {"model_id": self.model_id, "family": self.family}
        payload = {
            "model_id_family": model_id_family,
            "architecture_version": self.architecture_version,
            "checkpoint_revision": self.checkpoint_revision,
            "training_state": self.training_state,
            "input_schema": self.input_schema,
            "feature_groups": self.feature_groups,
            "context_length": self.context_length,
            "horizon": self.horizon,
            "personalization_method": self.personalization_method,
            "artifact_format": self.artifact_format,
            "runtime_requirements": self.runtime_requirements,
            "research_only_restrictions": self.research_only_restrictions,
            "mobile_export_contract": self.mobile_export_contract,
        }
        missing = [k for k in REGISTRY_METADATA_FIELDS if k not in payload]
        if missing:
            raise ValueError(f"Registry metadata missing {missing}")
        if set(payload) != set(REGISTRY_METADATA_FIELDS):
            raise ValueError("Registry metadata fields drifted from Section 7.")
        return payload

    def __post_init__(self) -> None:
        if "prohibited_for_treatment" not in self.research_only_restrictions:
            raise ValueError(
                "research_only_restrictions must prohibit treatment."
            )
        if self.availability_status not in AVAILABILITY_STATUSES:
            raise ValueError(
                f"Unknown availability status: {self.availability_status}"
            )
        if self.availability_status == "TRAINABLE":
            if self.blocker_reason is not None:
                raise ValueError("TRAINABLE models do not carry a blocker.")
        elif not self.blocker_reason:
            raise ValueError(
                "BLOCKED and DEFERRED models require a blocker reason."
            )
        expected = _schema_tier(self.model_id)
        if expected is not None and self.tier != expected:
            raise ValueError(
                f"{self.model_id} must be registered as tier {expected}."
            )
        if self.model_id == "chronos_2_base_120m" and 120 not in self.horizon:
            raise ValueError(
                "chronos_2_base_120m horizon must include 120 minutes."
            )
        self.metadata()

    @property
    def trainable(self) -> bool:
        return self.availability_status == "TRAINABLE"


def _schema_tier(model_id: str) -> str | None:
    if model_id in TIER_A_SCHEMA_IDS:
        return "A"
    if model_id in BLOCKED_OR_DEFERRED_MODELS:
        return "B"
    return None


Factory = Callable[[ResearchModelSpec, ResearchTrainingConfig], Any]


@dataclass
class ResearchModelRegistry:
    """Incumbents plus challengers added without touching evaluation code."""

    _specs: dict[str, ResearchModelSpec] = field(default_factory=dict)
    _factories: dict[str, Factory] = field(default_factory=dict)

    def register(self, spec: ResearchModelSpec, factory: Factory) -> None:
        if spec.model_id in self._specs:
            raise ValueError(f"Model id already registered: {spec.model_id}")
        if len(spec.metadata()) != len(REGISTRY_METADATA_FIELDS):
            raise ValueError("Registration did not record 13 metadata fields.")
        self._specs[spec.model_id] = spec
        self._factories[spec.model_id] = factory

    def register_unavailable(self, spec: ResearchModelSpec) -> None:
        """Track a BLOCKED or DEFERRED model. It has no training factory."""
        if spec.availability_status not in {"BLOCKED", "DEFERRED"}:
            raise ValueError(
                "register_unavailable requires BLOCKED or DEFERRED."
            )
        if spec.model_id in self._specs:
            raise ValueError(f"Model id already registered: {spec.model_id}")
        if len(spec.metadata()) != len(REGISTRY_METADATA_FIELDS):
            raise ValueError("Registration did not record 13 metadata fields.")
        self._specs[spec.model_id] = spec

    def register_challenger(
        self, spec: ResearchModelSpec, factory: Factory
    ) -> None:
        """Add a Tier A/B/C challenger. Incumbent ids stay unchanged.

        A DEFERRED schema slot may be replaced by a TRAINABLE challenger.
        A BLOCKED foundation model stays blocked until it is reconsidered.
        """
        if spec.incumbent:
            raise ValueError("Challengers are not incumbents.")
        if spec.tier not in {"A", "B", "C"}:
            raise ValueError("Challenger tier must be A, B, or C.")
        if spec.availability_status != "TRAINABLE":
            raise ValueError(
                "Challengers are TRAINABLE. Use register_unavailable "
                "for BLOCKED or DEFERRED models."
            )
        existing = self._specs.get(spec.model_id)
        if existing is not None:
            if existing.incumbent or existing.availability_status == "BLOCKED":
                raise ValueError(
                    f"Refusing to train {spec.model_id}: "
                    f"{existing.availability_status}. {existing.blocker_reason}"
                )
            if existing.availability_status != "DEFERRED":
                raise ValueError(
                    f"Model id already registered: {spec.model_id}"
                )
            del self._specs[spec.model_id]
        self.register(spec, factory)

    def spec(self, model_id: str) -> ResearchModelSpec:
        return self._specs[model_id]

    def ids(self) -> tuple[str, ...]:
        return tuple(self._specs)

    def build(
        self,
        model_id: str,
        training: ResearchTrainingConfig | None = None,
    ) -> Any:
        spec = self._specs[model_id]
        if spec.availability_status != "TRAINABLE":
            raise RuntimeError(
                f"{model_id} is {spec.availability_status} and is not "
                f"trainable. {spec.blocker_reason}"
            )
        cfg = training or ResearchTrainingConfig(
            personalization_method=spec.personalization_method
        )
        return self._factories[model_id](spec, cfg)

    def evaluate_endpoints(
        self,
        model_id: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        abstained: np.ndarray,
    ) -> ResearchEvaluationResult:
        spec = self._specs[model_id]
        metrics = compute_forecast_metrics(y_true, y_pred, lo, hi, abstained)
        return ResearchEvaluationResult(
            model_id=spec.model_id,
            family=spec.family,
            endpoint_metrics=metrics,
        )

    def metadata_field_names(self) -> tuple[str, ...]:
        return REGISTRY_METADATA_FIELDS
