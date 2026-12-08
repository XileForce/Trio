"""Protocol and dataset identity for absolute-error comparisons.

Phase 1.5 exhaustive historical evaluation, Phase 1.6 stride-6 historical
evaluation, previously inspected development evidence, and genuine future
observations are different origin and eligibility contracts. A bare MAE
from one contract is not a MAE from another.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


class ProtocolMismatch(ValueError):
    """Raised when absolute errors come from different contracts."""


def _fingerprint(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class OriginContract:
    """How forecast origins were chosen."""

    step_minutes: int
    origin_stride_steps: int
    horizon_steps: int
    population: str
    split_id: str
    window_id: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "step_minutes": self.step_minutes,
            "origin_stride_steps": self.origin_stride_steps,
            "horizon_steps": self.horizon_steps,
            "population": self.population,
            "split_id": self.split_id,
            "window_id": self.window_id,
        }

    def fingerprint(self) -> str:
        return _fingerprint(self.as_dict())


@dataclass(frozen=True)
class EligibilityContract:
    """Which rows are allowed into an absolute-error average."""

    eligibility_id: str
    input_contract: str
    cohort_rule: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "eligibility_id": self.eligibility_id,
            "input_contract": self.input_contract,
            "cohort_rule": self.cohort_rule,
        }

    def fingerprint(self) -> str:
        return _fingerprint(self.as_dict())


@dataclass(frozen=True)
class ProtocolIdentity:
    """One named evaluation contract. Derivatives keep the family id."""

    protocol_id: str
    dataset_id: str
    description: str
    origin: OriginContract
    eligibility: EligibilityContract

    def as_dict(self) -> dict[str, Any]:
        return {
            "protocol_id": self.protocol_id,
            "dataset_id": self.dataset_id,
            "description": self.description,
            "origin": self.origin.as_dict(),
            "eligibility": self.eligibility.as_dict(),
        }

    def origin_fingerprint(self) -> str:
        return self.origin.fingerprint()

    def eligibility_fingerprint(self) -> str:
        return self.eligibility.fingerprint()

    def derive(
        self,
        *,
        split_id: str | None = None,
        window_id: str | None = None,
        origin_stride_steps: int | None = None,
        horizon_steps: int | None = None,
        input_contract: str | None = None,
        eligibility_id: str | None = None,
        cohort_rule: str | None = None,
    ) -> ProtocolIdentity:
        """Return a specialized contract. It does not match the parent."""
        origin = OriginContract(
            step_minutes=self.origin.step_minutes,
            origin_stride_steps=(
                self.origin.origin_stride_steps
                if origin_stride_steps is None
                else origin_stride_steps
            ),
            horizon_steps=(
                self.origin.horizon_steps
                if horizon_steps is None
                else horizon_steps
            ),
            population=self.origin.population,
            split_id=self.origin.split_id if split_id is None else split_id,
            window_id=(
                self.origin.window_id if window_id is None else window_id
            ),
        )
        eligibility = EligibilityContract(
            eligibility_id=(
                self.eligibility.eligibility_id
                if eligibility_id is None
                else eligibility_id
            ),
            input_contract=(
                self.eligibility.input_contract
                if input_contract is None
                else input_contract
            ),
            cohort_rule=(
                self.eligibility.cohort_rule
                if cohort_rule is None
                else cohort_rule
            ),
        )
        return ProtocolIdentity(
            protocol_id=self.protocol_id,
            dataset_id=self.dataset_id,
            description=self.description,
            origin=origin,
            eligibility=eligibility,
        )


def assert_same_contract(
    left: ProtocolIdentity, right: ProtocolIdentity
) -> None:
    """Refuse absolute-error comparison across mismatched contracts."""
    if left.protocol_id != right.protocol_id:
        raise ProtocolMismatch(
            f"Protocol {left.protocol_id} is not {right.protocol_id}."
        )
    if left.origin_fingerprint() != right.origin_fingerprint():
        raise ProtocolMismatch(
            "Origin contracts differ. Absolute errors are not comparable."
        )
    if left.eligibility_fingerprint() != right.eligibility_fingerprint():
        raise ProtocolMismatch(
            "Eligibility contracts differ. Absolute errors are not "
            "comparable."
        )


@dataclass(frozen=True)
class LabeledAbsoluteError:
    """An MAE that cannot be subtracted from a different contract."""

    mae: float
    n_eval: int
    label: str
    protocol: ProtocolIdentity

    def delta(self, other: LabeledAbsoluteError) -> float:
        assert_same_contract(self.protocol, other.protocol)
        return float(self.mae) - float(other.mae)

    def as_public_dict(self) -> dict[str, Any]:
        """Aggregate fields only. No origins and no raw timestamps."""
        return {
            "label": self.label,
            "mae": round(float(self.mae), 4),
            "n_eval": int(self.n_eval),
            "protocol_id": self.protocol.protocol_id,
            "dataset_id": self.protocol.dataset_id,
            "origin_fingerprint": self.protocol.origin_fingerprint(),
            "eligibility_fingerprint": (
                self.protocol.eligibility_fingerprint()
            ),
            "origin": self.protocol.origin.as_dict(),
            "eligibility": self.protocol.eligibility.as_dict(),
            "comparable_only_with_same_fingerprints": True,
        }


PHASE15_EXHAUSTIVE_HISTORICAL = ProtocolIdentity(
    protocol_id="phase15_exhaustive_historical",
    dataset_id="phase15_historical_replay",
    description=(
        "Phase 1.5 exhaustive historical evaluation. Origins are every "
        "eligible 5-minute step under the phase15_exact_v2 contract."
    ),
    origin=OriginContract(
        step_minutes=5,
        origin_stride_steps=1,
        horizon_steps=48,
        population="historical_replay",
        split_id="phase15_published_splits",
        window_id="full_history",
    ),
    eligibility=EligibilityContract(
        eligibility_id="phase15_exact_v2",
        input_contract="phase15_mode_specific",
        cohort_rule="phase15_exact_v2_eligible_origins",
    ),
)

PHASE16_STRIDE6_HISTORICAL = ProtocolIdentity(
    protocol_id="phase16_stride6_historical",
    dataset_id="phase16_historical_replay",
    description=(
        "Phase 1.6 historical evaluation at origin stride 6, context 288, "
        "horizon 48. The published CGM-only complement mask was empty."
    ),
    origin=OriginContract(
        step_minutes=5,
        origin_stride_steps=6,
        horizon_steps=48,
        population="historical_replay",
        split_id="phase16_tier4_splits",
        window_id="full_history",
    ),
    eligibility=EligibilityContract(
        eligibility_id="phase16_stride6_matched",
        input_contract="phase16_matched_cohort",
        cohort_rule=(
            "stride_6_matched_origins_wearable_context_in_trailing_6h"
        ),
    ),
)

PREVIOUSLY_INSPECTED_DEVELOPMENT = ProtocolIdentity(
    protocol_id="previously_inspected_development",
    dataset_id="inspected_development_evidence",
    description=(
        "Development evidence that has already been inspected. It is not "
        "a historical freeze replay and it is not a future observation."
    ),
    origin=OriginContract(
        step_minutes=5,
        origin_stride_steps=6,
        horizon_steps=48,
        population="inspected_development",
        split_id="unspecified",
        window_id="unspecified",
    ),
    eligibility=EligibilityContract(
        eligibility_id="inspected_development",
        input_contract="unspecified",
        cohort_rule="inspected_development_rows",
    ),
)

GENUINE_FUTURE_OBSERVATIONS = ProtocolIdentity(
    protocol_id="genuine_future_observations",
    dataset_id="post_freeze_future",
    description=(
        "Observations collected after a research freeze. None are loaded "
        "by Wave 1. Status remains PROSPECTIVE_VALIDATION_PENDING."
    ),
    origin=OriginContract(
        step_minutes=5,
        origin_stride_steps=1,
        horizon_steps=48,
        population="future_uninspected",
        split_id="post_freeze",
        window_id="not_yet_collected",
    ),
    eligibility=EligibilityContract(
        eligibility_id="genuine_future_pending",
        input_contract="unspecified",
        cohort_rule="post_freeze_eligible_origins_only",
    ),
)

PROTOCOL_REGISTRY: dict[str, ProtocolIdentity] = {
    PHASE15_EXHAUSTIVE_HISTORICAL.protocol_id: PHASE15_EXHAUSTIVE_HISTORICAL,
    PHASE16_STRIDE6_HISTORICAL.protocol_id: PHASE16_STRIDE6_HISTORICAL,
    PREVIOUSLY_INSPECTED_DEVELOPMENT.protocol_id: (
        PREVIOUSLY_INSPECTED_DEVELOPMENT
    ),
    GENUINE_FUTURE_OBSERVATIONS.protocol_id: GENUINE_FUTURE_OBSERVATIONS,
}


def side_by_side(
    left: LabeledAbsoluteError, right: LabeledAbsoluteError
) -> dict[str, Any]:
    """Show two scores without emitting an unlabeled difference."""
    same = True
    reason = ""
    try:
        assert_same_contract(left.protocol, right.protocol)
    except ProtocolMismatch as exc:
        same = False
        reason = str(exc)
    payload: dict[str, Any] = {
        "comparable": same,
        "left": left.as_public_dict(),
        "right": right.as_public_dict(),
    }
    if same:
        payload["mae_delta_left_minus_right"] = round(left.delta(right), 4)
    else:
        payload["refusal_reason"] = reason
    return payload
