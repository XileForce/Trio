"""Versioned, read-only contract for archived native Trio observations.

Six missingness states stay distinct. Missing insulin or meals are never
rewritten as zero. This contract does not change Phase 1.5 feature code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

NATIVE_OBSERVATION_CONTRACT_VERSION = "aegis.native_obs.v1"

MISSINGNESS_STATES: tuple[str, ...] = (
    "observed_zero",
    "missing",
    "unknown_history",
    "unsupported",
    "delayed",
    "explicitly_withheld",
)


_PRESENT_STATES: frozenset[str] = frozenset(
    {"observed", *MISSINGNESS_STATES}
)
_ABSENT_STATES: frozenset[str] = frozenset(
    {
        "missing",
        "unknown_history",
        "unsupported",
        "explicitly_withheld",
    }
)


@dataclass(frozen=True)
class Measurement:
    """One observational value and why it is or is not usable.

    ``observed`` and ``observed_zero`` are real numbers. The other five
    states carry no numeric stand-in. ``delayed`` keeps the eventual value
    but hides it until ``availability_utc``.
    """

    state: str
    value: float | None = None
    availability_utc: int | None = None

    def __post_init__(self) -> None:
        if self.state not in _PRESENT_STATES:
            raise ValueError(f"Unknown missingness state: {self.state}")
        if self.state == "observed_zero" and self.value != 0.0:
            raise ValueError("observed_zero requires value 0.0.")
        if self.state == "observed" and (
            self.value is None or self.value == 0.0
        ):
            raise ValueError(
                "observed requires a non-zero value. Use observed_zero "
                "for a real zero."
            )
        if self.state in _ABSENT_STATES and self.value is not None:
            raise ValueError(
                f"{self.state} must not carry a number. Missing insulin "
                "and meals are never stored as zero."
            )
        if self.state == "delayed" and self.value == 0.0:
            raise ValueError(
                "A real zero uses observed_zero, even if it arrives late."
            )

    def causal_value(self, as_of_utc: int) -> float | None:
        """Return a number only when it was observed and already available."""
        if self.state in _ABSENT_STATES:
            return None
        if self.availability_utc is None or self.availability_utc > as_of_utc:
            return None
        if self.state == "observed_zero":
            return 0.0
        if self.state in {"observed", "delayed"} and self.value is not None:
            return float(self.value)
        return None


def observed(value: float, availability_utc: int) -> Measurement:
    """A real observation that is already knowable at ``availability_utc``."""
    if value == 0.0:
        return Measurement(
            "observed_zero", 0.0, availability_utc=availability_utc
        )
    return Measurement(
        "observed", float(value), availability_utc=availability_utc
    )


@dataclass(frozen=True)
class NativeCgmPoint:
    timestamp_utc: int
    value_mg_dl: float
    status: str
    availability_utc: int


@dataclass(frozen=True)
class NativeTrajectory:
    """Trio's own forecast, stored as an observation, not a treatment."""

    forecast_id: str
    scenario: str
    origin_timestamp_utc: int
    step_minutes: int
    values_mg_dl: tuple[float, ...]
    available: bool
    availability_utc: int


@dataclass(frozen=True)
class NativeTrioObservation:
    """Optional fields a future archive may attach to a cutoff."""

    record_id: str
    origin_timestamp_utc: int
    availability_timestamp_utc: int
    contract_version: str
    cgm: tuple[NativeCgmPoint, ...]
    confirmed_insulin: Measurement
    iob: Measurement
    cob: Measurement
    sensitivity: Measurement
    native_trajectories: tuple[NativeTrajectory, ...]
    controller_provenance: str | None
    controller_state: str

    def __post_init__(self) -> None:
        if self.contract_version != NATIVE_OBSERVATION_CONTRACT_VERSION:
            raise ValueError(
                f"Unsupported native contract {self.contract_version}"
            )
        if self.controller_state not in MISSINGNESS_STATES and (
            self.controller_state != "observed"
        ):
            raise ValueError("controller provenance state is not explicit.")


def project_native_view(
    records: tuple[NativeTrioObservation, ...] | list[NativeTrioObservation],
    as_of_utc: int,
) -> list[dict[str, Any]]:
    """Drop anything that was not available at ``as_of_utc``.

    CGM points inside an available record are still hidden when their own
    timestamp or availability is after the cutoff. Future rows cannot leak
    by sitting inside an earlier archive record.
    """
    view: list[dict[str, Any]] = []
    for record in records:
        if record.availability_timestamp_utc > as_of_utc:
            continue
        if record.origin_timestamp_utc > as_of_utc:
            continue
        points = [
            {
                "timestamp_utc": point.timestamp_utc,
                "value_mg_dl": point.value_mg_dl,
                "status": point.status,
            }
            for point in record.cgm
            if point.timestamp_utc <= as_of_utc
            and point.availability_utc <= as_of_utc
        ]
        trajectories = [
            {
                "forecast_id": path.forecast_id,
                "scenario": path.scenario,
                "values_mg_dl": path.values_mg_dl,
            }
            for path in record.native_trajectories
            if path.available and path.availability_utc <= as_of_utc
        ]
        view.append(
            {
                "record_id": record.record_id,
                "cgm": points,
                "confirmed_insulin": record.confirmed_insulin.causal_value(
                    as_of_utc
                ),
                "insulin_state": record.confirmed_insulin.state,
                "iob": record.iob.causal_value(as_of_utc),
                "cob": record.cob.causal_value(as_of_utc),
                "sensitivity": record.sensitivity.causal_value(as_of_utc),
                "native_trajectories": trajectories,
                "controller_provenance": (
                    record.controller_provenance
                    if record.controller_state == "observed"
                    else None
                ),
            }
        )
    return view
