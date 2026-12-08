"""Absolute errors stay inside one origin and eligibility contract."""

from __future__ import annotations

import pytest

from ml_research.phase17.protocol import (
    GENUINE_FUTURE_OBSERVATIONS,
    PHASE15_EXHAUSTIVE_HISTORICAL,
    PHASE16_STRIDE6_HISTORICAL,
    PREVIOUSLY_INSPECTED_DEVELOPMENT,
    PROTOCOL_REGISTRY,
    LabeledAbsoluteError,
    ProtocolMismatch,
    side_by_side,
)


def _error(protocol: object, mae: float, label: str) -> LabeledAbsoluteError:
    return LabeledAbsoluteError(
        mae=mae, n_eval=10, label=label, protocol=protocol
    )


def test_four_protocol_identities_are_distinct() -> None:
    ids = (
        "phase15_exhaustive_historical",
        "phase16_stride6_historical",
        "previously_inspected_development",
        "genuine_future_observations",
    )
    assert tuple(PROTOCOL_REGISTRY) == ids
    fingerprints = {
        item.origin_fingerprint() + item.eligibility_fingerprint()
        for item in PROTOCOL_REGISTRY.values()
    }
    assert len(fingerprints) == 4
    assert PHASE15_EXHAUSTIVE_HISTORICAL.origin.origin_stride_steps == 1
    assert PHASE16_STRIDE6_HISTORICAL.origin.origin_stride_steps == 6
    assert (
        PREVIOUSLY_INSPECTED_DEVELOPMENT.origin.population
        == "inspected_development"
    )
    assert GENUINE_FUTURE_OBSERVATIONS.origin.population == "future_uninspected"


def test_mismatched_contracts_refuse_absolute_error_comparison() -> None:
    phase15 = _error(PHASE15_EXHAUSTIVE_HISTORICAL, 12.0, "p15")
    phase16 = _error(PHASE16_STRIDE6_HISTORICAL, 10.0, "p16")
    development = _error(PREVIOUSLY_INSPECTED_DEVELOPMENT, 9.0, "dev")
    future = _error(GENUINE_FUTURE_OBSERVATIONS, 8.0, "future")
    with pytest.raises(ProtocolMismatch):
        phase15.delta(phase16)
    with pytest.raises(ProtocolMismatch):
        development.delta(future)
    with pytest.raises(ProtocolMismatch):
        phase16.delta(development)
    refused = side_by_side(phase15, phase16)
    assert refused["comparable"] is False
    assert "mae_delta_left_minus_right" not in refused


def test_same_contract_can_be_compared_and_a_derived_split_cannot() -> None:
    left = _error(PHASE16_STRIDE6_HISTORICAL, 11.0, "a")
    right = _error(PHASE16_STRIDE6_HISTORICAL, 9.5, "b")
    assert left.delta(right) == pytest.approx(1.5)
    dev = PREVIOUSLY_INSPECTED_DEVELOPMENT.derive(
        split_id="dev_cal",
        window_id="bounded_recent_60d_stride_6",
        input_contract="cgm_only",
    )
    hold = dev.derive(split_id="holdout")
    contextual = dev.derive(input_contract="contextual")
    with pytest.raises(ProtocolMismatch):
        _error(dev, 5.0, "dev").delta(_error(hold, 6.0, "hold"))
    with pytest.raises(ProtocolMismatch):
        _error(dev, 5.0, "cgm").delta(_error(contextual, 4.0, "ctx"))
    shown = side_by_side(_error(dev, 5.0, "dev"), _error(hold, 6.0, "hold"))
    assert shown["comparable"] is False
