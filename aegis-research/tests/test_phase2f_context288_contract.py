"""Phase 2F context-288 LSTM export contract."""

from __future__ import annotations

import json
from pathlib import Path

from ml_research.mobile_export.selected_lstm_export import (
    CHANNELS,
    CONTEXT,
    PACKED_WIDTH,
    PARAMETERS,
    REJECTED_CONTEXT,
    contract_facts,
    example_features,
)
from ml_research.phase17.sequence_contract import CONTEXTUAL_CHANNELS

_REPO = Path(__file__).resolve().parents[2]
_COPIES = (
    _REPO / "aegis-research/tests/fixtures/context288_lstm_contract_v1.json",
    _REPO
    / "aegis-observational/Tests/Fixtures/context288_lstm_contract_v1.json",
)


def test_shared_fixture_matches_the_selected_contract() -> None:
    first = _COPIES[0].read_bytes()
    assert first == _COPIES[1].read_bytes()
    document = json.loads(first)
    facts = contract_facts()
    assert CONTEXT == 288
    assert REJECTED_CONTEXT == 144
    assert CHANNELS == 19
    assert PACKED_WIDTH == 38
    assert facts["parameters"] == PARAMETERS == 31177
    assert facts["context_length"] == document["context_steps"] == 288
    assert (
        facts["rejected_context_length"] == document["rejected_context_steps"]
    )
    assert facts["input_shape"] == document["input_shape"]
    assert facts["output_shape"] == document["output_shape"]
    assert document["selected_phase"] == "phase1.8"
    assert document["weights"] == "synthetic"
    assert document["not_a_trained_checkpoint"] is True
    assert len(CONTEXTUAL_CHANNELS) == 19
    features = example_features(1)
    assert tuple(features.shape) == (1, 288, 38)
    assert tuple(features.shape) != (1, 144, 38)
