"""Phase 2G shared evidence contract.

Synthetic fixtures are not personal evidence.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_COPIES = (
    _REPO / "aegis-research/tests/fixtures/evidence_contract_cases_v1.json",
    _REPO
    / "aegis-observational/Tests/Fixtures/evidence_contract_cases_v1.json",
)
_SCRIPT = _REPO / "aegis-observational/scripts/evidence_contract.py"


def _module():
    spec = importlib.util.spec_from_file_location(
        "evidence_contract", _SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _document() -> dict:
    return json.loads(_COPIES[0].read_text(encoding="utf-8"))


def test_fixture_copies_are_byte_identical() -> None:
    first = _COPIES[0].read_bytes()
    assert first == _COPIES[1].read_bytes()
    assert first.endswith(b"\n")


def test_fixture_matches_the_builder() -> None:
    module = _module()
    assert module.fixture_bytes() == _COPIES[0].read_bytes()


def test_selected_lstm_contract_is_unchanged() -> None:
    module = _module()
    assert module.CONTEXT_STEPS == 288
    assert module.REJECTED_CONTEXT == 144
    assert module.CHANNELS == 19
    assert module.OBSERVATION_MASKS == 19
    assert module.PACKED_WIDTH == 38
    assert module.HORIZON_STEPS == 48
    assert module.PARAMETERS == 31177
    assert module.ARCHITECTURE == "lstm_typed_step_v1"
    assert module.WEIGHTS == "synthetic"


def _names() -> list[str]:
    return [case["name"] for case in _document()["cases"]]


@pytest.mark.parametrize("name", _names())
def test_case_accepts_or_rejects_with_gate_1c_closed(name: str) -> None:
    module = _module()
    document = _document()
    assert document["gate_1c_pass"] is False
    assert document["personal_evidence"] is False
    case = next(item for item in document["cases"] if item["name"] == name)
    report = module.evaluate(case["archive"], case["submitted_bytes"])
    for key, value in case["expected"].items():
        assert report[key] == value
    assert report["gate_1c_pass"] is False
    assert report["prospective_evidence"] == "PROSPECTIVE_VALIDATION_PENDING"
    assert report["study_started"] is False
    assert report["synthetic_is_personal_evidence"] is False
    assert report["may_display_as_personal_evidence"] is False
    assert report["personal_use_authorized"] is False
    assert report["phone_export"] == "NOT_PERFORMED"
