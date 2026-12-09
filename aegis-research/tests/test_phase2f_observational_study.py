"""Phase 2F synthetic observational study workflow."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_FIXTURE = (
    _REPO
    / "aegis-observational"
    / "Tests"
    / "Fixtures"
    / "observational_study_synthetic_v1.json"
)
_SCRIPT = (
    _REPO
    / "aegis-observational"
    / "scripts"
    / "observational_study_analysis.py"
)


def _module():
    spec = importlib.util.spec_from_file_location(
        "observational_study_analysis", _SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _document():
    return json.loads(_FIXTURE.read_text(encoding="utf-8"))


def test_fixture_matches_the_builder_and_scores_scenarios_apart() -> None:
    study = _module()
    document = _document()
    assert document == study.build_synthetic_demonstration()
    report = study.analyze(document, _FIXTURE.stat().st_size)
    assert report["stopped"] is False
    assert report["stop_reason"] is None
    assert report["personal_use_authorized"] is False
    assert report["may_display_as_personal_evidence"] is False
    assert report["dosing_advice_emitted"] is False
    assert report["original_forecasts_rewritten"] is False
    assert report["scenarios_blended"] is False
    assert report["native_scenarios_pooled"] is False
    assert report["observational_versus_counterfactual_separated"] is True
    assert report["records_considered"] == 5
    assert report["counterfactual_records_excluded"] == 1
    assert report["immature_outcomes"] == 1
    assert report["missing_outcomes"] == 1
    assert report["insufficient_context_records"] == 1
    assert report["missing_channel_steps"] == 1252
    assert report["sleep_channel_zero_coverage"] is True
    assert report["scored_native_pairs"] == 6
    assert report["scored_model_pairs"] == 4
    by_scenario = {row["scenario"]: row for row in report["scenarios"]}
    assert list(by_scenario) == ["IOB", "COB", "UAM", "ZT"]
    assert by_scenario["IOB"]["mae_mg_dl"] == 2.5
    assert by_scenario["IOB"]["scored_pairs"] == 4
    assert by_scenario["COB"]["mae_mg_dl"] == 9.5
    assert by_scenario["COB"]["available"] == 1
    assert by_scenario["UAM"]["scored_pairs"] == 0
    assert by_scenario["UAM"]["unavailable"] == 4
    assert by_scenario["ZT"]["expired"] == 1
    assert by_scenario["ZT"]["scored_pairs"] == 0
    by_model = {row["model_id"]: row for row in report["models"]}
    assert by_model["frozen-contextual-lstm"]["mae_mg_dl"] == 10
    assert by_model["frozen-contextual-lstm"]["artifact_version"] == (
        "context288-synthetic-v1"
    )
    assert by_model["frozen-contextual-lgb"]["mae_mg_dl"] == 5
    assert [row["model_id"] for row in report["models"]] == [
        "frozen-contextual-lgb",
        "frozen-contextual-lstm",
    ]


def test_stopping_criteria_emit_no_scores() -> None:
    study = _module()
    document = _document()
    size = _FIXTURE.stat().st_size

    def expect(mutated: dict, reason: str) -> None:
        report = study.analyze(mutated, size)
        assert report["stopped"] is True
        assert report["stop_reason"] == reason
        assert report["scored_native_pairs"] == 0
        assert report["scored_model_pairs"] == 0
        assert report["records_considered"] == 0
        assert report["dosing_advice_emitted"] is False

    consent = json.loads(json.dumps(document))
    consent["research_consent"] = "withdrawn"
    expect(consent, "consent_not_granted")

    framing = json.loads(json.dumps(document))
    framing["shadow_prediction_meaning"] = "counterfactual_treatment_effect"
    expect(framing, "framing")

    privacy = json.loads(json.dumps(document))
    privacy["contains_phi"] = True
    expect(privacy, "privacy")

    review = json.loads(json.dumps(document))
    review["synthetic"] = False
    review["not_personal_health_data"] = False
    review["independent_review"] = None
    expect(review, "independent_review_required")

    limited = json.loads(json.dumps(document))
    limited["resource_limits"]["max_records"] = 1
    expect(limited, "resource_limit")

    observer = json.loads(json.dumps(document))
    observer["live_observer_connected"] = True
    expect(observer, "live_observer_connected")

    treatment = json.loads(json.dumps(document))
    treatment["treatment_influence_requested"] = True
    expect(treatment, "treatment_influence_requested")

    retention = json.loads(json.dumps(document))
    retention["retention"]["personal_export_allowed"] = True
    expect(retention, "retention_policy")

    legacy = json.loads(json.dumps(document))
    legacy["selected_lstm_contract"]["context_steps"] = 144
    expect(legacy, "export_contract")

    mutated = json.loads(json.dumps(document))
    mutated["records"][0]["native_forecasts"][0]["values_mg_dl"] = [1, 1]
    expect(mutated, "forecast_mutated")

    identity = json.loads(json.dumps(document))
    identity["records"][0]["experimental_forecasts"][0]["artifact_sha256"] = (
        "not-the-frozen-identity"
    )
    expect(identity, "artifact_identity_mismatch")

    personal = json.loads(json.dumps(document))
    personal["synthetic"] = False
    personal["not_personal_health_data"] = False
    reviewed = study.analyze(personal, size)
    assert reviewed["stopped"] is False
    assert reviewed["independent_review_satisfied"] is True
    assert reviewed["personal_use_authorized"] is False
    assert reviewed["may_display_as_personal_evidence"] is True
    assert reviewed["synthetic_demonstration"] is False
    assert reviewed["scored_native_pairs"] == 6
