"""Synthetic aegis.archive.v1 import and offline feedback."""

from __future__ import annotations

import json
from pathlib import Path

from ml_research.phase16.archive import (
    SHADOW_PREDICTION_MEANING,
    build_synthetic_archive,
    validate_archive,
)
from ml_research.phase16.feedback import run_offline_feedback

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "fixtures"
    / "synthetic_archive_v1.json"
)


def test_committed_fixture_matches_the_schema_builder() -> None:
    document = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert document == build_synthetic_archive()
    assert validate_archive(document) == []
    assert document["schema_version"] == "aegis.archive.v1"
    assert document["source_provenance"]["synthetic"] is True
    assert document["shadow_prediction_meaning"] == SHADOW_PREDICTION_MEANING


def test_rejects_tampered_integrity_and_duplicates() -> None:
    document = build_synthetic_archive()
    document["records"][0]["experimental_forecasts"][0]["point_mg_dl"][0] = 1.0
    assert "integrity_sha256" in validate_archive(document)
    fresh = build_synthetic_archive()
    fresh["records"].append(fresh["records"][0])
    errors = validate_archive(fresh)
    assert any(item.startswith("duplicate_record") for item in errors)


def test_offline_pipeline_trains_on_an_untouched_partition(
    tmp_path: Path,
) -> None:
    report = run_offline_feedback(
        FIXTURE, tmp_path / "freeze", allow_public_synthetic=False
    )
    assert report["status"] == "PASS"
    assert report["shadow_prediction_meaning"] == SHADOW_PREDICTION_MEANING
    assert report["comparison"]["counterfactual_treatment_effect"] is None
    assert report["comparison"]["n_native"] > 0
    assert report["comparison"]["abstention_count"] >= 1
    candidate = report["candidate"]
    assert candidate["prohibited_for_treatment"] is True
    assert candidate["status"] == "REVIEWED_CANDIDATE_NOT_PROMOTED"
    assert candidate["untouched_n"] >= 2
    assert Path(report["candidate_path"]).is_file()
    original = json.loads(FIXTURE.read_text(encoding="utf-8"))
    point = original["records"][0]["experimental_forecasts"][0]["point_mg_dl"]
    assert point[0] != 1.0
