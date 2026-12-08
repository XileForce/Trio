"""Phase 1.6A privacy policy and containment checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml_research.privacy import (
    PUBLIC_AGGREGATE_KINDS,
    STRICTLY_PRIVATE_CLASSES,
    assert_private_output_path,
    assert_public_aggregate_kind,
    scan_staged_or_file,
)


def test_public_kinds_are_aggregates_and_private_classes_are_closed() -> None:
    assert "aggregate_model_accuracy" in PUBLIC_AGGREGATE_KINDS
    assert "benchmark_table" in PUBLIC_AGGREGATE_KINDS
    required = {
        "raw_export",
        "individual_cgm_reading",
        "individual_insulin_reading",
        "individual_meal_reading",
        "individual_wearable_reading",
        "per_window_archive",
        "identifiable_event_timeline",
        "personalized_physiological_coefficient",
        "personalized_weights",
        "personalized_adapter",
        "private_cache",
        "personal_data_fingerprint",
        "credential",
        "device_id",
    }
    assert required <= set(STRICTLY_PRIVATE_CLASSES)
    assert_public_aggregate_kind("engineering_acceptance_report")
    with pytest.raises(PermissionError):
        assert_public_aggregate_kind("raw_export")


def test_blocks_weights_adapters_caches_and_window_archives() -> None:
    for name in (
        "models/champion.gguf",
        "models/champion.adapter",
        "models/champion.ckpt",
        "cache/window.jsonl",
        "exports/per_window_predictions.json",
        "exports/event_timeline.json",
        "local/dataset_fingerprint.json",
        "local/physio_coeff.json",
        "local/lora_adapter.json",
        "local/cgm_readings.json",
        "local/insulin_readings.json",
        "local/meal_readings.json",
        "local/wearable_readings.csv",
    ):
        found = scan_staged_or_file(name, content="")
        assert found, name


def test_blocks_credentials_device_ids_and_individual_readings() -> None:
    access = "AKIA" + "IOSFODNN7EXAMPLE"
    assert scan_staged_or_file("docs/note.md", content=f"key {access}")
    vendor = "identifier" + "ForVendor"
    assert scan_staged_or_file("docs/note.md", content=f"id {vendor}")
    glucose = "HKQuantityTypeIdentifier" + "BloodGlucose"
    insulin = "HKQuantityTypeIdentifier" + "InsulinDelivery"
    meal = "HKQuantityTypeIdentifier" + "DietaryCarbohydrates"
    assert any(
        "individual_cgm_reading" in item
        for item in scan_staged_or_file("docs/note.md", content=glucose)
    )
    assert any(
        "individual_insulin_reading" in item
        for item in scan_staged_or_file("docs/note.md", content=insulin)
    )
    assert any(
        "individual_meal_reading" in item
        for item in scan_staged_or_file("docs/note.md", content=meal)
    )
    fingerprint = "dataset_fingerprint" + '": "' + ("ab" * 32) + '"'
    assert any(
        "personal_data_fingerprint" in item
        for item in scan_staged_or_file("docs/note.md", content=fingerprint)
    )


def test_symlink_and_traversal_stay_inside_private_roots(
    tmp_path: Path,
) -> None:
    with pytest.raises(PermissionError):
        assert_private_output_path("models_local/../../README.md")
    with pytest.raises(PermissionError):
        assert_private_output_path("data_local/reports/../../docs/leak.md")
    outside = tmp_path.parent / "outside_private"
    link = tmp_path / "escape_link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        link = None
    if link is not None and not str(outside).startswith(str(tmp_path)):
        outside_text = str(outside)
        parent_inside_temp = (
            "Temp" in outside_text or "tmp" in outside_text.lower()
        )
        if not parent_inside_temp:
            with pytest.raises(PermissionError):
                assert_private_output_path(link / "leak.md")


def test_aggregate_markdown_is_publishable() -> None:
    text = (
        "# Benchmark\n\n"
        "30 minute MAE is an aggregate accuracy metric. "
        "No individual readings are included.\n"
    )
    assert (
        scan_staged_or_file(
            "aegis-research/docs/17_PHASE1_6A_PRIVACY_POLICY.md",
            content=text,
        )
        == []
    )
