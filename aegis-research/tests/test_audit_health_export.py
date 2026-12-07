"""Tests for the memory-bounded streaming Apple Health audit engine."""

from __future__ import annotations

import ast
import re
import zipfile
from pathlib import Path

from ml_research.audit_health_export import (
    anonymize_source_name,
    audit_export,
    render_markdown_report,
)

SYNTHETIC_EXPORT_XML = """<?xml version="1.0" encoding="UTF-8"?>
<HealthData locale="en_US">
  <ExportDate value="2026-12-01 10:00:00 -0800"/>
  <Me HKCharacteristicTypeIdentifierDateOfBirth="1990-01-02"
      HKCharacteristicTypeIdentifierBiologicalSex="HKBiologicalSexMale"/>

  <!-- Blood Glucose: Trio real-time, Dexcom G7 (~3h delay), manual mmol/L -->
  <Record type="HKQuantityTypeIdentifierBloodGlucose"
          sourceName="Trio"
          unit="mg/dL"
          creationDate="2026-05-10 14:00:08 -0700"
          startDate="2026-05-10 14:00:00 -0700"
          endDate="2026-05-10 14:00:00 -0700"
          value="112"/>
  <Record type="HKQuantityTypeIdentifierBloodGlucose"
          sourceName="Trio"
          unit="mg/dL"
          creationDate="2026-05-10 14:05:10 -0700"
          startDate="2026-05-10 14:05:00 -0700"
          endDate="2026-05-10 14:05:00 -0700"
          value="116"/>
  <Record type="HKQuantityTypeIdentifierBloodGlucose"
          sourceName="Trio"
          unit="mg/dL"
          creationDate="2026-05-10 16:50:12 -0700"
          startDate="2026-05-10 16:50:00 -0700"
          endDate="2026-05-10 16:50:00 -0700"
          value="125"/>

  <Record type="HKQuantityTypeIdentifierBloodGlucose"
          sourceName="Dexcom G7"
          unit="mg/dL"
          creationDate="2026-05-10 17:00:05 -0700"
          startDate="2026-05-10 14:00:00 -0700"
          endDate="2026-05-10 14:00:00 -0700"
          value="112"/>
  <Record type="HKQuantityTypeIdentifierBloodGlucose"
          sourceName="Dexcom G7"
          unit="mg/dL"
          creationDate="2026-05-10 17:05:05 -0700"
          startDate="2026-05-10 14:05:00 -0700"
          endDate="2026-05-10 14:05:00 -0700"
          value="116"/>

  <Record type="HKQuantityTypeIdentifierBloodGlucose"
          sourceName="Contour Meter"
          unit="mmol/L"
          creationDate="2026-05-10 14:37:22 -0700"
          startDate="2026-05-10 14:37:00 -0700"
          endDate="2026-05-10 14:37:00 -0700"
          value="6.5"/>

  <!-- Insulin Delivery: Basal (1), Bolus (2), Unspecified + >24h gap -->
  <Record type="HKQuantityTypeIdentifierInsulinDelivery"
          sourceName="Trio"
          unit="IU"
          creationDate="2026-05-10 14:05:05 -0700"
          startDate="2026-05-10 14:00:00 -0700"
          endDate="2026-05-10 14:05:00 -0700"
          value="0.10">
    <MetadataEntry key="HKMetadataKeyInsulinDeliveryReason" value="1"/>
    <MetadataEntry key="HKMetadataKeySyncIdentifier" value="UDID-SECRET-999"/>
  </Record>
  <Record type="HKQuantityTypeIdentifierInsulinDelivery"
          sourceName="Trio"
          unit="IU"
          creationDate="2026-05-10 14:06:03 -0700"
          startDate="2026-05-10 14:06:00 -0700"
          endDate="2026-05-10 14:06:00 -0700"
          value="1.50">
    <MetadataEntry key="HKMetadataKeyInsulinDeliveryReason" value="2"/>
  </Record>
  <Record type="HKQuantityTypeIdentifierInsulinDelivery"
          sourceName="Trio"
          unit="IU"
          creationDate="2026-05-12 15:00:05 -0700"
          startDate="2026-05-12 15:00:00 -0700"
          endDate="2026-05-12 15:00:00 -0700"
          value="0.40"/>
  <Record type="HKQuantityTypeIdentifierInsulinDelivery"
          sourceName="Trio"
          unit="IU"
          creationDate="2026-05-12 15:05:05 -0700"
          startDate="2026-05-12 15:05:00 -0700"
          endDate="2026-05-12 15:05:00 -0700"
          value="0.25">
    <MetadataEntry key="HKInsulinDeliveryReason" value="1"/>
  </Record>

  <!-- Nutrition -->
  <Record type="HKQuantityTypeIdentifierDietaryCarbohydrates"
          sourceName="Trio"
          unit="g"
          creationDate="2026-05-10 12:00:05 -0700"
          startDate="2026-05-10 12:00:00 -0700"
          endDate="2026-05-10 12:00:00 -0700"
          value="45"/>
  <Record type="HKQuantityTypeIdentifierDietaryFatTotal"
          sourceName="Cronometer"
          unit="g"
          creationDate="2026-05-10 12:05:00 -0700"
          startDate="2026-05-10 12:00:00 -0700"
          endDate="2026-05-10 12:00:00 -0700"
          value="18"/>
  <Record type="HKQuantityTypeIdentifierDietaryProtein"
          sourceName="Cronometer"
          unit="g"
          creationDate="2026-05-10 12:05:00 -0700"
          startDate="2026-05-10 12:00:00 -0700"
          endDate="2026-05-10 12:00:00 -0700"
          value="25"/>

  <!-- Wearable Context -->
  <Record type="HKQuantityTypeIdentifierHeartRate"
          sourceName="Alice\u2019s Apple Watch"
          unit="count/min"
          creationDate="2026-05-10 14:10:30 -0700"
          startDate="2026-05-10 14:10:00 -0700"
          endDate="2026-05-10 14:10:00 -0700"
          value="72"/>
  <Record type="HKQuantityTypeIdentifierActiveEnergyBurned"
          sourceName="Alice\u2019s Apple Watch"
          unit="kcal"
          creationDate="2026-05-10 14:15:00 -0700"
          startDate="2026-05-10 14:10:00 -0700"
          endDate="2026-05-10 14:15:00 -0700"
          value="12.4"/>
  <Record type="HKQuantityTypeIdentifierStepCount"
          sourceName="Alice's iPhone 16 Pro"
          unit="count"
          creationDate="2026-05-10 14:15:00 -0700"
          startDate="2026-05-10 14:10:00 -0700"
          endDate="2026-05-10 14:15:00 -0700"
          value="120"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis"
          sourceName="Alice\u2019s Apple Watch"
          creationDate="2026-05-11 07:00:00 -0700"
          startDate="2026-05-10 23:00:00 -0700"
          endDate="2026-05-11 06:30:00 -0700"
          value="HKCategoryValueSleepAnalysisAsleepCore"/>

  <!-- Workouts: legacy totalEnergyBurned + iOS 16+ WorkoutStatistics -->
  <Workout workoutActivityType="HKWorkoutActivityTypeRunning"
           duration="30.0"
           durationUnit="min"
           totalEnergyBurned="310.0"
           totalEnergyBurnedUnit="kcal"
           sourceName="Alice\u2019s Apple Watch"
           creationDate="2026-05-10 18:35:00 -0700"
           startDate="2026-05-10 18:00:00 -0700"
           endDate="2026-05-10 18:30:00 -0700"/>
  <Workout workoutActivityType="HKWorkoutActivityTypeCycling"
           duration="45.0"
           durationUnit="min"
           sourceName="Alice\u2019s Apple Watch"
           creationDate="2026-05-11 18:50:00 -0700"
           startDate="2026-05-11 18:00:00 -0700"
           endDate="2026-05-11 18:45:00 -0700">
    <WorkoutStatistics type="HKQuantityTypeIdentifierActiveEnergyBurned"
                       startDate="2026-05-11 18:00:00 -0700"
                       endDate="2026-05-11 18:45:00 -0700"
                       sum="420.5"
                       unit="kcal"/>
  </Workout>
</HealthData>
"""


def test_no_dom_parse_used() -> None:
    """Verify no module in ml_research calls DOM XML parse()."""
    pkg_dir = Path(__file__).resolve().parents[1] / "ml_research"
    for py_file in pkg_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(
                node.func, ast.Attribute
            ):
                if node.func.attr == "parse" and isinstance(
                    node.func.value, ast.Name
                ):
                    assert node.func.value.id not in {"ET", "etree", "minidom"}


def test_anonymize_source_name() -> None:
    """Scrub personal names from Apple device sourceName strings."""
    assert (
        anonymize_source_name("Ryan\u2019s Apple Watch")
        == "<Owner>'s Apple Watch"
    )
    assert (
        anonymize_source_name("Ryan's iPhone 16 Pro")
        == "<Owner>'s iPhone 16 Pro"
    )
    assert anonymize_source_name("Trio") == "Trio"
    assert anonymize_source_name("Dexcom G7") == "Dexcom G7"
    assert anonymize_source_name("Cronometer") == "Cronometer"


def test_blood_glucose_audit_delays_and_overlap(tmp_path: Path) -> None:
    """Verify BG source stats, write delays, overlap, and gap detection."""
    xml_path = tmp_path / "export.xml"
    xml_path.write_text(SYNTHETIC_EXPORT_XML, encoding="utf-8")

    summary = audit_export(xml_path)
    bg = summary["blood_glucose"]
    sources = {row["source_name"]: row for row in bg["sources"]}

    assert sources["Trio"]["count"] == 3
    assert sources["Trio"]["units"] == {"mg/dL": 3}
    assert sources["Trio"]["start_date"] == "2026-05-10"
    assert sources["Trio"]["end_date"] == "2026-05-10"
    assert sources["Trio"]["delay_sec"]["p50"] == 10.0

    assert sources["Dexcom G7"]["count"] == 2
    assert sources["Dexcom G7"]["delay_sec"]["p50"] == 10805.0

    assert sources["Contour Meter"]["units"] == {"mmol/L": 1}

    overlaps = bg["pairwise_overlaps"]
    assert len(overlaps) >= 1
    trio_dexcom = next(
        o
        for o in overlaps
        if {o["source_a"], o["source_b"]} == {"Trio", "Dexcom G7"}
    )
    assert trio_dexcom["matched_150s"] == 2
    assert trio_dexcom["value_agree_1mgdl"] == 2

    assert bg["merged_gaps"]["gt_15m"] >= 1
    assert bg["merged_gaps"]["gt_2h"] >= 1
    assert bg["recommended_priority"][0] == "Trio"


def test_insulin_delivery_audit(tmp_path: Path) -> None:
    """Verify insulin reason breakdown, metadata keys, and gap counts."""
    xml_path = tmp_path / "export.xml"
    xml_path.write_text(SYNTHETIC_EXPORT_XML, encoding="utf-8")

    summary = audit_export(xml_path)
    ins = summary["insulin_delivery"]
    assert ins["total_count"] == 4
    reasons = ins["reason_counts"]
    assert reasons["basal (1)"] == 2
    assert reasons["bolus (2)"] == 1
    assert reasons["unspecified"] == 1
    assert "HKMetadataKeyInsulinDeliveryReason" in ins["metadata_keys"]
    assert "HKInsulinDeliveryReason" in ins["metadata_keys"]
    assert "HKMetadataKeySyncIdentifier" in ins["metadata_keys"]
    assert ins["gaps"]["gt_24h"] == 1


def test_nutrition_and_wearable_audit(tmp_path: Path) -> None:
    """Verify nutrition, wearable streams, and WorkoutStatistics parsing."""
    xml_path = tmp_path / "export.xml"
    xml_path.write_text(SYNTHETIC_EXPORT_XML, encoding="utf-8")

    summary = audit_export(xml_path)
    nut = summary["nutrition"]
    assert nut["HKQuantityTypeIdentifierDietaryCarbohydrates"]["count"] == 1
    assert nut["HKQuantityTypeIdentifierDietaryFatTotal"]["count"] == 1
    assert nut["HKQuantityTypeIdentifierDietaryProtein"]["count"] == 1

    wear = summary["wearable"]
    assert wear["HKQuantityTypeIdentifierHeartRate"]["count"] == 1
    assert wear["HKCategoryTypeIdentifierSleepAnalysis"]["count"] == 1

    workouts = summary["workouts"]
    assert workouts["total_count"] == 2
    by_type = {w["activity_type"]: w for w in workouts["by_type"]}
    assert by_type["HKWorkoutActivityTypeRunning"]["total_kcal"] == 310.0
    assert by_type["HKWorkoutActivityTypeCycling"]["total_kcal"] == 420.5


def test_markdown_report_contains_zero_raw_timestamps_or_phi(
    tmp_path: Path,
) -> None:
    """Ensure generated Markdown contains zero PHI or HH:MM:SS timestamps."""
    xml_path = tmp_path / "export.xml"
    xml_path.write_text(SYNTHETIC_EXPORT_XML, encoding="utf-8")

    summary = audit_export(xml_path)
    md = render_markdown_report(summary)

    assert "1990-01-02" not in md
    assert "Alice" not in md
    assert "UDID-SECRET-999" not in md
    assert not re.search(r"\b\d{2}:\d{2}:\d{2}\b", md)
    assert "<Owner>'s Apple Watch" in md


def test_streaming_from_export_zip(tmp_path: Path) -> None:
    """Verify streaming audit directly from export.zip without extraction."""
    zip_path = tmp_path / "export.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("apple_health_export/export.xml", SYNTHETIC_EXPORT_XML)
        zf.writestr("apple_health_export/export_cda.xml", "<ClinicalDocument/>")

    summary = audit_export(zip_path)
    assert summary["blood_glucose"]["total_count"] == 6
    assert summary["insulin_delivery"]["total_count"] == 4
    assert summary["workouts"]["total_count"] == 2
