"""Tests for streaming XML-to-Parquet ingestion."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq

from ml_research.config import Phase1Config
from ml_research.ingest import ingest_export, load_processed_tables
from ml_research.synthetic import generate_synthetic_export_xml


def test_ingest_synthetic_export_to_parquet(tmp_path: Path) -> None:
    """Verify streaming XML -> Parquet tables, dedup, and quality flags."""
    xml_path = tmp_path / "export.xml"
    manual_csv = tmp_path / "manual_context.csv"
    out_dir = tmp_path / "processed"
    generate_synthetic_export_xml(
        xml_path, days=7, seed=7, manual_csv_path=manual_csv
    )

    cfg = Phase1Config()
    manifest = ingest_export(
        xml_path=xml_path,
        output_dir=out_dir,
        config=cfg,
        manual_csv_path=manual_csv,
    )

    assert (out_dir / "cgm.parquet").exists()
    assert (out_dir / "insulin.parquet").exists()
    assert (out_dir / "meals.parquet").exists()
    assert (out_dir / "manual_context.parquet").exists()
    assert (out_dir / "wearables.parquet").exists()
    assert (out_dir / "workouts.parquet").exists()
    assert (out_dir / "ingestion_manifest.json").exists()

    cgm = pq.read_table(out_dir / "cgm.parquet").to_pydict()
    assert len(cgm["event_utc"]) == manifest["tables"]["cgm"]["rows"]
    assert manifest["cgm_dedup_dropped"] > 0
    # Default available_utc == event_utc for CGM
    assert cgm["available_utc"] == cgm["event_utc"]
    # Should detect 3h sensor gap + post-gap warmup
    assert any(cgm["is_sensor_gap"])
    assert any(cgm["is_post_gap_warmup"])

    ins = pq.read_table(out_dir / "insulin.parquet").to_pydict()
    assert "basal" in ins["delivery_reason"]
    assert "bolus" in ins["delivery_reason"]
    assert manifest["tables"]["manual_context"]["rows"] > 0

    tables = load_processed_tables(out_dir)
    assert "cgm" in tables and "insulin" in tables and "workouts" in tables
    parsed_manifest = json.loads(
        (out_dir / "ingestion_manifest.json").read_text(encoding="utf-8")
    )
    assert "schema_hash" in parsed_manifest


def test_ingest_respect_hk_creation_flag_on_cgm(tmp_path: Path) -> None:
    """Verify respect_hk_creation_on_cgm=True enforces delayed availability."""
    xml_path = tmp_path / "export.xml"
    out_dir = tmp_path / "processed_delayed"
    generate_synthetic_export_xml(xml_path, days=3, seed=11)

    cfg = Phase1Config(respect_hk_creation_on_cgm=True)
    ingest_export(xml_path=xml_path, output_dir=out_dir, config=cfg)
    cgm = pq.read_table(out_dir / "cgm.parquet").to_pydict()
    assert all(
        avail >= ev for avail, ev in zip(cgm["available_utc"], cgm["event_utc"])
    )
    assert any(
        avail > ev for avail, ev in zip(cgm["available_utc"], cgm["event_utc"])
    )
