"""End-to-end synthetic Phase 1.2 validation test."""

from __future__ import annotations

from pathlib import Path

from ml_research.config import Phase1Config
from ml_research.ingest import ingest_export
from ml_research.phase12 import run_phase12
from ml_research.synthetic import generate_synthetic_export_xml


def test_phase12_end_to_end_synthetic(tmp_path: Path) -> None:
    """Run full Phase 1.2 pipeline on synthetic 21-day Apple Health export."""
    xml_path = tmp_path / "export.xml"
    manual_csv = tmp_path / "manual_context.csv"
    proc_dir = tmp_path / "processed"
    models_dir = tmp_path / "models_local"
    report_md = tmp_path / "02_PHASE1_2_SYNTHETIC.md"

    generate_synthetic_export_xml(
        xml_path, days=21, seed=42, manual_csv_path=manual_csv
    )
    cfg = Phase1Config()
    ingest_export(xml_path, proc_dir, cfg, manual_csv_path=manual_csv)
    res = run_phase12(
        proc_dir,
        models_dir,
        report_md,
        cfg,
        allow_public_synthetic=True,
        run_full_sensitivity=False,
    )
    assert res["gate_1a"] == "UNVERIFIED"
    assert res["gate_1c"] == "PROSPECTIVE_VALIDATION_PENDING"
    assert report_md.exists()
    text = report_md.read_text(encoding="utf-8")
    assert "ORACLE_AVAILABILITY_RESEARCH_ONLY" in text
    assert "CONSERVATIVE_HISTORICAL_HEALTHKIT" in text
    assert "SIMULATED_LATENCY_SENSITIVITY" in text
