"""End-to-end synthetic Phase 1 pipeline gate test."""

from __future__ import annotations

from pathlib import Path

from ml_research.cli import run_benchmark
from ml_research.config import AbstentionConfig, Phase1Config, SplitConfig
from ml_research.ingest import ingest_export
from ml_research.manifest import validate_model_manifest
from ml_research.synthetic import generate_synthetic_export_xml


def test_end_to_end_synthetic_pipeline_and_manifests(tmp_path: Path) -> None:
    """Validate synthetic XML -> Parquet -> ML benchmark -> Manifests."""
    xml_path = tmp_path / "export.xml"
    manual_csv = tmp_path / "manual_context.csv"
    proc_dir = tmp_path / "processed"
    models_dir = tmp_path / "models_local"
    report_md = tmp_path / "01_BASELINE_AND_ML_BENCHMARK.md"

    generate_synthetic_export_xml(
        xml_path, days=21, seed=42, manual_csv_path=manual_csv
    )

    cfg = Phase1Config(
        splits=SplitConfig(
            purge_gap_hours=30.0, train_frac=0.60, cal_frac=0.20
        ),
        abstention=AbstentionConfig(),
    )
    ingest_export(xml_path, proc_dir, cfg, manual_csv_path=manual_csv)
    res = run_benchmark(proc_dir, models_dir, report_md, cfg)

    assert res["cohort1"]["status"] == "OK"
    assert res["cohort2"]["status"] == "OK"
    assert report_md.exists()
    text = report_md.read_text(encoding="utf-8")
    assert "Cohort 1" in text and "Cohort 2" in text
    assert "CausalTCN_GPU" in text

    # Verify SHA-256 manifests and prohibited_for_treatment == True
    manifests = list(models_dir.glob("*.manifest.json"))
    assert len(manifests) >= 2
    for m_path in manifests:
        art_name = m_path.name.replace(".manifest.json", ".pkl")
        assert validate_model_manifest(m_path, models_dir / art_name)
