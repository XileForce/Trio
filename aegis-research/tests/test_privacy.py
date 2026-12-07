"""Tests for Track 1.2A privacy protection and disclosure detection."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml_research.privacy import assert_private_output_path, scan_staged_or_file


def test_blocks_staged_health_export_and_datasets() -> None:
    """Detect accidentally staged health exports, Parquet, and CSV files."""
    assert scan_staged_or_file("aegis-research/data_local/export.xml")
    assert scan_staged_or_file("exports/apple_health_export.zip")
    assert scan_staged_or_file(
        "aegis-research/data_local/processed/cgm.parquet"
    )
    assert scan_staged_or_file("manual_context.csv")


def test_blocks_model_artifacts_and_serialized_formats() -> None:
    """Detect pkl, joblib, npy, sqlite, pt, and mlpackage artifacts."""
    for ext in (".pkl", ".joblib", ".npy", ".sqlite", ".pt", ".mlpackage"):
        v = scan_staged_or_file(f"artifacts/model{ext}")
        assert any("blocked_artifact_extension" in item for item in v)


def test_blocks_sensitive_markdown_and_personal_fixture_markers() -> None:
    """Detect raw HealthKit XML/timestamps and generic PHI markers."""
    tag = "HealthData"
    dob = "HKCharacteristicTypeIdentifier" + "DateOfBirth"
    sex = "HKCharacteristicTypeIdentifier" + "BiologicalSex"
    xml_leak = f'<{tag}><Me {dob}="1985-01-01"/></{tag}>'
    assert scan_staged_or_file("tests/bad_fixture.py", content=xml_leak)

    ts_leak = (
        "Sample observed at " + "2026-05-10" + " 14:37:22" + " -0700 in log."
    )
    assert scan_staged_or_file("aegis-research/docs/leak.md", content=ts_leak)

    sex_leak = f"Header contains {sex} attribute."
    assert scan_staged_or_file("aegis-research/docs/leak2.md", content=sex_leak)

    assert scan_staged_or_file("aegis-research/docs/02_BENCHMARK_PRIVATE.md")


def test_enforces_private_output_path_guard(tmp_path: Path) -> None:
    """Personal reports outside data_local/ or models_local/ must raise."""
    with pytest.raises(PermissionError):
        assert_private_output_path(
            Path("aegis-research/docs/02_PHASE1_2_BENCHMARK.md")
        )

    ok_local = assert_private_output_path(
        Path(
            "aegis-research/data_local/reports/02_PHASE1_2_BENCHMARK_PRIVATE.md"
        )
    )
    assert "data_local" in str(ok_local)

    ok_tmp = assert_private_output_path(tmp_path / "report.md")
    assert ok_tmp.name == "report.md"

    # Path traversal out of data_local/ must be blocked
    with pytest.raises(PermissionError):
        assert_private_output_path(Path("data_local/../docs/leak.md"))

    # Symlink escape test (if OS permits symlinks)
    esc_target = tmp_path.parent / "escaped.txt"
    link_path = tmp_path / "link_out.txt"
    try:
        link_path.symlink_to(esc_target)
    except OSError:
        link_path = None
    if link_path is not None:
        with pytest.raises(PermissionError):
            assert_private_output_path(link_path)

    # Alternate blocked extensions (.safetensors, .bundle.json)
    assert scan_staged_or_file("models/weights.safetensors")
    assert scan_staged_or_file("aegis-research/docs/model.bundle.json")


def test_public_synthetic_docs_pass_cleanly() -> None:
    """Sanitized synthetic methodology docs must have zero violations."""
    safe_md = (
        "# Public Summary\n\n"
        "Synthetic 21-day fixture evaluation with 30.0h purge gaps.\n"
    )
    v = scan_staged_or_file(
        "aegis-research/docs/02_PHASE1_2_PUBLIC_SUMMARY.md", content=safe_md
    )
    assert v == []
