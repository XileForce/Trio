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


def test_private_containment_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ml_research import privacy

    # Nonexistent nested output dir under tmp_path resolves to exact Path
    nested = tmp_path / "nonexistent" / "sub" / "report.md"
    resolved = assert_private_output_path(nested)
    assert resolved == nested.resolve(strict=False)

    # Ambiguous relative path from another working directory must be rejected
    outside_cwd = tmp_path / "other_cwd"
    outside_cwd.mkdir()
    monkeypatch.chdir(privacy._AEGIS_ROOT.parent)
    with pytest.raises(PermissionError):
        assert_private_output_path(Path("data_local/leak.md"))
    monkeypatch.undo()

    # Symlink loop must fail closed with PermissionError
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    with pytest.raises(PermissionError):
        assert_private_output_path(loop_a / "file.txt")

    # Broken symlink must fail closed
    broken = tmp_path / "broken_link"
    broken.symlink_to(tmp_path / "does_not_exist_target")
    with pytest.raises(PermissionError):
        assert_private_output_path(broken)

    # Nested symlink inside directory
    sub = tmp_path / "sub"
    sub.mkdir()
    nested_link = sub / "inner_link"
    nested_link.symlink_to(outside_cwd)
    with pytest.raises(PermissionError):
        assert_private_output_path(nested_link / "deep" / "out.txt")

    # Symlinked private root directory must be rejected
    fake_root = tmp_path / "fake_aegis"
    fake_root.mkdir()
    fake_outside = tmp_path / "fake_outside"
    fake_outside.mkdir()
    (fake_root / "data_local").symlink_to(fake_outside)
    monkeypatch.setattr(privacy, "_AEGIS_ROOT", fake_root)
    with pytest.raises(PermissionError):
        assert_private_output_path(fake_root / "data_local" / "report.md")
    monkeypatch.undo()

    # macOS /var alias to /private/var inside temp dir remains allowed for
    # non-symlink leaf under tmp_path
    var_tmp = Path("/var/tmp")
    if var_tmp.is_symlink() and Path(str(tmp_path)).exists():
        # System /var -> /private/var must not break valid tmp_path writes
        assert assert_private_output_path(tmp_path / "ok.txt").is_absolute()

    # safe_open_private_output writes to exact validated target and blocks
    # symlink destination replacement via O_NOFOLLOW
    valid_target = tmp_path / "safe_out.txt"
    with privacy.safe_open_private_output(valid_target, mode="w") as f:
        f.write("ok")
    assert valid_target.read_text(encoding="utf-8") == "ok"

    replaced = tmp_path / "replaced.txt"
    replaced.symlink_to(tmp_path / "other.txt")
    with pytest.raises(PermissionError):
        privacy.safe_open_private_output(replaced, mode="w")

    # Append mode must not truncate existing content
    with privacy.safe_open_private_output(valid_target, mode="a") as f:
        f.write("_appended")
    assert valid_target.read_text(encoding="utf-8") == "ok_appended"

    # Exclusive creation mode must fail if file exists
    with pytest.raises(FileExistsError):
        privacy.safe_open_private_output(valid_target, mode="x")

    # Unsupported mode must raise ValueError
    with pytest.raises(ValueError):
        privacy.safe_open_private_output(valid_target, mode="r+")
