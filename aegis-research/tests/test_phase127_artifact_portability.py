"""Phase 1.27 & 2X: Artifact portability and 12 mandatory failure-case tests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ml_research.phase119.run_phase119 import BOLUS_FEATURE_NAMES
from ml_research.phase121.shadow_archive import (
    SHADOW_ARCHIVE_SCHEMA_V2,
    export_shadow_archive,
    verify_shadow_archive,
)
from ml_research.phase126.portfolio_and_contract_audit import _parity
from ml_research.phase127.artifact_manager import (
    CRITICAL_FREEZE_MANIFEST_REL,
    EVAL_REGISTRY_REL,
    ArtifactManagerError,
    backup_workspace,
    list_snapshots,
    restore_snapshot,
    verify_repository,
)


def _init_git(repo_dir: Path, msg: str = "init") -> str:
    subprocess.run(
        ["git", "init"], cwd=repo_dir, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Tester"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    (repo_dir / "README.md").write_text(msg + "\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "README.md"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "commit", "-m", msg],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _make_synthetic_ws(base: Path) -> Path:
    ws = base / "ws"
    (ws / "aegis-research/models_local/phase19_baseline_epoch").mkdir(
        parents=True
    )
    (ws / "aegis-research/data_local/reports").mkdir(parents=True)
    (ws / "aegis-research/data_local/processed_v2").mkdir(parents=True)
    (
        ws / "aegis-research/models_local/phase19_baseline_epoch/w.txt"
    ).write_text("weights-v1", encoding="utf-8")
    (ws / CRITICAL_FREEZE_MANIFEST_REL).write_text(
        json.dumps({"freeze_receipt_sha256": "abc123"}), encoding="utf-8"
    )
    (ws / EVAL_REGISTRY_REL).write_text(
        json.dumps(
            {
                "previously_inspected_target_cells": {
                    "last_inspected_outcome_utc": 100
                }
            }
        ),
        encoding="utf-8",
    )
    _init_git(ws, "base")
    return ws


def _make_repo_and_pw(base: Path) -> tuple[Path, Path]:
    pw = base / "secret.restic-pass"
    pw.write_text("super-secret-test-pass-123\n", encoding="utf-8")
    repo = base / "restic_repo"
    return repo, pw


def test_failure_01_incorrect_password(tmp_path: Path) -> None:
    ws = _make_synthetic_ws(tmp_path)
    repo, pw = _make_repo_and_pw(tmp_path)
    backup_workspace(
        ws,
        str(repo),
        profile="frozen_portfolio",
        password_file=pw,
        init_repo=True,
        verify_freeze_before_backup=False,
    )
    bad_pw = tmp_path / "wrong.restic-pass"
    bad_pw.write_text("wrong-password-999\n", encoding="utf-8")
    with pytest.raises(ArtifactManagerError) as ei:
        list_snapshots(str(repo), password_file=bad_pw)
    assert ei.value.code == "INCORRECT_PASSWORD"
    assert "wrong-password-999" not in ei.value.message


def test_failure_02_missing_snapshot(tmp_path: Path) -> None:
    ws = _make_synthetic_ws(tmp_path)
    repo, pw = _make_repo_and_pw(tmp_path)
    backup_workspace(
        ws,
        str(repo),
        profile="frozen_portfolio",
        password_file=pw,
        init_repo=True,
        verify_freeze_before_backup=False,
    )
    dest = tmp_path / "dest"
    with pytest.raises(ArtifactManagerError) as ei:
        restore_snapshot(
            str(repo), dest, snapshot_id="deadbeef", password_file=pw
        )
    assert ei.value.code == "SNAPSHOT_NOT_FOUND"
    assert not dest.exists()


def test_failure_03_missing_required_artifact(tmp_path: Path) -> None:
    ws = tmp_path / "empty_ws"
    ws.mkdir()
    repo, pw = _make_repo_and_pw(tmp_path)
    with pytest.raises(ArtifactManagerError) as ei:
        backup_workspace(
            ws,
            str(repo),
            profile="frozen_portfolio",
            password_file=pw,
            init_repo=True,
            verify_freeze_before_backup=False,
        )
    assert ei.value.code == "NOTHING_TO_BACKUP"


def test_failure_04_corrupted_backup_content(tmp_path: Path) -> None:
    ws = _make_synthetic_ws(tmp_path)
    repo, pw = _make_repo_and_pw(tmp_path)
    backup_workspace(
        ws,
        str(repo),
        profile="frozen_portfolio",
        password_file=pw,
        init_repo=True,
        verify_freeze_before_backup=False,
    )
    packs = list((repo / "data").rglob("*"))
    pack_files = [p for p in packs if p.is_file()]
    assert pack_files, "Expected at least one encrypted pack file"
    data = bytearray(pack_files[0].read_bytes())
    data[-1] ^= 0xFF
    pack_files[0].write_bytes(bytes(data))
    with pytest.raises(ArtifactManagerError) as ei:
        verify_repository(str(repo), password_file=pw, read_data=True)
    assert ei.value.code == "RESTIC_COMMAND_FAILED"


def test_failure_05_interrupted_restoration(tmp_path: Path) -> None:
    ws = _make_synthetic_ws(tmp_path)
    repo, pw = _make_repo_and_pw(tmp_path)
    backup_workspace(
        ws,
        str(repo),
        profile="source_data",
        password_file=pw,
        init_repo=True,
        verify_freeze_before_backup=False,
    )
    dest = tmp_path / "dest_interrupt"
    dest.mkdir()
    (dest / "marker.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ArtifactManagerError) as ei:
        restore_snapshot(
            str(repo),
            dest,
            password_file=pw,
            simulate_stage_interrupt=True,
        )
    assert ei.value.code == "INTERRUPTED_RESTORATION"
    assert (dest / "marker.txt").read_text(encoding="utf-8") == "keep"
    assert not (dest / "aegis-research").exists()


def test_failure_06_incompatible_source_revision(tmp_path: Path) -> None:
    ws = _make_synthetic_ws(tmp_path)
    repo, pw = _make_repo_and_pw(tmp_path)
    backup_workspace(
        ws,
        str(repo),
        profile="source_data",
        password_file=pw,
        init_repo=True,
        verify_freeze_before_backup=False,
    )
    dest = tmp_path / "dest_rev"
    dest.mkdir()
    _init_git(dest, "different-revision")
    with pytest.raises(ArtifactManagerError) as ei:
        restore_snapshot(str(repo), dest, password_file=pw)
    assert ei.value.code == "INCOMPATIBLE_SOURCE_REVISION"


def test_failure_07_conflicting_destination_files(tmp_path: Path) -> None:
    ws = _make_synthetic_ws(tmp_path)
    repo, pw = _make_repo_and_pw(tmp_path)
    backup_workspace(
        ws,
        str(repo),
        profile="source_data",
        password_file=pw,
        init_repo=True,
        verify_freeze_before_backup=False,
    )
    dest = tmp_path / "dest_conflict"
    (dest / "aegis-research/models_local").mkdir(parents=True)
    with pytest.raises(ArtifactManagerError) as ei:
        restore_snapshot(str(repo), dest, password_file=pw)
    assert ei.value.code == "CONFLICTING_DESTINATION_FILES"


def test_failure_08_conflicting_evaluation_registry(tmp_path: Path) -> None:
    ws = _make_synthetic_ws(tmp_path)
    repo, pw = _make_repo_and_pw(tmp_path)
    backup_workspace(
        ws,
        str(repo),
        profile="source_data",
        password_file=pw,
        init_repo=True,
        verify_freeze_before_backup=False,
    )
    dest = tmp_path / "dest_reg"
    (dest / "aegis-research/data_local/reports").mkdir(parents=True)
    (dest / EVAL_REGISTRY_REL).write_text(
        json.dumps(
            {
                "previously_inspected_target_cells": {
                    "last_inspected_outcome_utc": 999
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ArtifactManagerError) as ei:
        restore_snapshot(
            str(repo),
            dest,
            password_file=pw,
            allow_existing_approved=True,
        )
    assert ei.value.code == "EVALUATION_REGISTRY_CONFLICT"
    kept = json.loads((dest / EVAL_REGISTRY_REL).read_text(encoding="utf-8"))
    assert (
        kept["previously_inspected_target_cells"]["last_inspected_outcome_utc"]
        == 999
    )


def test_failure_09_insufficient_disk_space(tmp_path: Path) -> None:
    ws = _make_synthetic_ws(tmp_path)
    repo, pw = _make_repo_and_pw(tmp_path)
    backup_workspace(
        ws,
        str(repo),
        profile="source_data",
        password_file=pw,
        init_repo=True,
        verify_freeze_before_backup=False,
    )
    dest = tmp_path / "dest_disk"
    with pytest.raises(ArtifactManagerError) as ei:
        restore_snapshot(
            str(repo),
            dest,
            password_file=pw,
            min_free_bytes_override=10**18,
        )
    assert ei.value.code == "INSUFFICIENT_DISK_SPACE"


def test_failure_10_unsafe_destination_path(tmp_path: Path) -> None:
    ws = _make_synthetic_ws(tmp_path)
    repo, pw = _make_repo_and_pw(tmp_path)
    backup_workspace(
        ws,
        str(repo),
        profile="source_data",
        password_file=pw,
        init_repo=True,
        verify_freeze_before_backup=False,
    )
    with pytest.raises(ArtifactManagerError) as ei1:
        restore_snapshot(str(repo), tmp_path / "a/../b", password_file=pw)
    assert ei1.value.code == "UNSAFE_DESTINATION_PATH"

    with pytest.raises(ArtifactManagerError) as ei2:
        restore_snapshot(str(repo), repo / "sub", password_file=pw)
    assert ei2.value.code == "UNSAFE_DESTINATION_OVERLAP"


def test_failure_11_incomplete_frozen_portfolio(tmp_path: Path) -> None:
    ws = _make_synthetic_ws(tmp_path)
    repo, pw = _make_repo_and_pw(tmp_path)
    (ws / CRITICAL_FREEZE_MANIFEST_REL).unlink()
    backup_workspace(
        ws,
        str(repo),
        profile="frozen_portfolio",
        password_file=pw,
        init_repo=True,
        verify_freeze_before_backup=False,
    )
    dest = tmp_path / "dest_incomplete"
    with pytest.raises(ArtifactManagerError) as ei:
        restore_snapshot(str(repo), dest, password_file=pw)
    assert ei.value.code == "INCOMPLETE_FROZEN_PORTFOLIO"


def test_failure_12_invalid_trusted_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _make_synthetic_ws(tmp_path)
    repo, pw = _make_repo_and_pw(tmp_path)
    backup_workspace(
        ws,
        str(repo),
        profile="frozen_portfolio",
        password_file=pw,
        init_repo=True,
        verify_freeze_before_backup=False,
    )
    monkeypatch.setattr(
        "ml_research.phase127.artifact_manager.verify_research_freeze",
        lambda *_a, **_kw: {
            "verified": True,
            "freeze_receipt_sha256": "1" * 64,
        },
    )
    dest = tmp_path / "dest_bad_receipt"
    with pytest.raises(ArtifactManagerError) as ei:
        restore_snapshot(
            str(repo), dest, password_file=pw, expected_receipt="0" * 64
        )
    assert ei.value.code == "INVALID_TRUSTED_RECEIPT"


def test_remote_blocked_and_quiescent_guard(tmp_path: Path) -> None:
    ws = _make_synthetic_ws(tmp_path)
    pw = tmp_path / "pw.restic-pass"
    pw.write_text("pw-123\n", encoding="utf-8")
    with pytest.raises(ArtifactManagerError) as ei:
        list_snapshots("s3:my-bucket/aegis", password_file=pw)
    assert ei.value.code == "REMOTE_DESTINATION_UNAUTHORIZED"

    (
        ws / "aegis-research/models_local/phase19_baseline_epoch/x.tmp"
    ).write_text("in-flight", encoding="utf-8")
    repo = tmp_path / "repo_q"
    with pytest.raises(ArtifactManagerError) as ei2:
        backup_workspace(
            ws,
            str(repo),
            profile="frozen_portfolio",
            password_file=pw,
            init_repo=True,
            verify_freeze_before_backup=False,
        )
    assert ei2.value.code == "WORKSPACE_NOT_QUIESCENT"


def test_phase126_bounded_audit_assertions(tmp_path: Path) -> None:
    nan_arr = np.full((4, 4), np.nan, dtype=np.float32)
    res_nan = _parity(nan_arr, nan_arr)
    assert res_nan["parity_ok"] is False
    assert res_nan["n_finite_both"] == 0

    assert len(BOLUS_FEATURE_NAMES) == 7

    r1 = {
        "record_id": "ordinary",
        "origin_utc": 1_800_000_000,
        "input_cutoff_utc": 1_800_000_000,
        "generated_utc": 1_800_000_001,
        "recorded_utc": 1_800_000_002,
        "model_identity": "synthetic_tree_lstm_ensemble_v1",
        "freeze_receipt_sha256": "p125",
        "feature_contract_id": "synthetic_60f_context288_v1",
        "calibration_identity": "synthetic_fixed_v1",
        "supported_horizons_min": [30, 60],
        "forecast_units": "mg/dL",
        "ml_forecasts": {"30m": 115.0, "60m": 120.0},
        "forecast_availability": {"30m": True, "60m": True},
        "uncertainty": {
            "30m": {"low": 100.0, "point": 115.0, "high": 130.0},
            "60m": {"low": 105.0, "point": 120.0, "high": 135.0},
        },
        "native_trio_scenarios": {
            s: {"available": False} for s in ("IOB", "COB", "UAM", "ZT")
        },
        "inference_perf_ms": 1.0,
        "evidence_classification": "synthetic_fixture",
    }
    r2 = dict(
        r1,
        ml_forecasts={"30m": 116.0, "60m": 120.0},
        uncertainty={
            "30m": {"low": 101.0, "point": 116.0, "high": 131.0},
            "60m": {"low": 105.0, "point": 120.0, "high": 135.0},
        },
    )
    export_shadow_archive(
        tmp_path / "a1",
        [r2],
        snapshot_id="s1",
        schema_version=SHADOW_ARCHIVE_SCHEMA_V2,
        compress=False,
    )
    assert len(verify_shadow_archive(tmp_path / "a1")) == 1
    with pytest.raises(ValueError):
        export_shadow_archive(
            tmp_path / "a2",
            [r1, r2],
            snapshot_id="s2",
            schema_version=SHADOW_ARCHIVE_SCHEMA_V2,
            compress=False,
        )
