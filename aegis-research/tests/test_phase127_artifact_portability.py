"""Phase 1.27 & 2X: Artifact portability and 12 mandatory failure-case tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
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
    BACKUP_CONFIG_SCHEMA,
    CRITICAL_FREEZE_MANIFEST_REL,
    EVAL_REGISTRY_REL,
    ArtifactManagerError,
    backup_workspace,
    collect_inventory,
    list_snapshots,
    load_local_config,
    restore_snapshot,
    verify_repository,
)
from ml_research.phase127.artifact_manager import (
    main as cli_main,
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
    dirs = (
        "aegis-research/models_local/phase19_baseline_epoch",
        "aegis-research/models_local/frozen_phase1_3",
        "aegis-research/data_local/freeze/phase15_epoch",
        "aegis-research/data_local/models/phase119_arm_b_v1",
        "aegis-research/data_local/models/phase119_arm_c_v1",
        "aegis-research/data_local/models/phase119_arm_n_v1",
        "aegis-research/data_local/models/reliability_method_c_v2",
        "aegis-research/data_local/processed_v2",
        "aegis-research/data_local/phase114_real_eval",
        "aegis-research/data_local/phase119_predictions",
        "aegis-research/data_local/cache/phase19_wave2",
        "aegis-research/data_local/reports",
    )
    for d in dirs:
        (ws / d).mkdir(parents=True, exist_ok=True)
        (ws / d / "part.txt").write_text(f"data:{d}", encoding="utf-8")
    (
        ws
        / "aegis-research/data_local/cache/phase19_wave2/circadian_baseline.npz"
    ).write_text("npz", encoding="utf-8")
    (
        ws
        / "aegis-research/data_local/cache/phase19_wave2/selected_contract.json"
    ).write_text("{}", encoding="utf-8")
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
    assert ei.value.code == "MISSING_REQUIRED_ARTIFACT"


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
    pack_files[0].chmod(pack_files[0].stat().st_mode | 0o200)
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
            profile="source_data",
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
        restore_snapshot(
            str(repo), dest, profile="source_data", password_file=pw
        )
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
        restore_snapshot(
            str(repo), dest, profile="source_data", password_file=pw
        )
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
            profile="source_data",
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
            profile="source_data",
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
        restore_snapshot(
            str(repo),
            tmp_path / "a/../b",
            profile="source_data",
            password_file=pw,
        )
    assert ei1.value.code == "UNSAFE_DESTINATION_PATH"

    with pytest.raises(ArtifactManagerError) as ei2:
        restore_snapshot(
            str(repo), repo / "sub", profile="source_data", password_file=pw
        )
    assert ei2.value.code == "UNSAFE_DESTINATION_OVERLAP"


def test_failure_11_incomplete_frozen_portfolio(tmp_path: Path) -> None:
    ws = _make_synthetic_ws(tmp_path)
    repo, pw = _make_repo_and_pw(tmp_path)
    (ws / CRITICAL_FREEZE_MANIFEST_REL).unlink()
    with pytest.raises(ArtifactManagerError) as ei:
        backup_workspace(
            ws,
            str(repo),
            profile="frozen_portfolio",
            password_file=pw,
            init_repo=True,
            verify_freeze_before_backup=False,
        )
    assert ei.value.code == "MISSING_REQUIRED_ARTIFACT"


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
            str(repo),
            dest,
            profile="frozen_portfolio",
            password_file=pw,
            expected_receipt="0" * 64,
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


def test_phase127a_01_02_03_consistency_and_rejected_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _make_synthetic_ws(tmp_path)
    repo, pw = _make_repo_and_pw(tmp_path)
    monkeypatch.setattr(
        "ml_research.phase127.artifact_manager.verify_research_freeze",
        lambda *_a, **_kw: {
            "verified": True,
            "freeze_receipt_sha256": "abc123",
        },
    )
    ok_bk = backup_workspace(
        ws,
        str(repo),
        profile="frozen_portfolio",
        password_file=pw,
        init_repo=True,
    )
    assert ok_bk["acceptance_status"] == "accepted"

    # Mutate a non-manifest artifact during backup -> must reject & preserve
    noncrit = ws / "aegis-research/models_local/phase19_baseline_epoch/part.txt"
    with pytest.raises(ArtifactManagerError) as ei:
        backup_workspace(
            ws,
            str(repo),
            profile="frozen_portfolio",
            password_file=pw,
            post_backup_hook=lambda: noncrit.write_text(
                "mutated-during-backup", encoding="utf-8"
            ),
        )
    assert ei.value.code == "BACKUP_CONSISTENCY_FAILED"

    # File added during backup -> also rejected
    added = ws / "aegis-research/models_local/phase19_baseline_epoch/new.txt"
    with pytest.raises(ArtifactManagerError) as ei_add:
        backup_workspace(
            ws,
            str(repo),
            profile="frozen_portfolio",
            password_file=pw,
            post_backup_hook=lambda: added.write_text(
                "added", encoding="utf-8"
            ),
        )
    assert ei_add.value.code == "BACKUP_CONSISTENCY_FAILED"

    snaps = list_snapshots(str(repo), password_file=pw)
    rejected = [s for s in snaps if s["status"] == "rejected"]
    assert len(rejected) == 2

    # Explicit restore of rejected snapshot fails closed
    with pytest.raises(ArtifactManagerError) as ei_rej:
        restore_snapshot(
            str(repo),
            tmp_path / "dest_rej",
            snapshot_id=rejected[0]["id"],
            password_file=pw,
            expected_receipt="abc123",
        )
    assert ei_rej.value.code == "SNAPSHOT_NOT_ACCEPTED"

    # Restore latest --profile frozen_portfolio still selects accepted snapshot
    dest_ok = tmp_path / "dest_ok"
    res = restore_snapshot(
        str(repo),
        dest_ok,
        snapshot_id="latest",
        profile="frozen_portfolio",
        password_file=pw,
        expected_receipt="abc123",
    )
    assert res["snapshot_id"] == ok_bk["snapshot_id"]
    assert res["post_publication_verified"] is True


def test_phase127a_04_05_mixed_profiles_and_unknown_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _make_synthetic_ws(tmp_path)
    repo, pw = _make_repo_and_pw(tmp_path)
    monkeypatch.setattr(
        "ml_research.phase127.artifact_manager.verify_research_freeze",
        lambda *_a, **_kw: {
            "verified": True,
            "freeze_receipt_sha256": "abc123",
        },
    )
    bk_frozen = backup_workspace(
        ws,
        str(repo),
        profile="frozen_portfolio",
        password_file=pw,
        init_repo=True,
    )
    bk_src = backup_workspace(
        ws,
        str(repo),
        profile="source_data",
        password_file=pw,
    )
    assert bk_src["profile"] == "source_data"

    # Ambiguous latest without profile must fail
    with pytest.raises(ArtifactManagerError) as ei_amb:
        restore_snapshot(
            str(repo),
            tmp_path / "dest_amb",
            snapshot_id="latest",
            password_file=pw,
        )
    assert ei_amb.value.code == "AMBIGUOUS_LATEST_PROFILE"

    # Unknown profile rejected
    with pytest.raises(ArtifactManagerError) as ei_unk:
        restore_snapshot(
            str(repo),
            tmp_path / "dest_unk",
            snapshot_id="latest",
            profile="nonexistent_profile",
            password_file=pw,
        )
    assert ei_unk.value.code == "UNKNOWN_PROFILE"

    # Deterministic selection picks frozen_portfolio, not newer source_data
    dest_f = tmp_path / "dest_frozen"
    res = restore_snapshot(
        str(repo),
        dest_f,
        snapshot_id="latest",
        profile="frozen_portfolio",
        password_file=pw,
        expected_receipt="abc123",
    )
    assert res["snapshot_id"] == bk_frozen["snapshot_id"]
    assert res["profile"] == "frozen_portfolio"


def test_phase127a_06_07_interrupted_publication_rolls_back(
    tmp_path: Path,
) -> None:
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
    dest = tmp_path / "dest_pub_int"
    dest.mkdir()
    (dest / "existing_keep.txt").write_text("preserve-me", encoding="utf-8")
    with pytest.raises(ArtifactManagerError) as ei:
        restore_snapshot(
            str(repo),
            dest,
            snapshot_id="latest",
            profile="source_data",
            password_file=pw,
            simulate_publish_interrupt_after=1,
        )
    assert ei.value.code == "PUBLICATION_INTERRUPTED_ROLLED_BACK"
    assert (dest / "existing_keep.txt").read_text(
        encoding="utf-8"
    ) == "preserve-me"
    assert not (dest / "aegis-research").exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows junction test")
def test_phase127a_08_unsafe_windows_junction_rejected(tmp_path: Path) -> None:
    ws = _make_synthetic_ws(tmp_path)
    repo, pw = _make_repo_and_pw(tmp_path)
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    (outside / "secret.txt").write_text("x", encoding="utf-8")
    junc = ws / "aegis-research/data_local/processed_v2/escape_junc"
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(junc), str(outside)],
        check=True,
        capture_output=True,
    )
    try:
        with pytest.raises(ArtifactManagerError) as ei:
            backup_workspace(
                ws,
                str(repo),
                profile="source_data",
                password_file=pw,
                init_repo=True,
                verify_freeze_before_backup=False,
            )
        assert ei.value.code == "UNSAFE_FILESYSTEM_LINK"
    finally:
        if junc.exists():
            os.rmdir(junc)


def test_phase127a_09_disk_space_both_staging_and_publication(
    tmp_path: Path,
) -> None:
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
    with pytest.raises(ArtifactManagerError) as ei:
        restore_snapshot(
            str(repo),
            tmp_path / "dest_space",
            snapshot_id="latest",
            profile="source_data",
            password_file=pw,
            min_free_bytes_override=10**18,
        )
    assert ei.value.code == "INSUFFICIENT_DISK_SPACE"


def test_phase127a_10_config_loading_precedence_and_validation(
    tmp_path: Path,
) -> None:
    ws = _make_synthetic_ws(tmp_path)
    repo, pw = _make_repo_and_pw(tmp_path)

    # Unresolved placeholder rejected
    bad_ph = tmp_path / "bad_placeholder.json"
    bad_ph.write_text(
        json.dumps(
            {
                "schema_version": BACKUP_CONFIG_SCHEMA,
                "repository_path": "<LOCAL_BACKUP_REPO_PATH>",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ArtifactManagerError) as ei1:
        load_local_config(bad_ph, ws)
    assert ei1.value.code == "CONFIG_UNRESOLVED_PLACEHOLDER"

    # Password in config forbidden
    bad_pw = tmp_path / "bad_pw.json"
    bad_pw.write_text(
        json.dumps(
            {
                "schema_version": BACKUP_CONFIG_SCHEMA,
                "repository_path": str(repo),
                "password": "plaintext-password",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ArtifactManagerError) as ei2:
        load_local_config(bad_pw, ws)
    assert ei2.value.code == "PASSWORD_IN_CONFIG_FORBIDDEN"

    # Remote destination in config still requires CLI --authorize-remote
    rem_cfg = tmp_path / "remote.json"
    rem_cfg.write_text(
        json.dumps(
            {
                "schema_version": BACKUP_CONFIG_SCHEMA,
                "repository_path": "s3:bucket/aegis",
                "password_file": str(pw),
                "authorize_remote": True,
            }
        ),
        encoding="utf-8",
    )
    rc = cli_main(["--workspace", str(ws), "--config", str(rem_cfg), "list"])
    assert rc == 3

    # Valid local config + CLI precedence: CLI --profile overrides config
    cfg = tmp_path / "valid.local.json"
    cfg.write_text(
        json.dumps(
            {
                "schema_version": BACKUP_CONFIG_SCHEMA,
                "default_profile": "frozen_portfolio",
                "repository_path": str(repo),
                "password_file": str(pw),
            }
        ),
        encoding="utf-8",
    )
    rc_ok = cli_main(
        [
            "--workspace",
            str(ws),
            "--config",
            str(cfg),
            "backup",
            "--profile",
            "source_data",
            "--init",
        ]
    )
    assert rc_ok == 0
    snaps = list_snapshots(str(repo), password_file=pw)
    assert snaps[-1]["profile"] == "source_data"


def test_phase127a_12_13_inventory_dedup_and_credential_exclusion(
    tmp_path: Path,
) -> None:
    ws = _make_synthetic_ws(tmp_path)
    inv = collect_inventory(ws)
    # BOUND_CACHE_FILES and processed_v2 overlap paths must not double-count
    fp = inv["profiles"]["frozen_portfolio"]
    assert fp["deduplicated"] is True
    assert fp["missing_required_paths"] == []
    assert fp["file_count"] == 14

    # Credential file inside backup scope must be rejected
    (ws / "aegis-research/data_local/processed_v2/leak.restic-pass").write_text(
        "secret", encoding="utf-8"
    )
    repo, pw = _make_repo_and_pw(tmp_path)
    with pytest.raises(ArtifactManagerError) as ei:
        backup_workspace(
            ws,
            str(repo),
            profile="source_data",
            password_file=pw,
            init_repo=True,
            verify_freeze_before_backup=False,
        )
    assert ei.value.code == "CREDENTIAL_FILE_IN_BACKUP_SCOPE"
