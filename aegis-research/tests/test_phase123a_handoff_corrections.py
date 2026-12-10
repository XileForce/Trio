"""Tests for Phase 1.23A Apple handoff, cached eval, and eligibility fixes."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ml_research.phase120.freeze_and_registry import verify_research_freeze
from ml_research.phase120 import new_export_eval
from ml_research.phase120.new_export_eval import (
    _save_pred,
    _sha256_array,
    run_new_export_evaluation,
)
from ml_research.phase121.shadow_archive import (
    SHADOW_ARCHIVE_SCHEMA_V2,
    export_shadow_archive,
    reconcile_archive_with_outcomes,
)


def _v2_record(rid: str = "r1", *, avail_60: bool = True) -> dict:
    origin_utc = 1_800_000_000
    return {
        "record_id": rid,
        "origin_utc": origin_utc,
        "input_cutoff_utc": origin_utc,
        "generated_utc": origin_utc + 1,
        "recorded_utc": origin_utc + 2,
        "model_identity": "synthetic_short_horizon_v1",
        "freeze_receipt_sha256": "abc",
        "feature_contract_id": "synthetic_60f_context288_contract_v1",
        "calibration_identity": "synthetic_quantile_weighted_v1",
        "supported_horizons_min": [30, 60],
        "forecast_units": "mg/dL",
        "ml_forecasts": {"30m": 120.0, "60m": 125.0 if avail_60 else None},
        "forecast_availability": {"30m": True, "60m": avail_60},
        "uncertainty": (
            {
                "30m": {"low": 105.0, "point": 120.0, "high": 135.0},
                "60m": {"low": 108.0, "point": 125.0, "high": 142.0},
            }
            if avail_60
            else {"30m": {"low": 105.0, "point": 120.0, "high": 135.0}}
        ),
        "native_trio_scenarios": {
            s: {"available": False} for s in ("IOB", "COB", "UAM", "ZT")
        },
        "inference_perf_ms": 0.5,
        "evidence_classification": "synthetic_fixture",
    }


def test_cached_eval_rejects_missing_origins_bg_and_tampered_intervals(
    tmp_path: Path,
) -> None:
    aegis_root = Path(__file__).resolve().parents[1]
    freeze_p = (
        aegis_root
        / "data_local/reports/phase120_research_freeze_manifest_private.json"
    )
    if not freeze_p.is_file():
        pytest.skip("Workspace frozen models not present")

    f_ver = verify_research_freeze(aegis_root)
    f_sha = f_ver["freeze_receipt_sha256"]
    proto_id = f_ver["evaluation_protocol_id"]

    out = tmp_path / "cached_strict"
    origins = np.array([1_800_000_000, 1_800_000_300], dtype=np.int64)
    t48 = np.full((2, 48), 130.0, dtype=np.float32)
    bg_now = np.full(2, 120.0, dtype=np.float64)
    p48 = np.full((2, 48), 120.0, dtype=np.float32)
    _save_pred(
        out / "predictions",
        "calibrated_ensemble",
        "new_export",
        "all_48",
        p48,
        origins,
        f_sha,
    )
    (out / "new_export_eval_report.json").write_text(
        json.dumps(
            {
                "freeze_receipt_sha256": f_sha,
                "new_origins_sha256": _sha256_array(origins),
            }
        ),
        encoding="utf-8",
    )

    # 1. Missing targets_48_manifest.json must raise FileNotFoundError
    np.savez(out / "targets_48.npz", targets_48=t48)
    with pytest.raises(FileNotFoundError, match="targets_48_manifest.json"):
        run_new_export_evaluation(
            aegis_root,
            mode="evaluate-cached",
            out_dir=out,
            persist_registry=False,
        )

    # 2. Missing origins / bg_now arrays in targets_48.npz must raise ValueError
    iv_lo = p48 - 10.0
    iv_hi = p48 + 10.0
    np.savez(
        out / "predictions/calibrated_ensemble/new_export/intervals_48.npz",
        low=iv_lo,
        high=iv_hi,
    )
    tman_p = out / "targets_48_manifest.json"
    tman = {
        "targets_sha256": _sha256_array(t48),
        "origins_sha256": _sha256_array(origins),
        "bg_now_sha256": _sha256_array(bg_now),
        "intervals_48_sha256": _sha256_array(np.stack([iv_lo, iv_hi], axis=-1)),
        "freeze_receipt_sha256": f_sha,
        "evaluation_protocol_id": proto_id,
        "evidence_classification": "synthetic_fixture",
    }
    tman_p.write_text(json.dumps(tman), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required array: origins"):
        run_new_export_evaluation(
            aegis_root,
            mode="evaluate-cached",
            out_dir=out,
            persist_registry=False,
        )

    # 3. Tampered intervals_48.npz must raise ValueError
    np.savez(
        out / "targets_48.npz", targets_48=t48, origins=origins, bg_now=bg_now
    )
    np.savez(
        out / "predictions/calibrated_ensemble/new_export/intervals_48.npz",
        low=iv_lo - 5.0,
        high=iv_hi,
    )
    with pytest.raises(ValueError, match="intervals_48.npz checksum mismatch"):
        run_new_export_evaluation(
            aegis_root,
            mode="evaluate-cached",
            out_dir=out,
            persist_registry=False,
        )


def test_archive_outcome_availability_and_forecast_eligibility(
    tmp_path: Path,
) -> None:
    arch = tmp_path / "arch"
    rec = _v2_record("r_avail", avail_60=False)
    export_shadow_archive(
        arch,
        [rec],
        snapshot_id="s1",
        schema_version=SHADOW_ARCHIVE_SCHEMA_V2,
        compress=False,
    )

    # 1. available_utc < event_utc must be rejected
    bad_cgm = {
        "event_utc": [1_800_000_000 + 1800],
        "available_utc": [1_800_000_000 + 1700],
        "glucose_mgdl": [120.0],
    }
    with pytest.raises(ValueError, match="available_utc < event_utc"):
        reconcile_archive_with_outcomes(arch, bad_cgm, horizon_min=30)

    # 2. Missing available_utc must not silently fabricate availability time
    no_av_cgm = {
        "event_utc": [1_800_000_000 + 1800, 1_800_000_000 + 3600],
        "glucose_mgdl": [120.0, 125.0],
    }
    res_no_av = reconcile_archive_with_outcomes(arch, no_av_cgm, horizon_min=30)
    assert (
        res_no_av["availability_provenance"] == "unverified_availability_absent"
    )
    assert (
        res_no_av["outcomes"][0]["horizons"]["30m"]["matched_available_utc"]
        is None
    )
    # Unavailable 60m forecast must NOT be counted as scored_prediction
    assert res_no_av["n_matured_outcomes"] == 1
    assert res_no_av["n_scored_predictions"] == 1
    assert (
        res_no_av["outcomes"][0]["horizons"]["60m"]["outcome_status"]
        == "mature"
    )
    assert (
        res_no_av["outcomes"][0]["horizons"]["60m"]["forecast_available"]
        is False
    )
    assert (
        res_no_av["outcomes"][0]["horizons"]["60m"]["scored_prediction"]
        is False
    )


def test_validate_macos_native_script_syntax_and_fail_closed() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    sh_path = repo_root / "aegis-observational/scripts/validate_macos_native.sh"
    text = sh_path.read_text(encoding="utf-8")
    assert "name=iPhone 16" not in text
    assert "complete_validation_disposition" in text
    assert "APPLE_NATIVE_VALIDATION_BLOCKED_BY_HOST" in text

    if os.name == "nt" and shutil.which("wsl"):
        wsl_sh = f"/mnt/{sh_path.drive[0].lower()}{sh_path.as_posix()[2:]}"
        command = [
            "wsl",
            "-e",
            "bash",
            "-lc",
            f"tr -d '\\r' < '{wsl_sh}' | bash -n",
        ]
    elif os.name != "nt" and shutil.which("bash"):
        command = ["bash", "-n", str(sh_path)]
    else:
        pytest.skip("Bash is unavailable")
    syn = subprocess.run(command, capture_output=True, text=True, check=False)
    assert syn.returncode == 0, syn.stderr


@pytest.mark.skipif(os.name == "nt", reason="Requires a POSIX shell")
def test_native_handoff_continues_after_first_failure(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for cmd, body in {
        "uname": "echo Darwin",
        "swift": (
            'case "$*" in *aegis-telemetry*) echo telemetry-ran;; '
            '*AegisSyntheticHarness*) echo harness-ran;; *) echo observational-failed; exit 42;; esac'
        ),
        "xcodebuild": "echo no-simulator-sdk",
        "xcrun": "exit 127",
        "validation-python": (
            'case "$1" in *validate_coreml_lstm.py) echo coreml-ran; exit 43;; esac\n'
            f'exec {shlex.quote(sys.executable)} "$@"'
        ),
    }.items():
        stub = bin_dir / cmd
        stub.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        stub.chmod(0o755)
    base = tmp_path / "report directory"
    base.mkdir()
    sentinel = base / "user-data.txt"
    sentinel.write_text("keep me", encoding="utf-8")
    previous = base / "native_validation.json"
    previous.write_text("old report", encoding="utf-8")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
           "AEGIS_VALIDATION_DIR": str(base), "AEGIS_PYTHON": str(bin_dir / "validation-python")}
    run = subprocess.run(
        ["bash", str(root / "aegis-observational/scripts/validate_macos_native.sh")],
        env=env, capture_output=True, text=True, check=False,
    )
    assert run.returncode != 0
    report_path, = base.glob("run.*/native_validation.json")
    report = json.loads(report_path.read_text())
    steps = report["steps"]
    assert steps["obs-swift-test"]["exit"] == 42
    assert steps["tel-swift-test"]["exit"] == steps["synth-harness"]["exit"] == 0
    assert (report_path.parent / steps["tel-swift-test"]["log"]).read_text().strip() == "telemetry-ran"
    assert "archive" in steps and "coreml" in steps and "simulator-sdks" in steps
    assert steps["coreml"]["exit"] == 43
    assert report["validation_run_id"] == report_path.parent.name
    assert len(report["source_revision"]) == 40
    assert sentinel.read_text() == "keep me" and previous.read_text() == "old report"


def test_cached_complete_requires_embedded_origins_checked_uncertainty_and_identity(tmp_path, monkeypatch):
    receipt, proto = "a" * 64, "synthetic-test-protocol"
    model_sha = "b" * 64
    horizons = ("30m", "60m", "120m", "240m")
    hashes = {
        **{f"data_local/models/phase119_arm_b_v1/{h}/model.txt": model_sha for h in horizons},
        **{f"models_local/frozen_phase1_3/C1_NEAR_RT_{h}_LightGBM.bundle.json": model_sha for h in horizons[:2]},
    }
    monkeypatch.setattr(new_export_eval, "verify_research_freeze", lambda _: {
        "freeze_receipt_sha256": receipt, "evaluation_protocol_id": proto, "verified_hashes": hashes,
    })
    origins = np.array([1_800_000_000, 1_800_000_300], dtype=np.int64)
    t48 = np.full((2, 48), 130.0, dtype=np.float32)
    bg = np.full(2, 120.0, dtype=np.float32)
    preds = tmp_path / "predictions"
    entries = [
        *((c, "all_48", t48, receipt) for c in (
            "broad_lgbm", "recent_lgbm", "parent_lgbm", "contextual_lstm", "raw_ensemble", "calibrated_ensemble")),
        *(("Arm_B_direct", h, bg, model_sha) for h in horizons),
        *(("dedicated_short_lgbm", h, bg, model_sha) for h in horizons[:2]),
    ]
    for identity, horizon, data, sha in entries:
        _save_pred(preds, identity, "new_export", horizon, data, origins, sha, embed_origins=True)
    lo, hi, width = t48 - 10, t48 + 10, np.full_like(t48, 10)
    np.savez(preds / "calibrated_ensemble/new_export/intervals_48.npz", low=lo, high=hi)
    np.savez(preds / "Method_C_uncertainty_48.npz", low=lo, high=hi, half_width=width, err_hat=width)
    np.savez(tmp_path / "targets_48.npz", targets_48=t48, origins=origins, bg_now=bg)
    prior = {"freeze_receipt_sha256": receipt, "new_origins_sha256": _sha256_array(origins)}
    (tmp_path / "new_export_eval_report.json").write_text(json.dumps(prior))
    manifest_path = tmp_path / "targets_48_manifest.json"
    manifest = {
        "freeze_receipt_sha256": receipt, "evaluation_protocol_id": proto,
        "evidence_classification": "synthetic_fixture", "origins_sha256": _sha256_array(origins),
        "targets_sha256": _sha256_array(t48), "bg_now_sha256": _sha256_array(bg),
        "intervals_48_sha256": _sha256_array(np.stack([lo, hi], axis=-1)),
        "method_c_sha256": _sha256_array(np.stack([lo, hi, width, width], axis=-1)),
    }

    def evaluate():
        manifest_path.write_text(json.dumps(manifest))
        return run_new_export_evaluation(tmp_path, mode="evaluate-cached", out_dir=tmp_path)

    assert evaluate()["bundle_completeness"] == "COMPLETE_VERIFIED_BUNDLE"
    p = preds / "broad_lgbm/new_export/all_48.npz"
    np.savez(p, pred=t48)
    manifest.pop("method_c_sha256")
    legacy = evaluate()
    assert legacy["bundle_completeness"] == "PARTIAL_LEGACY_EVIDENCE"
    assert legacy["provenance_limited_cached_artifacts"] == ["broad_lgbm", "Method_C_uncertainty_48.npz"]
    np.savez(p, pred=t48, origins=origins[::-1])
    with pytest.raises(ValueError, match="embedded origins mismatch"):
        evaluate()
    _save_pred(preds, "broad_lgbm", "new_export", "all_48", t48, origins, model_sha, embed_origins=True)
    with pytest.raises(ValueError, match="model_sha256 mismatch"):
        evaluate()
