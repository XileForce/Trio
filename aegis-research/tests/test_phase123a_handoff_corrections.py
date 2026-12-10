"""Tests for Phase 1.23A Apple handoff, cached eval, and eligibility fixes."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ml_research.phase120.freeze_and_registry import verify_research_freeze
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

    probe = subprocess.run(
        ["wsl", "-e", "bash", "-lc", "which bash"],
        capture_output=True,
        check=False,
    )
    if probe.returncode == 0:
        wsl_sh = f"/mnt/{sh_path.drive[0].lower()}{sh_path.as_posix()[2:]}"
        syn = subprocess.run(
            ["wsl", "-e", "bash", "-lc", f"bash -n '{wsl_sh}'"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert syn.returncode == 0, syn.stderr
