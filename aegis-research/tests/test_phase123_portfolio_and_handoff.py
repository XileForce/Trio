"""Tests for Phase 1.23 & 2T: lineage, archive v2, scorecard & Swift parity."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ml_research.phase120.freeze_and_registry import verify_research_freeze
from ml_research.phase120.new_export_eval import (
    _compute_full_scorecard,
    _save_pred,
    _sha256_array,
    run_new_export_evaluation,
)
from ml_research.phase121.shadow_archive import (
    SHADOW_ARCHIVE_SCHEMA_V2,
    export_shadow_archive,
    merge_archive_generation,
    publish_archive_generation,
    reconcile_archive_with_outcomes,
    verify_shadow_archive,
)
from ml_research.phase123.lineage_and_validation import (
    resolve_short_horizon_lineage,
    verify_multi_record_swift_archive,
)


def _v2_rec(rid: str = "r1", origin_utc: int = 1_800_000_000) -> dict:
    horizons = [30, 60]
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
        "supported_horizons_min": horizons,
        "forecast_units": "mg/dL",
        "ml_forecasts": {"30m": 120.0, "60m": 125.0},
        "forecast_availability": {"30m": True, "60m": True},
        "uncertainty": {
            "30m": {"low": 105.0, "point": 120.0, "high": 135.0},
            "60m": {"low": 108.0, "point": 125.0, "high": 142.0},
        },
        "native_trio_scenarios": {
            s: {"available": False} for s in ("IOB", "COB", "UAM", "ZT")
        },
        "inference_perf_ms": 0.5,
        "evidence_classification": "synthetic_fixture",
    }


def test_archive_v2_strict_consistency_and_bounds(tmp_path: Path) -> None:
    # Unsorted horizons rejected
    bad_h = _v2_rec()
    bad_h["supported_horizons_min"] = [60, 30]
    with pytest.raises(ValueError, match="supported_horizons_min"):
        export_shadow_archive(
            tmp_path / "b1",
            [bad_h],
            snapshot_id="s",
            schema_version=SHADOW_ARCHIVE_SCHEMA_V2,
        )

    # Contradictory availability: available=False with numeric value
    bad_av = _v2_rec()
    bad_av["forecast_availability"]["60m"] = False
    with pytest.raises(ValueError, match="Unavailable ml_forecasts"):
        export_shadow_archive(
            tmp_path / "b2",
            [bad_av],
            snapshot_id="s",
            schema_version=SHADOW_ARCHIVE_SCHEMA_V2,
        )

    # Disallowed model_identity rejected
    good = _v2_rec()
    d = tmp_path / "ok"
    export_shadow_archive(
        d,
        [good],
        snapshot_id="s",
        schema_version=SHADOW_ARCHIVE_SCHEMA_V2,
        compress=False,
    )
    with pytest.raises(ValueError, match="Unrecognized model_identity"):
        verify_shadow_archive(d, allowed_model_identities={"other_model"})

    # Streaming line-size ceiling enforced
    with pytest.raises(ValueError, match="max_line_bytes"):
        verify_shadow_archive(d, max_line_bytes=50)


def test_immutable_merge_and_outcome_reconciliation(tmp_path: Path) -> None:
    root = tmp_path / "gens"
    r1 = _v2_rec("r1", 1_800_000_000)
    g1 = publish_archive_generation(
        root, [r1], snapshot_id="s1", compress=False
    )
    r2 = _v2_rec("r2", 1_800_000_300)
    g2 = merge_archive_generation(
        root, Path(g1["generation_dir"]), [r2], snapshot_id="s2", compress=False
    )
    assert g2["generation"] == "gen_0002"
    assert len(verify_shadow_archive(Path(g1["generation_dir"]))) == 1
    assert len(verify_shadow_archive(Path(g2["generation_dir"]))) == 2

    # Reconcile with invalid observation (999.0) and unsupported horizon (120m)
    cgm = {
        "event_utc": [1_800_000_000 + 1800, 1_800_000_000 + 3600],
        "available_utc": [1_800_000_000 + 1815, 1_800_000_000 + 3615],
        "glucose_mgdl": [122.0, 999.0],
    }
    rec = reconcile_archive_with_outcomes(
        Path(g1["generation_dir"]),
        cgm,
        horizon_min=30,
        horizons_min=[30, 60, 120],
        source_id="synth_cgm",
    )
    hmap = rec["outcomes"][0]["horizons"]
    assert hmap["30m"]["outcome_status"] == "mature"
    assert hmap["30m"]["matched_available_utc"] == 1_800_000_000 + 1815
    assert hmap["60m"]["outcome_status"] == "invalid_observation"
    assert hmap["120m"]["outcome_status"] == "unsupported_horizon"
    assert rec["source_id"] == "synth_cgm"


def test_cached_evaluation_full_scorecard_parity(tmp_path: Path) -> None:
    aegis_root = Path(__file__).resolve().parents[1]
    freeze_p = (
        aegis_root
        / "data_local/reports/phase120_research_freeze_manifest_private.json"
    )
    if not freeze_p.is_file():
        pytest.skip("Workspace frozen models not present")

    fv = verify_research_freeze(aegis_root)
    f_sha = fv["freeze_receipt_sha256"]
    v_hashes = fv["verified_hashes"]
    out = tmp_path / "cached_full"
    n = 4
    origins = np.array(
        [1_800_000_000 + i * 300 for i in range(n)], dtype=np.int64
    )
    rng = np.random.default_rng(123)
    t48 = (120.0 + rng.normal(scale=10.0, size=(n, 48))).astype(np.float32)
    bg_now = np.full(n, 118.0, dtype=np.float64)
    full_p = {
        k: (120.0 + rng.normal(scale=5.0, size=(n, 48))).astype(np.float32)
        for k in (
            "broad_lgbm",
            "recent_lgbm",
            "parent_lgbm",
            "contextual_lstm",
            "raw_ensemble",
            "calibrated_ensemble",
        )
    }
    for k, arr in full_p.items():
        _save_pred(
            out / "predictions",
            k,
            "new_export",
            "all_48",
            arr,
            origins,
            f_sha,
            embed_origins=True,
        )
    ab_p = {
        h: (121.0 + rng.normal(scale=5.0, size=n)).astype(np.float32)
        for h in ("30m", "60m", "120m", "240m")
    }
    for h, arr in ab_p.items():
        _save_pred(
            out / "predictions",
            "Arm_B_direct",
            "new_export",
            h,
            arr,
            origins,
            v_hashes[f"data_local/models/phase119_arm_b_v1/{h}/model.txt"],
            embed_origins=True,
        )
    sh_p = {
        h: (119.0 + rng.normal(scale=5.0, size=n)).astype(np.float32)
        for h in ("30m", "60m")
    }
    for h, arr in sh_p.items():
        _save_pred(
            out / "predictions",
            "dedicated_short_lgbm",
            "new_export",
            h,
            arr,
            origins,
            v_hashes[
                f"models_local/frozen_phase1_3/C1_NEAR_RT_{h}_LightGBM.bundle.json"
            ],
            embed_origins=True,
        )
    cal_lo = full_p["calibrated_ensemble"] - 15.0
    cal_hi = full_p["calibrated_ensemble"] + 15.0
    np.savez(
        out / "predictions/calibrated_ensemble/new_export/intervals_48.npz",
        low=cal_lo,
        high=cal_hi,
    )
    mc_lo = full_p["calibrated_ensemble"] - 12.0
    mc_hi = full_p["calibrated_ensemble"] + 12.0
    mc_hw = np.full((n, 48), 12.0, dtype=np.float32)
    mc_eh = np.full((n, 48), 8.0, dtype=np.float32)
    np.savez(
        out / "predictions/Method_C_uncertainty_48.npz",
        low=mc_lo,
        high=mc_hi,
        half_width=mc_hw,
        err_hat=mc_eh,
    )
    np.savez(
        out / "targets_48.npz",
        targets_48=t48,
        origins=origins,
        bg_now=bg_now,
    )
    proto_id = fv["evaluation_protocol_id"]
    (out / "targets_48_manifest.json").write_text(
        json.dumps(
            {
                "targets_sha256": _sha256_array(t48),
                "origins_sha256": _sha256_array(origins),
                "bg_now_sha256": _sha256_array(bg_now),
                "intervals_48_sha256": _sha256_array(
                    np.stack([cal_lo, cal_hi], axis=-1)
                ),
                "method_c_sha256": _sha256_array(
                    np.stack([mc_lo, mc_hi, mc_hw, mc_eh], axis=-1)
                ),
                "freeze_receipt_sha256": f_sha,
                "evaluation_protocol_id": proto_id,
                "evidence_classification": "synthetic_fixture",
            }
        ),
        encoding="utf-8",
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
    exp_by_h, exp_unc = _compute_full_scorecard(
        full_p,
        ab_p,
        sh_p,
        t48,
        origins,
        bg_now,
        cal_lo,
        cal_hi,
        mc_lo,
        mc_hi,
        mc_eh,
        0,
    )
    res = run_new_export_evaluation(
        aegis_root, mode="evaluate-cached", out_dir=out, persist_registry=False
    )
    assert res["bundle_completeness"] == "COMPLETE_VERIFIED_BUNDLE"
    assert res["inference_calls"] == 0
    assert res["by_horizon"] == exp_by_h
    assert res["uncertainty_evaluation"] == exp_unc


def test_lineage_and_multi_record_swift_parity() -> None:
    aegis_root = Path(__file__).resolve().parents[1]
    if (aegis_root / "models_local/frozen_phase1_3").is_dir():
        lin = resolve_short_horizon_lineage(aegis_root, n_origins=16)
        assert lin["freeze_overwritten"] is False
        assert lin["horizons"]["30m"]["phase15_epoch"]["parity_ok"] is True
        assert lin["horizons"]["30m"]["frozen_phase1_3"]["parity_ok"] is True

    import shutil
    if shutil.which("wsl") is None:
        pytest.skip("WSL2 swift toolchain unavailable")
    probe = subprocess.run(
        ["wsl", "-e", "bash", "-lc", "which swift"],
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip("WSL2 swift toolchain unavailable")
    sw = verify_multi_record_swift_archive(aegis_root)
    assert sw["record_count"] == 3
    assert sw["record_ids"] == [
        "swift_synth_001",
        "swift_synth_002",
        "swift_synth_003",
    ]
    assert sw["r2_unavailable_count"] == 24
    assert sw["r3_horizons"] == [30, 60]
    assert sw["reconciled_counts"]["partial"] >= 1
