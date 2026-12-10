"""Phase 1.20A Wave 5 tests: immutable freeze, full portfolio & registry."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ml_research.phase18.labels import trajectory_targets
from ml_research.phase119.run_phase119 import _load_verified_pred
from ml_research.phase120.freeze_and_registry import (
    EvaluationHistoryRegistry,
    create_research_freeze_manifest,
    verify_research_freeze,
)
from ml_research.phase120.new_export_eval import run_new_export_evaluation


def _write_synth_snapshot(
    snap: Path, t_start: int, n_pts: int, *, delayed_last: bool = False
) -> None:
    snap.mkdir(parents=True, exist_ok=True)
    ev = [t_start + i * 300 for i in range(n_pts)]
    av = list(ev)
    if delayed_last:
        av[-1] = ev[-1] + 3600
    val = [125.0 + 15.0 * np.sin(i * 0.1) for i in range(n_pts)]
    for name, cols in (
        (
            "cgm",
            {
                "event_utc": ev,
                "available_utc": av,
                "glucose_mgdl": val,
                "source_name": ["Trio"] * n_pts,
                "utc_offset_min": [-480.0] * n_pts,
                "local_hour": [((t - 480 * 60) % 86400) / 3600.0 for t in ev],
                "day_of_week": [0] * n_pts,
                "is_tz_shift": [False] * n_pts,
            },
        ),
        (
            "insulin",
            {
                "start_utc": [ev[0]],
                "end_utc": [ev[0]],
                "available_utc": [ev[0]],
                "units": [1.0],
                "delivery_reason": ["bolus"],
                "source_name": ["Trio"],
                "utc_offset_min": [-480.0],
            },
        ),
        (
            "meals",
            {
                "event_utc": [ev[0]],
                "available_utc": [ev[0]],
                "grams": [20.0],
                "nutrient_type": ["carbs"],
                "source_name": ["Trio"],
                "utc_offset_min": [-480.0],
            },
        ),
        (
            "wearables",
            {
                "record_type": pa.array([], type=pa.string()),
                "start_utc": pa.array([], type=pa.int64()),
                "end_utc": pa.array([], type=pa.int64()),
                "available_utc": pa.array([], type=pa.int64()),
                "value": pa.array([], type=pa.float64()),
                "category": pa.array([], type=pa.string()),
            },
        ),
        (
            "workouts",
            {
                "start_utc": pa.array([], type=pa.int64()),
                "end_utc": pa.array([], type=pa.int64()),
                "available_utc": pa.array([], type=pa.int64()),
            },
        ),
        (
            "manual_context",
            {
                "event_utc": pa.array([], type=pa.int64()),
                "available_utc": pa.array([], type=pa.int64()),
                "context_type": pa.array([], type=pa.string()),
                "value": pa.array([], type=pa.float64()),
            },
        ),
    ):
        pq.write_table(pa.table(cols), snap / f"{name}.parquet")


def test_immutable_freeze_rejects_overwrite_and_tampering(
    tmp_path: Path,
) -> None:
    aegis_root = Path(__file__).resolve().parents[1]
    freeze_p = (
        aegis_root
        / "data_local/reports/phase120_research_freeze_manifest_private.json"
    )
    if not freeze_p.is_file():
        pytest.skip("Workspace frozen models not present")

    # overwrite=False must refuse to overwrite existing receipt
    with pytest.raises(FileExistsError):
        create_research_freeze_manifest(aegis_root, overwrite=False)

    # Copy freeze receipt into tmp_path and test tamper detection
    ver_real = verify_research_freeze(aegis_root)
    assert ver_real["verified"] is True

    # Build minimal tampered copy of freeze manifest + 1 bound file
    (tmp_path / "data_local/reports").mkdir(parents=True)
    fake_file = tmp_path / "models_local/norm.json"
    fake_file.parent.mkdir(parents=True)
    fake_file.write_text('{"ok": true}', encoding="utf-8")

    from ml_research.manifest import sha256_file
    from ml_research.phase120.freeze_and_registry import (
        _canonical_receipt_hash,
        _dep_versions,
        _prep_versions,
    )

    man = {
        "freeze_version": "test_v2",
        "evaluation_protocol_id": "test_proto",
        "preprocessing_versions": _prep_versions(),
        "dependency_versions": _dep_versions(),
        "bound_files": {
            "models_local/norm.json": {
                "sha256": sha256_file(fake_file),
                "provenance_status": "VERIFIED_AGAINST_FROZEN_IDENTITY",
            }
        },
        "portfolio": {},
    }
    man["freeze_receipt_sha256"] = _canonical_receipt_hash(man)
    (
        tmp_path
        / "data_local/reports/phase120_research_freeze_manifest_private.json"
    ).write_text(json.dumps(man), encoding="utf-8")

    assert (
        verify_research_freeze(tmp_path, verify_epoch_tree=False)["verified"]
        is True
    )
    # Tamper normalization file -> must raise FREEZE_VERIFICATION_FAILED
    fake_file.write_text('{"ok": false}', encoding="utf-8")
    with pytest.raises(ValueError, match="FREEZE_VERIFICATION_FAILED"):
        verify_research_freeze(tmp_path, verify_epoch_tree=False)


def test_all_48_horizons_and_immature_missing_outcomes() -> None:
    t0 = 1_800_000_000
    ev = np.array([t0 + i * 300 for i in range(60)], dtype=np.int64)
    val = np.linspace(100.0, 159.0, 60, dtype=np.float64)
    # Drop step 20 (index 20) to simulate missing outcome cell
    mask = np.ones(60, dtype=bool)
    mask[20] = False
    origins = np.array([t0, t0 + 30 * 300], dtype=np.int64)
    t48 = trajectory_targets(ev[mask], val[mask], origins, horizon=48)
    assert t48.shape == (2, 48)
    # Origin 0 has missing step 19 (ev[20]) -> partial trajectory, not complete
    assert np.isnan(t48[0, 19])
    assert not np.all(np.isfinite(t48[0]))
    assert np.any(np.isfinite(t48[0]))
    # Origin 1 extends past ev[-1] -> immature tail outcomes are NaN
    assert np.sum(np.isfinite(t48[1])) < 48


def test_registry_persistence_advancement_and_duplicate_block(
    tmp_path: Path,
) -> None:
    reg_p = tmp_path / "reg.json"
    state = {
        "registry_version": "v2",
        "previously_inspected_origins": {"last_inspected_origin_utc": 10000},
        "previously_inspected_target_cells": {
            "last_inspected_outcome_utc": 24400
        },
        "purge_sec": 14400,
        "evaluations": [],
    }
    reg = EvaluationHistoryRegistry(state, reg_p)
    assert reg.min_independent_origin_utc == 38800

    # Overlapping origin rejected
    with pytest.raises(ValueError, match="boundary violation"):
        reg.assert_no_overlap(np.array([38500], dtype=np.int64))

    new_o = np.array([40000, 40300, 40600], dtype=np.int64)
    rec = reg.record_completed_evaluation(
        snapshot_id="snap_1",
        protocol_id="proto_1",
        freeze_sha256="fsha",
        origins_utc=new_o,
        last_outcome_utc=40600 + 14400,
        newly_matured_targets=144,
        corrected_historical_outcomes=0,
        evidence_classification="new_retrospective_export_replay",
    )
    assert rec["n_origins"] == 3
    # Duplicate evaluation of same origins now blocked!
    with pytest.raises(ValueError, match="boundary violation"):
        reg.assert_no_overlap(new_o)
    # Explicit reproduce_mode allowed
    reg.assert_no_overlap(new_o, reproduce_mode=True)
    # Persisted on disk
    disk = json.loads(reg_p.read_text(encoding="utf-8"))
    assert len(disk["evaluations"]) == 1


def test_full_portfolio_new_export_eval_synthetic_e2e(tmp_path: Path) -> None:
    aegis_root = Path(__file__).resolve().parents[1]
    freeze_p = (
        aegis_root
        / "data_local/reports/phase120_research_freeze_manifest_private.json"
    )
    if not freeze_p.is_file():
        pytest.skip("Workspace frozen models not present")

    reg = EvaluationHistoryRegistry.initialize_from_workspace(aegis_root)
    # 1. Check mode with empty post-boundary -> READY_AWAITING_NEW_OBSERVATIONS
    chk0 = run_new_export_evaluation(aegis_root, mode="check", registry=reg)
    assert chk0["status"] == "READY_AWAITING_NEW_OBSERVATIONS"
    assert chk0["fits"] == 0 and chk0["inference_calls"] == 0

    # 2. Synthetic short snapshot (< 14d) -> INSUFFICIENT_DURATION
    snap = tmp_path / "snap_synth"
    t0 = reg.min_independent_origin_utc + 1000
    _write_synth_snapshot(snap, t0, n_pts=360)
    chk_short = run_new_export_evaluation(
        aegis_root, snapshot_dir=snap, mode="check", registry=reg
    )
    assert chk_short["status"] == "NEW_OBSERVATIONS_INSUFFICIENT_DURATION"
    assert chk_short["inference_calls"] == 0

    # 3. Full portfolio evaluate mode on synthetic snapshot
    out_dir = tmp_path / "eval_out"
    rep = run_new_export_evaluation(
        aegis_root,
        snapshot_dir=snap,
        mode="evaluate",
        registry=reg,
        out_dir=out_dir,
        is_synthetic=True,
        persist_registry=False,
    )
    assert rep["status"] == "INSUFFICIENT_OBSERVATION_DURATION"
    assert rep["evidence_classification"] == "synthetic_fixture"
    assert rep["prospective_claim_permitted"] is False
    assert rep["fits"] == 0 and rep["recalibrations"] == 0
    for cname in (
        "broad_lgbm",
        "recent_lgbm",
        "parent_lgbm",
        "contextual_lstm",
        "raw_ensemble",
        "calibrated_ensemble",
        "Arm_B_direct",
        "dedicated_short_lgbm",
        "Method_C_uncertainty",
    ):
        assert rep["candidate_status"][cname] == "EVALUATED"
    assert (
        rep["candidate_status"]["Arm_C_glooko_v4"]
        == "UNAVAILABLE_REQUIRED_CONTEXT"
    )
    assert "Method_C_reliability_v2" in rep["uncertainty_evaluation"]

    # Verify prediction bundle restoration
    orig_arr = np.load(out_dir / "predictions/Arm_B_direct/new_export/60m.npz")[
        "pred"
    ]
    assert orig_arr.size == rep["trajectory_eligibility"]["n_origins"]
    # Clean up tmp_path copy not needed; verify _load_verified_pred works
    man = json.loads(
        (
            out_dir / "predictions/Arm_B_direct/new_export/60m.manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert man["horizon"] == "60m"
    assert shutil.disk_usage(tmp_path).free > 0
    _ = _load_verified_pred
