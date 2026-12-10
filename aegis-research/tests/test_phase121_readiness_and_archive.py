"""Tests for Phase 1.21 & 2R readiness, evaluator parity, and shadow archive."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from ml_research.phase120.freeze_and_registry import (
    EvaluationHistoryRegistry,
    verify_research_freeze,
)
from ml_research.phase120.new_export_eval import run_new_export_evaluation
from ml_research.phase121.readiness_audit import verify_evaluator_parity
from ml_research.phase121.shadow_archive import (
    PROHIBITED_RECORD_KEYS,
    export_shadow_archive,
    incremental_merge_archives,
    reconcile_archive_with_outcomes,
    verify_shadow_archive,
)


def _sample_record(
    record_id: str = "rec_001",
    origin_utc: int = 1_800_000_000,
    horizon_60: float = 124.5,
) -> dict:
    return {
        "record_id": record_id,
        "origin_utc": origin_utc,
        "generated_utc": origin_utc + 1,
        "model_identity": "phase19_baseline_epoch",
        "freeze_receipt_sha256": "abc123",
        "ml_forecasts": {"30m": 118.0, "60m": horizon_60},
        "native_trio_scenarios": {
            "IOB": [110.0],
            "COB": [120.0],
            "ZT": [105.0],
        },
        "uncertainty": {"floor_60m": 18.2},
        "input_availability": {"cgm": True, "insulin": False},
        "inference_perf_ms": 12.4,
        "evidence_classification": "SYNTHETIC_FIXTURE",
    }


def test_incomplete_freeze_manifest_rejected(tmp_path: Path) -> None:
    (tmp_path / "data_local/reports").mkdir(parents=True)
    man = {
        "freeze_version": "phase120a_research_freeze_v2",
        "bound_files": {},
        "freeze_receipt_sha256": "deadbeef",
    }
    (
        tmp_path
        / "data_local/reports/phase120_research_freeze_manifest_private.json"
    ).write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(ValueError, match="FREEZE_VERIFICATION_FAILED"):
        verify_research_freeze(tmp_path)


def test_reproduce_mode_does_not_increment_matured_cells(
    tmp_path: Path,
) -> None:
    reg_p = tmp_path / "registry.json"
    state = {
        "schema_version": "phase120a_registry_v1",
        "purge_sec": 300,
        "previously_inspected_origins": {
            "last_inspected_origin_utc": 1_799_990_000
        },
        "previously_inspected_target_cells": {
            "last_inspected_outcome_utc": 1_799_990_000
        },
        "newly_matured_target_cells": 0,
        "corrected_historical_outcomes": 0,
        "genuinely_prospective_forecasts": 0,
        "evaluations": [],
    }
    reg = EvaluationHistoryRegistry(state, reg_p)
    reg.record_completed_evaluation(
        snapshot_id="s1",
        protocol_id="p1",
        freeze_sha256="f1",
        origins_utc=np.array([1_800_000_000, 1_800_000_300], dtype=np.int64),
        last_outcome_utc=1_800_000_600,
        newly_matured_targets=2,
        corrected_historical_outcomes=0,
        evidence_classification="prospective",
        reproduce_mode=False,
    )
    assert reg.state["newly_matured_target_cells"] == 2
    assert reg.state["genuinely_prospective_forecasts"] == 2
    reg.record_completed_evaluation(
        snapshot_id="s1",
        protocol_id="p1",
        freeze_sha256="f1",
        origins_utc=np.array([1_800_000_000, 1_800_000_300], dtype=np.int64),
        last_outcome_utc=1_800_000_600,
        newly_matured_targets=5,
        corrected_historical_outcomes=3,
        evidence_classification="prospective",
        reproduce_mode=True,
    )
    assert reg.state["newly_matured_target_cells"] == 2
    assert reg.state["corrected_historical_outcomes"] == 0
    assert reg.state["genuinely_prospective_forecasts"] == 2


def test_new_export_eval_cached_and_report_modes_zero_inference(
    tmp_path: Path,
) -> None:
    aegis_root = Path(__file__).resolve().parents[1]
    freeze_p = (
        aegis_root
        / "data_local/reports/phase120_research_freeze_manifest_private.json"
    )
    if not freeze_p.is_file():
        pytest.skip("Workspace frozen models not present")

    rep_out = tmp_path / "rep_out"
    rep_out.mkdir(parents=True)
    (rep_out / "new_export_eval_report.json").write_text(
        json.dumps(
            {
                "runner_version": "phase120a.new_export_eval.v2",
                "status": "READY_AWAITING_NEW_OBSERVATIONS",
                "freeze_verified": True,
                "candidates": {
                    "Arm_C_glooko_v4": {
                        "status": "UNAVAILABLE_REQUIRED_CONTEXT"
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    res_rep = run_new_export_evaluation(
        aegis_root, mode="report", out_dir=rep_out, persist_registry=False
    )
    assert res_rep["freeze_verified"] is True
    assert res_rep["inference_calls"] == 0
    assert res_rep["fits"] == 0
    assert (
        res_rep["candidates"]["Arm_C_glooko_v4"]["status"]
        == "UNAVAILABLE_REQUIRED_CONTEXT"
    )

    with pytest.raises(FileNotFoundError, match="evaluate-cached"):
        run_new_export_evaluation(
            aegis_root,
            mode="evaluate-cached",
            out_dir=tmp_path / "missing_dir",
            persist_registry=False,
        )


def test_evaluator_parity_passes_on_workspace_models() -> None:
    aegis_root = Path(__file__).resolve().parents[1]
    epoch_dir = aegis_root / "models_local/phase19_baseline_epoch"
    if not epoch_dir.is_dir():
        pytest.skip("Workspace frozen epoch not present")
    res = verify_evaluator_parity(aegis_root)
    assert res["status"] == "PASS"
    assert res["checks"]["calibrated_point"]["max_abs_diff"] <= 1e-4
    assert res["checks"]["calibrated_low"]["max_abs_diff"] <= 1e-4
    assert res["checks"]["calibrated_high"]["max_abs_diff"] <= 1e-4
    assert res["n_origins"] > 0


def test_shadow_archive_round_trip_merge_and_integrity(tmp_path: Path) -> None:
    arch_dir = tmp_path / "archive"
    r1 = _sample_record("rec_001", 1_800_000_000, 124.5)
    r2 = _sample_record("rec_002", 1_800_000_300, 130.0)
    man1 = export_shadow_archive(arch_dir, [r1, r2], snapshot_id="snap_1")
    assert man1["record_count"] == 2

    loaded = verify_shadow_archive(arch_dir)
    assert [r["record_id"] for r in loaded] == ["rec_001", "rec_002"]

    # Incremental merge with 1 duplicate (identical) + 1 new record
    r3 = _sample_record("rec_003", 1_800_000_600, 135.0)
    man2 = incremental_merge_archives(arch_dir, [r2, r3], snapshot_id="snap_2")
    assert man2["record_count"] == 3

    # Conflicting duplicate must raise
    r2_conflict = _sample_record("rec_002", 1_800_000_300, 999.0)
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        incremental_merge_archives(
            arch_dir, [r2_conflict], snapshot_id="snap_3"
        )

    # Prohibited treatment key must raise
    bad_rec = _sample_record("rec_004", 1_800_000_900, 140.0)
    bad_key = sorted(PROHIBITED_RECORD_KEYS)[0]
    bad_rec[bad_key] = 1.5
    with pytest.raises(ValueError, match="Prohibited treatment/HealthKit keys"):
        export_shadow_archive(
            tmp_path / "bad_arch", [bad_rec], snapshot_id="bad"
        )

    # Reconcile outcomes without altering original forecasts
    cgm_tbl = {
        "event_utc": [1_800_000_000 + 3600, 1_800_000_300 + 3600],
        "glucose_mgdl": [126.0, 132.0],
    }
    rec_summary = reconcile_archive_with_outcomes(
        arch_dir, cgm_tbl, horizon_min=60
    )
    assert rec_summary["n_records"] == 3
    assert rec_summary["n_matured_outcomes"] == 2
    assert (arch_dir / "reconciled_outcomes.json").is_file()

    # Original archive records remain immutable after reconciliation
    after_rec = verify_shadow_archive(arch_dir)
    assert after_rec[0]["ml_forecasts"]["60m"] == 124.5

    # Corrupt checksum must fail verification
    gz_path = arch_dir / "shadow_forecasts.jsonl.gz"
    with gzip.open(gz_path, "wb") as f:
        f.write((json.dumps(r1) + "\n").encode("utf-8"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_shadow_archive(arch_dir)
