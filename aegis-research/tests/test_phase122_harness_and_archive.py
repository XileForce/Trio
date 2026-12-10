"""Tests for Phase 1.22 & 2S native harness, archive v2, and evaluator."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ml_research.phase115.reliability_estimator import (
    DisagreementReliabilityArtifact,
)
from ml_research.phase120.new_export_eval import run_new_export_evaluation
from ml_research.phase121.shadow_archive import (
    SHADOW_ARCHIVE_SCHEMA_V2,
    export_shadow_archive,
    publish_archive_generation,
    reconcile_archive_with_outcomes,
    verify_shadow_archive,
)
from ml_research.phase122.audit_and_benchmark import (
    audit_short_horizon_lineage,
    run_swift_harness_and_parity,
)


def _v2_record(
    record_id: str = "rec_v2_001",
    origin_utc: int = 1_800_000_000,
    *,
    generated_utc: int | None = None,
    recorded_utc: int | None = None,
    ev_class: str = "synthetic_fixture",
) -> dict:
    gen = (origin_utc + 1) if generated_utc is None else generated_utc
    rec = (origin_utc + 2) if recorded_utc is None else recorded_utc
    horizons = list(range(5, 245, 5))
    return {
        "record_id": record_id,
        "origin_utc": origin_utc,
        "input_cutoff_utc": origin_utc,
        "generated_utc": gen,
        "recorded_utc": rec,
        "model_identity": "synthetic_representative_ensemble_v1",
        "freeze_receipt_sha256": "abc123",
        "feature_contract_id": "synthetic_60f_context288_contract_v1",
        "calibration_identity": "synthetic_quantile_weighted_v1",
        "supported_horizons_min": horizons,
        "forecast_units": "mg/dL",
        "ml_forecasts": {
            f"{h}m": 120.0 + 0.1 * i for i, h in enumerate(horizons)
        },
        "forecast_availability": {f"{h}m": True for h in horizons},
        "uncertainty": {
            f"{h}m": {
                "low": 100.0 + 0.1 * i,
                "point": 120.0 + 0.1 * i,
                "high": 140.0 + 0.1 * i,
            }
            for i, h in enumerate(horizons)
        },
        "native_trio_scenarios": {
            s: {"available": False} for s in ("IOB", "COB", "UAM", "ZT")
        },
        "inference_perf_ms": 1.25,
        "evidence_classification": ev_class,
    }


def test_archive_v2_schema_rejects_invalid_records(tmp_path: Path) -> None:
    # Generation before origin
    bad_gen = _v2_record(generated_utc=1_799_999_999)
    with pytest.raises(ValueError, match="timestamp ordering"):
        export_shadow_archive(
            tmp_path / "b1",
            [bad_gen],
            snapshot_id="s",
            schema_version=SHADOW_ARCHIVE_SCHEMA_V2,
        )

    # Recording before generation
    bad_rec = _v2_record(
        generated_utc=1_800_000_010, recorded_utc=1_800_000_005
    )
    with pytest.raises(ValueError, match="timestamp ordering"):
        export_shadow_archive(
            tmp_path / "b2",
            [bad_rec],
            snapshot_id="s",
            schema_version=SHADOW_ARCHIVE_SCHEMA_V2,
        )

    # Non-finite prediction
    bad_nan = _v2_record()
    bad_nan["ml_forecasts"]["5m"] = float("nan")
    with pytest.raises(ValueError, match="must be finite"):
        export_shadow_archive(
            tmp_path / "b3",
            [bad_nan],
            snapshot_id="s",
            schema_version=SHADOW_ARCHIVE_SCHEMA_V2,
        )

    # Inverted uncertainty bounds
    bad_unc = _v2_record()
    bad_unc["uncertainty"]["5m"] = {"low": 150.0, "point": 120.0, "high": 140.0}
    with pytest.raises(ValueError, match="Inverted uncertainty"):
        export_shadow_archive(
            tmp_path / "b4",
            [bad_unc],
            snapshot_id="s",
            schema_version=SHADOW_ARCHIVE_SCHEMA_V2,
        )

    # Unauthorized genuine_prospective classification
    bad_cls = _v2_record(ev_class="genuine_prospective")
    with pytest.raises(ValueError, match="evidence_classification"):
        export_shadow_archive(
            tmp_path / "b5",
            [bad_cls],
            snapshot_id="s",
            schema_version=SHADOW_ARCHIVE_SCHEMA_V2,
        )

    # Nested prohibited treatment key
    bad_nest = _v2_record()
    bad_nest["uncertainty"]["5m"]["bolus_command"] = 2.0
    with pytest.raises(ValueError, match="Prohibited treatment/HealthKit keys"):
        export_shadow_archive(
            tmp_path / "b6",
            [bad_nest],
            snapshot_id="s",
            schema_version=SHADOW_ARCHIVE_SCHEMA_V2,
        )


def test_record_digest_verification_and_generations(tmp_path: Path) -> None:
    root = tmp_path / "gens"
    (root / ".tmp_gen_0001").mkdir(parents=True)
    r1 = _v2_record("r1", 1_800_000_000)
    g1 = publish_archive_generation(
        root, [r1], snapshot_id="snap1", compress=False
    )
    assert g1["generation"] == "gen_0001"
    assert not (root / ".tmp_gen_0001").exists()

    r2 = _v2_record("r2", 1_800_000_300)
    g2 = publish_archive_generation(
        root, [r1, r2], snapshot_id="snap2", compress=False
    )
    assert g2["generation"] == "gen_0002"
    assert len(verify_shadow_archive(root / "gen_0001")) == 1
    assert len(verify_shadow_archive(root / "gen_0002")) == 2

    # Missing digest entry in manifest must fail
    man_p = root / "gen_0002/archive_manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    del man["record_digests"]["r2"]
    man_p.write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing digest entry"):
        verify_shadow_archive(root / "gen_0002")

    # Tamper record digest
    man["record_digests"]["r2"] = "0" * 64
    man_p.write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(ValueError, match="Record digest mismatch"):
        verify_shadow_archive(root / "gen_0002")

    # Enforces max_records ceiling
    with pytest.raises(ValueError, match="exceeds"):
        publish_archive_generation(
            root, [r1, r2], snapshot_id="snap3", max_records=1
        )


def test_multi_horizon_48step_reconciliation(tmp_path: Path) -> None:
    arch = tmp_path / "arch"
    r_full = _v2_record("full", 1_800_000_000)
    r_part = _v2_record("part", 1_800_007_200)  # +2h -> tail immature
    export_shadow_archive(
        arch,
        [r_full, r_part],
        snapshot_id="s_rec",
        schema_version=SHADOW_ARCHIVE_SCHEMA_V2,
        compress=False,
    )
    # Provide CGM through 1_800_014_400 (+4h from r_full, +2h from r_part)
    ev = [1_800_000_000 + h * 60 for h in range(5, 245, 5)]
    cgm = {"event_utc": ev, "glucose_mgdl": [120.0] * len(ev)}
    rec = reconcile_archive_with_outcomes(arch, cgm, horizon_min=60)
    assert rec["trajectory_status_counts"]["complete"] == 1
    assert rec["trajectory_status_counts"]["partial"] == 1
    assert rec["outcomes"][0]["horizons"]["240m"]["outcome_status"] == "mature"
    assert (
        rec["outcomes"][1]["horizons"]["240m"]["outcome_status"] == "immature"
    )
    assert len(verify_shadow_archive(arch)) == 2


def test_method_c_identity_check_and_cached_recalculation(
    tmp_path: Path,
) -> None:
    aegis_root = Path(__file__).resolve().parents[1]
    rel_dir = aegis_root / "data_local/models/reliability_method_c_v2"
    if rel_dir.is_dir():
        art = DisagreementReliabilityArtifact.load(rel_dir)
        dummy = np.full((2, 48), 120.0, dtype=np.float32)
        with pytest.raises(ValueError, match="Forecast component identity"):
            art.predict_uncertainty(
                dummy,
                dummy,
                forecast_component_ids={"lgbm": "Arm_B", "lstm": "other"},
                normalization_id="sealed_epoch_sidecar",
            )

    freeze_p = (
        aegis_root
        / "data_local/reports/phase120_research_freeze_manifest_private.json"
    )
    if not freeze_p.is_file():
        pytest.skip("Workspace frozen models not present")

    # Verify evaluate-cached recalculates metrics from cached arrays + targets
    from ml_research.phase120.freeze_and_registry import verify_research_freeze
    from ml_research.phase120.new_export_eval import _save_pred, _sha256_array

    f_sha = verify_research_freeze(aegis_root)["freeze_receipt_sha256"]
    out = tmp_path / "cached_eval"
    origins = np.array([1_800_000_000, 1_800_000_300], dtype=np.int64)
    p48 = np.full((2, 48), 120.0, dtype=np.float32)
    t48 = np.full((2, 48), 130.0, dtype=np.float32)
    _save_pred(
        out / "predictions",
        "calibrated_ensemble",
        "new_export",
        "all_48",
        p48,
        origins,
        f_sha,
    )
    bg_now = np.full(2, 118.0, dtype=np.float64)
    np.savez(
        out / "targets_48.npz", targets_48=t48, origins=origins, bg_now=bg_now
    )
    proto_id = verify_research_freeze(aegis_root)["evaluation_protocol_id"]
    (out / "targets_48_manifest.json").write_text(
        json.dumps(
            {
                "targets_sha256": _sha256_array(t48),
                "origins_sha256": _sha256_array(origins),
                "bg_now_sha256": _sha256_array(bg_now),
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
    res = run_new_export_evaluation(
        aegis_root, mode="evaluate-cached", out_dir=out, persist_registry=False
    )
    assert res["inference_calls"] == 0
    assert (
        res["recalculated_by_horizon"]["60m"]["native"]["calibrated_ensemble"][
            "mae"
        ]
        == 10.0
    )


def test_short_horizon_lineage_and_swift_harness_parity() -> None:
    aegis_root = Path(__file__).resolve().parents[1]
    if (aegis_root / "models_local/frozen_phase1_3").is_dir():
        lin = audit_short_horizon_lineage(aegis_root)
        assert lin["horizons"]["30m"]["identical_artifacts"] is False
        assert lin["horizons"]["30m"]["identical_feature_schema"] is True

    if os.name == "nt":
        if not shutil.which("wsl"):
            pytest.skip("WSL2 unavailable")
        probe = subprocess.run(
            ["wsl", "-e", "bash", "-lc", "which swift"],
            capture_output=True,
            check=False,
        )
        if probe.returncode != 0:
            pytest.skip("WSL2 Swift toolchain unavailable")
    elif not shutil.which("swift"):
        pytest.skip("Swift toolchain unavailable")
    par = run_swift_harness_and_parity(aegis_root)
    assert par["parity_status"] == "PASS"
    assert par["python_verified_record_count"] >= 1
    assert par["reconciled_trajectory_counts"]["complete"] >= 1
