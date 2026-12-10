"""Phase 1.20 Wave 7 tests: cache integrity, source trust & new-export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ml_research.phase119.glooko_v4_causal import (
    regenerate_verified_glooko_cache_v4,
)
from ml_research.phase119.run_phase119 import (
    _load_prepared,
    _load_verified_pred,
    _save_or_load_arm_model_v2,
    _save_pred,
)
from ml_research.phase120.freeze_and_registry import EvaluationHistoryRegistry
from ml_research.phase120.new_export_eval import run_new_export_evaluation


def test_load_prepared_rejects_bol_300_bol_560_mat_mask_and_stale_manifest(
    tmp_path: Path,
) -> None:
    aegis_root = Path(__file__).resolve().parents[1]
    # Build minimal prepare_manifest + v2/v4/contract fixture
    (tmp_path / "data_local/processed_v2").mkdir(parents=True)
    (tmp_path / "data_local/processed_v2/cgm.parquet").write_bytes(b"v2cgm")
    (tmp_path / "data_local/processed_glooko_v4").mkdir(parents=True)
    (
        tmp_path / "data_local/processed_glooko_v4/enrichment_v4_manifest.json"
    ).write_text(
        json.dumps({"bolus_unified_sha256": "v4sha"}), encoding="utf-8"
    )
    (tmp_path / "data_local/cache/phase19_wave2").mkdir(parents=True)
    sc_names = ["bg_now", "cgm_age_sec"]
    (
        tmp_path / "data_local/cache/phase19_wave2/selected_contract.json"
    ).write_text(json.dumps({"selected_names": sc_names}), encoding="utf-8")

    import hashlib

    from ml_research.phase118.glooko_v3_causal import _sha256_file
    from ml_research.phase119.audit_matrix import _sha256_array
    from ml_research.phase119.causal_features_125 import FEATURE_BUILDER_VERSION
    from ml_research.phase119.glooko_v4_causal import V4_IMPL_VERSION
    from ml_research.phase119.run_phase119 import _dep_versions

    cdir = tmp_path / "data_local/phase119_cache"
    cdir.mkdir(parents=True)
    x560 = np.zeros((4, 2), dtype=np.float32)
    b0 = np.zeros((4, 7), dtype=np.float32)
    b300 = np.zeros((4, 7), dtype=np.float32)
    b560 = np.zeros((4, 7), dtype=np.float32)
    mm = np.array([True, False, True, False], dtype=bool)
    np.savez(cdir / "x_b_560.npz", x=x560)
    np.savez(
        cdir / "bolus_v4_features.npz", bol_0=b0, bol_300=b300, bol_560=b560
    )
    np.savez(cdir / "materialized_mask.npz", mask=mm)

    man = {
        "feature_builder_version": FEATURE_BUILDER_VERSION,
        "v4_impl_version": V4_IMPL_VERSION,
        "v2_cgm_sha256": _sha256_file(
            tmp_path / "data_local/processed_v2/cgm.parquet"
        ),
        "bolus_unified_v4_sha256": "v4sha",
        "selected_contract_sha256": hashlib.sha256(
            json.dumps(sc_names).encode("utf-8")
        ).hexdigest(),
        "dependency_versions": _dep_versions(),
        "x_b_560_sha256": _sha256_array(x560),
        "bol_0_sha256": _sha256_array(b0),
        "bol_300_sha256": _sha256_array(b300),
        "bol_560_sha256": _sha256_array(b560),
        "mat_mask_sha256": _sha256_array(mm),
    }
    (cdir / "prepare_manifest.json").write_text(
        json.dumps(man), encoding="utf-8"
    )
    assert _load_prepared(tmp_path)["mat_mask"].tolist() == mm.tolist()

    # Mutate bol_300 independently -> must raise
    b300_bad = b300.copy()
    b300_bad[0, 0] = 1.0
    np.savez(
        cdir / "bolus_v4_features.npz", bol_0=b0, bol_300=b300_bad, bol_560=b560
    )
    with pytest.raises(ValueError, match="bol_300_sha256"):
        _load_prepared(tmp_path)

    # Restore bol_300, mutate mat_mask -> must raise
    np.savez(
        cdir / "bolus_v4_features.npz", bol_0=b0, bol_300=b300, bol_560=b560
    )
    mm_bad = mm.copy()
    mm_bad[1] = True
    np.savez(cdir / "materialized_mask.npz", mask=mm_bad)
    with pytest.raises(ValueError, match="mat_mask_sha256"):
        _load_prepared(tmp_path)

    # Restore mat_mask, mutate v2 source -> must raise stale manifest
    np.savez(cdir / "materialized_mask.npz", mask=mm)
    (tmp_path / "data_local/processed_v2/cgm.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="v2_cgm_sha256"):
        _load_prepared(tmp_path)
    assert aegis_root.is_dir()


def test_model_cache_invalidates_on_training_config_and_pred_identity(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(11)
    x_tr = rng.normal(size=(120, 4)).astype(np.float32)
    y_tr = (x_tr[:, 0] + rng.normal(scale=0.1, size=120)).astype(np.float64)
    o_tr = np.arange(1000, 1000 + 120 * 300, 300, dtype=np.int64)
    x_va = rng.normal(size=(40, 4)).astype(np.float32)
    y_va = x_va[:, 0].astype(np.float64)
    o_va = np.arange(50000, 50000 + 40 * 300, 300, dtype=np.int64)
    fnames = ["f0", "f1", "f2", "f3"]
    mdir = tmp_path / "models"

    _, meta, hit = _save_or_load_arm_model_v2(
        mdir,
        "Arm_B",
        "60m",
        fnames,
        x_tr,
        y_tr,
        o_tr,
        x_va,
        y_va,
        o_va,
        "msha",
        "sem",
        {"fb": "1"},
        fit_if_missing=True,
    )
    assert hit is False
    # Changing training config (e.g. random_state) must miss
    with pytest.raises(FileNotFoundError):
        _save_or_load_arm_model_v2(
            mdir,
            "Arm_B",
            "60m",
            fnames,
            x_tr,
            y_tr,
            o_tr,
            x_va,
            y_va,
            o_va,
            "msha",
            "sem",
            {"fb": "1"},
            training_params={"random_state": 99},
            fit_if_missing=False,
        )

    # Prediction identity mismatch checks
    pdir = tmp_path / "preds"
    pred = np.ones(40, dtype=np.float32)
    _save_pred(
        pdir, "Arm_B", "holdout", "60m", pred, o_va, meta["model_sha256"]
    )
    with pytest.raises(ValueError, match="Model SHA mismatch"):
        _load_verified_pred(
            pdir,
            "Arm_B",
            "holdout",
            "60m",
            o_va,
            expected_model_sha="wrong_sha",
        )
    with pytest.raises(ValueError, match="Horizon mismatch"):
        _load_verified_pred(
            pdir, "Arm_B", "holdout", "60m", o_va, expected_horizon="30m"
        )


def test_regenerate_glooko_cache_fresh_parse(tmp_path: Path) -> None:
    from tests.test_phase118_causal_bolus import _write_synth_glooko_zip

    zp = tmp_path / "synth.zip"
    _write_synth_glooko_zip(zp)
    cdir = tmp_path / "gcache"
    res1 = regenerate_verified_glooko_cache_v4(zp, cdir)
    assert "table_parquet_sha256" in res1["manifest"]
    # Corrupt cached parquet in final dir, then regenerate -> heals from source
    parsed_sub = next(p for p in cdir.iterdir() if p.is_dir())
    (parsed_sub / "cgm.parquet").write_bytes(b"corrupt")
    res2 = regenerate_verified_glooko_cache_v4(zp, cdir)
    assert res2["table_hashes"] == res1["table_hashes"]


def test_eval_history_registry_and_new_export_eval_synthetic(
    tmp_path: Path,
) -> None:
    aegis_root = Path(__file__).resolve().parents[1]
    reg_real = EvaluationHistoryRegistry.initialize_from_workspace(aegis_root)

    # Overlapping origin must be rejected
    with pytest.raises(ValueError, match="boundary violation"):
        reg_real.assert_no_overlap(
            np.array([reg_real.last_inspected_origin_utc], dtype=np.int64)
        )
    # Inside 4h purge window after last_inspected_outcome_utc must be rejected
    with pytest.raises(ValueError, match="boundary violation"):
        reg_real.assert_no_overlap(
            np.array(
                [reg_real.last_inspected_outcome_utc + 300], dtype=np.int64
            )
        )

    # Synthetic post-boundary snapshot with real frozen models (fits=0)
    t_start = reg_real.min_independent_origin_utc + 288 * 300
    n_pts = 350
    ev = [t_start - (300 - i) * 300 for i in range(n_pts)]
    av = list(ev)
    val = [125.0 + 15.0 * np.sin(i * 0.1) for i in range(n_pts)]
    snap = tmp_path / "snap_v_new"
    snap.mkdir()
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

    rep = run_new_export_evaluation(
        aegis_root,
        snapshot_dir=snap,
        mode="evaluate",
        registry=reg_real,
        out_dir=tmp_path / "new_eval_out",
        is_synthetic=True,
        persist_registry=False,
    )
    assert rep["status"] == "INSUFFICIENT_OBSERVATION_DURATION"
    assert rep["evidence_classification"] == "synthetic_fixture"
    assert rep["prospective_claim_permitted"] is False
    assert rep["fits"] == 0
    assert rep["recalibrations"] == 0
    assert rep["maturity"]["n_origins"] > 0
    assert "30m" in rep["by_horizon"] and "60m" in rep["by_horizon"]
