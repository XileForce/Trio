"""Phase 1.26 & 2W: Frozen portfolio verification & native contract audit."""

from __future__ import annotations

import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import pyarrow as pa
import sklearn
import torch

from ml_research.artifacts import load_frozen_bundle
from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.ingest import load_processed_tables
from ml_research.manifest import sha256_file
from ml_research.phase17.typed_channels import ModelSpec, build_model
from ml_research.phase18.artifacts import load_checkpoint
from ml_research.phase18.calibration48 import (
    apply_residual_offsets,
    apply_symmetric_interval,
)
from ml_research.phase18.labels import trajectory_targets
from ml_research.phase18.masking import mask_unobserved_treatments
from ml_research.phase18.restoration import blend_equal, predict_lstm
from ml_research.phase18.sequence_builder import IndexedSequenceBuilder
from ml_research.phase19.graph import (
    load_parent_graph,
    predict_blend,
    predict_components,
)
from ml_research.phase115.reliability_estimator import (
    DisagreementReliabilityArtifact,
)
from ml_research.phase119.audit_matrix import HORIZONS, _sha256_array
from ml_research.phase119.causal_features_125 import build_causal_125_features
from ml_research.phase119.run_phase119 import BOLUS_FEATURE_NAMES
from ml_research.phase120.freeze_and_registry import (
    TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
    verify_research_freeze,
)
from ml_research.phase120.new_export_eval import (
    _compute_full_scorecard,
    _save_pred,
    run_new_export_evaluation,
)
from ml_research.phase121.shadow_archive import (
    SHADOW_ARCHIVE_SCHEMA_V2,
    export_shadow_archive,
    verify_shadow_archive,
)


def _parity(
    a: np.ndarray, b: np.ndarray, *, min_finite_coverage: float = 0.99
) -> dict[str, Any]:
    fa, fb = np.isfinite(a), np.isfinite(b)
    mm = int(np.sum(fa != fb))
    both = fa & fb
    n_both = int(np.sum(both))
    cov = float(n_both / a.size) if a.size > 0 else 0.0
    mad = (
        float(np.max(np.abs(a[both] - b[both]))) if n_both > 0 else float("inf")
    )
    return {
        "mask_mismatches": mm,
        "n_finite_both": n_both,
        "finite_coverage_ratio": round(cov, 6),
        "max_abs_diff": round(mad, 6) if np.isfinite(mad) else None,
        "parity_ok": (
            mm == 0
            and n_both > 0
            and cov >= min_finite_coverage
            and mad <= 1e-4
        ),
    }


def collect_env_inventory(aegis_root: Path) -> dict[str, Any]:
    """Collect workspace, dependency, CUDA, dataset, and registry status."""
    root = Path(aegis_root).resolve()
    repo = root.parent
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    wsl_sw = subprocess.run(
        ["wsl", "-e", "bash", "-lc", "swift --version | head -n 1"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    reg_p = root / "data_local/reports/evaluation_history_registry_private.json"
    reg = (
        json.loads(reg_p.read_text(encoding="utf-8")) if reg_p.is_file() else {}
    )
    cuda_dev = None
    if torch.cuda.is_available():
        try:
            cuda_dev = torch.cuda.get_device_name(0)
        except Exception:
            cuda_dev = "cuda_unavailable_under_mask"
    return {
        "git_head": head,
        "windows_platform": platform.platform(),
        "wsl_swift": wsl_sw or "unavailable",
        "python_version": platform.python_version(),
        "dependencies": {
            "numpy": np.__version__,
            "lightgbm": lgb.__version__,
            "torch": torch.__version__,
            "polars": pl.__version__,
            "pyarrow": pa.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": cuda_dev,
        "processed_datasets": [
            d
            for d in ("data_local/processed", "data_local/processed_v2")
            if (root / d).is_dir()
        ],
        "prediction_archives": [
            d
            for d in (
                "data_local/phase114_real_eval",
                "data_local/phase119_predictions",
                "data_local/phase120_new_export_eval",
            )
            if (root / d).is_dir()
        ],
        "evaluation_registry_present": bool(
            "previously_inspected_target_cells" in reg
        ),
        "private_boundary_redacted": True,
    }


def audit_freeze_and_inventory(aegis_root: Path) -> dict[str, Any]:
    """Verify freeze receipt + sealed epoch and inventory 11 components."""
    root = Path(aegis_root).resolve()
    fv = verify_research_freeze(root, verify_epoch_tree=True)
    ep = root / "models_local/phase19_baseline_epoch"
    d13 = root / "models_local/frozen_phase1_3"
    d15 = root / "data_local/freeze/phase15_epoch"
    rel_dir = root / "data_local/models/reliability_method_c_v2"

    components = {
        "dedicated_short_phase1_3": {
            "30m_sha256": sha256_file(
                d13 / "C1_NEAR_RT_30m_LightGBM.bundle.json"
            ),
            "60m_sha256": sha256_file(
                d13 / "C1_NEAR_RT_60m_LightGBM.bundle.json"
            ),
            "contract": "44_features_causal_cgm_clock",
        },
        "dedicated_short_phase1_5_ref": {
            "30m_sha256": sha256_file(
                d15 / "C1_NEAR_RT_30m_LightGBM.bundle.json"
            ),
            "60m_sha256": sha256_file(
                d15 / "C1_NEAR_RT_60m_LightGBM.bundle.json"
            ),
            "contract": "44_features_causal_cgm_clock",
        },
        "broad_lgbm": {
            "graph_sha256": sha256_file(
                ep / "lightgbm/broad_full_s6/graph.json"
            ),
            "contract": "72_features_48_horizons_masked_treatments",
        },
        "recent_lgbm": {
            "graph_sha256": sha256_file(
                ep / "lightgbm/recent_60d_s1/graph.json"
            ),
            "contract": "72_features_48_horizons_masked_treatments",
        },
        "parent_lgbm_blend": {
            "weights_sha256": sha256_file(
                ep / "ensemble/parent_blend_weights.npy"
            ),
            "contract": "horizon_specific_blend_broad_recent",
        },
        "contextual_lstm": {
            "checkpoint_sha256": sha256_file(ep / "lstm/model.pt"),
            "sidecar_sha256": sha256_file(ep / "lstm/model.sidecar.json"),
            "contract": (
                "lstm_typed_step_v1_ctx288_19ch_19mask_38packed_31177params"
            ),
        },
        "raw_equal_weight_ensemble": {"weights": [0.5, 0.5]},
        "calibrated_equal_weight_ensemble": {
            "cal_sha256": sha256_file(
                ep / "calibration/equal_weight_baseline.npz"
            ),
            "contract": "48_residual_offsets_and_symmetric_floor_mgdl",
        },
        "arm_b_direct_lgbm": {
            "60m_sha256": sha256_file(
                root / "data_local/models/phase119_arm_b_v1/60m/model.txt"
            ),
            "contract": "125_features_horizons_30_60_120_240",
        },
        "arm_c_bolus_context_lgbm": {
            "60m_sha256": sha256_file(
                root / "data_local/models/phase119_arm_c_v1/60m/model.txt"
            ),
            "contract": "132_features_125base_plus_7bolus_glooko_v4",
        },
        "method_c_reliability_v2": {
            "manifest_sha256": sha256_file(rel_dir / "manifest.json"),
            "contract": (
                "48_horizon_disagreement_conformal_lgbm_parent_contextual_lstm"
            ),
        },
    }
    return {
        "freeze_verified": fv["verified"],
        "receipt_matches_pinned": (
            fv["freeze_receipt_sha256"]
            == TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
        ),
        "n_verified_files": fv["n_verified_files"],
        "n_components": len(components),
        "components": components,
    }


def audit_restoration_and_contracts(
    aegis_root: Path, *, n_origins: int = 32
) -> dict[str, Any]:
    """Verify 32-origin restoration parity and tree/LSTM contracts on CPU."""
    root = Path(aegis_root).resolve()
    ev_dir = root / "data_local/phase114_real_eval"
    prep = np.load(ev_dir / "artifacts/causal_prep.npz")
    origins = prep["origins"][:n_origins].astype(np.int64)
    ref_json = json.loads(
        (ev_dir / "artifacts/predictions_incumbent.json").read_text(
            encoding="utf-8"
        )
    )
    pc_dir = ev_dir / "prediction_cache"

    tbl = load_processed_tables(root / "data_local/processed_v2")
    cfg = Phase1Config()
    x_nat, n_nat, _ = build_feature_matrix(tbl, origins, cfg)
    nat_map = {n: i for i, n in enumerate(n_nat)}
    x_masked = mask_unobserved_treatments(x_nat, n_nat)
    win_288 = np.asarray(
        IndexedSequenceBuilder(tbl)
        .build(origins, contract="contextual", context_len=288)
        .values,
        dtype=np.float32,
    )

    ep = root / "models_local/phase19_baseline_epoch"
    broad_g = load_parent_graph(ep / "lightgbm/broad_full_s6")
    recent_g = load_parent_graph(ep / "lightgbm/recent_60d_s1")
    w_blend = np.load(ep / "ensemble/parent_blend_weights.npy")
    broad_48 = predict_components(broad_g, x_masked)["ensemble"]
    recent_48 = predict_components(recent_g, x_masked)["ensemble"]
    parent_48 = predict_blend(broad_48, recent_48, w_blend)

    sidecar = json.loads(
        (ep / "lstm/model.sidecar.json").read_text(encoding="utf-8")
    )
    lstm_48 = predict_lstm(
        ep / "lstm/model.pt", win_288, sidecar["names"], sidecar
    )
    raw_48 = blend_equal(parent_48, lstm_48)
    cal_npz = np.load(ep / "calibration/equal_weight_baseline.npz")
    cal_48 = apply_residual_offsets(raw_48, cal_npz["offsets"])
    cal_lo, cal_hi = apply_symmetric_interval(cal_48, cal_npz["floor"])
    cal_ref = np.load(ev_dir / "artifacts/calibrated.npz")

    rel_art = DisagreementReliabilityArtifact.load(
        root / "data_local/models/reliability_method_c_v2"
    )
    mc_out = rel_art.predict_uncertainty(
        parent_48,
        lstm_48,
        forecast_component_ids={
            "lgbm": "lgbm_parent",
            "lstm": "contextual_lstm",
        },
        normalization_id="sealed_epoch_sidecar",
    )
    mc_lo = cal_48 - mc_out["half_width"]
    mc_hi = cal_48 + mc_out["half_width"]

    restoration = {
        "broad_lgbm": _parity(
            broad_48,
            np.load(pc_dir / ref_json["cache_keys"]["broad"] / "median.npy")[
                :n_origins
            ],
        ),
        "recent_lgbm": _parity(
            recent_48,
            np.load(pc_dir / ref_json["cache_keys"]["recent"] / "median.npy")[
                :n_origins
            ],
        ),
        "parent_lgbm": _parity(
            parent_48,
            np.load(pc_dir / ref_json["cache_keys"]["parent"] / "median.npy")[
                :n_origins
            ],
        ),
        "contextual_lstm": _parity(
            lstm_48,
            np.load(pc_dir / ref_json["cache_keys"]["lstm"] / "median.npy")[
                :n_origins
            ],
        ),
        "raw_ensemble": _parity(
            raw_48,
            np.load(pc_dir / ref_json["cache_keys"]["ensemble"] / "median.npy")[
                :n_origins
            ],
        ),
        "calibrated_point": _parity(cal_48, cal_ref["point"][:n_origins]),
        "calibrated_low": _parity(cal_lo, cal_ref["low"][:n_origins]),
        "calibrated_high": _parity(cal_hi, cal_ref["high"][:n_origins]),
        "method_c_bounds_validation": {
            "valid_cells": int(np.sum(mc_out["valid_mask"])),
            "ordered_bounds": bool(
                np.all(mc_lo <= cal_48) and np.all(cal_48 <= mc_hi)
            ),
            "frozen_floor_positive": bool(np.all(cal_npz["floor"] > 0)),
        },
        "method_c_historical_parity": {
            "status": "NO_HISTORICAL_REFERENCE_ARRAY_AVAILABLE",
        },
    }

    # Verify LSTM checkpoint parameter count & architecture contract
    spec = ModelSpec.from_dict(sidecar["spec"])
    net = build_model(spec)
    load_checkpoint(ep / "lstm/model.pt", net)
    n_params = sum(int(p.numel()) for p in net.parameters())

    # Verify 125 & 132 feature contracts
    arm_b_meta = json.loads(
        (
            root / "data_local/models/phase119_arm_b_v1/60m/metadata.json"
        ).read_text(encoding="utf-8")
    )
    arm_c_meta = json.loads(
        (
            root / "data_local/models/phase119_arm_c_v1/60m/metadata.json"
        ).read_text(encoding="utf-8")
    )
    x_125 = build_causal_125_features(
        root, tbl, origins, arm_b_meta["feature_names"]
    )
    b13_dir = root / "models_local/frozen_phase1_3"
    b13 = load_frozen_bundle(
        b13_dir / "C1_NEAR_RT_60m_LightGBM.bundle.json",
        b13_dir / "C1_NEAR_RT_60m_LightGBM.manifest_v2.json",
        cfg,
    )
    contracts = {
        "short_horizon_44": len(b13.feature_names),
        "extended_parent_72": len(n_nat),
        "arm_b_direct_125": len(arm_b_meta["feature_names"]),
        "arm_c_bolus_132": len(arm_c_meta["feature_names"]),
        "bolus_addon_7_match": len(BOLUS_FEATURE_NAMES) == 7,
        "bolus_addon_7_exact_order": (
            arm_c_meta["feature_names"][125:] == list(BOLUS_FEATURE_NAMES)
        ),
        "x_125_matches_arm_b": (
            x_125.shape == (n_origins, 125)
            and arm_c_meta["feature_names"][:125] == arm_b_meta["feature_names"]
        ),
        "lstm_architecture": (
            sidecar["spec"].get("architecture")
            or sidecar["spec"].get("architecture_id")
            or type(net).__name__
        ),
        "lstm_context_length": int(spec.context_length),
        "lstm_n_channels": int(spec.n_channels),
        "lstm_packed_width": int(spec.n_channels) * 2,
        "lstm_parameters": n_params,
        "lstm_horizon_steps": int(lstm_48.shape[1]),
    }

    # Scratch COMPLETE_VERIFIED_BUNDLE cached evaluation parity
    ev_cgm = np.asarray(tbl["cgm"]["event_utc"], dtype=np.int64)
    val_cgm = np.asarray(tbl["cgm"]["glucose_mgdl"], dtype=np.float64)
    if ev_cgm.size > 1 and bool(np.any(ev_cgm[1:] < ev_cgm[:-1])):
        ord_i = np.argsort(ev_cgm, kind="mergesort")
        ev_cgm, val_cgm = ev_cgm[ord_i], val_cgm[ord_i]
    t48 = trajectory_targets(ev_cgm, val_cgm, origins, horizon=48).astype(
        np.float32
    )
    bg_now = x_nat[:, nat_map["bg_now"]].astype(np.float64)
    fv = verify_research_freeze(root)
    f_sha = fv["freeze_receipt_sha256"]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpd:
        out = Path(tmpd)
        preds_48 = {
            "broad_lgbm": broad_48.astype(np.float32),
            "recent_lgbm": recent_48.astype(np.float32),
            "parent_lgbm": parent_48.astype(np.float32),
            "contextual_lstm": lstm_48.astype(np.float32),
            "raw_ensemble": raw_48.astype(np.float32),
            "calibrated_ensemble": cal_48.astype(np.float32),
        }
        for cname, arr in preds_48.items():
            _save_pred(
                out / "predictions",
                cname,
                "new_export",
                "all_48",
                arr,
                origins,
                f_sha,
                embed_origins=True,
            )
        ab_p: dict[str, np.ndarray] = {}
        for hname, _ in HORIZONS:
            mp = (
                root
                / "data_local/models/phase119_arm_b_v1"
                / hname
                / "model.txt"
            )
            mb = lgb.Booster(model_file=str(mp))
            pb = mb.predict(x_125).astype(np.float32)
            ab_p[hname] = pb
            _save_pred(
                out / "predictions",
                "Arm_B_direct",
                "new_export",
                hname,
                pb,
                origins,
                sha256_file(mp),
                embed_origins=True,
            )
        sh_p: dict[str, np.ndarray] = {}
        for hname in ("30m", "60m"):
            art_p = (
                root
                / "models_local/frozen_phase1_3"
                / f"C1_NEAR_RT_{hname}_LightGBM.bundle.json"
            )
            bun = load_frozen_bundle(
                art_p,
                root
                / "models_local/frozen_phase1_3"
                / f"C1_NEAR_RT_{hname}_LightGBM.manifest_v2.json",
                cfg,
            )
            pt, _, _, abst, _ = bun.predict(
                x_nat[:, [nat_map[c] for c in bun.feature_names]]
            )
            ps = np.where(abst, np.nan, pt).astype(np.float32)
            sh_p[hname] = ps
            _save_pred(
                out / "predictions",
                "dedicated_short_lgbm",
                "new_export",
                hname,
                ps,
                origins,
                sha256_file(art_p),
                embed_origins=True,
            )

        np.savez(
            out / "predictions/calibrated_ensemble/new_export/intervals_48.npz",
            low=cal_lo.astype(np.float32),
            high=cal_hi.astype(np.float32),
        )
        np.savez(
            out / "predictions/Method_C_uncertainty_48.npz",
            low=mc_lo.astype(np.float32),
            high=mc_hi.astype(np.float32),
            half_width=mc_out["half_width"].astype(np.float32),
            err_hat=mc_out["err_hat"].astype(np.float32),
        )
        np.savez(
            out / "targets_48.npz",
            targets_48=t48,
            origins=origins,
            bg_now=bg_now,
        )
        (out / "targets_48_manifest.json").write_text(
            json.dumps(
                {
                    "targets_sha256": _sha256_array(t48),
                    "origins_sha256": _sha256_array(origins),
                    "bg_now_sha256": _sha256_array(bg_now),
                    "intervals_48_sha256": _sha256_array(
                        np.stack(
                            [
                                cal_lo.astype(np.float32),
                                cal_hi.astype(np.float32),
                            ],
                            axis=-1,
                        )
                    ),
                    "method_c_sha256": _sha256_array(
                        np.stack(
                            [
                                mc_lo.astype(np.float32),
                                mc_hi.astype(np.float32),
                                mc_out["half_width"].astype(np.float32),
                                mc_out["err_hat"].astype(np.float32),
                            ],
                            axis=-1,
                        )
                    ),
                    "freeze_receipt_sha256": f_sha,
                    "evaluation_protocol_id": fv["evaluation_protocol_id"],
                    "evidence_classification": "retrospective_scratch_replay",
                    "snapshot_id": "processed_v2",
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
            preds_48,
            ab_p,
            sh_p,
            t48,
            origins,
            bg_now,
            cal_lo.astype(np.float32),
            cal_hi.astype(np.float32),
            mc_lo.astype(np.float32),
            mc_hi.astype(np.float32),
            mc_out["err_hat"].astype(np.float32),
            0,
        )
        cached = run_new_export_evaluation(
            root, mode="evaluate-cached", out_dir=out, persist_registry=False
        )
        cached_parity = {
            "scope": "scratch_reproducibility_replay",
            "bundle_completeness": cached["bundle_completeness"],
            "fits": cached["fits"],
            "recalibrations": cached["recalibrations"],
            "inference_calls": cached["inference_calls"],
            "by_horizon_exact_match": cached["by_horizon"] == exp_by_h,
            "uncertainty_exact_match": cached["uncertainty_evaluation"]
            == exp_unc,
        }

    # Phase 1.25 archive compatibility & repeated-ID conflict check
    with tempfile.TemporaryDirectory() as tmpa:
        adir = Path(tmpa) / "p125_compat"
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
        export_shadow_archive(
            adir,
            [r1],
            snapshot_id="p125",
            schema_version=SHADOW_ARCHIVE_SCHEMA_V2,
            compress=False,
        )
        loaded_p125 = verify_shadow_archive(adir)
        r1_conflict = dict(
            r1,
            ml_forecasts={"30m": 116.0, "60m": 120.0},
            uncertainty={
                "30m": {"low": 101.0, "point": 116.0, "high": 131.0},
                "60m": {"low": 105.0, "point": 120.0, "high": 135.0},
            },
        )
        adir_c = Path(tmpa) / "p125_valid_alt"
        export_shadow_archive(
            adir_c,
            [r1_conflict],
            snapshot_id="p125_alt",
            schema_version=SHADOW_ARCHIVE_SCHEMA_V2,
            compress=False,
        )
        alt_valid = len(verify_shadow_archive(adir_c)) == 1
        conflict_rejected = False
        try:
            export_shadow_archive(
                adir,
                [r1, r1_conflict],
                snapshot_id="p125_dup",
                schema_version=SHADOW_ARCHIVE_SCHEMA_V2,
                compress=False,
            )
        except ValueError:
            conflict_rejected = True

    readiness = run_new_export_evaluation(root, mode="check")
    return {
        "restoration_32_origins": restoration,
        "contracts": contracts,
        "cached_scorecard_parity": cached_parity,
        "phase125_archive_compat": {
            "verified_count": len(loaded_p125),
            "conflict_record_individually_valid": alt_valid,
            "repeated_scenario_id_conflict_rejected": conflict_rejected,
        },
        "new_export_readiness": {
            "status": readiness["status"],
            "freeze_verified": readiness["freeze_verified"],
            "evaluation_registry_present": bool(
                readiness.get("min_independent_origin_utc") is not None
            ),
            "private_boundary_redacted": True,
            "maturity": readiness["maturity"],
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    aegis_dir = Path(__file__).resolve().parents[2]
    rep = {
        "environment": collect_env_inventory(aegis_dir),
        "freeze_and_inventory": audit_freeze_and_inventory(aegis_dir),
        "restoration_and_contracts": audit_restoration_and_contracts(aegis_dir),
        "audit_runtime_sec": round(time.perf_counter() - t0, 3),
    }
    out_p = aegis_dir / "data_local/reports/phase126_audit_private.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(rep, indent=2, sort_keys=True), encoding="utf-8"
    )
    print("Freeze verified:", rep["freeze_and_inventory"]["freeze_verified"])
    print(
        "Cached scorecard match:",
        rep["restoration_and_contracts"]["cached_scorecard_parity"][
            "by_horizon_exact_match"
        ],
    )
    print(
        "Readiness status:",
        rep["restoration_and_contracts"]["new_export_readiness"]["status"],
    )
    print("Runtime sec:", rep["audit_runtime_sec"])


if __name__ == "__main__":
    main()
