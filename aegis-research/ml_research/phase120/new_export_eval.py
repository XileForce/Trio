"""Phase 1.20A: Complete frozen-portfolio new-export evaluation runner.

Usage:
    uv run --directory aegis-research python -m
    ml_research.phase120.new_export_eval --mode check
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from ml_research.artifacts import load_frozen_bundle
from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.ingest import load_processed_tables
from ml_research.manifest import sha256_file
from ml_research.phase16.screen_data import candidate_origins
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
from ml_research.phase112.incremental_ingest import incremental_ingest_export
from ml_research.phase115.reliability_estimator import (
    DisagreementReliabilityArtifact,
    evaluate_uncertainty_method,
)
from ml_research.phase118.run_reassessment import fast_block_mae_diff_ci
from ml_research.phase119.audit_matrix import HORIZONS, _sha256_array
from ml_research.phase119.causal_features_125 import build_causal_125_features
from ml_research.phase119.run_phase119 import (
    _evaluate_horizon_models,
    _save_pred,
)
from ml_research.phase120.freeze_and_registry import (
    EvaluationHistoryRegistry,
    verify_research_freeze,
)

NEW_EXPORT_RUNNER_VERSION = "phase120a.new_export_eval.v2"
RETRO_MIN_DAYS = 14.0
RETRO_MIN_BLOCKS_6H = 20
PROSP_MIN_DAYS = 28.0
PROSP_MIN_BLOCKS_6H = 50


def _assess_maturity(origins: np.ndarray) -> dict[str, Any]:
    if origins.size == 0:
        return {
            "n_origins": 0,
            "span_days": 0.0,
            "n_blocks_6h": 0,
            "meets_retro_14d_20blocks": False,
            "meets_prospective_28d_50blocks": False,
        }
    span_days = round(float((origins[-1] - origins[0]) / 86400.0), 4)
    n_blocks = int(np.unique(origins // (6 * 3600)).size)
    return {
        "n_origins": int(origins.size),
        "span_days": span_days,
        "n_blocks_6h": n_blocks,
        "meets_retro_14d_20blocks": bool(
            span_days >= RETRO_MIN_DAYS and n_blocks >= RETRO_MIN_BLOCKS_6H
        ),
        "meets_prospective_28d_50blocks": bool(
            span_days >= PROSP_MIN_DAYS and n_blocks >= PROSP_MIN_BLOCKS_6H
        ),
    }


def _select_new_origins(
    cgm_tbl: dict[str, list[Any]],
    reg: EvaluationHistoryRegistry,
    *,
    reproduce_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ev = np.asarray(cgm_tbl["event_utc"], dtype=np.int64)
    val = np.asarray(cgm_tbl["glucose_mgdl"], dtype=np.float64)
    if ev.size > 1 and bool(np.any(ev[1:] < ev[:-1])):
        order = np.argsort(ev, kind="mergesort")
        ev, val = ev[order], val[order]
    grid = candidate_origins(ev, context_length=288, horizon=48, stride=1)
    if not reproduce_mode:
        grid = reg.filter_new_origins(grid)
    return grid, ev, val


def run_new_export_evaluation(
    aegis_root: Path,
    *,
    snapshot_dir: Path | None = None,
    export_xml: Path | None = None,
    mode: str = "check",
    registry: EvaluationHistoryRegistry | None = None,
    out_dir: Path | None = None,
    is_synthetic: bool = False,
    persist_registry: bool = True,
    reproduce_mode: bool = False,
) -> dict[str, Any]:
    """Evaluate complete frozen portfolio on post-boundary observations."""
    t0 = time.perf_counter()
    root = Path(aegis_root).resolve()

    try:
        freeze_ver = verify_research_freeze(root)
    except (FileNotFoundError, ValueError) as exc:
        return {
            "runner_version": NEW_EXPORT_RUNNER_VERSION,
            "status": "BLOCKED_BY_ARTIFACT_PROVENANCE",
            "reason": str(exc),
            "fits": 0,
            "recalibrations": 0,
            "inference_calls": 0,
            "runtime_sec": round(time.perf_counter() - t0, 3),
        }

    if mode == "report":
        pred_root = (
            Path(out_dir).resolve()
            if out_dir is not None
            else (root / "data_local/phase120_new_export_eval")
        )
        rep_p = pred_root / "new_export_eval_report.json"
        if not rep_p.is_file():
            raise FileNotFoundError(
                f"Missing report for --mode report: {rep_p}"
            )
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        rep["fits"] = 0
        rep["recalibrations"] = 0
        rep["inference_calls"] = 0
        rep["report_only_runtime_sec"] = round(time.perf_counter() - t0, 4)
        return rep

    if mode == "evaluate-cached":
        pred_root = (
            Path(out_dir).resolve()
            if out_dir is not None
            else (root / "data_local/phase120_new_export_eval")
        )
        rep_p = pred_root / "new_export_eval_report.json"
        if not rep_p.is_file():
            raise FileNotFoundError(
                f"Missing cached report for evaluate-cached: {rep_p}"
            )
        prev = json.loads(rep_p.read_text(encoding="utf-8"))
        if (
            prev.get("freeze_receipt_sha256")
            != freeze_ver["freeze_receipt_sha256"]
        ):
            raise ValueError("Cached report freeze_receipt_sha256 mismatch")
        exp_orig_sha = prev.get("new_origins_sha256")
        verified_bundles: list[str] = []
        cached_arrays: dict[str, np.ndarray] = {}
        for comp in (
            "broad_lgbm",
            "recent_lgbm",
            "parent_lgbm",
            "contextual_lstm",
            "raw_ensemble",
            "calibrated_ensemble",
        ):
            mp = (
                pred_root
                / f"predictions/{comp}/new_export/all_48.manifest.json"
            )
            ap = pred_root / f"predictions/{comp}/new_export/all_48.npz"
            if mp.is_file() and ap.is_file():
                mj = json.loads(mp.read_text(encoding="utf-8"))
                arr = np.load(ap)["pred"]
                if _sha256_array(arr) != mj.get("pred_sha256"):
                    raise ValueError(f"Cached {comp} checksum mismatch")
                if exp_orig_sha and mj.get("origins_sha256") != exp_orig_sha:
                    raise ValueError(f"Cached {comp} origins_sha256 mismatch")
                cached_arrays[comp] = arr
                verified_bundles.append(comp)
        for hname, _ in HORIZONS:
            mp = (
                pred_root
                / f"predictions/Arm_B_direct/new_export/{hname}.manifest.json"
            )
            ap = pred_root / f"predictions/Arm_B_direct/new_export/{hname}.npz"
            if mp.is_file() and ap.is_file():
                mj = json.loads(mp.read_text(encoding="utf-8"))
                arr = np.load(ap)["pred"]
                if _sha256_array(arr) != mj.get("pred_sha256"):
                    raise ValueError(
                        f"Cached Arm_B_direct {hname} checksum mismatch"
                    )
                if exp_orig_sha and mj.get("origins_sha256") != exp_orig_sha:
                    raise ValueError(
                        f"Cached Arm_B_direct {hname} origins mismatch"
                    )
                cached_arrays[f"Arm_B_direct_{hname}"] = arr
                verified_bundles.append(f"Arm_B_direct:{hname}")
        for hname in ("30m", "60m"):
            sh_dir = pred_root / "predictions/dedicated_short_lgbm/new_export"
            mp = sh_dir / f"{hname}.manifest.json"
            ap = (
                pred_root
                / f"predictions/dedicated_short_lgbm/new_export/{hname}.npz"
            )
            if mp.is_file() and ap.is_file():
                mj = json.loads(mp.read_text(encoding="utf-8"))
                arr = np.load(ap)["pred"]
                if _sha256_array(arr) != mj.get("pred_sha256"):
                    raise ValueError(
                        f"Cached dedicated_short {hname} checksum mismatch"
                    )
                cached_arrays[f"dedicated_short_{hname}"] = arr
                verified_bundles.append(f"dedicated_short:{hname}")
        if not verified_bundles:
            raise ValueError("No verified cached prediction bundles found")

        tgt_p = pred_root / "targets_48.npz"
        if tgt_p.is_file():
            t48 = np.load(tgt_p)["targets_48"]
            recalc: dict[str, Any] = {}
            for hname, step_idx in HORIZONS:
                y_h = t48[:, step_idx]
                h_row: dict[str, Any] = {}
                for comp in (
                    "broad_lgbm",
                    "recent_lgbm",
                    "parent_lgbm",
                    "contextual_lstm",
                    "raw_ensemble",
                    "calibrated_ensemble",
                ):
                    if comp in cached_arrays:
                        p_h = cached_arrays[comp][:, step_idx]
                        m = np.isfinite(y_h) & np.isfinite(p_h)
                        err = p_h[m] - y_h[m]
                        h_row[comp] = {
                            "n": int(np.sum(m)),
                            "mae": round(float(np.mean(np.abs(err))), 4)
                            if np.any(m)
                            else None,
                            "rmse": round(float(np.sqrt(np.mean(err**2))), 4)
                            if np.any(m)
                            else None,
                        }
                ab_k = f"Arm_B_direct_{hname}"
                if ab_k in cached_arrays:
                    p_h = cached_arrays[ab_k]
                    m = np.isfinite(y_h) & np.isfinite(p_h)
                    err = p_h[m] - y_h[m]
                    h_row["Arm_B_direct"] = {
                        "n": int(np.sum(m)),
                        "mae": round(float(np.mean(np.abs(err))), 4)
                        if np.any(m)
                        else None,
                        "rmse": round(float(np.sqrt(np.mean(err**2))), 4)
                        if np.any(m)
                        else None,
                    }
                sh_k = f"dedicated_short_{hname}"
                if sh_k in cached_arrays:
                    p_h = cached_arrays[sh_k]
                    m = np.isfinite(y_h) & np.isfinite(p_h)
                    err = p_h[m] - y_h[m]
                    h_row["dedicated_short_lgbm"] = {
                        "n": int(np.sum(m)),
                        "mae": round(float(np.mean(np.abs(err))), 4)
                        if np.any(m)
                        else None,
                        "rmse": round(float(np.sqrt(np.mean(err**2))), 4)
                        if np.any(m)
                        else None,
                    }
                recalc[hname] = h_row
            prev["recalculated_by_horizon"] = recalc

        prev["verified_cached_bundles"] = verified_bundles
        prev["fits"] = 0
        prev["recalibrations"] = 0
        prev["inference_calls"] = 0
        prev["evaluate_cached_runtime_sec"] = round(time.perf_counter() - t0, 4)
        return prev

    reg = registry or EvaluationHistoryRegistry.initialize_from_workspace(root)

    ingest_info: dict[str, Any] | None = None
    if export_xml is not None:
        snap_id = f"snap_{int(time.time())}"
        snap = (root / "data_local/processed_snapshots" / snap_id).resolve()
        ingest_info = incremental_ingest_export(
            export_xml,
            snap,
            previous_processed_dir=root / "data_local/processed_v2",
            snapshot_id=snap_id,
        )
    else:
        snap = (
            Path(snapshot_dir).resolve()
            if snapshot_dir is not None
            else (root / "data_local/processed_v2").resolve()
        )

    tbl = load_processed_tables(snap)
    new_origins, ev_sorted, val_sorted = _select_new_origins(
        tbl["cgm"], reg, reproduce_mode=reproduce_mode
    )
    if new_origins.size > 0:
        targets_48 = trajectory_targets(
            ev_sorted, val_sorted, new_origins, horizon=48
        )
        matured_60m = new_origins[np.isfinite(targets_48[:, 11])]
    else:
        targets_48 = np.empty((0, 48), dtype=np.float64)
        matured_60m = np.empty(0, dtype=np.int64)
    maturity = _assess_maturity(matured_60m)
    maturity["n_candidate_origins"] = int(new_origins.size)
    maturity["n_matured_60m_origins"] = int(matured_60m.size)

    if mode == "check":
        if matured_60m.size == 0:
            st = "READY_AWAITING_NEW_OBSERVATIONS"
        elif not maturity["meets_retro_14d_20blocks"]:
            st = "NEW_OBSERVATIONS_INSUFFICIENT_DURATION"
        else:
            st = "ELIGIBLE_RETROSPECTIVE_EVALUATION_AVAILABLE"
        return {
            "runner_version": NEW_EXPORT_RUNNER_VERSION,
            "status": st,
            "freeze_verified": True,
            "freeze_version": freeze_ver["freeze_version"],
            "freeze_receipt_sha256": freeze_ver["freeze_receipt_sha256"],
            "min_independent_origin_utc": reg.min_independent_origin_utc,
            "maturity": maturity,
            "fits": 0,
            "recalibrations": 0,
            "inference_calls": 0,
            "runtime_sec": round(time.perf_counter() - t0, 3),
        }

    if new_origins.size == 0:
        return {
            "runner_version": NEW_EXPORT_RUNNER_VERSION,
            "status": "READY_AWAITING_NEW_OBSERVATIONS",
            "freeze_verified": True,
            "maturity": maturity,
            "fits": 0,
            "recalibrations": 0,
            "inference_calls": 0,
            "runtime_sec": round(time.perf_counter() - t0, 3),
        }

    reg.assert_no_overlap(new_origins, reproduce_mode=reproduce_mode)

    # Build all 48 5-minute trajectory targets (5m..240m)
    targets_48 = trajectory_targets(
        ev_sorted, val_sorted, new_origins, horizon=48
    )
    complete_traj = np.all(np.isfinite(targets_48), axis=1)
    partial_traj = np.any(np.isfinite(targets_48), axis=1)

    # Compute shared representations ONCE
    p1_cfg = Phase1Config()
    x_nat, n_nat, _ = build_feature_matrix(tbl, new_origins, p1_cfg)
    nat_map = {n: i for i, n in enumerate(n_nat)}
    x_masked = mask_unobserved_treatments(x_nat, n_nat)

    seq_batch = IndexedSequenceBuilder(tbl).build(
        new_origins, contract="contextual", context_len=288
    )
    win_288 = np.asarray(seq_batch.values, dtype=np.float32)

    sc = json.loads(
        (
            root / "data_local/cache/phase19_wave2/selected_contract.json"
        ).read_text(encoding="utf-8")
    )
    sel_names = list(sc["selected_names"])
    x_125 = build_causal_125_features(root, tbl, new_origins, sel_names)
    bg_now = np.asarray(x_125[:, 0], dtype=np.float64)

    pred_root = (
        Path(out_dir).resolve()
        if out_dir is not None
        else (root / "data_local/phase120_new_export_eval")
    )
    pred_root.mkdir(parents=True, exist_ok=True)
    ep = root / "models_local/phase19_baseline_epoch"

    candidate_status: dict[str, str] = {}
    inference_calls = 0
    full_preds_48: dict[str, np.ndarray] = {}

    # 1. Broad, Recent, Parent LightGBM (48-step)
    broad_g = load_parent_graph(ep / "lightgbm/broad_full_s6")
    recent_g = load_parent_graph(ep / "lightgbm/recent_60d_s1")
    w_blend = np.load(ep / "ensemble/parent_blend_weights.npy")
    broad_48 = predict_components(broad_g, x_masked)["ensemble"]
    recent_48 = predict_components(recent_g, x_masked)["ensemble"]
    parent_48 = predict_blend(broad_48, recent_48, w_blend)
    full_preds_48["broad_lgbm"] = broad_48
    full_preds_48["recent_lgbm"] = recent_48
    full_preds_48["parent_lgbm"] = parent_48
    candidate_status["broad_lgbm"] = "EVALUATED"
    candidate_status["recent_lgbm"] = "EVALUATED"
    candidate_status["parent_lgbm"] = "EVALUATED"
    inference_calls += 2

    # 2. Contextual LSTM (48-step)
    sidecar = json.loads(
        (ep / "lstm/model.sidecar.json").read_text(encoding="utf-8")
    )
    lstm_48 = predict_lstm(
        ep / "lstm/model.pt", win_288, sidecar["names"], sidecar
    )
    full_preds_48["contextual_lstm"] = lstm_48
    candidate_status["contextual_lstm"] = "EVALUATED"
    inference_calls += 1

    # 3. Raw & Calibrated Equal-Weight Ensemble (48-step)
    raw_48 = blend_equal(parent_48, lstm_48)
    cal_npz = np.load(ep / "calibration/equal_weight_baseline.npz")
    cal_48 = apply_residual_offsets(raw_48, cal_npz["offsets"])
    cal_low_48, cal_high_48 = apply_symmetric_interval(cal_48, cal_npz["floor"])
    full_preds_48["raw_ensemble"] = raw_48
    full_preds_48["calibrated_ensemble"] = cal_48
    candidate_status["raw_ensemble"] = "EVALUATED"
    candidate_status["calibrated_ensemble"] = "EVALUATED"

    # 4. Arm B Direct LightGBM (30m-240m) & Dedicated Short (30m, 60m)
    arm_b_preds: dict[str, np.ndarray] = {}
    short_preds: dict[str, np.ndarray] = {}
    for hname, _ in HORIZONS:
        arm_b_txt = (
            root / "data_local/models/phase119_arm_b_v1" / hname / "model.txt"
        )
        arm_b_meta = json.loads(
            arm_b_txt.with_name("metadata.json").read_text(encoding="utf-8")
        )
        mb = lgb.Booster(model_file=str(arm_b_txt))
        pb = mb.predict(x_125).astype(np.float32)
        _save_pred(
            pred_root / "predictions",
            "Arm_B_direct",
            "new_export",
            hname,
            pb,
            new_origins,
            arm_b_meta["model_sha256"],
        )
        arm_b_preds[hname] = pb
        inference_calls += 1

        if hname in ("30m", "60m"):
            stem = f"C1_NEAR_RT_{hname}_LightGBM"
            art_p = (
                root / "models_local/frozen_phase1_3" / f"{stem}.bundle.json"
            )
            man_p = (
                root
                / "models_local/frozen_phase1_3"
                / f"{stem}.manifest_v2.json"
            )
            bundle = load_frozen_bundle(art_p, man_p, p1_cfg)
            pt, lo_q, hi_q, abstain, _ = bundle.predict(
                x_nat[:, [nat_map[c] for c in bundle.feature_names]]
            )
            ps = np.where(abstain, np.nan, pt).astype(np.float32)
            _save_pred(
                pred_root / "predictions",
                "dedicated_short_lgbm",
                "new_export",
                hname,
                ps,
                new_origins,
                sha256_file(art_p),
            )
            np.savez(
                pred_root
                / "predictions/dedicated_short_lgbm/new_export"
                / f"{hname}_details.npz",
                point=ps,
                q05=np.where(abstain, np.nan, lo_q).astype(np.float32),
                q95=np.where(abstain, np.nan, hi_q).astype(np.float32),
                abstain=np.asarray(abstain, dtype=bool),
            )
            short_preds[hname] = ps
            inference_calls += 1

    candidate_status["Arm_B_direct"] = "EVALUATED"
    candidate_status["dedicated_short_lgbm"] = "EVALUATED"

    # 5. Arm C Glooko v4 Bolus LightGBM (never infer coverage from CGM)
    # Without verified Glooko v4 bolus features + predictions, mark unavailable.
    candidate_status["Arm_C_glooko_v4"] = "UNAVAILABLE_REQUIRED_CONTEXT"

    # 6. Method C Adaptive Uncertainty strictly on Parent LGBM + Contextual LSTM
    rel_dir = root / "data_local/models/reliability_method_c_v2"
    rel_art = DisagreementReliabilityArtifact.load(rel_dir)
    mc_out = rel_art.predict_uncertainty(
        parent_48,
        lstm_48,
        forecast_component_ids={
            "lgbm": "lgbm_parent",
            "lstm": "contextual_lstm",
        },
        normalization_id="sealed_epoch_sidecar",
    )
    mc_low_48 = cal_48 - mc_out["half_width"]
    mc_high_48 = cal_48 + mc_out["half_width"]
    uncertainty_eval = {
        "calibrated_ensemble_frozen": evaluate_uncertainty_method(
            "calibrated_ensemble_frozen",
            targets_48,
            cal_48,
            cal_low_48,
            cal_high_48,
            parent_48,
            lstm_48,
            bg_now,
        ),
        "Method_C_reliability_v2": evaluate_uncertainty_method(
            "Method_C_reliability_v2",
            targets_48,
            cal_48,
            mc_low_48,
            mc_high_48,
            parent_48,
            lstm_48,
            bg_now,
            err_hat=mc_out["err_hat"],
        ),
    }
    candidate_status["Method_C_uncertainty"] = "EVALUATED"

    # Persist ALL 48-step ensemble, component & Method C bundles
    f_sha = freeze_ver["freeze_receipt_sha256"]
    for comp_name, arr48 in full_preds_48.items():
        _save_pred(
            pred_root / "predictions",
            comp_name,
            "new_export",
            "all_48",
            arr48.astype(np.float32),
            new_origins,
            f_sha,
        )
    np.savez(
        pred_root
        / "predictions/calibrated_ensemble/new_export/intervals_48.npz",
        low=cal_low_48.astype(np.float32),
        high=cal_high_48.astype(np.float32),
    )
    np.savez(
        pred_root / "predictions/Method_C_uncertainty_48.npz",
        low=mc_low_48.astype(np.float32),
        high=mc_high_48.astype(np.float32),
        half_width=mc_out["half_width"].astype(np.float32),
        err_hat=mc_out["err_hat"].astype(np.float32),
    )

    # Outcome-bearing 6h blocks (at least one finite 60m target)
    has_out_60 = np.isfinite(targets_48[:, 11])
    n_outcome_blocks_6h = (
        int(np.unique(new_origins[has_out_60] // (6 * 3600)).size)
        if np.any(has_out_60)
        else 0
    )
    maturity["n_outcome_blocks_6h"] = n_outcome_blocks_6h
    maturity["meets_retro_14d_20blocks"] = bool(
        maturity["span_days"] >= RETRO_MIN_DAYS
        and n_outcome_blocks_6h >= RETRO_MIN_BLOCKS_6H
    )

    # Build prespecified horizon scorecard (30m, 60m, 120m, 240m)
    by_horizon: dict[str, Any] = {}
    for hname, step in HORIZONS:
        models_h: dict[str, np.ndarray] = {
            k: v[:, step] for k, v in full_preds_48.items()
        }
        models_h["Arm_B_direct"] = arm_b_preds[hname]
        if hname in short_preds:
            models_h["dedicated_short_lgbm"] = short_preds[hname]
        h_res = _evaluate_horizon_models(models_h, targets_48[:, step], bg_now)
        paired_h: dict[str, Any] = {}
        if n_outcome_blocks_6h >= 5:
            for ref_n in (
                "dedicated_short_lgbm",
                "parent_lgbm",
                "calibrated_ensemble",
                "contextual_lstm",
            ):
                if ref_n in models_h:
                    paired_h[f"ArmB_minus_{ref_n}"] = {
                        f"{bh}h": fast_block_mae_diff_ci(
                            new_origins,
                            targets_48[:, step],
                            models_h[ref_n],
                            arm_b_preds[hname],
                            block_hours=bh,
                        )
                        for bh in (6, 12, 24)
                    }
        h_res["paired_comparisons"] = (
            paired_h if paired_h else "INSUFFICIENT_BLOCKS"
        )
        by_horizon[hname] = h_res

    ev_class = (
        "synthetic_fixture"
        if is_synthetic
        else (
            "reproduced_previously_inspected"
            if reproduce_mode
            else "new_retrospective_export_replay"
        )
    )
    overall_status = (
        "EVALUATED_RETROSPECTIVE_REPLAY"
        if maturity["meets_retro_14d_20blocks"]
        else "INSUFFICIENT_OBSERVATION_DURATION"
    )

    rep: dict[str, Any] = {
        "runner_version": NEW_EXPORT_RUNNER_VERSION,
        "status": overall_status,
        "evidence_classification": ev_class,
        "prospective_claim_permitted": False,
        "freeze_version": freeze_ver["freeze_version"],
        "freeze_receipt_sha256": freeze_ver["freeze_receipt_sha256"],
        "evaluation_protocol_id": freeze_ver["evaluation_protocol_id"],
        "ingest_info": ingest_info,
        "maturity": maturity,
        "trajectory_eligibility": {
            "n_origins": int(new_origins.size),
            "n_complete_48step_trajectories": int(np.sum(complete_traj)),
            "n_partial_only_trajectories": int(
                np.sum(partial_traj & (~complete_traj))
            ),
            "n_targets_finite_cells": int(np.sum(np.isfinite(targets_48))),
        },
        "candidate_status": candidate_status,
        "new_origins_sha256": _sha256_array(new_origins),
        "fits": 0,
        "recalibrations": 0,
        "inference_calls": inference_calls,
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "by_horizon": by_horizon,
        "uncertainty_evaluation": uncertainty_eval,
        "method_c_metadata_limitation": (
            "symbolic_component_ids_only_cryptographic_binding_via_freeze_receipt"
        ),
    }

    np.savez(
        pred_root / "targets_48.npz",
        targets_48=targets_48.astype(np.float32),
    )

    # Write durable report BEFORE advancing evaluation registry
    tmp = pred_root / "new_export_eval_report.json.tmp"
    tmp.write_text(json.dumps(rep, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, pred_root / "new_export_eval_report.json")

    if persist_registry and not is_synthetic:
        last_out = int(new_origins[-1] + 48 * 300)
        reg.record_completed_evaluation(
            snapshot_id=snap.name,
            protocol_id=freeze_ver["evaluation_protocol_id"],
            freeze_sha256=freeze_ver["freeze_receipt_sha256"],
            origins_utc=new_origins,
            last_outcome_utc=last_out,
            newly_matured_targets=int(np.sum(np.isfinite(targets_48))),
            corrected_historical_outcomes=0,
            evidence_classification=ev_class,
            reproduce_mode=reproduce_mode,
        )
    return rep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot-dir", type=Path, default=None)
    parser.add_argument("--export-xml", type=Path, default=None)
    parser.add_argument(
        "--mode",
        choices=("check", "evaluate", "evaluate-cached", "report"),
        default="check",
    )
    parser.add_argument("--reproduce", action="store_true")
    args = parser.parse_args()
    aegis_dir = Path(__file__).resolve().parents[2]
    res = run_new_export_evaluation(
        aegis_dir,
        snapshot_dir=args.snapshot_dir,
        export_xml=args.export_xml,
        mode=args.mode,
        reproduce_mode=args.reproduce,
    )
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
