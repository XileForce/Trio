"""Phase 1.31 & 2AB: Frozen representation & boundary verification."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from ml_research.phase18.masking import mask_unobserved_treatments
from ml_research.phase19.graph import load_parent_graph
from ml_research.phase120.freeze_and_registry import (
    TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
    verify_research_freeze,
)
from ml_research.phase120.new_export_eval import run_new_export_evaluation
from ml_research.phase126.portfolio_and_contract_audit import (
    audit_restoration_and_contracts,
)
from ml_research.phase129.structural_audit import (
    EXTENDED_72_FEATURE_NAMES,
    SHORT_44_FEATURE_NAMES,
)

LIGHTWEIGHT_LIMITS = {
    "maxArtifactBytes": 16 * 1024 * 1024,
    "maxTotalNodes": 1_000_000,
    "maxNodesPerTree": 65_536,
    "maxDepth": 64,
    "maxFeatures": 128,
}


def verify_exact_schema_equality(aegis_root: Path) -> dict[str, Any]:
    """Verify exact ordered names across all frozen artifacts & kits."""
    root = Path(aegis_root).resolve()
    spec129 = json.loads(
        (
            root / "native_reference_kit/phase129_v1/structural_spec.json"
        ).read_text(encoding="utf-8")
    )
    spec130 = json.loads(
        (
            root / "native_reference_kit/phase130_v2/structural_spec.json"
        ).read_text(encoding="utf-8")
    )
    ep = root / "models_local/phase19_baseline_epoch"
    gb = load_parent_graph(ep / "lightgbm/broad_full_s6")
    gr = load_parent_graph(ep / "lightgbm/recent_60d_s1")
    sc = json.loads(
        (ep / "lstm/model.sidecar.json").read_text(encoding="utf-8")
    )

    exp_short = list(SHORT_44_FEATURE_NAMES)
    exp_ext = list(EXTENDED_72_FEATURE_NAMES)
    exp_cond = [*exp_ext, "horizon_minutes"]
    exp_res = list(spec129["extended_72"]["residual_input_names"])
    exp_seq = [c["name"] for c in spec129["contextual_lstm"]["channels"]]

    contradictions: list[str] = []
    if spec130["shortNames"] != exp_short:
        contradictions.append("phase130_v2.shortNames != SHORT_44")
    if spec130["extendedNames"] != exp_ext:
        contradictions.append("phase130_v2.extendedNames != EXTENDED_72")
    if spec130["sequenceNames"] != exp_seq:
        contradictions.append("phase130_v2.sequenceNames != CONTEXT_19")

    # Check 4 short-horizon bundles
    pos_44 = [f"Column_{i}" for i in range(len(exp_short))]
    pos_72 = [f"Column_{i}" for i in range(len(exp_ext))]
    pos_73 = [f"Column_{i}" for i in range(len(exp_cond))]
    pos_46 = [f"Column_{i}" for i in range(len(exp_res))]
    checked_short = checked_graphs = checked_boosters = 0

    for label, bdir in (
        ("frozen_phase1_3", root / "models_local/frozen_phase1_3"),
        ("phase15_epoch", root / "data_local/freeze/phase15_epoch"),
    ):
        for h in ("30m", "60m"):
            b = json.loads(
                (bdir / f"C1_NEAR_RT_{h}_LightGBM.bundle.json").read_text(
                    encoding="utf-8"
                )
            )
            checked_short += 1
            if b["feature_names"] != exp_short:
                contradictions.append(f"{label}_{h}.feature_names != SHORT_44")
            for head_k in ("pt_model_str", "lo_model_str", "hi_model_str"):
                fn = lgb.Booster(model_str=b[head_k]).feature_name()
                checked_boosters += 1
                if fn not in (exp_short, pos_44):
                    contradictions.append(f"{label}_{h}.{head_k} != SHORT_44")

    # Check broad & recent graphs + all 194 boosters
    for gname, g in (("broad_full_s6", gb), ("recent_60d_s1", gr)):
        checked_graphs += 1
        if g["feature_names"] != exp_ext:
            contradictions.append(f"{gname}.feature_names != EXTENDED_72")
        res_sel = [
            n for n, k in zip(g["feature_names"], g["residual_keep"]) if k
        ]
        if res_sel != exp_res:
            contradictions.append(f"{gname}.residual_keep != RESIDUAL_46")
        for idx, b in enumerate(g["independent"]):
            if b is not None:
                checked_boosters += 1
                if b.feature_name() not in (exp_ext, pos_72):
                    contradictions.append(f"{gname}.ind[{idx}] != EXTENDED_72")
        if g["conditioned"] is not None:
            checked_boosters += 1
            if g["conditioned"].feature_name() not in (exp_cond, pos_73):
                contradictions.append(f"{gname}.conditioned != EXTENDED_73")
        for idx, r in enumerate(g["residual"]):
            if r is not None:
                fn = lgb.Booster(model_str=r["booster_text"]).feature_name()
                checked_boosters += 1
                if fn not in (exp_res, pos_46):
                    contradictions.append(f"{gname}.res[{idx}] != RESIDUAL_46")

    if list(sc["names"]) != exp_seq:
        contradictions.append("lstm.sidecar.names != CONTEXT_19")

    return {
        "exact_equality_verified": len(contradictions) == 0,
        "contradictions": contradictions,
        "booster_internal_names_positional": True,
        "checked_short_bundles": checked_short,
        "checked_extended_graphs": checked_graphs,
        "checked_boosters_feature_names": checked_boosters,
        "checked_lstm_channels": len(sc["names"]),
    }


def _check_single_booster_bounds(
    booster: lgb.Booster, *, raw_text_bytes: int
) -> dict[str, Any]:
    d = booster.dump_model()
    trees = d.get("tree_info", [])
    total_nodes = 0
    max_tree_nodes = 0
    max_depth = 0
    nonfinite = 0
    lin = False
    decs: set[str] = set()
    miss: set[str] = set()
    dleft: set[bool] = set()

    def walk(node: dict[str, Any], dep: int = 0) -> int:
        nonlocal max_depth, nonfinite, lin
        if dep > max_depth:
            max_depth = dep
        cnt = 1
        if "split_index" in node:
            decs.add(str(node.get("decision_type")))
            miss.add(str(node.get("missing_type")))
            dleft.add(bool(node.get("default_left")))
            thr = node.get("threshold")
            if isinstance(thr, (int, float)) and not np.isfinite(thr):
                nonfinite += 1
            cnt += walk(node["left_child"], dep + 1)
            cnt += walk(node["right_child"], dep + 1)
        else:
            lv = node.get("leaf_value")
            if isinstance(lv, (int, float)) and not np.isfinite(lv):
                nonfinite += 1
            if "leaf_const" in node or "leaf_features" in node:
                lin = True
        return cnt

    for t in trees:
        tn = walk(t["tree_structure"], 0)
        total_nodes += tn
        max_tree_nodes = max(max_tree_nodes, tn)

    nfeat = len(d.get("feature_names", []))
    within_limits = (
        max_depth <= LIGHTWEIGHT_LIMITS["maxDepth"]
        and max_tree_nodes <= LIGHTWEIGHT_LIMITS["maxNodesPerTree"]
        and total_nodes <= LIGHTWEIGHT_LIMITS["maxTotalNodes"]
        and nfeat <= LIGHTWEIGHT_LIMITS["maxFeatures"]
        and raw_text_bytes <= LIGHTWEIGHT_LIMITS["maxArtifactBytes"]
        and nonfinite == 0
    )
    return {
        "trees": len(trees),
        "total_nodes": total_nodes,
        "max_tree_nodes": max_tree_nodes,
        "max_depth": max_depth,
        "n_features": nfeat,
        "raw_text_bytes": raw_text_bytes,
        "nonfinite_params": nonfinite,
        "objective": str(d.get("objective")),
        "format": str(d.get("version")),
        "decs": sorted(decs),
        "miss": sorted(miss),
        "dleft": sorted(dleft),
        "lin": lin,
        "cat": any("==" in x or "cat" in x.lower() for x in decs),
        "within_limits": within_limits,
    }


def verify_206_booster_bounds(aegis_root: Path) -> dict[str, Any]:
    """Verify all 206 retained boosters against LightweightModelLimits."""
    root = Path(aegis_root).resolve()
    ep = root / "models_local/phase19_baseline_epoch"
    results: list[dict[str, Any]] = []

    for gname in ("broad_full_s6", "recent_60d_s1"):
        g = load_parent_graph(ep / "lightgbm" / gname)
        for idx, (b, txt) in enumerate(
            zip(g["independent"], g["independent_text"])
        ):
            if b is not None:
                results.append(
                    _check_single_booster_bounds(
                        b, raw_text_bytes=len(txt.encode("utf-8"))
                    )
                )
        if g["conditioned"] is not None:
            results.append(
                _check_single_booster_bounds(
                    g["conditioned"],
                    raw_text_bytes=len(g["conditioned_text"].encode("utf-8")),
                )
            )
        for r in g["residual"]:
            if r is not None:
                txt = r["booster_text"]
                results.append(
                    _check_single_booster_bounds(
                        lgb.Booster(model_str=txt),
                        raw_text_bytes=len(txt.encode("utf-8")),
                    )
                )

    for bdir in (
        root / "models_local/frozen_phase1_3",
        root / "data_local/freeze/phase15_epoch",
    ):
        for h in ("30m", "60m"):
            b = json.loads(
                (bdir / f"C1_NEAR_RT_{h}_LightGBM.bundle.json").read_text(
                    encoding="utf-8"
                )
            )
            for hk in ("pt_model_str", "lo_model_str", "hi_model_str"):
                txt = b[hk]
                results.append(
                    _check_single_booster_bounds(
                        lgb.Booster(model_str=txt),
                        raw_text_bytes=len(txt.encode("utf-8")),
                    )
                )

    return {
        "total_boosters_checked": len(results),
        "all_within_lightweight_limits": all(
            r["within_limits"] for r in results
        ),
        "all_finite_params": all(r["nonfinite_params"] == 0 for r in results),
        "max_depth_observed": max(r["max_depth"] for r in results),
        "max_tree_nodes_observed": max(r["max_tree_nodes"] for r in results),
        "max_booster_nodes_observed": max(r["total_nodes"] for r in results),
        "max_raw_text_bytes_observed": max(
            r["raw_text_bytes"] for r in results
        ),
        "total_nodes_across_206": sum(r["total_nodes"] for r in results),
        "total_trees_across_206": sum(r["trees"] for r in results),
        "objectives": sorted({r["objective"] for r in results}),
        "format_versions": sorted({r["format"] for r in results}),
        "decision_types": sorted({x for r in results for x in r["decs"]}),
        "missing_types": sorted({x for r in results for x in r["miss"]}),
        "any_linear_leaves": any(r["lin"] for r in results),
        "any_categorical_splits": any(r["cat"] for r in results),
        "arm_c_candidate_width_exceeds_128": 132
        > LIGHTWEIGHT_LIMITS["maxFeatures"],
    }


def audit_short_horizon_contracts(aegis_root: Path) -> dict[str, Any]:
    """Audit all 4 short-horizon bundles/manifests against Phase 1.30 Swift."""
    root = Path(aegis_root).resolve()
    bundles: dict[str, Any] = {}
    for label, bdir in (
        ("frozen_phase1_3", root / "models_local/frozen_phase1_3"),
        ("phase15_epoch", root / "data_local/freeze/phase15_epoch"),
    ):
        for h in ("30m", "60m"):
            b = json.loads(
                (bdir / f"C1_NEAR_RT_{h}_LightGBM.bundle.json").read_text(
                    encoding="utf-8"
                )
            )
            m = json.loads(
                (bdir / f"C1_NEAR_RT_{h}_LightGBM.manifest_v2.json").read_text(
                    encoding="utf-8"
                )
            )
            g = b["gate"]
            bundles[f"{label}_{h}"] = {
                "bundle_format": b["format"],
                "n_features": len(b["feature_names"]),
                "requires_insulin": bool(g["requires_insulin"]),
                "n_ood_col_indices": len(g["ood_col_indices"]),
                "max_width_mgdl": float(g["max_width_mgdl"]),
                "abstention_cfg_keys": sorted(g["abstention_cfg"].keys()),
                "calibrator_keys": sorted(b["calibrator"].keys()),
                "manifest_has_artifact_hash": bool(m.get("artifact_hash")),
                "manifest_prohibited_for_treatment": bool(
                    m.get("prohibited_for_treatment")
                ),
            }
    return {
        "bundles": bundles,
        "all_requires_insulin_false": all(
            not v["requires_insulin"] for v in bundles.values()
        ),
        "swift_gap_requires_insulin_unmodeled": True,
        "swift_gap_abstention_note": (
            "SyntheticShortHorizon models bg_min/bg_max/max_cgm_age/ood_z/"
            "max_width/warmup/roc; future bundles with requires_insulin=True "
            "need an explicit insulin_coverage_code >= 2 gate."
        ),
    }


def audit_integrated_masking_boundary() -> dict[str, Any]:
    """Reproduce the historical Phase 1.31 audit (before native enforcement)."""
    names = list(EXTENDED_72_FEATURE_NAMES)
    row_unmasked = np.zeros((1, len(names)), dtype=np.float64)
    idx_cov = names.index("insulin_coverage_code")
    idx_carb = names.index("mins_since_last_carb")
    idx_iob = names.index("iob_u")
    idx_carbs_1h = names.index("carbs_g_1h")

    row_unmasked[0, idx_cov] = 1.0  # < 2 -> insulin must be masked
    row_unmasked[0, idx_carb] = 999.0  # >= 998 -> meals must be masked
    row_unmasked[0, idx_iob] = 3.5
    row_unmasked[0, idx_carbs_1h] = 45.0

    masked = mask_unobserved_treatments(row_unmasked, names)
    return {
        "python_masks_iob_when_cov_lt_2": bool(np.isnan(masked[0, idx_iob])),
        "python_masks_meal_when_carb_age_ge_998": bool(
            np.isnan(masked[0, idx_carbs_1h])
        ),
        "swift_native_graph_calls_maskPrepared_internally": False,
        "swift_caller_must_invoke_maskPrepared_first": True,
    }


def run_phase131_verification(aegis_root: Path) -> dict[str, Any]:
    """Run bounded Phase 1.31 verification and record stage runtimes."""
    root = Path(aegis_root).resolve()
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    fv = verify_research_freeze(root, verify_epoch_tree=True)
    timings["freeze_verify_sec"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    schemas = verify_exact_schema_equality(root)
    timings["schema_equality_sec"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    bounds = verify_206_booster_bounds(root)
    timings["booster_bounds_206_sec"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    short = audit_short_horizon_contracts(root)
    timings["short_horizon_audit_sec"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    restoration = audit_restoration_and_contracts(root, n_origins=32)
    timings["restoration_32_audit_sec"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    masking = audit_integrated_masking_boundary()
    readiness = run_new_export_evaluation(root, mode="check")
    timings["masking_and_readiness_sec"] = round(time.perf_counter() - t0, 3)

    return {
        "freeze": {
            "verified": fv["verified"],
            "receipt_matches_pinned": (
                fv["freeze_receipt_sha256"]
                == TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
            ),
            "n_verified_files": fv["n_verified_files"],
            "epoch_tree_verified": fv.get("epoch_tree_verified"),
        },
        "schema_equality": schemas,
        "booster_bounds_206": bounds,
        "short_horizon_contracts": short,
        "restoration_32_origins": restoration["restoration_32_origins"],
        "integrated_masking_boundary": masking,
        "independent_readiness": {
            "status": readiness["status"],
            "freeze_verified": readiness["freeze_verified"],
            "maturity": readiness["maturity"],
            "private_boundary_redacted": True,
        },
        "stage_timings_sec": timings,
    }
