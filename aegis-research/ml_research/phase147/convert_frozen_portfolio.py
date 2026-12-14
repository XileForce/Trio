"""Convert frozen Phase 1.20A portfolio artifacts for desktop verification.

Reads strictly from verified frozen sources under ``models_local/`` and
``data_local/`` after ``verify_research_freeze`` passes, and writes derived
desktop-only representations into a separate gitignored local directory
(default ``models_local/phase147_desktop_research/``) without modifying any
source artifact or creating mobile deployment targets.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

import coremltools as ct
import lightgbm as lgb
import numpy as np
import torch

from ml_research.config import Phase1Config
from ml_research.phase17.typed_channels import ModelSpec, build_model
from ml_research.phase18.artifacts import load_checkpoint
from ml_research.phase19.graph import load_parent_graph
from ml_research.phase115.reliability_estimator import (
    DisagreementReliabilityArtifact,
)
from ml_research.phase120.freeze_and_registry import (
    TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
    verify_research_freeze,
)
from ml_research.privacy import (
    assert_private_output_path,
    safe_open_private_output,
)

CONVERSION_SCHEMA = "aegis.phase147_desktop_conversion.v1"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _package_hashes(pkg_dir: Path) -> tuple[dict[str, str], str]:
    pkg_map: dict[str, str] = {}
    for p in sorted(pkg_dir.rglob("*")):
        if p.is_file() and not p.name.startswith("."):
            rel = p.relative_to(pkg_dir).as_posix()
            pkg_map[rel] = _sha256_file(p)
    canonical = "\n".join(f"{k}:{pkg_map[k]}" for k in sorted(pkg_map.keys()))
    return pkg_map, _sha256_bytes(canonical.encode("utf-8"))


def booster_to_native_trees(
    booster: lgb.Booster,
) -> tuple[list[list[dict[str, Any]]], int, int]:
    """Convert a LightGBM Booster to NativeTreeNode lists + tree/node counts."""
    dump = booster.dump_model()
    trees_out: list[list[dict[str, Any]]] = []
    node_count = 0

    for tree_info in dump["tree_info"]:
        nodes: list[dict[str, Any]] = []

        def visit(node: dict[str, Any]) -> int:
            idx = len(nodes)
            nodes.append({})
            if "leaf_value" in node:
                nodes[idx] = {"leafValue": float(node["leaf_value"])}
                return idx
            decision = str(node.get("decision_type", "<="))
            if decision != "<=":
                raise ValueError(
                    f"Unsupported LightGBM decision_type: {decision}"
                )
            left = visit(node["left_child"])
            right = visit(node["right_child"])
            nodes[idx] = {
                "featureIndex": int(node["split_feature"]),
                "threshold": float(node["threshold"]),
                "defaultLeft": bool(node.get("default_left", True)),
                "decisionType": decision,
                "leftChild": left,
                "rightChild": right,
            }
            return idx

        visit(tree_info["tree_structure"])
        trees_out.append(nodes)
        node_count += len(nodes)

    return trees_out, len(trees_out), node_count


def _extract_short_horizon_gate(
    bundle: dict[str, Any], cfg: Phase1Config
) -> dict[str, Any]:
    cal = bundle.get("calibrator", {})
    gate = bundle.get("gate", {})
    med = gate.get("train_median")
    scale = gate.get("train_scale")
    return {
        "conformalHalfPad": float(cal.get("q_hat", 0.0)),
        "maxIntervalWidth": (
            float(gate["max_width_mgdl"])
            if gate.get("max_width_mgdl") is not None
            else None
        ),
        "maxCgmAgeSec": float(cfg.abstention.max_cgm_age_sec),
        "oodBgMin": float(cfg.abstention.ood_bg_min),
        "oodBgMax": float(cfg.abstention.ood_bg_max),
        "oodZMax": float(cfg.abstention.ood_z_max),
        "requiresInsulin": bool(gate.get("requires_insulin", False)),
        "oodColIndices": [int(i) for i in gate.get("ood_col_indices", [])],
        "trainMedian": [float(v) for v in (med if med is not None else [])],
        "trainScale": [float(v) for v in (scale if scale is not None else [])],
    }


def _convert_short_horizon_bundle(
    cid: str,
    bundle_path: Path,
    manifest_path: Path,
    out_path: Path,
    cfg: Phase1Config,
) -> dict[str, Any]:
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    if bundle.get("format") != "aegis_lgbm_bundle_v2":
        raise ValueError(
            f"Unsupported short-horizon format: {bundle.get('format')}"
        )
    horizon_min = 30 if "30m" in cid else 60
    features = list(bundle["feature_names"])

    horizon_trees = []
    tree_total = 0
    node_total = 0
    for key in ("pt_model_str", "lo_model_str", "hi_model_str"):
        b = lgb.Booster(model_str=bundle[key])
        trees, t_cnt, n_cnt = booster_to_native_trees(b)
        horizon_trees.append(trees)
        tree_total += t_cnt
        node_total += n_cnt

    artifact = {
        "componentID": cid,
        "featureOrder": features,
        "horizons": [horizon_min],
        "baseScore": 0.0,
        "learningRate": 1.0,
        "abstentionContract": _extract_short_horizon_gate(bundle, cfg),
        "horizonTrees": horizon_trees,
    }
    raw = json.dumps(artifact, sort_keys=True).encode("utf-8")
    with safe_open_private_output(out_path, mode="wb") as f:
        f.write(raw)

    return {
        "component_id": cid,
        "source_paths": [str(bundle_path), str(manifest_path)],
        "source_sha256": {
            "bundle": _sha256_file(bundle_path),
            "manifest": _sha256_file(manifest_path),
        },
        "derived_path": str(out_path),
        "derived_sha256": _sha256_bytes(raw),
        "boosters": 3,
        "trees": tree_total,
        "nodes": node_total,
    }


def _convert_extended_graph(
    cid: str,
    graph_id: str,
    graph_dir: Path,
    out_path: Path,
) -> dict[str, Any]:
    g = load_parent_graph(graph_dir)
    horizons_48 = [5 * (i + 1) for i in range(48)]
    feats_72 = list(g["feature_names"])
    keep_mask = [bool(x) for x in g["residual_keep"]]

    boosters_cnt = 0
    trees_cnt = 0
    nodes_cnt = 0

    ind_trees = []
    for b in g["independent"]:
        t, tc, nc = booster_to_native_trees(b)
        ind_trees.append(t)
        boosters_cnt += 1
        trees_cnt += tc
        nodes_cnt += nc

    cond_trees, tc, nc = booster_to_native_trees(g["conditioned"])
    boosters_cnt += 1
    trees_cnt += tc
    nodes_cnt += nc

    res_branches = []
    for rb in g["residual"]:
        rb_booster = lgb.Booster(model_str=rb["booster_text"])
        rt, tc, nc = booster_to_native_trees(rb_booster)
        boosters_cnt += 1
        trees_cnt += tc
        nodes_cnt += nc
        res_branches.append(
            {
                "dependencyID": f"{cid}_res_v1",
                "imputer": [float(v) for v in rb["imputer_statistics"]],
                "mean": [float(v) for v in rb["scaler_mean"]],
                "scale": [float(v) for v in rb["scaler_scale"]],
                "coefficients": [float(v) for v in rb["ridge_coef"]],
                "intercept": float(rb["ridge_intercept"]),
                "trees": rt,
            }
        )

    artifact = {
        "componentID": cid,
        "graphID": graph_id,
        "featureOrder72": feats_72,
        "horizons": horizons_48,
        "keepMask72": keep_mask,
        "independentTrees": ind_trees,
        "conditionedTrees": cond_trees,
        "residualBranches": res_branches,
        "branchWeights": [[float(x) for x in row] for row in g["weights"]],
    }
    raw = json.dumps(artifact, sort_keys=True).encode("utf-8")
    with safe_open_private_output(out_path, mode="wb") as f:
        f.write(raw)

    return {
        "component_id": cid,
        "graph_id": graph_id,
        "derived_path": str(out_path),
        "derived_sha256": _sha256_bytes(raw),
        "boosters": boosters_cnt,
        "trees": trees_cnt,
        "nodes": nodes_cnt,
    }


def _convert_lstm_to_coreml_fp32(
    ckpt_path: Path,
    sidecar_path: Path,
    pkg_out: Path,
    sidecar_out: Path,
) -> dict[str, Any]:
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    spec = ModelSpec.from_dict(sidecar["spec"])
    net = build_model(spec)
    load_checkpoint(ckpt_path, net)
    net.eval()
    param_count = sum(int(p.numel()) for p in net.parameters())

    example = torch.zeros(
        (1, int(spec.context_length), int(spec.n_channels) * 2),
        dtype=torch.float32,
    )
    with torch.no_grad():
        traced = torch.jit.trace(net, example)
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(
                name="features", shape=example.shape, dtype=np.float32
            )
        ],
        compute_precision=ct.precision.FLOAT32,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
    )
    if pkg_out.exists():
        shutil.rmtree(pkg_out)
    mlmodel.save(str(pkg_out))
    pkg_map, pkg_sha = _package_hashes(pkg_out)

    sidecar_art = {
        "componentID": "contextual_lstm",
        "dependencyID": "coreml_fp32_cpuonly_v1",
        "contextLength": int(spec.context_length),
        "channelNames": list(sidecar["names"]),
        "targetScale": float(sidecar["target_scale"]),
        "targetCenter": float(sidecar["target_center"]),
    }
    sc_raw = json.dumps(sidecar_art, sort_keys=True, indent=2).encode("utf-8")
    with safe_open_private_output(sidecar_out, mode="wb") as f:
        f.write(sc_raw)

    return {
        "component_id": "contextual_lstm",
        "lstm_converted": True,
        "parameters": param_count,
        "source_ckpt_sha256": _sha256_file(ckpt_path),
        "source_sidecar_sha256": _sha256_file(sidecar_path),
        "derived_package_sha256": pkg_sha,
        "package_files_sha256": pkg_map,
        "derived_sidecar_sha256": _sha256_bytes(sc_raw),
    }


def convert_frozen_portfolio(
    aegis_root: Path,
    *,
    out_dir: Path | None = None,
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Convert all frozen Phase 1.20A artifacts to desktop representations."""
    t0 = time.perf_counter()
    freeze_res = verify_research_freeze(aegis_root)
    if (
        not freeze_res.get("verified")
        or not freeze_res.get("epoch_tree_verified")
        or freeze_res.get("freeze_receipt_sha256")
        != TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
    ):
        raise ValueError("TRUSTED_FREEZE_RECEIPT_VERIFICATION_FAILED")

    dest = assert_private_output_path(
        out_dir
        or (aegis_root / "models_local" / "phase147_desktop_research")
    )
    manifest_out = assert_private_output_path(
        dest / "conversion_provenance_manifest.json"
    )
    if not allow_overwrite and manifest_out.exists():
        raise FileExistsError(
            f"Refusing silent overwrite of converted artifacts in {dest}"
        )
    dest.mkdir(parents=True, exist_ok=True)

    cfg = Phase1Config()
    components: dict[str, Any] = {}
    total_boosters = 0
    total_trees = 0
    total_nodes = 0

    for cid, bdir, h_min in (
        ("phase1_3_30m", aegis_root / "models_local/frozen_phase1_3", 30),
        ("phase1_3_60m", aegis_root / "models_local/frozen_phase1_3", 60),
        ("phase1_5_30m", aegis_root / "data_local/freeze/phase15_epoch", 30),
        ("phase1_5_60m", aegis_root / "data_local/freeze/phase15_epoch", 60),
    ):
        h = f"{h_min}m"
        info = _convert_short_horizon_bundle(
            cid,
            bdir / f"C1_NEAR_RT_{h}_LightGBM.bundle.json",
            bdir / f"C1_NEAR_RT_{h}_LightGBM.manifest_v2.json",
            assert_private_output_path(dest / f"{cid}.json"),
            cfg,
        )
        components[cid] = info
        total_boosters += info["boosters"]
        total_trees += info["trees"]
        total_nodes += info["nodes"]

    ep = aegis_root / "models_local/phase19_baseline_epoch"
    for cid, gid, gdir in (
        ("broad_lightgbm", "broad_full_s6", ep / "lightgbm/broad_full_s6"),
        ("recent_lightgbm", "recent_60d_s1", ep / "lightgbm/recent_60d_s1"),
    ):
        info = _convert_extended_graph(
            cid,
            gid,
            gdir,
            assert_private_output_path(dest / f"{cid}.json"),
        )
        components[cid] = info
        total_boosters += info["boosters"]
        total_trees += info["trees"]
        total_nodes += info["nodes"]

    # Parent aggregation [48, 2]
    w_src = ep / "ensemble/parent_blend_weights.npy"
    w_arr = np.load(w_src)
    parent_art = {
        "componentID": "parent_lightgbm",
        "dependencyID": "parent_blend_dep_v1",
        "weightPairs": [[float(r[0]), float(r[1])] for r in w_arr],
    }
    p_raw = json.dumps(parent_art, sort_keys=True).encode("utf-8")
    p_out = assert_private_output_path(dest / "parent_lightgbm.params.json")
    with safe_open_private_output(p_out, mode="wb") as f:
        f.write(p_raw)
    components["parent_lightgbm"] = {
        "source_sha256": _sha256_file(w_src),
        "derived_sha256": _sha256_bytes(p_raw),
        "shape": list(w_arr.shape),
    }

    # Contextual LSTM (.pt -> Core ML FP32 .mlpackage + sidecar)
    components["contextual_lstm"] = _convert_lstm_to_coreml_fp32(
        ep / "lstm/model.pt",
        ep / "lstm/model.sidecar.json",
        assert_private_output_path(dest / "lstm_typed_step_v1_fp32.mlpackage"),
        assert_private_output_path(dest / "contextual_lstm.sidecar.json"),
    )

    # Calibration
    cal_src = ep / "calibration/equal_weight_baseline.npz"
    cal_npz = np.load(cal_src)
    cal_art = {
        "componentID": "calibrated_forecast",
        "dependencyID": "cal_48_dep_v1",
        "offsets": [float(v) for v in cal_npz["offsets"]],
        "pads": [float(v) for v in cal_npz["floor"]],
    }
    c_raw = json.dumps(cal_art, sort_keys=True).encode("utf-8")
    c_out = assert_private_output_path(
        dest / "calibrated_forecast.params.json"
    )
    with safe_open_private_output(c_out, mode="wb") as f:
        f.write(c_raw)
    components["calibrated_forecast"] = {
        "source_sha256": _sha256_file(cal_src),
        "derived_sha256": _sha256_bytes(c_raw),
    }

    # Method C
    mc_dir = aegis_root / "data_local/models/reliability_method_c_v2"
    rel_art = DisagreementReliabilityArtifact.load(mc_dir)
    mc_art = {
        "componentID": "method_c_uncertainty",
        "dependencyID": "method_c_dep_v1",
        "forecastComponentIDs": dict(rel_art.forecast_component_ids),
        "normalizationID": str(rel_art.normalization_id),
        "intercepts": [float(v) for v in rel_art.intercepts],
        "slopes": [float(v) for v in rel_art.disagreement_slopes],
        "multipliers": [float(v) for v in rel_art.conformal_multipliers],
    }
    m_raw = json.dumps(mc_art, sort_keys=True).encode("utf-8")
    m_out = assert_private_output_path(
        dest / "method_c_uncertainty.params.json"
    )
    with safe_open_private_output(m_out, mode="wb") as f:
        f.write(m_raw)
    components["method_c_uncertainty"] = {
        "derived_sha256": _sha256_bytes(m_raw),
    }

    manifest = {
        "schema_version": CONVERSION_SCHEMA,
        "freeze_receipt_sha256": TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
        "lightgbm_boosters": total_boosters,
        "lightgbm_trees": total_trees,
        "lightgbm_nodes": total_nodes,
        "lstm_converted": components["contextual_lstm"]["lstm_converted"],
        "lstm_parameters": components["contextual_lstm"]["parameters"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "components": components,
    }
    with safe_open_private_output(manifest_out, mode="wb") as f:
        f.write(json.dumps(manifest, sort_keys=True, indent=2).encode("utf-8"))
    return manifest


EXPECTED_CONVERTED_COMPONENTS: frozenset[str] = frozenset(
    {
        "phase1_3_30m",
        "phase1_3_60m",
        "phase1_5_30m",
        "phase1_5_60m",
        "broad_lightgbm",
        "recent_lightgbm",
        "parent_lightgbm",
        "contextual_lstm",
        "calibrated_forecast",
        "method_c_uncertainty",
    }
)


def verify_conversion_provenance(
    conv_dir: Path,
    *,
    expected_freeze_receipt: str = TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
) -> dict[str, Any]:
    """Verify converted desktop artifacts against provenance manifest."""
    man_path = conv_dir / "conversion_provenance_manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError(
            f"Missing conversion provenance manifest in {conv_dir}"
        )
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if man.get("schema_version") != CONVERSION_SCHEMA:
        raise ValueError(
            f"Unexpected conversion schema: {man.get('schema_version')}"
        )
    if man.get("freeze_receipt_sha256") != expected_freeze_receipt:
        raise ValueError("Conversion manifest freeze_receipt_sha256 mismatch")

    comps = man.get("components", {})
    if set(comps.keys()) != EXPECTED_CONVERTED_COMPONENTS:
        missing = sorted(EXPECTED_CONVERTED_COMPONENTS - set(comps.keys()))
        extra = sorted(set(comps.keys()) - EXPECTED_CONVERTED_COMPONENTS)
        raise ValueError(
            f"Incomplete or unexpected converted components: "
            f"missing={missing}, extra={extra}"
        )

    file_map = {
        "phase1_3_30m": "phase1_3_30m.json",
        "phase1_3_60m": "phase1_3_60m.json",
        "phase1_5_30m": "phase1_5_30m.json",
        "phase1_5_60m": "phase1_5_60m.json",
        "broad_lightgbm": "broad_lightgbm.json",
        "recent_lightgbm": "recent_lightgbm.json",
        "parent_lightgbm": "parent_lightgbm.params.json",
        "calibrated_forecast": "calibrated_forecast.params.json",
        "method_c_uncertainty": "method_c_uncertainty.params.json",
    }
    for cid, fname in file_map.items():
        fpath = conv_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing converted artifact: {fpath}")
        if _sha256_file(fpath) != comps[cid].get("derived_sha256"):
            raise ValueError(
                f"Converted artifact digest mismatch for {cid} ({fname})"
            )

    lstm = comps["contextual_lstm"]
    if not lstm.get("lstm_converted"):
        raise ValueError("LSTM conversion not marked complete")
    pkg_dir = conv_dir / "lstm_typed_step_v1_fp32.mlpackage"
    if not pkg_dir.is_dir():
        raise FileNotFoundError(f"Missing converted LSTM package: {pkg_dir}")
    actual_pkg_map, actual_pkg_sha = _package_hashes(pkg_dir)
    if actual_pkg_map != lstm.get("package_files_sha256") or (
        actual_pkg_sha != lstm.get("derived_package_sha256")
    ):
        raise ValueError("Converted LSTM .mlpackage digest mismatch")

    sidecar_path = conv_dir / "contextual_lstm.sidecar.json"
    if not sidecar_path.is_file() or _sha256_file(sidecar_path) != lstm.get(
        "derived_sidecar_sha256"
    ):
        raise ValueError("Converted LSTM sidecar digest mismatch")

    return man
