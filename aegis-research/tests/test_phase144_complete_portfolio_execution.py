"""Complete 11-component genuine synthetic portfolio execution (Phase 1.44)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from ml_research.phase141.reference_generator import (
    export_cross_language_reference_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OBS_SCRIPTS = REPO_ROOT / "aegis-observational" / "scripts"
PARITY_PKG = REPO_ROOT / "aegis-offline-parity"
PINNED_RECEIPT = (
    "94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4"
)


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


def _parity_bin() -> Path:
    res = subprocess.run(
        [
            "swift",
            "build",
            "--package-path",
            str(PARITY_PKG),
            "--show-bin-path",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    exe = Path(res.stdout.strip()) / "aegis-offline-parity"
    if not exe.exists():
        subprocess.run(
            ["swift", "build", "--package-path", str(PARITY_PKG)],
            check=True,
        )
    return exe


def _lgb_tree_to_native(tree_struct: dict[str, Any]) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []

    def visit(node: dict[str, Any]) -> int:
        idx = len(nodes)
        nodes.append({})
        if "leaf_value" in node:
            nodes[idx] = {"leafValue": float(node["leaf_value"])}
            return idx
        left = visit(node["left_child"])
        right = visit(node["right_child"])
        nodes[idx] = {
            "featureIndex": int(node["split_feature"]),
            "threshold": float(node["threshold"]),
            "defaultLeft": bool(node.get("default_left", True)),
            "decisionType": str(node.get("decision_type", "<=")),
            "leftChild": left,
            "rightChild": right,
        }
        return idx

    visit(tree_struct)
    return nodes


def _train_synth_booster(
    seed: int, n_features: int, n_horizons: int
) -> tuple[list[list[list[dict[str, Any]]]], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_train = rng.normal(0.0, 1.0, size=(32, n_features)).astype(np.float32)
    x_train[0, 0] = np.nan  # enable NaN missing-value routing in LightGBM
    x_eval = rng.normal(0.0, 1.0, size=(2, n_features)).astype(np.float32)
    x_eval[0, 0] = np.nan  # exercise missing-value routing
    horizon_trees: list[list[list[dict[str, Any]]]] = []
    preds = np.zeros((2, n_horizons), dtype=np.float64)
    for h in range(n_horizons):
        y = 110.0 + 5.0 * np.nan_to_num(x_train[:, h % n_features])
        ds = lgb.Dataset(x_train, label=y, free_raw_data=False)
        booster = lgb.train(
            {
                "objective": "regression",
                "num_leaves": 4,
                "min_data_in_leaf": 2,
                "learning_rate": 0.25,
                "verbosity": -1,
                "seed": seed + h,
            },
            ds,
            num_boost_round=2,
        )
        dump = booster.dump_model()
        horizon_trees.append(
            [
                _lgb_tree_to_native(t["tree_structure"])
                for t in dump["tree_info"]
            ]
        )
        preds[:, h] = booster.predict(x_eval)
    return horizon_trees, x_eval, preds


def _write_manifest(
    path: Path,
    *,
    manifest_id: str,
    role: str,
    graph_role: str,
    schema_id: str,
    feature_order: list[str],
    dep_id: str,
    horizons: list[int],
    preproc_id: str,
    cal_id: str = "none",
    res_id: str = "none",
) -> str:
    doc = {
        "freezeReceiptSHA256": PINNED_RECEIPT,
        "manifestIdentity": manifest_id,
        "componentRole": role,
        "graphRole": graph_role,
        "featureSchemaID": schema_id,
        "featureOrder": feature_order,
        "numericalDependencyID": dep_id,
        "horizonAssociation": horizons,
        "preprocessingID": preproc_id,
        "calibrationID": cal_id,
        "residualDependencyID": res_id,
        "referenceSampleID": "p144_full_portfolio_2_origins_v1",
        "isSyntheticFixture": True,
    }
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def test_complete_11_component_synthetic_portfolio_execution(
    tmp_path: Path,
) -> None:
    coreml_tmp = tmp_path / "coreml_export"
    subprocess.run(
        [
            sys.executable,
            str(OBS_SCRIPTS / "validate_coreml_lstm.py"),
            str(coreml_tmp),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    src_root = coreml_tmp / "lstm_typed_step_v1"
    dst_pkg = bundle_dir / "lstm_typed_step_v1_fp32.mlpackage"
    shutil.copytree(src_root / "lstm_typed_step_v1_fp32.mlpackage", dst_pkg)
    pkg_map, pkg_sha = _package_hashes(dst_pkg)

    npz = np.load(src_root / "reference_tensors.npz")
    x_windows = np.stack(
        [npz["fully_observed_input"][0], npz["missing_context_input"][0]],
        axis=0,
    ).astype(np.float64)
    py_lstm_all = np.stack(
        [npz["fully_observed_output"][0], npz["missing_context_output"][0]],
        axis=0,
    ).astype(np.float64)  # [2, 48, 3]
    py_lstm_q50 = py_lstm_all[:, :, 1]
    py_lstm_flat144 = py_lstm_all.reshape(2, 144)

    horizons_48 = [5 * (i + 1) for i in range(48)]
    feats_44 = [f"short_f_{i}" for i in range(44)]
    feats_72 = [f"ext_f_{i}" for i in range(72)]
    lstm_feats = [f"ch_{i}" for i in range(38)]

    artifacts_meta: list[dict[str, Any]] = []
    lgbm_inputs: dict[str, list[list[float | None]]] = {}
    ref_components: dict[str, dict[str, Any]] = {}
    feature_contracts: dict[str, list[str]] = {}

    def add_lgbm(
        cid: str,
        seed: int,
        n_feat: int,
        feats: list[str],
        horizons: list[int],
        role: str,
        graph_role: str,
        schema_id: str,
    ) -> np.ndarray:
        trees, x_ev, preds = _train_synth_booster(seed, n_feat, len(horizons))
        art_rel = f"{cid}.json"
        man_rel = f"{cid}.manifest.json"
        art_path = bundle_dir / art_rel
        art_path.write_text(
            json.dumps(
                {
                    "componentID": cid,
                    "featureOrder": feats,
                    "horizons": horizons,
                    "baseScore": 0.0,
                    "learningRate": 1.0,
                    "horizonTrees": trees,
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        man_sha = _write_manifest(
            bundle_dir / man_rel,
            manifest_id=f"{cid}_manifest_v1",
            role=role,
            graph_role=graph_role,
            schema_id=schema_id,
            feature_order=feats,
            dep_id="lightgbm_genuine_booster_v1",
            horizons=horizons,
            preproc_id=f"{schema_id}_preproc",
        )
        lgbm_inputs[cid] = [
            [None if np.isnan(v) else float(v) for v in row] for row in x_ev
        ]
        ref_components[cid] = {
            "horizons": horizons,
            "shape": [2, len(horizons)],
            "dtype": "float64",
            "values": preds.tolist(),
            "valid_mask": [[True] * len(horizons) for _ in range(2)],
        }
        feature_contracts[cid] = feats
        artifacts_meta.append(
            {
                "componentID": cid,
                "role": role,
                "artifactRelPath": art_rel,
                "manifestRelPath": man_rel,
                "expectedFreezeReceiptSHA256": PINNED_RECEIPT,
                "expectedManifestSHA256": man_sha,
                "expectedManifestIdentity": f"{cid}_manifest_v1",
                "expectedArtifactSHA256": _sha256_file(art_path),
                "expectedPackageFilesSHA256": None,
                "expectedComponentRole": role,
                "expectedGraphRole": graph_role,
                "expectedFeatureSchemaID": schema_id,
                "expectedFeatureOrder": feats,
                "expectedNumericalDependencyID": "lightgbm_genuine_booster_v1",
                "expectedHorizonAssociation": horizons,
                "expectedPreprocessingID": f"{schema_id}_preproc",
                "expectedCalibrationID": "none",
                "expectedResidualDependencyID": "none",
                "expectedReferenceSampleID": "p144_full_portfolio_2_origins_v1",
                "inputShape": [2, n_feat],
                "outputShape": [2, len(horizons)],
                "maxAllowedTolerance": 0.001,
            }
        )
        return preds

    # 1-4: Short-horizon dedicated models (44 features)
    add_lgbm(
        "phase1_3_30m", 11, 44, feats_44, [30],
        "short_horizon", "dedicated", "short_44_v1",
    )
    add_lgbm(
        "phase1_3_60m", 12, 44, feats_44, [60],
        "short_horizon", "dedicated", "short_44_v1",
    )
    add_lgbm(
        "phase1_5_30m", 13, 44, feats_44, [30],
        "short_horizon", "dedicated", "short_44_v1",
    )
    add_lgbm(
        "phase1_5_60m", 14, 44, feats_44, [60],
        "short_horizon", "dedicated", "short_44_v1",
    )

    # 5-6: Broad & Recent extended LightGBM (72 features, 48 horizons)
    py_broad = add_lgbm(
        "broad_lightgbm", 21, 72, feats_72, horizons_48,
        "extended_lgbm", "broad", "ext_72_v1",
    )
    py_recent = add_lgbm(
        "recent_lightgbm", 22, 72, feats_72, horizons_48,
        "extended_lgbm", "recent", "ext_72_v1",
    )

    # 8: Contextual LSTM (all 3 channels -> 144 columns)
    lstm_man_sha = _write_manifest(
        bundle_dir / "contextual_lstm.manifest.json",
        manifest_id="contextual_lstm_fp32_v1",
        role="contextual_lstm",
        graph_role="extended_ensemble_branch",
        schema_id="contextual_38ch_v1",
        feature_order=lstm_feats,
        dep_id="coreml_fp32_cpuonly_v1",
        horizons=list(range(1, 145)),
        preproc_id="contextual_288_zscore_v1",
    )
    ref_components["contextual_lstm"] = {
        "horizons": list(range(1, 145)),
        "shape": [2, 144],
        "dtype": "float64",
        "values": py_lstm_flat144.tolist(),
        "valid_mask": [[True] * 144 for _ in range(2)],
    }
    feature_contracts["contextual_lstm"] = lstm_feats
    artifacts_meta.append(
        {
            "componentID": "contextual_lstm",
            "role": "contextual_lstm",
            "artifactRelPath": "lstm_typed_step_v1_fp32.mlpackage",
            "manifestRelPath": "contextual_lstm.manifest.json",
            "expectedFreezeReceiptSHA256": PINNED_RECEIPT,
            "expectedManifestSHA256": lstm_man_sha,
            "expectedManifestIdentity": "contextual_lstm_fp32_v1",
            "expectedArtifactSHA256": pkg_sha,
            "expectedPackageFilesSHA256": pkg_map,
            "expectedComponentRole": "contextual_lstm",
            "expectedGraphRole": "extended_ensemble_branch",
            "expectedFeatureSchemaID": "contextual_38ch_v1",
            "expectedFeatureOrder": lstm_feats,
            "expectedNumericalDependencyID": "coreml_fp32_cpuonly_v1",
            "expectedHorizonAssociation": list(range(1, 145)),
            "expectedPreprocessingID": "contextual_288_zscore_v1",
            "expectedCalibrationID": "none",
            "expectedResidualDependencyID": "none",
            "expectedReferenceSampleID": "p144_full_portfolio_2_origins_v1",
            "inputShape": [1, 288, 38],
            "outputShape": [1, 48, 3],
            "maxAllowedTolerance": 0.001,
        }
    )

    # 7, 9, 10, 11: Derived portfolio graph nodes
    w_blend = np.linspace(0.3, 0.7, 48)
    cal_off = np.linspace(-0.5, 0.5, 48)
    mc_a = np.full(48, 1.5)
    mc_b = np.full(48, 0.25)
    mc_q = np.full(48, 1.8)

    py_parent = w_blend * py_broad + (1.0 - w_blend) * py_recent
    py_ext = 0.5 * py_parent + 0.5 * py_lstm_q50
    py_cal = py_ext + cal_off
    py_mc_hw = mc_q * np.maximum(
        mc_a + mc_b * np.abs(py_parent - py_lstm_q50), 1.0
    )

    param_bodies = {
        "parent_lightgbm": {
            "componentID": "parent_lightgbm",
            "dependencyID": "native_portfolio_graph_v1",
            "weights": w_blend.tolist(),
        },
        "extended_ensemble": {
            "componentID": "extended_ensemble",
            "dependencyID": "native_portfolio_graph_v1",
        },
        "calibrated_forecast": {
            "componentID": "calibrated_forecast",
            "dependencyID": "native_portfolio_graph_v1",
            "offsets": cal_off.tolist(),
            "pads": [0.0] * 48,
        },
        "method_c_uncertainty": {
            "componentID": "method_c_uncertainty",
            "dependencyID": "native_portfolio_graph_v1",
            "forecastComponentIDs": {
                "lgbm": "lgbm_parent",
                "lstm": "contextual_lstm",
            },
            "normalizationID": "sealed_epoch_sidecar",
            "intercepts": mc_a.tolist(),
            "slopes": mc_b.tolist(),
            "multipliers": mc_q.tolist(),
        },
    }
    for cid, arr, role in (
        ("parent_lightgbm", py_parent, "parent_aggregation"),
        ("extended_ensemble", py_ext, "extended_ensemble"),
        ("calibrated_forecast", py_cal, "calibrated_forecast"),
        ("method_c_uncertainty", py_mc_hw, "method_c_uncertainty"),
    ):
        c_art = bundle_dir / f"{cid}.params.json"
        c_art.write_text(json.dumps(param_bodies[cid]), encoding="utf-8")
        c_man_sha = _write_manifest(
            bundle_dir / f"{cid}.manifest.json",
            manifest_id=f"{cid}_manifest_v1",
            role=role,
            graph_role=role,
            schema_id="portfolio_48_v1",
            feature_order=["h"],
            dep_id="native_portfolio_graph_v1",
            horizons=horizons_48,
            preproc_id="upstream_derived",
        )
        ref_components[cid] = {
            "horizons": horizons_48,
            "shape": [2, 48],
            "dtype": "float64",
            "values": arr.tolist(),
            "valid_mask": [[True] * 48 for _ in range(2)],
        }
        feature_contracts[cid] = ["h"]
        artifacts_meta.append(
            {
                "componentID": cid,
                "role": role,
                "artifactRelPath": f"{cid}.params.json",
                "manifestRelPath": f"{cid}.manifest.json",
                "expectedFreezeReceiptSHA256": PINNED_RECEIPT,
                "expectedManifestSHA256": c_man_sha,
                "expectedManifestIdentity": f"{cid}_manifest_v1",
                "expectedArtifactSHA256": _sha256_file(c_art),
                "expectedPackageFilesSHA256": None,
                "expectedComponentRole": role,
                "expectedGraphRole": role,
                "expectedFeatureSchemaID": "portfolio_48_v1",
                "expectedFeatureOrder": ["h"],
                "expectedNumericalDependencyID": "native_portfolio_graph_v1",
                "expectedHorizonAssociation": horizons_48,
                "expectedPreprocessingID": "upstream_derived",
                "expectedCalibrationID": "none",
                "expectedResidualDependencyID": "none",
                "expectedReferenceSampleID": "p144_full_portfolio_2_origins_v1",
                "inputShape": [2, 48],
                "outputShape": [2, 48],
                "maxAllowedTolerance": 0.001,
            }
        )

    origin_ids = ["origin_1", "origin_2"]
    export_cross_language_reference_bundle(
        bundle_dir,
        sample_id="p144_full_portfolio_2_origins_v1",
        origin_ids=origin_ids,
        freeze_receipt_sha256=PINNED_RECEIPT,
        provenance="SYNTHETIC_REFERENCE_FIXTURE",
        components=ref_components,
        feature_contracts=feature_contracts,
    )

    desc = {
        "evidenceClassification": "synthetic_fixture",
        "referenceProvenance": "SYNTHETIC_REFERENCE_FIXTURE",
        "expectedFreezeReceiptSHA256": PINNED_RECEIPT,
        "expectedOriginIDs": origin_ids,
        "lstmComponentID": "contextual_lstm",
        "lstmInputName": "features",
        "lstmOutputName": "var_102",
        "lstmCompareAllThreeChannels": True,
        "lstmWindows": x_windows.tolist(),
        "lightgbmComponents": lgbm_inputs,
        "portfolioGraphParams": {
            "parentBlendWeights": w_blend.tolist(),
            "calibrationOffsets": cal_off.tolist(),
            "methodCIntercepts": mc_a.tolist(),
            "methodCSlopes": mc_b.tolist(),
            "methodCMultipliers": mc_q.tolist(),
        },
        "artifacts": artifacts_meta,
    }
    (bundle_dir / "execution_descriptor.json").write_text(
        json.dumps(desc), encoding="utf-8"
    )

    exe = _parity_bin()
    res = subprocess.run(
        [str(exe), "--execute-bundle", str(bundle_dir)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    report = json.loads(res.stdout)
    assert report["disposition"] == "SYNTHETIC_NATIVE_EXECUTION_PASS"
    assert len(report["executedComponents"]) == 11
    assert report["parityResult"]["status"] == "NUMERICAL_PARITY_PASS"
    assert report["parityResult"]["maxAbsError"] <= 0.001

    # Negative: tamper with a file inside .mlpackage -> failure
    (dst_pkg / "Manifest.json").write_text("{}", encoding="utf-8")
    tampered = subprocess.run(
        [str(exe), "--execute-bundle", str(bundle_dir)],
        capture_output=True,
        text=True,
    )
    assert tampered.returncode != 0
    t_rep = json.loads(tampered.stdout)
    assert t_rep["disposition"] == "ARTIFACT_AUTHENTICATION_FAILED"
