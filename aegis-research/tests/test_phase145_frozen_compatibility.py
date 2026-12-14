"""Phase 1.45 frozen-compatibility & full output-channel parity tests."""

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


def _train_trees(
    rng: np.random.Generator,
    x_train: np.ndarray,
    y: np.ndarray,
    seed: int,
) -> tuple[lgb.Booster, list[list[dict[str, Any]]]]:
    ds = lgb.Dataset(x_train, label=y, free_raw_data=False)
    booster = lgb.train(
        {
            "objective": "regression",
            "num_leaves": 4,
            "min_data_in_leaf": 2,
            "learning_rate": 0.25,
            "verbosity": -1,
            "seed": seed,
        },
        ds,
        num_boost_round=2,
    )
    dump = booster.dump_model()
    return booster, [
        _lgb_tree_to_native(t["tree_structure"]) for t in dump["tree_info"]
    ]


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
        "referenceSampleID": "p145_full_channels_2_origins_v1",
        "isSyntheticFixture": True,
    }
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def test_frozen_compatible_full_channels_and_authenticated_params(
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
    ext_inputs: dict[str, list[list[float | None]]] = {}
    ref_components: dict[str, dict[str, Any]] = {}
    feature_contracts: dict[str, list[str]] = {}

    # 1-4: Short-horizon 3-quantile models (point, low, high)
    rng = np.random.default_rng(145)
    for cid, seed, h_val in (
        ("phase1_3_30m", 101, 30),
        ("phase1_3_60m", 102, 60),
        ("phase1_5_30m", 103, 30),
        ("phase1_5_60m", 104, 60),
    ):
        x_tr = rng.normal(0.0, 1.0, size=(32, 44)).astype(np.float32)
        x_tr[0, 0] = np.nan
        x_ev = rng.normal(0.0, 1.0, size=(2, 44)).astype(np.float32)
        x_ev[0, 0] = np.nan
        b_pt, t_pt = _train_trees(
            rng, x_tr, 115.0 + 4.0 * np.nan_to_num(x_tr[:, 0]), seed
        )
        b_lo, t_lo = _train_trees(
            rng, x_tr, 100.0 + 4.0 * np.nan_to_num(x_tr[:, 0]), seed + 10
        )
        b_hi, t_hi = _train_trees(
            rng, x_tr, 130.0 + 4.0 * np.nan_to_num(x_tr[:, 0]), seed + 20
        )
        preds_3ch = np.stack(
            [b_pt.predict(x_ev), b_lo.predict(x_ev), b_hi.predict(x_ev)],
            axis=1,
        )
        art_rel = f"{cid}.json"
        man_rel = f"{cid}.manifest.json"
        art_path = bundle_dir / art_rel
        art_path.write_text(
            json.dumps(
                {
                    "componentID": cid,
                    "featureOrder": feats_44,
                    "horizons": [h_val],
                    "baseScore": 0.0,
                    "learningRate": 1.0,
                    "horizonTrees": [t_pt, t_lo, t_hi],
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        man_sha = _write_manifest(
            bundle_dir / man_rel,
            manifest_id=f"{cid}_manifest_v1",
            role="short_horizon",
            graph_role="dedicated",
            schema_id="short_44_v1",
            feature_order=feats_44,
            dep_id="lightgbm_3quantile_v1",
            horizons=[h_val],
            preproc_id="short_44_preproc",
        )
        lgbm_inputs[cid] = [
            [None if np.isnan(v) else float(v) for v in row] for row in x_ev
        ]
        ref_components[cid] = {
            "horizons": [h_val],
            "output_channels": ["point", "low", "high"],
            "shape": [2, 3],
            "dtype": "float64",
            "values": preds_3ch.tolist(),
            "valid_mask": [[True, True, True], [True, True, True]],
        }
        feature_contracts[cid] = feats_44
        artifacts_meta.append(
            {
                "componentID": cid,
                "role": "short_horizon",
                "artifactRelPath": art_rel,
                "manifestRelPath": man_rel,
                "expectedFreezeReceiptSHA256": PINNED_RECEIPT,
                "expectedManifestSHA256": man_sha,
                "expectedManifestIdentity": f"{cid}_manifest_v1",
                "expectedArtifactSHA256": _sha256_file(art_path),
                "expectedPackageFilesSHA256": None,
                "expectedComponentRole": "short_horizon",
                "expectedGraphRole": "dedicated",
                "expectedFeatureSchemaID": "short_44_v1",
                "expectedFeatureOrder": feats_44,
                "expectedNumericalDependencyID": "lightgbm_3quantile_v1",
                "expectedHorizonAssociation": [h_val],
                "expectedOutputChannels": ["point", "low", "high"],
                "expectedPreprocessingID": "short_44_preproc",
                "expectedCalibrationID": "none",
                "expectedResidualDependencyID": "none",
                "expectedReferenceSampleID": "p145_full_channels_2_origins_v1",
                "inputShape": [2, 44],
                "outputShape": [2, 3],
                "maxAllowedTolerance": 0.001,
            }
        )

    # 5-6: Broad & Recent 3-branch extended LightGBM graphs (72/73/46)
    keep_mask = [i < 46 for i in range(72)]
    ext_preds: dict[str, np.ndarray] = {}
    for cid, seed, graph_id in (
        ("broad_lightgbm", 201, "broad_full_s6"),
        ("recent_lightgbm", 202, "recent_60d_s1"),
    ):
        x_tr72 = rng.normal(0.0, 1.0, size=(32, 72)).astype(np.float32)
        x_ev72 = rng.normal(0.0, 1.0, size=(2, 72)).astype(np.float32)
        ind_trees, ind_preds = [], np.zeros((2, 48), dtype=np.float64)
        for h_idx in range(48):
            b, t = _train_trees(
                rng,
                x_tr72,
                110.0 + 3.0 * x_tr72[:, h_idx % 72],
                seed + h_idx,
            )
            ind_trees.append(t)
            ind_preds[:, h_idx] = b.predict(x_ev72)

        # Conditioned booster on 73 features (72 + horizon_minutes)
        x_tr73 = np.column_stack(
            [x_tr72, np.full(32, 60.0, dtype=np.float32)]
        )
        b_cond, cond_trees = _train_trees(
            rng, x_tr73, 105.0 + 0.1 * x_tr73[:, 72], seed + 500
        )
        cond_preds = np.column_stack(
            [
                b_cond.predict(
                    np.column_stack(
                        [x_ev72, np.full(2, float(h), dtype=np.float32)]
                    )
                )
                for h in horizons_48
            ]
        )

        # 46-feature standardized linear + residual booster
        imp = np.zeros(46, dtype=np.float64)
        mean = np.zeros(46, dtype=np.float64)
        scale = np.ones(46, dtype=np.float64)
        coef = np.array([1.5] + [0.0] * 45, dtype=np.float64)
        intercept = 2.0
        res_branches = []
        res_preds = np.zeros((2, 48), dtype=np.float64)
        b_res, t_res = _train_trees(
            rng, x_tr72[:, :46], 100.0 + x_tr72[:, 0], seed + 900
        )
        rb_pred_base = b_res.predict(x_ev72[:, :46])
        for h_idx in range(48):
            res_branches.append(
                {
                    "dependencyID": f"{cid}_res_v1",
                    "imputer": imp.tolist(),
                    "mean": mean.tolist(),
                    "scale": scale.tolist(),
                    "coefficients": coef.tolist(),
                    "intercept": intercept,
                    "trees": t_res,
                }
            )
            dot = ((x_ev72[:, :46].astype(np.float64) - mean) / scale) @ coef
            res_preds[:, h_idx] = dot + intercept + rb_pred_base

        bw = [[0.5, 0.25, 0.25] for _ in range(48)]
        blended = 0.5 * ind_preds + 0.25 * cond_preds + 0.25 * res_preds
        ext_preds[cid] = blended

        art_rel = f"{cid}.json"
        man_rel = f"{cid}.manifest.json"
        art_path = bundle_dir / art_rel
        art_path.write_text(
            json.dumps(
                {
                    "componentID": cid,
                    "graphID": graph_id,
                    "featureOrder72": feats_72,
                    "horizons": horizons_48,
                    "keepMask72": keep_mask,
                    "independentTrees": ind_trees,
                    "conditionedTrees": cond_trees,
                    "residualBranches": res_branches,
                    "branchWeights": bw,
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        man_sha = _write_manifest(
            bundle_dir / man_rel,
            manifest_id=f"{cid}_graph_v1",
            role="extended_lgbm",
            graph_role=graph_id,
            schema_id="ext_72_v1",
            feature_order=feats_72,
            dep_id=f"{cid}_3branch_v1",
            horizons=horizons_48,
            preproc_id="ext_72_preproc",
            res_id=f"{cid}_res_v1",
        )
        ext_inputs[cid] = [
            [float(v) for v in row] for row in x_ev72
        ]
        ref_components[cid] = {
            "horizons": horizons_48,
            "output_channels": ["point"],
            "shape": [2, 48],
            "dtype": "float64",
            "values": blended.tolist(),
            "valid_mask": [[True] * 48 for _ in range(2)],
        }
        feature_contracts[cid] = feats_72
        artifacts_meta.append(
            {
                "componentID": cid,
                "role": "extended_lgbm",
                "artifactRelPath": art_rel,
                "manifestRelPath": man_rel,
                "expectedFreezeReceiptSHA256": PINNED_RECEIPT,
                "expectedManifestSHA256": man_sha,
                "expectedManifestIdentity": f"{cid}_graph_v1",
                "expectedArtifactSHA256": _sha256_file(art_path),
                "expectedPackageFilesSHA256": None,
                "expectedComponentRole": "extended_lgbm",
                "expectedGraphRole": graph_id,
                "expectedFeatureSchemaID": "ext_72_v1",
                "expectedFeatureOrder": feats_72,
                "expectedNumericalDependencyID": f"{cid}_3branch_v1",
                "expectedHorizonAssociation": horizons_48,
                "expectedOutputChannels": ["point"],
                "expectedPreprocessingID": "ext_72_preproc",
                "expectedCalibrationID": "none",
                "expectedResidualDependencyID": f"{cid}_res_v1",
                "expectedReferenceSampleID": "p145_full_channels_2_origins_v1",
                "inputShape": [2, 72],
                "outputShape": [2, 48],
                "maxAllowedTolerance": 0.001,
            }
        )

    # 8: Contextual LSTM with explicit horizons 5..240 & explicit 3 channels
    lstm_man_sha = _write_manifest(
        bundle_dir / "contextual_lstm.manifest.json",
        manifest_id="contextual_lstm_fp32_v1",
        role="contextual_lstm",
        graph_role="extended_ensemble_branch",
        schema_id="contextual_38ch_v1",
        feature_order=lstm_feats,
        dep_id="coreml_fp32_cpuonly_v1",
        horizons=horizons_48,
        preproc_id="contextual_288_zscore_v1",
    )
    ref_components["contextual_lstm"] = {
        "horizons": horizons_48,
        "output_channels": ["q05", "q50", "q95"],
        "shape": [2, 48, 3],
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
            "expectedHorizonAssociation": horizons_48,
            "expectedOutputChannels": ["q05", "q50", "q95"],
            "expectedPreprocessingID": "contextual_288_zscore_v1",
            "expectedCalibrationID": "none",
            "expectedResidualDependencyID": "none",
            "expectedReferenceSampleID": "p145_full_channels_2_origins_v1",
            "inputShape": [1, 288, 38],
            "outputShape": [1, 48, 3],
            "maxAllowedTolerance": 0.001,
        }
    )

    # 7, 9, 10, 11: Authenticated on-disk parameter artifacts + full channels
    w_blend = np.linspace(0.3, 0.7, 48)
    cal_off = np.linspace(-0.5, 0.5, 48)
    cal_pads = np.full(48, 12.0)
    mc_a = np.full(48, 1.5)
    mc_b = np.full(48, 0.25)
    mc_q = np.full(48, 1.8)

    py_parent = (
        w_blend * ext_preds["broad_lightgbm"]
        + (1.0 - w_blend) * ext_preds["recent_lightgbm"]
    )
    py_ext = 0.5 * py_parent + 0.5 * py_lstm_q50
    py_cal_pt = py_ext + cal_off
    py_cal_lo = py_cal_pt - cal_pads
    py_cal_hi = py_cal_pt + cal_pads
    py_cal_3ch = np.stack(
        [py_cal_pt, py_cal_lo, py_cal_hi], axis=2
    ).reshape(2, 144)

    py_mc_hw = mc_q * np.maximum(
        mc_a + mc_b * np.abs(py_parent - py_lstm_q50), 1.0
    )
    py_mc_lo = py_cal_pt - py_mc_hw
    py_mc_hi = py_cal_pt + py_mc_hw
    py_mc_3ch = np.stack([py_mc_hw, py_mc_lo, py_mc_hi], axis=2).reshape(2, 144)

    param_specs = [
        (
            "parent_lightgbm",
            "parent_aggregation",
            "parent_blend_dep_v1",
            ["point"],
            [2, 48],
            py_parent,
            {
                "componentID": "parent_lightgbm",
                "dependencyID": "parent_blend_dep_v1",
                "weights": w_blend.tolist(),
            },
        ),
        (
            "extended_ensemble",
            "extended_ensemble",
            "equal_5050_dep_v1",
            ["point"],
            [2, 48],
            py_ext,
            {
                "componentID": "extended_ensemble",
                "dependencyID": "equal_5050_dep_v1",
            },
        ),
        (
            "calibrated_forecast",
            "calibrated_forecast",
            "cal_48_dep_v1",
            ["point", "low", "high"],
            [2, 48, 3],
            py_cal_3ch,
            {
                "componentID": "calibrated_forecast",
                "dependencyID": "cal_48_dep_v1",
                "offsets": cal_off.tolist(),
                "pads": cal_pads.tolist(),
            },
        ),
        (
            "method_c_uncertainty",
            "method_c_uncertainty",
            "method_c_dep_v1",
            ["half_width", "low", "high"],
            [2, 48, 3],
            py_mc_3ch,
            {
                "componentID": "method_c_uncertainty",
                "dependencyID": "method_c_dep_v1",
                "forecastComponentIDs": {
                    "lgbm": "lgbm_parent",
                    "lstm": "contextual_lstm",
                },
                "normalizationID": "sealed_epoch_sidecar",
                "intercepts": mc_a.tolist(),
                "slopes": mc_b.tolist(),
                "multipliers": mc_q.tolist(),
            },
        ),
    ]
    for cid, role, dep_id, out_ch, out_shape, arr, param_body in param_specs:
        c_art = bundle_dir / f"{cid}.params.json"
        c_art.write_text(
            json.dumps(param_body, sort_keys=True), encoding="utf-8"
        )
        c_man_sha = _write_manifest(
            bundle_dir / f"{cid}.manifest.json",
            manifest_id=f"{cid}_manifest_v1",
            role=role,
            graph_role=role,
            schema_id="portfolio_48_v1",
            feature_order=["h"],
            dep_id=dep_id,
            horizons=horizons_48,
            preproc_id="upstream_derived",
        )
        n_cols = arr.shape[1]
        ref_components[cid] = {
            "horizons": horizons_48,
            "output_channels": out_ch,
            "shape": out_shape,
            "dtype": "float64",
            "values": arr.tolist(),
            "valid_mask": [[True] * n_cols for _ in range(2)],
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
                "expectedNumericalDependencyID": dep_id,
                "expectedHorizonAssociation": horizons_48,
                "expectedOutputChannels": out_ch,
                "expectedPreprocessingID": "upstream_derived",
                "expectedCalibrationID": "none",
                "expectedResidualDependencyID": "none",
                "expectedReferenceSampleID": "p145_full_channels_2_origins_v1",
                "inputShape": [2, 48],
                "outputShape": out_shape,
                "maxAllowedTolerance": 0.001,
            }
        )

    origin_ids = ["origin_1", "origin_2"]
    export_cross_language_reference_bundle(
        bundle_dir,
        sample_id="p145_full_channels_2_origins_v1",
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
        "extendedGraphComponents": ext_inputs,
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

    # Negative: substitute calibration param artifact -> auth failure
    cal_file = bundle_dir / "calibrated_forecast.params.json"
    cal_file.write_text(
        json.dumps(
            {
                "componentID": "calibrated_forecast",
                "dependencyID": "cal_48_dep_v1",
                "offsets": [99.0] * 48,
                "pads": [12.0] * 48,
            }
        ),
        encoding="utf-8",
    )
    sub_res = subprocess.run(
        [str(exe), "--execute-bundle", str(bundle_dir)],
        capture_output=True,
        text=True,
    )
    assert sub_res.returncode != 0
    sub_rep = json.loads(sub_res.stdout)
    assert sub_rep["disposition"] == "ARTIFACT_AUTHENTICATION_FAILED"
