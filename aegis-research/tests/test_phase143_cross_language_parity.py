"""Cross-language Python-to-Swift native execution tests (Phase 1.43)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _package_hashes(pkg_dir: Path) -> tuple[dict[str, str], str]:
    pkg_map: dict[str, str] = {}
    for p in sorted(pkg_dir.rglob("*")):
        if p.is_file() and not p.name.startswith("."):
            rel = p.relative_to(pkg_dir).as_posix()
            pkg_map[rel] = _sha256(p)
    canonical = "\n".join(f"{k}:{pkg_map[k]}" for k in sorted(pkg_map.keys()))
    return pkg_map, hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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
    bin_dir = Path(res.stdout.strip())
    exe = bin_dir / "aegis-offline-parity"
    if not exe.exists():
        subprocess.run(
            ["swift", "build", "--package-path", str(PARITY_PKG)],
            check=True,
        )
    return exe


def _write_artifact_manifest(
    path: Path,
    *,
    manifest_id: str,
    component_role: str,
    graph_role: str,
    feature_schema_id: str,
    feature_order: list[str],
    dep_id: str,
    horizons: list[int],
    preproc_id: str,
) -> str:
    doc = {
        "freezeReceiptSHA256": PINNED_RECEIPT,
        "manifestIdentity": manifest_id,
        "componentRole": component_role,
        "graphRole": graph_role,
        "featureSchemaID": feature_schema_id,
        "featureOrder": feature_order,
        "numericalDependencyID": dep_id,
        "horizonAssociation": horizons,
        "preprocessingID": preproc_id,
        "calibrationID": "none",
        "residualDependencyID": "none",
        "referenceSampleID": "cross_lang_synth_2_origins_v1",
        "isSyntheticFixture": True,
    }
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_python_to_swift_genuine_coreml_and_lightgbm_parity(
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
    src_pkg = src_root / "lstm_typed_step_v1_fp32.mlpackage"
    dst_pkg = bundle_dir / "lstm_typed_step_v1_fp32.mlpackage"
    shutil.copytree(src_pkg, dst_pkg)

    npz = np.load(src_root / "reference_tensors.npz")
    c0, c1 = "fully_observed", "missing_context"
    # Use 2 synthetic origins: shape [2, 288, 38] and Python PyTorch q1 [2, 48]
    x_windows = np.stack(
        [npz[f"{c0}_input"][0], npz[f"{c1}_input"][0]], axis=0
    ).astype(np.float64)
    py_lstm_q1 = np.stack(
        [npz[f"{c0}_output"][0, :, 1], npz[f"{c1}_output"][0, :, 1]], axis=0
    ).astype(np.float64)

    lstm_features = [f"ch_{i}" for i in range(38)]
    lstm_horizons = [5 * (i + 1) for i in range(48)]
    pkg_map, pkg_sha = _package_hashes(dst_pkg)
    lstm_man_path = bundle_dir / "lstm.manifest.json"
    lstm_man_sha = _write_artifact_manifest(
        lstm_man_path,
        manifest_id="synth_lstm_fp32_v1",
        component_role="contextual_lstm",
        graph_role="extended_ensemble_branch",
        feature_schema_id="contextual_38ch_v1",
        feature_order=lstm_features,
        dep_id="coreml_fp32_cpuonly_v1",
        horizons=lstm_horizons,
        preproc_id="contextual_288_zscore_v1",
    )

    # Synthetic LightGBM tree artifact + independent Python evaluation
    lgbm_features = ["bg_now", "bg_delta_5m"]
    lgbm_horizons = [30, 60]
    lgbm_rows = [[110.0, -3.0], [135.0, 4.0]]
    lgbm_art = {
        "componentID": "phase1_3_short",
        "featureOrder": lgbm_features,
        "horizons": lgbm_horizons,
        "horizonTrees": [
            [
                [
                    {
                        "featureIndex": 0,
                        "threshold": 120.0,
                        "defaultLeft": True,
                        "leftChild": 1,
                        "rightChild": 2,
                    },
                    {"leafValue": 108.0},
                    {"leafValue": 142.0},
                ]
            ],
            [
                [
                    {
                        "featureIndex": 1,
                        "threshold": 0.0,
                        "defaultLeft": True,
                        "leftChild": 1,
                        "rightChild": 2,
                    },
                    {"leafValue": 112.0},
                    {"leafValue": 148.0},
                ]
            ],
        ],
    }
    lgbm_path = bundle_dir / "lgbm_synth.json"
    lgbm_path.write_text(json.dumps(lgbm_art, sort_keys=True), encoding="utf-8")
    lgbm_man_path = bundle_dir / "lgbm.manifest.json"
    lgbm_man_sha = _write_artifact_manifest(
        lgbm_man_path,
        manifest_id="synth_lgbm_v1",
        component_role="short_horizon_phase1_3",
        graph_role="dedicated_short_horizon",
        feature_schema_id="short_2ch_v1",
        feature_order=lgbm_features,
        dep_id="lightgbm_tree_fp32_v1",
        horizons=lgbm_horizons,
        preproc_id="raw_2ch_v1",
    )
    py_lgbm = [[108.0, 112.0], [142.0, 148.0]]

    origin_ids = ["origin_1", "origin_2"]
    components = {
        "contextual_lstm": {
            "horizons": lstm_horizons,
            "shape": [2, 48],
            "dtype": "float64",
            "values": py_lstm_q1.tolist(),
            "valid_mask": [[True] * 48, [True] * 48],
        },
        "phase1_3_short": {
            "horizons": lgbm_horizons,
            "shape": [2, 2],
            "dtype": "float64",
            "values": py_lgbm,
            "valid_mask": [[True, True], [True, True]],
        },
    }
    feature_contracts = {
        "contextual_lstm": lstm_features,
        "phase1_3_short": lgbm_features,
    }
    ref_archive, ref_manifest = export_cross_language_reference_bundle(
        bundle_dir,
        sample_id="cross_lang_synth_2_origins_v1",
        origin_ids=origin_ids,
        freeze_receipt_sha256=PINNED_RECEIPT,
        provenance="SYNTHETIC_REFERENCE_FIXTURE",
        components=components,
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
        "lstmCompareAllThreeChannels": False,
        "lstmWindows": x_windows.tolist(),
        "lightgbmComponents": {"phase1_3_short": lgbm_rows},
        "artifacts": [
            {
                "componentID": "contextual_lstm",
                "role": "contextual_lstm",
                "artifactRelPath": "lstm_typed_step_v1_fp32.mlpackage",
                "manifestRelPath": "lstm.manifest.json",
                "expectedFreezeReceiptSHA256": PINNED_RECEIPT,
                "expectedManifestSHA256": lstm_man_sha,
                "expectedManifestIdentity": "synth_lstm_fp32_v1",
                "expectedArtifactSHA256": pkg_sha,
                "expectedPackageFilesSHA256": pkg_map,
                "expectedComponentRole": "contextual_lstm",
                "expectedGraphRole": "extended_ensemble_branch",
                "expectedFeatureSchemaID": "contextual_38ch_v1",
                "expectedFeatureOrder": lstm_features,
                "expectedNumericalDependencyID": "coreml_fp32_cpuonly_v1",
                "expectedHorizonAssociation": lstm_horizons,
                "expectedPreprocessingID": "contextual_288_zscore_v1",
                "expectedCalibrationID": "none",
                "expectedResidualDependencyID": "none",
                "expectedReferenceSampleID": "cross_lang_synth_2_origins_v1",
                "inputShape": [1, 288, 38],
                "outputShape": [1, 48, 3],
                "maxAllowedTolerance": 0.001,
            },
            {
                "componentID": "phase1_3_short",
                "role": "short_horizon_phase1_3",
                "artifactRelPath": "lgbm_synth.json",
                "manifestRelPath": "lgbm.manifest.json",
                "expectedFreezeReceiptSHA256": PINNED_RECEIPT,
                "expectedManifestSHA256": lgbm_man_sha,
                "expectedManifestIdentity": "synth_lgbm_v1",
                "expectedArtifactSHA256": _sha256(lgbm_path),
                "expectedComponentRole": "short_horizon_phase1_3",
                "expectedGraphRole": "dedicated_short_horizon",
                "expectedFeatureSchemaID": "short_2ch_v1",
                "expectedFeatureOrder": lgbm_features,
                "expectedNumericalDependencyID": "lightgbm_tree_fp32_v1",
                "expectedHorizonAssociation": lgbm_horizons,
                "expectedPreprocessingID": "raw_2ch_v1",
                "expectedCalibrationID": "none",
                "expectedResidualDependencyID": "none",
                "expectedReferenceSampleID": "cross_lang_synth_2_origins_v1",
                "inputShape": [2, 2],
                "outputShape": [2, 2],
                "maxAllowedTolerance": 0.001,
            },
        ],
    }
    desc_path = bundle_dir / "execution_descriptor.json"
    desc_path.write_text(json.dumps(desc), encoding="utf-8")

    exe = _parity_bin()
    pos = subprocess.run(
        [str(exe), "--execute-bundle", str(bundle_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(pos.stdout)
    assert report["disposition"] == "SYNTHETIC_NATIVE_EXECUTION_PASS"
    assert report["canonicalPolicy"] == "cpuOnly_fp32"
    assert report["clinicalValidityClaimed"] is False
    assert report["parityResult"]["status"] == "NUMERICAL_PARITY_PASS"
    assert report["parityResult"]["maxAbsError"] <= 0.001
    modes = {
        c["componentID"]: c["executionMode"]
        for c in report["executedComponents"]
    }
    assert modes["contextual_lstm"] == "GENUINE_COREML_FP32_EXECUTION"
    assert modes["phase1_3_short"] == "GENUINE_LIGHTGBM_TREE_EXECUTION"

    # Negative 1: Input sensitivity — perturbing LSTM input changes output
    perturbed_desc = dict(desc)
    x_pert = x_windows.copy()
    x_pert[0, :, 0] += 3.5
    perturbed_desc["lstmWindows"] = x_pert.tolist()
    desc_path.write_text(json.dumps(perturbed_desc), encoding="utf-8")
    sens = subprocess.run(
        [str(exe), "--execute-bundle", str(bundle_dir)],
        capture_output=True,
        text=True,
    )
    assert sens.returncode != 0
    sens_report = json.loads(sens.stdout)
    assert sens_report["disposition"] == "NATIVE_NUMERICAL_PARITY_FAIL"
    assert sens_report["parityResult"]["maxAbsError"] > 0.001

    # Restore valid descriptor, then Negative 2: deliberately wrong reference
    desc_path.write_text(json.dumps(desc), encoding="utf-8")
    bad_components = dict(components)
    bad_lstm = dict(components["contextual_lstm"])
    bad_lstm["values"] = (py_lstm_q1 + 0.5).tolist()
    bad_components["contextual_lstm"] = bad_lstm
    export_cross_language_reference_bundle(
        bundle_dir,
        sample_id="cross_lang_synth_2_origins_v1",
        origin_ids=origin_ids,
        freeze_receipt_sha256=PINNED_RECEIPT,
        provenance="SYNTHETIC_REFERENCE_FIXTURE",
        components=bad_components,
        feature_contracts=feature_contracts,
    )
    bad_ref = subprocess.run(
        [str(exe), "--execute-bundle", str(bundle_dir)],
        capture_output=True,
        text=True,
    )
    assert bad_ref.returncode != 0
    bad_ref_report = json.loads(bad_ref.stdout)
    assert bad_ref_report["disposition"] == "NATIVE_NUMERICAL_PARITY_FAIL"
    assert bad_ref_report["parityResult"]["maxAbsError"] >= 0.49

    # Negative 3: tampered reference archive fails cryptographic verification
    ref_archive.write_bytes(ref_archive.read_bytes() + b" ")
    assert ref_manifest.exists()
    tampered = subprocess.run(
        [str(exe), "--execute-bundle", str(bundle_dir)],
        capture_output=True,
        text=True,
    )
    assert tampered.returncode != 0
    tampered_report = json.loads(tampered.stdout)
    assert tampered_report["disposition"] == "REFERENCE_UNAVAILABLE"
    assert (
        tampered_report["referenceReport"]["status"]
        == "REFERENCE_ARCHIVE_DIGEST_MISMATCH"
    )
