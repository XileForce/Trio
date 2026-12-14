"""Owner-authorized offline personalized native numerical verification."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.ingest import load_processed_tables
from ml_research.phase17.neural_data import (
    apply_channel_stats,
    observation_mask,
    pack_typed,
)
from ml_research.phase17.typed_channels import roles_for
from ml_research.phase18.masking import mask_unobserved_treatments
from ml_research.phase18.sequence_builder import IndexedSequenceBuilder
from ml_research.phase120.freeze_and_registry import (
    TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
    verify_research_freeze,
)
from ml_research.phase147.convert_frozen_portfolio import (
    verify_conversion_provenance,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _parity_bin(repo_root: Path) -> tuple[Path, str, str]:
    parity_pkg = repo_root / "aegis-offline-parity"
    subprocess.run(
        ["swift", "build", "--package-path", str(parity_pkg)],
        check=True,
        capture_output=True,
        text=True,
    )
    res = subprocess.run(
        [
            "swift",
            "build",
            "--package-path",
            str(parity_pkg),
            "--show-bin-path",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    exe = Path(res.stdout.strip()) / "aegis-offline-parity"
    if not exe.is_file():
        raise FileNotFoundError(f"Missing parity binary at {exe}")
    git_res = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return exe, git_res.stdout.strip(), _sha256_file(exe)


def _write_private_manifest(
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
    res_id: str = "none",
) -> str:
    doc = {
        "freezeReceiptSHA256": TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
        "manifestIdentity": manifest_id,
        "componentRole": role,
        "graphRole": graph_role,
        "featureSchemaID": schema_id,
        "featureOrder": feature_order,
        "numericalDependencyID": dep_id,
        "horizonAssociation": horizons,
        "preprocessingID": preproc_id,
        "calibrationID": "none",
        "residualDependencyID": res_id,
        "referenceSampleID": "phase114_real_eval_bounded_32_origins",
        "isSyntheticFixture": False,
    }
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def evaluate_preprocessing_acceptance(
    packed_swift: np.ndarray,
    packed_python: np.ndarray,
    *,
    expected_origins: int,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Enforce shape, finiteness, binary mask, and tolerance."""
    if expected_origins <= 0:
        return {
            "status": "PREPROCESSING_PARITY_FAIL",
            "max_abs_error": None,
            "mask_mismatches": None,
            "total_cells": 0,
            "reasons": [f"INVALID_EXPECTED_ORIGINS:{expected_origins}"],
        }
    expected_shape = (int(expected_origins), 288, 38)
    reasons: list[str] = []
    if packed_swift.shape != expected_shape:
        reasons.append(
            f"SWIFT_PREPROCESSING_SHAPE_MISMATCH:{list(packed_swift.shape)}!={list(expected_shape)}"
        )
    if packed_python.shape != expected_shape:
        reasons.append(
            f"PYTHON_PREPROCESSING_SHAPE_MISMATCH:{list(packed_python.shape)}!={list(expected_shape)}"
        )
    if reasons:
        return {
            "status": "PREPROCESSING_PARITY_FAIL",
            "max_abs_error": None,
            "mask_mismatches": None,
            "total_cells": 0,
            "reasons": reasons,
        }
    if not np.all(np.isfinite(packed_swift)):
        reasons.append("NONFINITE_SWIFT_PREPROCESSING_OUTPUT")
    if not np.all(np.isfinite(packed_python)):
        reasons.append("NONFINITE_PYTHON_PREPROCESSING_OUTPUT")
    if reasons:
        return {
            "status": "PREPROCESSING_PARITY_FAIL",
            "max_abs_error": None,
            "mask_mismatches": None,
            "total_cells": int(packed_swift.size),
            "reasons": reasons,
        }
    sw_masks = packed_swift[:, :, 19:]
    py_masks = packed_python[:, :, 19:]
    if not np.all((sw_masks == 0.0) | (sw_masks == 1.0)):
        reasons.append("NONBINARY_SWIFT_OBSERVATION_MASK")
    if not np.all((py_masks == 0.0) | (py_masks == 1.0)):
        reasons.append("NONBINARY_PYTHON_OBSERVATION_MASK")
    val_diff = float(
        np.max(np.abs(packed_swift[:, :, :19] - packed_python[:, :, :19]))
    )
    mask_mismatches = int(np.sum(sw_masks != py_masks))
    if not np.isfinite(val_diff):
        reasons.append("NONFINITE_PREPROCESSING_ERROR_METRIC")
    elif val_diff > tolerance:
        reasons.append(
            f"PREPROCESSING_TOLERANCE_EXCEEDED:{val_diff}>{tolerance}"
        )
    if mask_mismatches > 0:
        reasons.append(f"PREPROCESSING_MASK_MISMATCHES:{mask_mismatches}")
    return {
        "status": "PREPROCESSING_PARITY_PASS"
        if not reasons
        else "PREPROCESSING_PARITY_FAIL",
        "max_abs_error": val_diff,
        "mask_mismatches": mask_mismatches,
        "total_cells": int(packed_swift.size),
        "reasons": reasons,
    }


def run_owner_authorized_verification(
    aegis_root: Path,
    *,
    use_native_historical_inputs: bool = True,
) -> dict[str, Any]:
    """Execute owner-authorized native parity on all 11 frozen components."""
    t0 = time.perf_counter()
    freeze_res = verify_research_freeze(aegis_root)
    if (
        not freeze_res.get("verified")
        or not freeze_res.get("epoch_tree_verified")
        or freeze_res.get("freeze_receipt_sha256")
        != TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
    ):
        raise ValueError("TRUSTED_FREEZE_RECEIPT_VERIFICATION_FAILED")

    conv_dir = aegis_root / "models_local/phase147_desktop_research"
    ref_dir = aegis_root / "data_local/phase146_references"
    conv_man = verify_conversion_provenance(
        conv_dir,
        expected_freeze_receipt=TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
    )
    ref_man = json.loads(
        (ref_dir / "reference_manifest.json").read_text(encoding="utf-8")
    )
    if ref_man.get("schema_version") != "aegis.phase143_reference_bundle.v1":
        raise ValueError("Unexpected reference manifest schema")
    if (
        ref_man.get("freeze_receipt_sha256")
        != TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
    ):
        raise ValueError("Reference manifest freeze receipt mismatch")
    if ref_man.get("reference_archive_sha256") != _sha256_file(
        ref_dir / "reference_archive.json"
    ):
        raise ValueError("Reference archive digest mismatch")
    if len(ref_man.get("component_identities", [])) != 11:
        raise ValueError("Expected 11 components in reference manifest")
    origin_ids = list(ref_man["origin_ids"])
    if len(origin_ids) != 32 or int(ref_man.get("n_origins", -1)) != 32:
        raise ValueError(
            f"Expected bounded 32-origin inventory, got {len(origin_ids)}"
        )
    expected_origin_binding = _sha256_bytes(
        "\n".join(origin_ids).encode("utf-8")
    )
    if ref_man.get("origin_binding_sha256") != expected_origin_binding:
        raise ValueError("Reference manifest origin_binding_sha256 mismatch")
    conv_manifest_sha256 = _sha256_file(
        conv_dir / "conversion_provenance_manifest.json"
    )
    ref_manifest_sha256 = _sha256_file(ref_dir / "reference_manifest.json")
    origins_int = np.asarray([int(o) for o in origin_ids], dtype=np.int64)
    src_origins_path = (
        aegis_root / "data_local/phase114_real_eval/artifacts/causal_prep.npz"
    )
    if not src_origins_path.is_file():
        raise FileNotFoundError(
            f"Missing bounded origin source: {src_origins_path}"
        )
    with np.load(src_origins_path, allow_pickle=False) as src_npz:
        src_origins = src_npz["origins"][:32].astype(np.int64)
    if not np.array_equal(origins_int, src_origins):
        raise ValueError("Reference origins do not match phase114_real_eval")

    cfg = Phase1Config()
    tbl = load_processed_tables(aegis_root / "data_local/processed_v2")
    x_nat, n_nat, _ = build_feature_matrix(tbl, origins_int, cfg)
    nat_map = {n: i for i, n in enumerate(n_nat)}
    x_masked = mask_unobserved_treatments(x_nat, n_nat)
    win_288 = np.asarray(
        IndexedSequenceBuilder(tbl)
        .build(origins_int, contract="contextual", context_len=288)
        .values,
        dtype=np.float32,
    )

    ep = aegis_root / "models_local/phase19_baseline_epoch"
    sidecar_raw = json.loads(
        (ep / "lstm/model.sidecar.json").read_text(encoding="utf-8")
    )
    roles = roles_for(tuple(sidecar_raw["names"]))
    obs = observation_mask(win_288, roles)
    scaled = apply_channel_stats(
        win_288, obs, roles, list(sidecar_raw["channel_stats"])
    )
    packed_lstm = np.asarray(pack_typed(scaled, obs), dtype=np.float64)
    name_to_idx = {n: i for i, n in enumerate(sidecar_raw["names"])}
    swift_roles = [
        {
            "name": r.name,
            "kind": r.kind,
            "observationPartnerIndex": (
                name_to_idx[r.observation]
                if r.observation is not None
                else None
            ),
        }
        for r in roles
    ]
    swift_stats = [
        {
            "center": float(st["center"]),
            "scale": float(st["scale"]),
            "method": str(st["method"]),
        }
        for st in sidecar_raw["channel_stats"]
    ]
    raw_lstm_json = [
        [[None if np.isnan(v) else float(v) for v in step] for step in win]
        for win in win_288
    ]

    staging_parent = aegis_root / "data_local"
    with tempfile.TemporaryDirectory(
        dir=staging_parent, prefix=".phase147a_run_"
    ) as tmp_str:
        bdir = Path(tmp_str)
        os.chmod(bdir, 0o700)
        shutil.copy2(
            ref_dir / "reference_archive.json", bdir / "reference_archive.json"
        )
        shutil.copy2(
            ref_dir / "reference_manifest.json",
            bdir / "reference_manifest.json",
        )

        for fname in (
            "phase1_3_30m.json",
            "phase1_3_60m.json",
            "phase1_5_30m.json",
            "phase1_5_60m.json",
            "broad_lightgbm.json",
            "recent_lightgbm.json",
            "parent_lightgbm.params.json",
            "calibrated_forecast.params.json",
            "method_c_uncertainty.params.json",
            "contextual_lstm.sidecar.json",
        ):
            shutil.copy2(conv_dir / fname, bdir / fname)
        shutil.copytree(
            conv_dir / "lstm_typed_step_v1_fp32.mlpackage",
            bdir / "lstm_typed_step_v1_fp32.mlpackage",
        )
        # Extended ensemble marker artifact
        ext_art = bdir / "extended_ensemble.params.json"
        ext_art.write_text(
            json.dumps(
                {
                    "componentID": "extended_ensemble",
                    "dependencyID": "equal_5050_dep_v1",
                }
            ),
            encoding="utf-8",
        )

        horizons_48 = [5 * (i + 1) for i in range(48)]
        artifacts_meta: list[dict[str, Any]] = []
        lgbm_inputs: dict[str, list[list[float | None]]] = {}
        ext_inputs: dict[str, list[list[float | None]]] = {}

        # 1-4: Short-horizon models
        for cid, h_val in (
            ("phase1_3_30m", 30),
            ("phase1_3_60m", 60),
            ("phase1_5_30m", 30),
            ("phase1_5_60m", 60),
        ):
            art_path = bdir / f"{cid}.json"
            art_obj = json.loads(art_path.read_text(encoding="utf-8"))
            feats = list(art_obj["featureOrder"])
            x_in = x_nat[:, [nat_map[c] for c in feats]]
            lgbm_inputs[cid] = [
                [None if np.isnan(v) else float(v) for v in row]
                for row in x_in
            ]
            man_sha = _write_private_manifest(
                bdir / f"{cid}.manifest.json",
                manifest_id=f"{cid}_frozen_v1",
                role="short_horizon",
                graph_role="dedicated",
                schema_id="short_44_v1",
                feature_order=feats,
                dep_id="lightgbm_3quantile_v1",
                horizons=[h_val],
                preproc_id="short_44_preproc",
            )
            artifacts_meta.append(
                {
                    "componentID": cid,
                    "role": "short_horizon",
                    "artifactRelPath": f"{cid}.json",
                    "manifestRelPath": f"{cid}.manifest.json",
                    "expectedFreezeReceiptSHA256": (
                        TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
                    ),
                    "expectedManifestSHA256": man_sha,
                    "expectedManifestIdentity": f"{cid}_frozen_v1",
                    "expectedArtifactSHA256": conv_man["components"][cid][
                        "derived_sha256"
                    ],
                    "expectedPackageFilesSHA256": None,
                    "expectedComponentRole": "short_horizon",
                    "expectedGraphRole": "dedicated",
                    "expectedFeatureSchemaID": "short_44_v1",
                    "expectedFeatureOrder": feats,
                    "expectedNumericalDependencyID": "lightgbm_3quantile_v1",
                    "expectedHorizonAssociation": [h_val],
                    "expectedOutputChannels": ["point", "low", "high"],
                    "expectedPreprocessingID": "short_44_preproc",
                    "expectedCalibrationID": "none",
                    "expectedResidualDependencyID": "none",
                    "expectedReferenceSampleID": (
                        "phase114_real_eval_bounded_32_origins"
                    ),
                    "inputShape": [len(origin_ids), len(feats)],
                    "outputShape": [len(origin_ids), 3],
                    "maxAllowedTolerance": 0.001,
                }
            )

        # 5-6: Broad & Recent 3-branch extended LightGBM
        for cid, gid in (
            ("broad_lightgbm", "broad_full_s6"),
            ("recent_lightgbm", "recent_60d_s1"),
        ):
            art_path = bdir / f"{cid}.json"
            art_obj = json.loads(art_path.read_text(encoding="utf-8"))
            feats72 = list(art_obj["featureOrder72"])
            x_in72 = x_masked[:, [nat_map[c] for c in feats72]]
            ext_inputs[cid] = [
                [None if np.isnan(v) else float(v) for v in row]
                for row in x_in72
            ]
            man_sha = _write_private_manifest(
                bdir / f"{cid}.manifest.json",
                manifest_id=f"{cid}_frozen_v1",
                role="extended_lgbm",
                graph_role=gid,
                schema_id="ext_72_v1",
                feature_order=feats72,
                dep_id=f"{cid}_3branch_v1",
                horizons=horizons_48,
                preproc_id="ext_72_preproc",
                res_id=f"{cid}_res_v1",
            )
            artifacts_meta.append(
                {
                    "componentID": cid,
                    "role": "extended_lgbm",
                    "artifactRelPath": f"{cid}.json",
                    "manifestRelPath": f"{cid}.manifest.json",
                    "expectedFreezeReceiptSHA256": (
                        TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
                    ),
                    "expectedManifestSHA256": man_sha,
                    "expectedManifestIdentity": f"{cid}_frozen_v1",
                    "expectedArtifactSHA256": conv_man["components"][cid][
                        "derived_sha256"
                    ],
                    "expectedPackageFilesSHA256": None,
                    "expectedComponentRole": "extended_lgbm",
                    "expectedGraphRole": gid,
                    "expectedFeatureSchemaID": "ext_72_v1",
                    "expectedFeatureOrder": feats72,
                    "expectedNumericalDependencyID": f"{cid}_3branch_v1",
                    "expectedHorizonAssociation": horizons_48,
                    "expectedOutputChannels": ["point"],
                    "expectedPreprocessingID": "ext_72_preproc",
                    "expectedCalibrationID": "none",
                    "expectedResidualDependencyID": f"{cid}_res_v1",
                    "expectedReferenceSampleID": (
                        "phase114_real_eval_bounded_32_origins"
                    ),
                    "inputShape": [len(origin_ids), 72],
                    "outputShape": [len(origin_ids), 48],
                    "maxAllowedTolerance": 0.001,
                }
            )

        # 8: Contextual LSTM
        lstm_info = conv_man["components"]["contextual_lstm"]
        lstm_feats = list(sidecar_raw["names"])
        lstm_man_sha = _write_private_manifest(
            bdir / "contextual_lstm.manifest.json",
            manifest_id="contextual_lstm_frozen_fp32_v1",
            role="contextual_lstm",
            graph_role="extended_ensemble_branch",
            schema_id="contextual_38ch_v1",
            feature_order=lstm_feats,
            dep_id="coreml_fp32_cpuonly_v1",
            horizons=horizons_48,
            preproc_id="phase18_contextual_288_zscore",
        )
        artifacts_meta.append(
            {
                "componentID": "contextual_lstm",
                "role": "contextual_lstm",
                "artifactRelPath": "lstm_typed_step_v1_fp32.mlpackage",
                "manifestRelPath": "contextual_lstm.manifest.json",
                "expectedFreezeReceiptSHA256": (
                    TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
                ),
                "expectedManifestSHA256": lstm_man_sha,
                "expectedManifestIdentity": "contextual_lstm_frozen_fp32_v1",
                "expectedArtifactSHA256": lstm_info["derived_package_sha256"],
                "expectedPackageFilesSHA256": lstm_info["package_files_sha256"],
                "expectedComponentRole": "contextual_lstm",
                "expectedGraphRole": "extended_ensemble_branch",
                "expectedFeatureSchemaID": "contextual_38ch_v1",
                "expectedFeatureOrder": lstm_feats,
                "expectedNumericalDependencyID": "coreml_fp32_cpuonly_v1",
                "expectedHorizonAssociation": horizons_48,
                "expectedOutputChannels": ["q05", "q50", "q95"],
                "expectedPreprocessingID": "phase18_contextual_288_zscore",
                "expectedCalibrationID": "none",
                "expectedResidualDependencyID": "none",
                "expectedReferenceSampleID": (
                    "phase114_real_eval_bounded_32_origins"
                ),
                "inputShape": [1, 288, 38],
                "outputShape": [1, 48, 3],
                "maxAllowedTolerance": 0.001,
            }
        )

        # 7, 9, 10, 11: Derived portfolio graph nodes
        n_orig = len(origin_ids)
        for cid, role, dep_id, out_ch, out_shape in (
            (
                "parent_lightgbm",
                "parent_aggregation",
                "parent_blend_dep_v1",
                ["point"],
                [n_orig, 48],
            ),
            (
                "extended_ensemble",
                "extended_ensemble",
                "equal_5050_dep_v1",
                ["point"],
                [n_orig, 48],
            ),
            (
                "calibrated_forecast",
                "calibrated_forecast",
                "cal_48_dep_v1",
                ["point", "low", "high"],
                [n_orig, 48, 3],
            ),
            (
                "method_c_uncertainty",
                "method_c_uncertainty",
                "method_c_dep_v1",
                ["half_width", "low", "high"],
                [n_orig, 48, 3],
            ),
        ):
            p_path = bdir / f"{cid}.params.json"
            m_sha = _write_private_manifest(
                bdir / f"{cid}.manifest.json",
                manifest_id=f"{cid}_frozen_v1",
                role=role,
                graph_role=role,
                schema_id="portfolio_48_v1",
                feature_order=["h"],
                dep_id=dep_id,
                horizons=horizons_48,
                preproc_id="upstream_derived",
            )
            expected_sha = (
                conv_man["components"][cid]["derived_sha256"]
                if cid in conv_man["components"]
                else _sha256_file(p_path)
            )
            artifacts_meta.append(
                {
                    "componentID": cid,
                    "role": role,
                    "artifactRelPath": f"{cid}.params.json",
                    "manifestRelPath": f"{cid}.manifest.json",
                    "expectedFreezeReceiptSHA256": (
                        TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
                    ),
                    "expectedManifestSHA256": m_sha,
                    "expectedManifestIdentity": f"{cid}_frozen_v1",
                    "expectedArtifactSHA256": expected_sha,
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
                    "expectedReferenceSampleID": (
                        "phase114_real_eval_bounded_32_origins"
                    ),
                    "inputShape": [len(origin_ids), 48],
                    "outputShape": out_shape,
                    "maxAllowedTolerance": 0.001,
                }
            )

        staged_sc_path = bdir / "contextual_lstm.sidecar.json"
        staged_sc = json.loads(staged_sc_path.read_text(encoding="utf-8"))
        conv_lstm_entry = conv_man["components"]["contextual_lstm"]
        req_src_sc = conv_lstm_entry.get("source_sidecar_sha256")
        req_drv_sc = conv_lstm_entry.get("derived_sidecar_sha256")
        if not req_src_sc or not req_drv_sc:
            raise ValueError(
                "Missing required LSTM sidecar provenance fields "
                "(source_sidecar_sha256 / derived_sidecar_sha256)"
            )
        src_sc_path = ep / "lstm/model.sidecar.json"
        if not src_sc_path.is_file() or _sha256_file(src_sc_path) != req_src_sc:
            raise ValueError("LSTM source_sidecar_sha256 mismatch")
        if _sha256_file(staged_sc_path) != req_drv_sc:
            raise ValueError("LSTM derived_sidecar_sha256 mismatch")
        staged_sc["sourceSidecarSHA256"] = req_src_sc
        staged_sc["derivedSidecarSHA256"] = req_drv_sc
        staged_sc["channelRoles"] = swift_roles
        staged_sc["channelStats"] = swift_stats
        staged_sc_bytes = json.dumps(
            staged_sc, sort_keys=True, indent=2
        ).encode("utf-8")
        staged_sc_path.write_bytes(staged_sc_bytes)
        staged_sc_sha = _sha256_bytes(staged_sc_bytes)

        pre_req_path = bdir / "preprocess_req.json"
        if use_native_historical_inputs:
            from ml_research.phase147 import (
                personalized_historical_acceptance as pha,
            )

            _slice_tables_for_swift = pha._slice_tables_for_swift
            evaluate_historical_preparation_acceptance = (
                pha.evaluate_historical_preparation_acceptance
            )

            min_ts = int(origins_int.min()) - 172_800
            max_ts = int(origins_int.max())
            prep_payload = _slice_tables_for_swift(
                tbl, min_ts=min_ts, max_ts=max_ts
            )
            hist_req_path = bdir / "offline_prep_req.json"
            mask_rows_input = [
                [None if np.isnan(v) else float(v) for v in row]
                for row in x_nat
            ]
            hist_req_path.write_text(
                json.dumps(
                    {
                        "preparation": prep_payload,
                        "cutoffs": [int(o) for o in origins_int],
                        "channelRoles": swift_roles,
                        "channelStats": swift_stats,
                        "maskTest": {
                            "schemaIdentity": "extended_72",
                            "expectedNames": list(n_nat),
                            "expectedUnits": ["unit"] * len(n_nat),
                            "suppliedNames": list(n_nat),
                            "rows": mask_rows_input,
                        },
                    },
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
            exe_tmp, _, _ = _parity_bin(aegis_root.parent)
            hist_res = subprocess.run(
                [str(exe_tmp), "--prepare-offline", str(hist_req_path)],
                capture_output=True,
                text=True,
            )
            if hist_res.returncode != 0 or not hist_res.stdout.strip():
                raise RuntimeError(
                    f"--prepare-offline failed (rc={hist_res.returncode}): "
                    f"{hist_res.stderr}"
                )
            hist_out = json.loads(hist_res.stdout)
            supported_set = set(hist_out["supportedRawFeatures"])
            x_hybrid = x_nat.copy()
            for r_i, sw_r in enumerate(hist_out["featureRows"]):
                for c_name in supported_set:
                    c_idx = nat_map[c_name]
                    val = sw_r.get(c_name)
                    x_hybrid[r_i, c_idx] = (
                        np.nan if val is None else float(val)
                    )
            x_masked = mask_unobserved_treatments(x_hybrid, n_nat)
            raw_lstm_json = hist_out["rawContextWindows"]
            raw_sw = np.array(
                [
                    [
                        [np.nan if v is None else float(v) for v in r]
                        for r in w
                    ]
                    for w in raw_lstm_json
                ],
                dtype=np.float64,
            )
            raw_nan_mm = int(np.sum(np.isnan(raw_sw) != np.isnan(win_288)))
            valid_rm = (~np.isnan(raw_sw)) & (~np.isnan(win_288))
            raw_diffs = np.abs(
                raw_sw[valid_rm] - win_288[valid_rm].astype(np.float64)
            )
            supp_cols = [nat_map[n] for n in supported_set]
            py_masked_ref = mask_unobserved_treatments(x_nat.copy(), n_nat)
            mask_mm = 0
            for r_i in range(len(origins_int)):
                sw_m = hist_out["maskedRows"][r_i]
                for c_i in range(len(n_nat)):
                    py_m = float(py_masked_ref[r_i, c_i])
                    if np.isnan(py_m):
                        if sw_m[c_i] is not None:
                            mask_mm += 1
                    elif (
                        sw_m[c_i] is None
                        or abs(float(sw_m[c_i]) - py_m) > 1e-9
                    ):
                        mask_mm += 1
            hist_summary = {
                "origin_count": len(origins_int),
                "origin_source_verified": True,
                "historical_features": {
                    "supported_count": len(supported_set),
                    "supported_feature_identities": sorted(supported_set),
                    "unsupported_count": len(pha.TREATMENT_25_FEATURES),
                    "unsupported_feature_identities": list(
                        pha.TREATMENT_25_FEATURES
                    ),
                    "expected_cells": len(origins_int) * len(supported_set),
                    "compared_available_cells": int(
                        np.sum(~np.isnan(x_hybrid[:, supp_cols]))
                    ),
                    "missing_cells": int(
                        np.sum(np.isnan(x_hybrid[:, supp_cols]))
                    ),
                    "missingness_mismatches": int(
                        np.sum(
                            np.isnan(x_hybrid[:, supp_cols])
                            != np.isnan(x_nat[:, supp_cols])
                        )
                    ),
                    "max_abs_diff": float(
                        np.nanmax(
                            np.abs(
                                x_hybrid[:, supp_cols] - x_nat[:, supp_cols]
                            )
                        )
                    ),
                    "mean_abs_diff": float(
                        np.nanmean(
                            np.abs(
                                x_hybrid[:, supp_cols] - x_nat[:, supp_cols]
                            )
                        )
                    ),
                },
                "contextual_sequence": {
                    "channel_order_verified": (
                        list(hist_out["contextChannelNames"])
                        == list(sidecar_raw["names"])
                    ),
                    "channel_identities": list(
                        hist_out["contextChannelNames"]
                    ),
                    "raw_shape": list(raw_sw.shape),
                    "expected_raw_cells": int(win_288.size),
                    "compared_valid_raw_cells": int(raw_diffs.size),
                    "raw_nan_mismatches": raw_nan_mm,
                    "raw_max_abs_diff": (
                        float(np.max(raw_diffs)) if raw_diffs.size else 0.0
                    ),
                    "packed_acceptance": evaluate_preprocessing_acceptance(
                        np.asarray(hist_out["packedWindows"], dtype=np.float64),
                        packed_lstm.astype(np.float64),
                        expected_origins=len(origins_int),
                        tolerance=1e-6,
                    ),
                },
                "treatment_boundary": {
                    "mask_prepared_mismatches_72cols": mask_mm,
                },
            }
            hist_acc = evaluate_historical_preparation_acceptance(hist_summary)
            if hist_acc["status"] != "HISTORICAL_PREPARATION_PASS":
                raise ValueError(
                    f"HISTORICAL_PREPARATION_FAIL: {hist_acc['reasons']}"
                )
            # Re-serialize LightGBM & extended inputs from hybrid/masked native
            for meta in artifacts_meta:
                cid = meta["componentID"]
                feats = meta["expectedFeatureOrder"]
                if cid in lgbm_inputs:
                    x_in = x_hybrid[:, [nat_map[c] for c in feats]]
                    lgbm_inputs[cid] = [
                        [None if np.isnan(v) else float(v) for v in row]
                        for row in x_in
                    ]
                elif cid in ext_inputs:
                    x_in72 = x_masked[:, [nat_map[c] for c in feats]]
                    ext_inputs[cid] = [
                        [None if np.isnan(v) else float(v) for v in row]
                        for row in x_in72
                    ]
        else:
            hist_acc = {"status": "SKIPPED_PYTHON_DIAGNOSTIC", "reasons": []}

        pre_req_path.write_text(
            json.dumps(
                {
                    "roles": swift_roles,
                    "stats": swift_stats,
                    "rawWindows": raw_lstm_json,
                }
            ),
            encoding="utf-8",
        )

        desc = {
            "evidenceClassification": "owner_authorized_private_offline",
            "referenceProvenance": "NEWLY_GENERATED_FROZEN_PYTHON_REFERENCE",
            "expectedFreezeReceiptSHA256": (
                TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
            ),
            "expectedOriginIDs": origin_ids,
            "lstmComponentID": "contextual_lstm",
            "lstmInputName": "features",
            "lstmOutputName": "var_102",
            "lstmSidecarRelPath": "contextual_lstm.sidecar.json",
            "lstmSidecarSHA256": staged_sc_sha,
            "lstmCompareAllThreeChannels": True,
            "lstmRawWindows": raw_lstm_json,
            "lightgbmComponents": lgbm_inputs,
            "extendedGraphComponents": ext_inputs,
            "artifacts": artifacts_meta,
        }
        (bdir / "execution_descriptor.json").write_text(
            json.dumps(desc), encoding="utf-8"
        )

        exe, git_head_sha, exe_sha256 = _parity_bin(aegis_root.parent)
        dirty_res = subprocess.run(
            ["git", "-C", str(aegis_root.parent), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        )
        git_dirty = bool(dirty_res.stdout.strip())
        dirty_diff_sha256 = None
        if git_dirty:
            diff_res = subprocess.run(
                ["git", "-C", str(aegis_root.parent), "diff", "HEAD"],
                check=True,
                capture_output=True,
            )
            dirty_diff_sha256 = _sha256_bytes(diff_res.stdout)

        pre_res = subprocess.run(
            [str(exe), "--preprocess-lstm", str(pre_req_path)],
            capture_output=True,
            text=True,
        )
        if pre_res.returncode != 0 or not pre_res.stdout.strip():
            raise RuntimeError(
                f"Preprocessing CLI failed (rc={pre_res.returncode}): "
                f"{pre_res.stderr}"
            )
        pre_out = json.loads(pre_res.stdout)
        packed_swift = np.asarray(pre_out["packedWindows"], dtype=np.float64)
        pre_acc = evaluate_preprocessing_acceptance(
            packed_swift,
            packed_lstm.astype(np.float64),
            expected_origins=len(origin_ids),
            tolerance=1e-6,
        )

        res = subprocess.run(
            [
                str(exe),
                "--owner-authorized-offline-research",
                "--execute-bundle",
                str(bdir),
            ],
            capture_output=True,
            text=True,
        )
        if not res.stdout.strip():
            raise RuntimeError(
                f"Parity CLI empty stdout (rc={res.returncode}): {res.stderr}"
            )
        report = json.loads(res.stdout)
        parity = report.get("parityResult") or {}
        disposition = report["disposition"]
        reasons = list(report.get("reasons", []))
        if pre_acc["status"] != "PREPROCESSING_PARITY_PASS":
            disposition = "OWNER_AUTHORIZED_PREPROCESSING_FAIL"
            reasons.extend(pre_acc["reasons"])
        elif (
            res.returncode != 0
            and disposition == "OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS"
        ):
            disposition = "OWNER_AUTHORIZED_CLI_SUBPROCESS_ERROR"
            reasons.append(f"CLI_EXIT_NONZERO:{res.returncode}")
        sanitized_executed = [
            {k: v for k, v in item.items() if k != "authenticatedArtifactPath"}
            for item in report.get("executedComponents", [])
        ]
        return {
            "disposition": disposition,
            "canonical_policy": report["canonicalPolicy"],
            "clinical_validity_claimed": report["clinicalValidityClaimed"],
            "git_head_sha": git_head_sha,
            "git_dirty": git_dirty,
            "dirty_diff_sha256": dirty_diff_sha256,
            "executable_sha256": exe_sha256,
            "conversion_manifest_sha256": conv_manifest_sha256,
            "reference_manifest_sha256": ref_manifest_sha256,
            "reference_archive_sha256": ref_man["reference_archive_sha256"],
            "origin_count": len(origin_ids),
            "mask_prepared_mismatches_72cols": (
                mask_mm if use_native_historical_inputs else None
            ),
            "supplementary_provenance": {
                "phase": "1.53",
                "freeze_receipt_sha256": (
                    TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
                ),
                "conversion_manifest_sha256": conv_manifest_sha256,
                "reference_manifest_sha256": ref_manifest_sha256,
                "method_c_source_present": (
                    aegis_root / "data_local/models/reliability_method_c_v2"
                ).is_dir(),
                "extended_graphs_source_present": (
                    (ep / "lightgbm/broad_full_s6").is_dir()
                    and (ep / "lightgbm/recent_60d_s1").is_dir()
                ),
            },
            "historical_preparation_status": hist_acc["status"],
            "input_provenance": {
                "tabular_features": (
                    "HYBRID_NATIVE_47_PYTHON_TREATMENT_25"
                    if use_native_historical_inputs
                    else "PYTHON_PREPARED_72"
                ),
                "contextual_sequence": (
                    "NATIVE_SWIFT_CONTEXTUAL_SEQUENCE_288x19"
                    if use_native_historical_inputs
                    else "PYTHON_PREPARED_288x19"
                ),
                "lstm_preprocessing": pre_out["mode"],
            },
            "lstm_preprocessing_mode": pre_out["mode"],
            "preprocessing_status": pre_acc["status"],
            "preprocessing_cells": pre_acc["total_cells"],
            "preprocessing_max_abs_error": pre_acc["max_abs_error"],
            "preprocessing_mask_mismatches": pre_acc["mask_mismatches"],
            "parity_status": parity.get("status"),
            "max_abs_error": parity.get("maxAbsError"),
            "mean_abs_error": parity.get("meanAbsError"),
            "rmse": parity.get("rmse"),
            "reasons": reasons,
            "executed_components": sanitized_executed,
            "component_summaries": parity.get("componentSummaries", []),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    summary = run_owner_authorized_verification(root)
    print(json.dumps(summary, indent=2, sort_keys=True))
