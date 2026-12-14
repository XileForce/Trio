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


def run_owner_authorized_verification(aegis_root: Path) -> dict[str, Any]:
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
    origins_int = np.asarray([int(o) for o in origin_ids], dtype=np.int64)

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

        staged_sc = json.loads(
            (bdir / "contextual_lstm.sidecar.json").read_text(encoding="utf-8")
        )
        staged_sc["channelRoles"] = swift_roles
        staged_sc["channelStats"] = swift_stats
        staged_sc_bytes = json.dumps(
            staged_sc, sort_keys=True, indent=2
        ).encode("utf-8")
        (bdir / "contextual_lstm.sidecar.json").write_bytes(staged_sc_bytes)
        staged_sc_sha = _sha256_bytes(staged_sc_bytes)

        pre_req_path = bdir / "preprocess_req.json"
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

        pre_res = subprocess.run(
            [str(exe), "--preprocess-lstm", str(pre_req_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        pre_out = json.loads(pre_res.stdout)
        packed_swift = np.asarray(pre_out["packedWindows"], dtype=np.float64)
        pre_val_diff = float(
            np.max(np.abs(packed_swift[:, :, :19] - packed_lstm[:, :, :19]))
        )
        pre_mask_mismatches = int(
            np.sum(packed_swift[:, :, 19:] != packed_lstm[:, :, 19:])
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
        sanitized_executed = [
            {k: v for k, v in item.items() if k != "authenticatedArtifactPath"}
            for item in report.get("executedComponents", [])
        ]
        return {
            "disposition": report["disposition"],
            "canonical_policy": report["canonicalPolicy"],
            "clinical_validity_claimed": report["clinicalValidityClaimed"],
            "git_head_sha": git_head_sha,
            "git_dirty": git_dirty,
            "executable_sha256": exe_sha256,
            "lstm_preprocessing_mode": pre_out["mode"],
            "preprocessing_max_abs_error": pre_val_diff,
            "preprocessing_mask_mismatches": pre_mask_mismatches,
            "parity_status": parity.get("status"),
            "max_abs_error": parity.get("maxAbsError"),
            "mean_abs_error": parity.get("meanAbsError"),
            "rmse": parity.get("rmse"),
            "reasons": report.get("reasons", []),
            "executed_components": sanitized_executed,
            "component_summaries": parity.get("componentSummaries", []),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    summary = run_owner_authorized_verification(root)
    print(json.dumps(summary, indent=2, sort_keys=True))
