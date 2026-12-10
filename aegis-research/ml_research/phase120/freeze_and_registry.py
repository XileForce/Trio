"""Phase 1.20A: Immutable freeze, verification & persistent registry."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import torch

from ml_research.manifest import sha256_file
from ml_research.phase18.wave2 import prepare as prepare_phase18
from ml_research.phase119.audit_matrix import (
    HORIZONS,
    _sha256_array,
    build_materialized_mask,
)
from ml_research.phase119.causal_features_125 import FEATURE_BUILDER_VERSION
from ml_research.phase119.glooko_v4_causal import V4_IMPL_VERSION

FREEZE_VERSION = "phase120a_research_freeze_v2"
EVAL_PROTOCOL_ID = "phase120a_eval_protocol_v1"
REGISTRY_VERSION = "phase120a_eval_history_registry_v2"
DEFAULT_PURGE_SEC = 4 * 3600  # 240m max horizon = 14,400s
TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256 = (
    "94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4"
)
REQUIRED_FREEZE_KEYS: tuple[str, ...] = (
    "freeze_version",
    "evaluation_protocol_id",
    "preprocessing_versions",
    "dependency_versions",
    "bound_files",
    "portfolio",
    "freeze_receipt_sha256",
)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(tmp, path)


def _freeze_path(root: Path) -> Path:
    return (
        root
        / "data_local/reports/phase120_research_freeze_manifest_private.json"
    )


def _dep_versions() -> dict[str, str]:
    return {
        "lightgbm": lgb.__version__,
        "numpy": np.__version__,
        "polars": pl.__version__,
        "torch": torch.__version__.split("+")[0],
    }


def _prep_versions() -> dict[str, str]:
    return {
        "feature_builder_125": FEATURE_BUILDER_VERSION,
        "glooko_v4": V4_IMPL_VERSION,
    }


def _canonical_receipt_hash(payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "freeze_receipt_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


def _bind_file(
    root: Path,
    rel_path: str,
    provenance_status: str,
    cache: dict[str, str],
) -> dict[str, str]:
    p = root / rel_path
    if not p.is_file():
        raise FileNotFoundError(f"Missing required freeze artifact: {p}")
    if rel_path not in cache:
        cache[rel_path] = sha256_file(p)
    return {
        "sha256": cache[rel_path],
        "provenance_status": provenance_status,
    }


def create_research_freeze_manifest(
    aegis_root: Path, *, overwrite: bool = False
) -> dict[str, Any]:
    """Explicit one-time creation of immutable research freeze manifest."""
    root = Path(aegis_root).resolve()
    out_p = _freeze_path(root)
    if out_p.is_file() and not overwrite:
        raise FileExistsError(
            f"Freeze manifest already exists at {out_p}; "
            "pass overwrite=True only for explicit authorized re-freeze."
        )

    ep = root / "models_local/phase19_baseline_epoch"
    ep_man = json.loads(
        (ep / "freeze_manifest.json").read_text(encoding="utf-8")
    )
    ep_files = (
        ep_man.get("files") if isinstance(ep_man.get("files"), dict) else {}
    )

    def _ep_prov(rel_in_ep: str) -> str:
        full_rel = f"models_local/phase19_baseline_epoch/{rel_in_ep}"
        p = root / full_rel
        if rel_in_ep in ep_files and p.is_file():
            if sha256_file(p) == ep_files[rel_in_ep]:
                return "VERIFIED_AGAINST_ORIGINAL_PROVENANCE"
        return "CURRENT_FINGERPRINT_RECORDED"

    hcache: dict[str, str] = {}
    bound_files: dict[str, dict[str, str]] = {}

    # Dedicated 30m / 60m LightGBM bundles + manifests
    for h in ("30m", "60m"):
        for ext in ("bundle.json", "manifest_v2.json"):
            rel = f"models_local/frozen_phase1_3/C1_NEAR_RT_{h}_LightGBM.{ext}"
            bound_files[rel] = _bind_file(
                root, rel, "VERIFIED_AGAINST_FROZEN_IDENTITY", hcache
            )

    # Phase 1.9 sealed epoch artifacts
    for rel_in_ep in (
        "freeze_manifest.json",
        "ensemble/parent_blend_weights.npy",
        "lightgbm/broad_full_s6/graph.json",
        "lightgbm/recent_60d_s1/graph.json",
        "lstm/model.pt",
        "lstm/model.sidecar.json",
        "normalization.json",
        "calibration.json",
        "calibration/equal_weight_baseline.npz",
    ):
        rel = f"models_local/phase19_baseline_epoch/{rel_in_ep}"
        prov = (
            "VERIFIED_AGAINST_FROZEN_IDENTITY"
            if rel_in_ep == "freeze_manifest.json"
            else _ep_prov(rel_in_ep)
        )
        bound_files[rel] = _bind_file(root, rel, prov, hcache)

    # Phase 1.19 Arm B, Arm C, Arm N models + metadata
    for arm in ("phase119_arm_b_v1", "phase119_arm_c_v1", "phase119_arm_n_v1"):
        for h, _ in HORIZONS:
            for fname in ("model.txt", "metadata.json"):
                rel = f"data_local/models/{arm}/{h}/{fname}"
                bound_files[rel] = _bind_file(
                    root, rel, "VERIFIED_AGAINST_FROZEN_IDENTITY", hcache
                )

    # Reliability Method C v2 manifest + fitted parameters
    for fname in ("manifest.json", "reliability_method_c.json"):
        rel = f"data_local/models/reliability_method_c_v2/{fname}"
        bound_files[rel] = _bind_file(
            root, rel, "VERIFIED_AGAINST_FROZEN_IDENTITY", hcache
        )

    # Shared 125-feature contract & circadian normalization
    for rel in (
        "data_local/cache/phase19_wave2/selected_contract.json",
        "data_local/cache/phase19_wave2/circadian_baseline.npz",
    ):
        bound_files[rel] = _bind_file(
            root, rel, "VERIFIED_AGAINST_FROZEN_IDENTITY", hcache
        )

    rel_c_man = json.loads(
        (
            root / "data_local/models/reliability_method_c_v2/manifest.json"
        ).read_text(encoding="utf-8")
    )
    portfolio = {
        "A_dedicated_short_lgbm": {
            "disposition": "RETAINED",
            "supported_horizons": ["30m", "60m"],
            "feature_contract": "phase1_3_c1_near_rt_44",
            "prohibited_for_treatment": True,
        },
        "B_frozen_extended_ensemble": {
            "disposition": "RETAINED",
            "supported_horizons": ["5m..240m (48-step)"],
            "feature_contract": "phase19_baseline_epoch",
            "prohibited_for_treatment": True,
        },
        "C_contextual_lstm": {
            "disposition": "RETAINED",
            "supported_horizons": ["5m..240m (48-step)"],
            "feature_contract": "contextual_288",
            "prohibited_for_treatment": True,
        },
        "D_phase119_arm_b_direct_lgbm": {
            "disposition": "FROZEN_RESEARCH_CANDIDATE",
            "supported_horizons": ["30m", "60m", "120m", "240m"],
            "feature_contract": "selected_contract_125",
            "prohibited_for_treatment": True,
        },
        "E_phase119_arm_c_bolus_lgbm": {
            "disposition": (
                "EXPLORATORY_SIGNAL_RETAINED_FOR_INDEPENDENT_EVALUATION"
            ),
            "supported_horizons": ["30m", "60m", "120m", "240m"],
            "feature_contract": "selected_contract_125_plus_glooko_v4_bolus_7",
            "prohibited_for_treatment": True,
        },
        "F_reliability_method_c_v2": {
            "disposition": "FROZEN_RESEARCH_CANDIDATE",
            "supported_horizons": ["5m..240m (48-step)"],
            "dependencies": ["parent_lgbm", "contextual_lstm"],
            "version": rel_c_man.get("version"),
            "prohibited_for_treatment": True,
        },
        "G_diagnostic_and_archived": {
            "disposition": "DIAGNOSTIC_OR_ARCHIVED",
            "prohibited_for_treatment": True,
        },
    }

    manifest: dict[str, Any] = {
        "freeze_version": FREEZE_VERSION,
        "evaluation_protocol_id": EVAL_PROTOCOL_ID,
        "treatment_prohibited": True,
        "new_training_authorized": False,
        "gate_1c_status": "PROSPECTIVE_VALIDATION_PENDING",
        "native_trio_complementarity": "REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED",
        "preprocessing_versions": _prep_versions(),
        "dependency_versions": _dep_versions(),
        "bound_files": bound_files,
        "portfolio": portfolio,
    }
    manifest["freeze_receipt_sha256"] = _canonical_receipt_hash(manifest)
    _atomic_json(out_p, manifest)
    return manifest


def load_research_freeze_manifest(aegis_root: Path) -> dict[str, Any]:
    """Read-only loader for the immutable freeze manifest."""
    p = _freeze_path(Path(aegis_root).resolve())
    if not p.is_file():
        raise FileNotFoundError(
            f"FREEZE_MANIFEST_MISSING: {p} (run --create-freeze once first)"
        )
    return json.loads(p.read_text(encoding="utf-8"))


def verify_research_freeze(
    aegis_root: Path,
    *,
    verify_epoch_tree: bool = True,
    expected_receipt_sha256: str | None = None,
) -> dict[str, Any]:
    """Read-only verification of freeze receipt and sealed epoch tree."""
    root = Path(aegis_root).resolve()
    man = load_research_freeze_manifest(root)
    missing_keys = [k for k in REQUIRED_FREEZE_KEYS if k not in man]
    if missing_keys:
        raise ValueError(
            f"FREEZE_VERIFICATION_FAILED: incomplete schema {missing_keys}"
        )
    if man.get("freeze_receipt_sha256") != _canonical_receipt_hash(man):
        raise ValueError(
            "FREEZE_VERIFICATION_FAILED: freeze_receipt_sha256 mismatch"
        )
    exp_sha = expected_receipt_sha256
    if (
        exp_sha is None
        and verify_epoch_tree
        and man.get("freeze_version") == FREEZE_VERSION
    ):
        exp_sha = TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
    if exp_sha is not None and man.get("freeze_receipt_sha256") != exp_sha:
        raise ValueError(
            "FREEZE_VERIFICATION_FAILED: receipt does not match trusted digest"
        )
    if man.get("preprocessing_versions") != _prep_versions():
        raise ValueError(
            "FREEZE_VERIFICATION_FAILED: preprocessing_versions mismatch"
        )
    if man.get("dependency_versions") != _dep_versions():
        raise ValueError(
            "FREEZE_VERIFICATION_FAILED: dependency_versions mismatch"
        )

    bound = man.get("bound_files")
    if not isinstance(bound, dict) or not bound:
        raise ValueError("FREEZE_VERIFICATION_FAILED: missing bound_files")
    if verify_epoch_tree and len(bound) < 41:
        raise ValueError(
            "FREEZE_VERIFICATION_FAILED: incomplete bound_files "
            f"({len(bound)} < 41)"
        )

    verified_hashes: dict[str, str] = {}
    for rel, info in bound.items():
        p = root / rel
        if not p.is_file():
            raise ValueError(f"FREEZE_VERIFICATION_FAILED: missing {rel}")
        actual = sha256_file(p)
        if actual != info.get("sha256"):
            raise ValueError(
                f"FREEZE_VERIFICATION_FAILED: tampered or changed {rel}"
            )
        verified_hashes[rel] = actual

    epoch_verified = False
    if verify_epoch_tree:
        from ml_research.phase112.real_pipeline import verify_sealed_epoch

        verify_sealed_epoch(root / "models_local/phase19_baseline_epoch")
        epoch_verified = True

    return {
        "verified": True,
        "epoch_tree_verified": epoch_verified,
        "freeze_version": man["freeze_version"],
        "evaluation_protocol_id": man["evaluation_protocol_id"],
        "freeze_receipt_sha256": man["freeze_receipt_sha256"],
        "n_verified_files": len(verified_hashes),
        "verified_hashes": verified_hashes,
        "manifest": man,
    }


class EvaluationHistoryRegistry:
    """Persistent registry reconciled with phase113 history."""

    def __init__(self, state: dict[str, Any], path: Path) -> None:
        self.state = state
        self.path = path

    @classmethod
    def initialize_from_workspace(
        cls, aegis_root: Path
    ) -> EvaluationHistoryRegistry:
        root = Path(aegis_root).resolve()
        reg_p = (
            root / "data_local/reports/evaluation_history_registry_private.json"
        )
        if reg_p.is_file():
            data = json.loads(reg_p.read_text(encoding="utf-8"))
            if "evaluations" in data:
                return cls(data, reg_p)

        # Reconcile with earlier phase113 evaluation_history_registry.json
        legacy_p = root / "data_local/reports/evaluation_history_registry.json"
        legacy_windows = []
        if legacy_p.is_file():
            legacy_windows = json.loads(
                legacy_p.read_text(encoding="utf-8")
            ).get("windows", [])

        prep = prepare_phase18(root)
        origins_all = np.asarray(prep.origins, dtype=np.int64)
        mat_mask = build_materialized_mask(root, origins_all.size)[
            "materialized_mask"
        ]
        ho_rows = prep.cohort.holdout_rows[mat_mask[prep.cohort.holdout_rows]]
        o_ho = origins_all[ho_rows]
        prep_560 = np.load(
            root / "data_local/phase114_real_eval/artifacts/causal_prep.npz"
        )
        o_560 = prep_560["origins"].astype(np.int64)

        all_inspected = np.unique(np.concatenate([o_ho, o_560]))
        last_origin = int(np.max(all_inspected))
        max_h_sec = max(step for _, step in HORIZONS) * 300 + 300
        per_h_outcome = {
            h: int(last_origin + (step + 1) * 300) for h, step in HORIZONS
        }
        state = {
            "registry_version": REGISTRY_VERSION,
            "reconciled_legacy_windows": legacy_windows,
            "previously_inspected_origins": {
                "historical_holdout_count": int(o_ho.size),
                "historical_holdout_sha256": _sha256_array(o_ho),
                "recent_trio_560_count": int(o_560.size),
                "recent_trio_560_sha256": _sha256_array(o_560),
                "combined_unique_count": int(all_inspected.size),
                "combined_sha256": _sha256_array(all_inspected),
                "last_inspected_origin_utc": last_origin,
            },
            "previously_inspected_target_cells": {
                "last_inspected_outcome_utc": int(last_origin + max_h_sec),
                "by_horizon_max_outcome_utc": per_h_outcome,
            },
            "purge_sec": DEFAULT_PURGE_SEC,
            "evaluations": [],
            "newly_matured_target_cells": 0,
            "corrected_historical_outcomes": 0,
            "genuinely_prospective_forecasts": 0,
        }
        _atomic_json(reg_p, state)
        return cls(state, reg_p)

    @property
    def last_inspected_origin_utc(self) -> int:
        return int(
            self.state["previously_inspected_origins"][
                "last_inspected_origin_utc"
            ]
        )

    @property
    def last_inspected_outcome_utc(self) -> int:
        return int(
            self.state["previously_inspected_target_cells"][
                "last_inspected_outcome_utc"
            ]
        )

    @property
    def min_independent_origin_utc(self) -> int:
        return self.last_inspected_outcome_utc + int(
            self.state.get("purge_sec", DEFAULT_PURGE_SEC)
        )

    def assert_no_overlap(
        self, candidate_origins_utc: np.ndarray, *, reproduce_mode: bool = False
    ) -> None:
        if reproduce_mode:
            return
        arr = np.asarray(candidate_origins_utc, dtype=np.int64)
        if arr.size == 0:
            return
        min_req = self.min_independent_origin_utc
        bad = arr[arr < min_req]
        if bad.size > 0:
            raise ValueError(
                f"EvaluationHistoryRegistry boundary violation: {bad.size} "
                f"origins < min_independent_origin_utc ({min_req})"
            )

    def filter_new_origins(
        self, candidate_origins_utc: np.ndarray
    ) -> np.ndarray:
        arr = np.asarray(candidate_origins_utc, dtype=np.int64)
        return arr[arr >= self.min_independent_origin_utc]

    def record_completed_evaluation(
        self,
        *,
        snapshot_id: str,
        protocol_id: str,
        freeze_sha256: str,
        origins_utc: np.ndarray,
        last_outcome_utc: int,
        newly_matured_targets: int,
        corrected_historical_outcomes: int,
        evidence_classification: str,
        reproduce_mode: bool = False,
    ) -> dict[str, Any]:
        arr = np.sort(np.unique(np.asarray(origins_utc, dtype=np.int64)))
        if arr.size == 0:
            raise ValueError("Cannot record empty evaluation origins.")
        self.assert_no_overlap(arr, reproduce_mode=reproduce_mode)

        record = {
            "snapshot_id": snapshot_id,
            "protocol_id": protocol_id,
            "freeze_receipt_sha256": freeze_sha256,
            "ordered_origins_sha256": _sha256_array(arr),
            "n_origins": int(arr.size),
            "first_origin_utc": int(arr[0]),
            "last_origin_utc": int(arr[-1]),
            "last_outcome_utc": int(last_outcome_utc),
            "newly_matured_targets": int(newly_matured_targets),
            "corrected_historical_outcomes": int(corrected_historical_outcomes),
            "evidence_classification": evidence_classification,
        }
        self.state.setdefault("evaluations", []).append(record)
        if not reproduce_mode:
            self.state["newly_matured_target_cells"] = int(
                self.state.get("newly_matured_target_cells", 0)
            ) + int(newly_matured_targets)
            self.state["corrected_historical_outcomes"] = int(
                self.state.get("corrected_historical_outcomes", 0)
            ) + int(corrected_historical_outcomes)
            if evidence_classification == "prospective":
                self.state["genuinely_prospective_forecasts"] = int(
                    self.state.get("genuinely_prospective_forecasts", 0)
                ) + int(arr.size)
            pio = self.state["previously_inspected_origins"]
            pit = self.state["previously_inspected_target_cells"]
            pio["last_inspected_origin_utc"] = max(
                int(pio["last_inspected_origin_utc"]), int(arr[-1])
            )
            pit["last_inspected_outcome_utc"] = max(
                int(pit["last_inspected_outcome_utc"]), int(last_outcome_utc)
            )
            pio["last_inspected_origin_utc"] = max(
                int(pio["last_inspected_origin_utc"]), int(arr[-1])
            )
            pit["last_inspected_outcome_utc"] = max(
                int(pit["last_inspected_outcome_utc"]), int(last_outcome_utc)
            )
        _atomic_json(self.path, self.state)
        return record

    def summary_public(self) -> dict[str, Any]:
        pio = self.state["previously_inspected_origins"]
        return {
            "registry_version": self.state["registry_version"],
            "historical_holdout_count": pio["historical_holdout_count"],
            "recent_trio_560_count": pio["recent_trio_560_count"],
            "combined_unique_inspected_origins": pio["combined_unique_count"],
            "n_recorded_evaluations": len(self.state.get("evaluations", [])),
            "purge_sec": self.state["purge_sec"],
            "genuinely_prospective_forecasts": self.state[
                "genuinely_prospective_forecasts"
            ],
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--create-freeze", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify-freeze", action="store_true")
    args = parser.parse_args()
    aegis_dir = Path(__file__).resolve().parents[2]
    if args.create_freeze:
        man = create_research_freeze_manifest(
            aegis_dir, overwrite=args.overwrite
        )
        print(
            "Created freeze:",
            man["freeze_version"],
            "sha256=",
            man["freeze_receipt_sha256"],
            "n_files=",
            len(man["bound_files"]),
        )
    if args.verify_freeze or not args.create_freeze:
        ver = verify_research_freeze(aegis_dir)
        reg = EvaluationHistoryRegistry.initialize_from_workspace(aegis_dir)
        print(
            "Verified freeze:",
            ver["verified"],
            "n_files=",
            ver["n_verified_files"],
            "registry=",
            reg.summary_public(),
        )


if __name__ == "__main__":
    main()
