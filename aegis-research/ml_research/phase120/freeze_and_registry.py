"""Phase 1.20 Wave 4 & 5: Consolidated research freeze & evaluation registry."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.manifest import sha256_file
from ml_research.phase18.wave2 import prepare as prepare_phase18
from ml_research.phase119.audit_matrix import (
    HORIZONS,
    _sha256_array,
    build_materialized_mask,
)

FREEZE_VERSION = "phase120_research_freeze_v1"
REGISTRY_VERSION = "phase120_eval_history_registry_v1"
DEFAULT_PURGE_SEC = 4 * 3600  # 240m max horizon = 14,400s


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(tmp, path)


def build_research_freeze_manifest(aegis_root: Path) -> dict[str, Any]:
    """Create consolidated research freeze manifest covering portfolio A-G."""
    root = Path(aegis_root).resolve()
    ep = root / "models_local/phase19_baseline_epoch"
    ep_man = json.loads(
        (ep / "freeze_manifest.json").read_text(encoding="utf-8")
    )

    short_30 = (
        root
        / "models_local/frozen_phase1_3/C1_NEAR_RT_30m_LightGBM.bundle.json"
    )
    short_60 = (
        root
        / "models_local/frozen_phase1_3/C1_NEAR_RT_60m_LightGBM.bundle.json"
    )

    arm_b_hashes = {
        h: sha256_file(
            root / "data_local/models/phase119_arm_b_v1" / h / "model.txt"
        )
        for h, _ in HORIZONS
    }
    arm_c_hashes = {
        h: sha256_file(
            root / "data_local/models/phase119_arm_c_v1" / h / "model.txt"
        )
        for h, _ in HORIZONS
    }
    arm_n_hashes = {
        h: sha256_file(
            root / "data_local/models/phase119_arm_n_v1" / h / "model.txt"
        )
        for h, _ in HORIZONS
    }
    rel_c_dir = root / "data_local/models/reliability_method_c_v2"
    rel_c_man = json.loads(
        (rel_c_dir / "manifest.json").read_text(encoding="utf-8")
    )

    portfolio = {
        "A_dedicated_short_lgbm": {
            "disposition": "RETAINED",
            "supported_horizons": ["30m", "60m"],
            "required_inputs": "44 causal CGM/clock features (no treatment)",
            "feature_contract": "phase1_3_c1_near_rt_44",
            "normalization": "none_tree_native",
            "calibration_identity": "native_quantile_trees",
            "artifact_identities": {
                "30m_bundle_sha256": sha256_file(short_30),
                "60m_bundle_sha256": sha256_file(short_60),
            },
            "availability_assumptions": "near_real_time_cgm_observed_actual",
            "known_limitations": [
                "30m and 60m horizons only; 0.32% abstention on holdout"
            ],
            "prohibited_for_treatment": True,
        },
        "B_frozen_extended_ensemble": {
            "disposition": "RETAINED",
            "supported_horizons": ["15m..240m (48-step)"],
            "required_inputs": (
                "72 base features + 19-channel 288-step sequence"
            ),
            "feature_contract": "phase19_baseline_epoch",
            "normalization": "sealed_epoch_sidecar",
            "calibration_identity": sha256_file(
                ep / "calibration/equal_weight_baseline.npz"
            ),
            "artifact_identities": {
                "epoch_manifest_sha256": sha256_file(
                    ep / "freeze_manifest.json"
                ),
                "parent_blend_sha256": sha256_file(
                    ep / "ensemble/parent_blend_weights.npy"
                ),
                "lstm_sha256": sha256_file(ep / "lstm/model.pt"),
                "epoch_id": ep_man.get("epoch_id", "phase19_baseline_epoch"),
            },
            "availability_assumptions": "causal_cutoff_observed_actual",
            "known_limitations": [
                "Slower 30m than direct/short LGBM; "
                "negative bias on recent_trio_560"
            ],
            "prohibited_for_treatment": True,
        },
        "C_contextual_lstm": {
            "disposition": "RETAINED",
            "supported_horizons": ["15m..240m (48-step)"],
            "required_inputs": "19-channel 288-step contextual sequence",
            "feature_contract": "contextual_288",
            "normalization": "sealed_epoch_sidecar",
            "calibration_identity": "raw_point_component_of_phase19_epoch",
            "artifact_identities": {
                "lstm_sha256": sha256_file(ep / "lstm/model.pt"),
                "sidecar_sha256": sha256_file(ep / "lstm/model.sidecar.json"),
            },
            "availability_assumptions": "causal_cutoff_observed_actual",
            "known_limitations": [
                "Higher 30m-120m MAE than LightGBM; "
                "leads 240m on recent_trio_560"
            ],
            "prohibited_for_treatment": True,
        },
        "D_phase119_arm_b_direct_lgbm": {
            "disposition": "FROZEN_RESEARCH_CANDIDATE",
            "supported_horizons": ["30m", "60m", "120m", "240m"],
            "required_inputs": "125 causal base+glucose+circadian features",
            "feature_contract": "selected_contract_125",
            "normalization": "circadian_baseline_npz",
            "calibration_identity": "uncalibrated_l2_point",
            "artifact_identities": arm_b_hashes,
            "availability_assumptions": "materialized_causal_125",
            "known_limitations": [
                "4 point horizons only (no 48-step interpolation); "
                "recent_trio_560 vs dedicated_short inconclusive (9 blocks)"
            ],
            "prohibited_for_treatment": True,
        },
        "E_phase119_arm_c_bolus_lgbm": {
            "disposition": (
                "EXPLORATORY_SIGNAL_RETAINED_FOR_INDEPENDENT_EVALUATION"
            ),
            "supported_horizons": ["30m", "60m", "120m", "240m"],
            "required_inputs": (
                "125 base + 7 Glooko v4 causal bolus features (132)"
            ),
            "feature_contract": "selected_contract_125_plus_glooko_v4_bolus_7",
            "normalization": "circadian_baseline_npz",
            "calibration_identity": "uncalibrated_l2_point",
            "artifact_identities": arm_c_hashes,
            "availability_assumptions": (
                "Conditional on retrospective CGM-segment coverage assumptions "
                "(548 CGM-only days; 421 inside V4 intervals)"
            ),
            "known_limitations": [
                "Strict 6h MII (-0.15 mg/dL) not met (CI [-0.2657, -0.1480]); "
                "recent 30m degraded (+0.2806); no further training authorized"
            ],
            "prohibited_for_treatment": True,
        },
        "F_reliability_method_c_v2": {
            "disposition": "FROZEN_RESEARCH_CANDIDATE",
            "supported_horizons": ["15m..240m (48-step)"],
            "required_inputs": "Parent LGBM + Contextual LSTM disagreement",
            "feature_contract": "disagreement_abs_conformal_v2",
            "normalization": "split_conformal_on_cal_rows",
            "calibration_identity": sha256_file(rel_c_dir / "manifest.json"),
            "artifact_identities": {
                "manifest_sha256": sha256_file(rel_c_dir / "manifest.json"),
                "version": rel_c_man.get("version"),
                "dependencies": ["parent_lgbm", "contextual_lstm"],
            },
            "availability_assumptions": (
                "bound_strictly_to_parent_lgbm_and_contextual_lstm"
            ),
            "known_limitations": [
                "Not applicable to Arm B or Arm C; offline uncertainty only"
            ],
            "prohibited_for_treatment": True,
        },
        "G_diagnostic_and_archived": {
            "disposition": "DIAGNOSTIC_OR_ARCHIVED",
            "supported_horizons": ["varies"],
            "required_inputs": "N/A",
            "feature_contract": "archived",
            "normalization": "archived",
            "calibration_identity": "none",
            "artifact_identities": {
                "phase119_arm_n_v1": arm_n_hashes,
                "method_d_reliability": "deferred_phase118",
                "hybrid_challengers": "archived_phase19",
            },
            "availability_assumptions": (
                "diagnostic_negative_control_or_archived"
            ),
            "known_limitations": ["Not forecasting candidates"],
            "prohibited_for_treatment": True,
        },
    }

    manifest = {
        "freeze_version": FREEZE_VERSION,
        "treatment_prohibited": True,
        "new_training_authorized": False,
        "gate_1c_status": "PROSPECTIVE_VALIDATION_PENDING",
        "native_trio_complementarity": "REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED",
        "portfolio": portfolio,
    }
    _atomic_json(
        root
        / "data_local/reports/phase120_research_freeze_manifest_private.json",
        manifest,
    )
    return manifest


class EvaluationHistoryRegistry:
    """Tracks inspected origins/outcomes to prevent reuse as independent."""

    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state

    @classmethod
    def initialize_from_workspace(
        cls, aegis_root: Path
    ) -> EvaluationHistoryRegistry:
        root = Path(aegis_root).resolve()
        reg_p = (
            root / "data_local/reports/evaluation_history_registry_private.json"
        )
        if reg_p.is_file():
            return cls(json.loads(reg_p.read_text(encoding="utf-8")))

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
        max_h_sec = (
            max(step for _, step in HORIZONS) * 300 + 300
        )  # 240m = 14400s
        per_h_outcome = {
            h: int(last_origin + (step + 1) * 300) for h, step in HORIZONS
        }
        state = {
            "registry_version": REGISTRY_VERSION,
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
            "newly_matured_target_cells": 0,
            "newly_available_retrospective_observations": 0,
            "corrected_historical_outcomes": 0,
            "genuinely_prospective_forecasts": 0,
        }
        _atomic_json(reg_p, state)
        return cls(state)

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

    def assert_no_overlap(self, candidate_origins_utc: np.ndarray) -> None:
        arr = np.asarray(candidate_origins_utc, dtype=np.int64)
        if arr.size == 0:
            return
        min_req = self.min_independent_origin_utc
        bad = arr[arr < min_req]
        if bad.size > 0:
            raise ValueError(
                f"EvaluationHistoryRegistry boundary violation: "
                f"{bad.size} origins < min_independent_origin_utc ({min_req})"
            )

    def filter_new_origins(
        self, candidate_origins_utc: np.ndarray
    ) -> np.ndarray:
        arr = np.asarray(candidate_origins_utc, dtype=np.int64)
        return arr[arr >= self.min_independent_origin_utc]

    def summary_public(self) -> dict[str, Any]:
        pio = self.state["previously_inspected_origins"]
        return {
            "registry_version": self.state["registry_version"],
            "historical_holdout_count": pio["historical_holdout_count"],
            "recent_trio_560_count": pio["recent_trio_560_count"],
            "combined_unique_inspected_origins": pio["combined_unique_count"],
            "combined_origins_sha256": hashlib.sha256(
                str(pio["combined_sha256"]).encode("utf-8")
            ).hexdigest()[:16],
            "purge_sec": self.state["purge_sec"],
            "genuinely_prospective_forecasts": self.state[
                "genuinely_prospective_forecasts"
            ],
        }


if __name__ == "__main__":
    aegis_dir = Path(__file__).resolve().parents[2]
    fman = build_research_freeze_manifest(aegis_dir)
    reg = EvaluationHistoryRegistry.initialize_from_workspace(aegis_dir)
    print("Freeze manifest candidates:", list(fman["portfolio"].keys()))
    print(
        "Registry public summary:", json.dumps(reg.summary_public(), indent=2)
    )
