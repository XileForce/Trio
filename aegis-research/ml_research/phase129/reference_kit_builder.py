"""Phase 1.29 & 2Z: Deterministic sanitized native reference kit builder."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.phase18.sequence_builder import IndexedSequenceBuilder
from ml_research.phase129.structural_audit import (
    CONTEXT_19_CHANNELS,
    EXTENDED_72_FEATURE_NAMES,
    RESIDUAL_46_FEATURE_NAMES,
    SHORT_44_FEATURE_NAMES,
    build_72_feature_matrix_spec,
    build_compatibility_matrix,
)

KIT_SCHEMA_VERSION = "aegis_native_reference_kit_v1"
PRIVACY_CLASS = "PUBLIC_STRUCTURAL_METADATA_ONLY"
KIT_FILES = (
    "structural_spec.json",
    "preprocessing_fixtures.json",
    "model_representation_fixtures.json",
    "composition_fixtures.json",
)
FORBIDDEN_KEYS = {
    "thresholds",
    "leaf_value",
    "tree_structure",
    "ridge_coef",
    "ridge_intercept",
    "imputer_statistics",
    "scaler_mean",
    "scaler_scale",
    "channel_stats",
    "target_center",
    "target_scale",
    "offsets",
    "conformal_multipliers",
    "disagreement_slopes",
    "intercepts",
    "pt_model_str",
    "lo_model_str",
    "hi_model_str",
    "booster_text",
}
FORBIDDEN_SUBSTRINGS = (
    "models_local",
    "data_local",
    "apple_health_export",
    "glooko_export",
    "C:\\",
    "/Users/",
    "restic-pass",
)


def _git_head(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _empty_tables() -> dict[str, dict[str, list[Any]]]:
    cgm_cols = {
        "event_utc": [],
        "event_end_utc": [],
        "hk_creation_utc": [],
        "record_created_utc": [],
        "first_observed_utc": [],
        "available_utc": [],
        "availability_source": [],
        "availability_confidence": [],
        "availability_assumption": [],
        "record_revision": [],
        "creation_delay_sec": [],
        "glucose_mgdl": [],
        "source_name": [],
        "local_hour": [],
        "day_of_week": [],
        "utc_offset_min": [],
        "is_tz_shift": [],
        "prev_gap_sec": [],
        "is_sensor_gap": [],
        "is_post_gap_warmup": [],
        "is_anomalous_jump": [],
    }
    return {
        "cgm": dict(cgm_cols),
        "cgm_canonical": {k: list(v) for k, v in cgm_cols.items()},
        "cgm_raw": {
            "event_utc": [],
            "event_end_utc": [],
            "hk_creation_utc": [],
            "record_created_utc": [],
            "first_observed_utc": [],
            "available_utc": [],
            "availability_source": [],
            "availability_confidence": [],
            "availability_assumption": [],
            "record_revision": [],
            "creation_delay_sec": [],
            "glucose_mgdl": [],
            "source_name": [],
            "source_priority": [],
            "local_hour": [],
            "day_of_week": [],
            "utc_offset_min": [],
            "is_tz_shift": [],
        },
        "insulin": {
            "start_utc": [],
            "end_utc": [],
            "event_end_utc": [],
            "hk_creation_utc": [],
            "record_created_utc": [],
            "first_observed_utc": [],
            "available_utc": [],
            "availability_source": [],
            "availability_confidence": [],
            "availability_assumption": [],
            "record_revision": [],
            "units": [],
            "delivery_reason": [],
            "insulin_type": [],
            "scheduled_basal_rate_u_hr": [],
            "programmed_temp_basal_rate": [],
            "is_automatically_issued": [],
            "is_manually_entered": [],
            "is_suspend": [],
            "delivery_status": [],
            "source_name": [],
        },
        "meals": {
            "event_utc": [],
            "event_end_utc": [],
            "hk_creation_utc": [],
            "record_created_utc": [],
            "first_observed_utc": [],
            "available_utc": [],
            "availability_source": [],
            "availability_confidence": [],
            "availability_assumption": [],
            "record_revision": [],
            "nutrient_type": [],
            "grams": [],
            "source_name": [],
        },
        "wearables": {
            "record_type": [],
            "start_utc": [],
            "end_utc": [],
            "event_end_utc": [],
            "hk_creation_utc": [],
            "record_created_utc": [],
            "first_observed_utc": [],
            "available_utc": [],
            "availability_source": [],
            "availability_confidence": [],
            "availability_assumption": [],
            "record_revision": [],
            "value": [],
            "category": [],
            "source_name": [],
        },
        "workouts": {
            "start_utc": [],
            "end_utc": [],
            "event_end_utc": [],
            "hk_creation_utc": [],
            "record_created_utc": [],
            "first_observed_utc": [],
            "available_utc": [],
            "availability_source": [],
            "availability_confidence": [],
            "availability_assumption": [],
            "record_revision": [],
            "activity_type": [],
            "duration_min": [],
            "total_kcal": [],
            "source_name": [],
        },
        "manual_context": {
            "event_utc": [],
            "logged_utc": [],
            "available_utc": [],
            "tag": [],
            "value": [],
            "confirmed_state": [],
            "is_retrospective_entry": [],
        },
    }


def _sanitized_float_row(arr: np.ndarray) -> list[float | None]:
    return [
        round(float(x), 8) if np.isfinite(x) else None for x in arr.tolist()
    ]


def _build_structural_spec(source_rev: str) -> dict[str, Any]:
    return {
        "schema_version": KIT_SCHEMA_VERSION,
        "privacy_classification": PRIVACY_CLASS,
        "source_revision": source_rev,
        "horizons_minutes": list(range(5, 245, 5)),
        "short_horizon_44": {
            "models": [
                "phase1_3_30m",
                "phase1_3_60m",
                "phase1_5_30m",
                "phase1_5_60m",
            ],
            "identical_feature_order_across_families": True,
            "feature_names": list(SHORT_44_FEATURE_NAMES),
            "bundle_format": "aegis_lgbm_bundle_v2",
            "heads": ["pt_model_str", "lo_model_str", "hi_model_str"],
            "calibrator_fields": ["alpha", "q_hat"],
            "gate_fields": [
                "abstention_cfg",
                "max_width_mgdl",
                "ood_col_indices",
                "requires_insulin",
                "train_median",
                "train_scale",
            ],
            "output_units": "mg/dL",
        },
        "extended_72": {
            "graphs": ["broad_full_s6", "recent_60d_s1"],
            "identical_feature_order": True,
            "feature_names": list(EXTENDED_72_FEATURE_NAMES),
            "conditioned_input_names": [
                *EXTENDED_72_FEATURE_NAMES,
                "horizon_minutes",
            ],
            "residual_input_names": list(RESIDUAL_46_FEATURE_NAMES),
            "independent_boosters_per_graph": 48,
            "conditioned_boosters_per_graph": 1,
            "residual_stages_per_graph": 48,
            "weights_shape": [48, 3],
        },
        "contextual_lstm": {
            "architecture": "lstm_typed_step_v1",
            "context_length": 288,
            "n_channels": 19,
            "n_masks": 19,
            "packed_width": 38,
            "parameter_count": 31177,
            "output_shape": [1, 48, 3],
            "channels": list(CONTEXT_19_CHANNELS),
            "inverse_output_transform": (
                "median_tensor * target_scale + target_center"
            ),
        },
        "composition_and_method_c": {
            "parent_blend_weights_shape": [48, 2],
            "equal_weight_ensemble": [0.5, 0.5],
            "calibration_offsets_shape": [48],
            "calibration_floor_shape": [48],
            "method_c_formula": (
                "err_hat = max(a + b * |lgbm - lstm|, 1.0); "
                "half_width = q * err_hat"
            ),
            "method_c_vector_lengths": 48,
            "method_c_dependencies": [
                "lgbm_parent",
                "contextual_lstm",
                "sealed_epoch_sidecar",
            ],
        },
        "inventoried_candidates_only": {
            "arm_b_width": 125,
            "arm_c_width": 132,
            "status": "INVENTORIED_NOT_NATIVE_SCOPE",
        },
        "representation_requirements": {
            "decision_types": ["<="],
            "missing_types": ["NaN", "None"],
            "default_left_values": [False, True],
            "has_linear_leaves": False,
            "has_categorical_splits": False,
            "objectives": ["regression", "quantile"],
            "format_version": "v4",
        },
        "compatibility_matrix": build_compatibility_matrix(),
        "preprocessing_72_matrix": build_72_feature_matrix_spec(),
    }


def _build_preprocessing_fixtures(source_rev: str) -> dict[str, Any]:
    base_ts = 1_800_000_000  # Synthetic epoch outside personal history
    cgm_rows = [
        {
            "event_utc": base_ts - (11 - i) * 300,
            "event_end_utc": base_ts - (11 - i) * 300,
            "hk_creation_utc": base_ts
            - (11 - i) * 300
            + (600 if i == 10 else 10),
            "record_created_utc": base_ts
            - (11 - i) * 300
            + (600 if i == 10 else 10),
            "first_observed_utc": base_ts
            - (11 - i) * 300
            + (600 if i == 10 else 10),
            "available_utc": base_ts
            - (11 - i) * 300
            + (600 if i == 10 else 10),
            "availability_source": "synthetic",
            "availability_confidence": "high",
            "availability_assumption": "synthetic",
            "record_revision": 1,
            "creation_delay_sec": 600 if i == 10 else 10,
            "glucose_mgdl": 110.0 + float(i * 2),
            "source_name": "synthetic_cgm",
            "source_priority": 1,
            "local_hour": (12.0 + i * 5.0 / 60.0) % 24.0,
            "day_of_week": 2,
            "utc_offset_min": -480 if i < 6 else -420,
            "is_tz_shift": i == 6,
            "prev_gap_sec": 300,
            "is_sensor_gap": False,
            "is_post_gap_warmup": False,
            "is_anomalous_jump": False,
        }
        for i in range(12)
    ]
    # Duplicate & revision at t = base_ts - 600
    rev_row = dict(cgm_rows[-3])
    rev_row["available_utc"] = base_ts - 500
    rev_row["glucose_mgdl"] = 135.0
    rev_row["source_priority"] = 0
    rev_row["record_revision"] = 2
    cgm_rows.append(rev_row)

    tbl = _empty_tables()
    for r in cgm_rows:
        for k in tbl["cgm"]:
            tbl["cgm"][k].append(r[k])
            tbl["cgm_canonical"][k].append(r[k])
        for k in tbl["cgm_raw"]:
            tbl["cgm_raw"][k].append(r[k])

    wear_rows = [
        {
            "record_type": "HeartRate",
            "start_utc": base_ts - 300,
            "end_utc": base_ts - 300,
            "event_end_utc": base_ts - 300,
            "hk_creation_utc": base_ts - 250,
            "record_created_utc": base_ts - 250,
            "first_observed_utc": base_ts - 250,
            "available_utc": base_ts - 250,
            "availability_source": "synthetic",
            "availability_confidence": "high",
            "availability_assumption": "synthetic",
            "record_revision": 1,
            "value": 72.0,
            "category": "",
            "source_name": "synthetic_watch",
        },
        {
            "record_type": "StepCount",
            "start_utc": base_ts - 300,
            "end_utc": base_ts - 300,
            "event_end_utc": base_ts - 300,
            "hk_creation_utc": base_ts - 250,
            "record_created_utc": base_ts - 250,
            "first_observed_utc": base_ts - 250,
            "available_utc": base_ts - 250,
            "availability_source": "synthetic",
            "availability_confidence": "high",
            "availability_assumption": "synthetic",
            "record_revision": 1,
            "value": 0.0,
            "category": "",
            "source_name": "synthetic_watch",
        },
    ]
    for wr in wear_rows:
        for k in tbl["wearables"]:
            tbl["wearables"][k].append(wr[k])

    cfg = Phase1Config()
    origins = np.array(
        [base_ts, base_ts - 1800, base_ts + 3600], dtype=np.int64
    )
    mat, names, _ = build_feature_matrix(tbl, origins, cfg)
    seq = IndexedSequenceBuilder(tbl).build(
        origins[:2], contract="contextual", context_len=288
    )

    return {
        "schema_version": KIT_SCHEMA_VERSION,
        "privacy_classification": PRIVACY_CLASS,
        "source_revision": source_rev,
        "provenance": "synthetic_generator_phase129_v1",
        "scenarios_covered": [
            "ordinary_records",
            "missing_values",
            "observed_zeros_steps",
            "late_arrivals_available_gt_cutoff",
            "revisions_lower_priority_wins",
            "duplicate_records",
            "timezone_dst_shift",
            "partial_windows",
            "unavailable_contextual_inputs",
            "invalid_feature_ordering_case",
        ],
        "synthetic_inputs": {
            "origins_utc": origins.tolist(),
            "cgm_rows": cgm_rows,
            "wearable_rows": wear_rows,
        },
        "expected_feature_names": names,
        "expected_feature_matrix": [_sanitized_float_row(r) for r in mat],
        "expected_context_channel_names": list(seq.channel_names),
        "expected_context_shape": list(seq.values.shape),
        "expected_context_last_row": [
            _sanitized_float_row(seq.values[i, -1, :]) for i in range(2)
        ],
        "negative_case_invalid_order": {
            "swapped_names": [names[1], names[0], *names[2:]],
            "expected_error": "NativeResearchContractError.featureSchema",
        },
    }


def _make_synthetic_stump_text(
    *,
    feature_idx: int,
    threshold: float,
    left_val: float,
    right_val: float,
    default_left: bool,
    missing_type: str,
    objective: str,
) -> str:
    dleft_str = "1" if default_left else "0"
    m_code = "1" if missing_type == "None" else "0"
    dec_type = "0" if default_left else "1"
    # Use LightGBM native text v4 format
    _ = dec_type
    return (
        "tree\n"
        "version=v4\n"
        "num_class=1\n"
        "num_tree_per_iteration=1\n"
        "label_index=0\n"
        "max_feature_idx=3\n"
        f"objective={objective}\n"
        "feature_names=f0 f1 f2 f3\n"
        "feature_infos=none none none none\n"
        "tree_sizes=200\n\n"
        "Tree=0\n"
        "num_leaves=2\n"
        "num_cat=0\n"
        f"split_feature={feature_idx}\n"
        "split_gain=1.0\n"
        f"threshold={threshold}\n"
        f"decision_type="
        f"{2 + (1 if default_left else 0) + (8 if m_code == '1' else 0)}\n"
        "left_child=-1\n"
        "right_child=-2\n"
        f"leaf_value={left_val} {right_val}\n"
        "leaf_weight=1 1\n"
        "leaf_count=1 1\n"
        "internal_value=0\n"
        "internal_weight=0\n"
        "internal_count=2\n"
        "is_linear=0\n"
        "shrinkage=1\n\n"
        "end of trees\n"
        "pandas_categorical:null\n"
        f"# synthetic_default_left={dleft_str}_missing={missing_type}\n"
    )


def _build_model_representation_fixtures(source_rev: str) -> dict[str, Any]:
    specs = [
        {
            "id": "synth_reg_nan_left",
            "feature_idx": 0,
            "threshold": 120.5,
            "left_val": -2.5,
            "right_val": 4.0,
            "default_left": True,
            "missing_type": "NaN",
            "objective": "regression",
        },
        {
            "id": "synth_reg_none_right",
            "feature_idx": 1,
            "threshold": 10.0,
            "left_val": 1.25,
            "right_val": 6.75,
            "default_left": False,
            "missing_type": "None",
            "objective": "regression",
        },
        {
            "id": "synth_quantile_lo",
            "feature_idx": 2,
            "threshold": 0.0,
            "left_val": 95.0,
            "right_val": 110.0,
            "default_left": True,
            "missing_type": "NaN",
            "objective": "quantile",
        },
    ]
    probe_x = np.array(
        [
            [100.0, 5.0, -1.0, 0.0],
            [150.0, 15.0, 1.0, 0.0],
            [np.nan, np.nan, np.nan, 0.0],
        ],
        dtype=np.float32,
    )
    cases = []
    for sp in specs:
        txt = _make_synthetic_stump_text(
            feature_idx=int(sp["feature_idx"]),
            threshold=float(sp["threshold"]),
            left_val=float(sp["left_val"]),
            right_val=float(sp["right_val"]),
            default_left=bool(sp["default_left"]),
            missing_type=str(sp["missing_type"]),
            objective=str(sp["objective"]),
        )
        b = lgb.Booster(model_str=txt)
        preds = [round(float(v), 8) for v in b.predict(probe_x).tolist()]
        cases.append(
            {
                "id": sp["id"],
                "provenance": "manually_authored_synthetic_stump",
                "objective": sp["objective"],
                "decision_type": "<=",
                "missing_type": sp["missing_type"],
                "default_left": sp["default_left"],
                "synthetic_booster_text": txt,
                "probe_inputs": [
                    [None if np.isnan(x) else float(x) for x in r]
                    for r in probe_x.tolist()
                ],
                "expected_predictions": preds,
            }
        )
    return {
        "schema_version": KIT_SCHEMA_VERSION,
        "privacy_classification": PRIVACY_CLASS,
        "source_revision": source_rev,
        "cases": cases,
    }


def _build_composition_fixtures(source_rev: str) -> dict[str, Any]:
    return {
        "schema_version": KIT_SCHEMA_VERSION,
        "privacy_classification": PRIVACY_CLASS,
        "source_revision": source_rev,
        "provenance": "synthetic_composition_cases_v1",
        "valid_cases": {
            "horizons_minutes": list(range(5, 245, 5)),
            "broad_point": [120.0] * 48,
            "recent_point": [124.0] * 48,
            "parent_blend_weights": [[0.5, 0.5]] * 48,
            "expected_parent": [122.0] * 48,
            "contextual_lstm_median": [118.0] * 48,
            "expected_raw_equal": [120.0] * 48,
            "synthetic_offsets": [1.5] * 48,
            "pads_positive": [12.0] * 48,
            "expected_calibrated_point": [121.5] * 48,
            "expected_calibrated_low": [109.5] * 48,
            "expected_calibrated_high": [133.5] * 48,
            "method_c_a": 2.0,
            "method_c_b": 0.25,
            "method_c_q": 1.5,
            "expected_method_c_err_hat": 3.0,
            "expected_method_c_half_width": 4.5,
        },
        "boundary_and_negative_cases": [
            {
                "id": "invalid_weight_sum",
                "weights": [0.6, 0.6],
                "expected": "REJECT",
                "guard_kind": "python_parity",
            },
            {
                "id": "missing_component_propagates_nil",
                "broad_cell": None,
                "recent_cell": 120.0,
                "expected": None,
                "guard_kind": "python_parity",
            },
            {
                "id": "calibration_pad_zero",
                "pad": 0.0,
                "expected": "ALLOW_OR_GUARD_NOTE",
                "guard_kind": "proposed_integrity_guard",
            },
            {
                "id": "calibration_pad_negative",
                "pad": -1.0,
                "expected": "REJECT",
                "guard_kind": "proposed_integrity_guard",
            },
            {
                "id": "calibration_pad_unavailable",
                "pad": None,
                "expected_low": None,
                "expected_high": None,
                "guard_kind": "python_parity",
            },
            {
                "id": "normalization_scale_zero",
                "scale": 0.0,
                "expected": "REJECT",
                "guard_kind": "python_parity",
            },
            {
                "id": "method_c_negative_multiplier",
                "q": -1.0,
                "expected": "REJECT",
                "guard_kind": "proposed_integrity_guard",
            },
            {
                "id": "nonfinite_input_nan",
                "value": None,
                "expected": None,
                "guard_kind": "python_parity",
            },
        ],
    }


def validate_sanitized_kit(kit_dir: Path) -> dict[str, Any]:
    """Verify explicit allowlist & zero private/personal leaks across kit."""
    kdir = Path(kit_dir).resolve()
    for fname in KIT_FILES:
        fp = kdir / fname
        if not fp.is_file():
            raise ValueError(f"Missing sanitized kit file: {fname}")
        raw_txt = fp.read_text(encoding="utf-8")
        for sub in FORBIDDEN_SUBSTRINGS:
            if sub.lower() in raw_txt.lower():
                raise ValueError(
                    f"Forbidden private substring '{sub}' found in {fname}"
                )
        obj = json.loads(raw_txt)
        if obj.get("privacy_classification") != PRIVACY_CLASS:
            raise ValueError(f"Invalid privacy_classification in {fname}")
        if obj.get("schema_version") != KIT_SCHEMA_VERSION:
            raise ValueError(f"Invalid schema_version in {fname}")

        def _scan(node: Any) -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    if k in FORBIDDEN_KEYS:
                        raise ValueError(
                            f"Forbidden private key '{k}' in {fname}"
                        )
                    _scan(v)
            elif isinstance(node, list):
                for item in node:
                    _scan(item)

        _scan(obj)
    return {"validated": True, "files": list(KIT_FILES)}


def build_sanitized_reference_kit(
    repo_root: Path, out_dir: Path
) -> dict[str, Any]:
    """Generate and validate all 4 sanitized reference kit JSON files."""
    srev = _git_head(Path(repo_root).resolve())
    od = Path(out_dir).resolve()
    od.mkdir(parents=True, exist_ok=True)
    builders = {
        "structural_spec.json": _build_structural_spec(srev),
        "preprocessing_fixtures.json": _build_preprocessing_fixtures(srev),
        "model_representation_fixtures.json": (
            _build_model_representation_fixtures(srev)
        ),
        "composition_fixtures.json": _build_composition_fixtures(srev),
    }
    for fname, payload in builders.items():
        (od / fname).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    val = validate_sanitized_kit(od)
    return {"out_dir": str(od), "source_revision": srev, **val}
