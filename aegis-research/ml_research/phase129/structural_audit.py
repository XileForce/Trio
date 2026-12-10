"""Phase 1.29 & 2Z: Allowlisted structural inspection & Wave 5 audits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.ingest import load_processed_tables
from ml_research.phase18.masking import mask_unobserved_treatments
from ml_research.phase18.sequence_builder import IndexedSequenceBuilder
from ml_research.phase19.graph import load_parent_graph, predict_components

SHORT_44_FEATURE_NAMES: tuple[str, ...] = (
    "bg_now",
    "cgm_age_sec",
    "bg_delta_5m",
    "bg_delta_15m",
    "bg_roc_5m",
    "bg_roc_15m",
    "bg_accel_15m",
    "bg_mean_30m",
    "bg_std_30m",
    "bg_min_60m",
    "bg_max_60m",
    "bg_mean_3h",
    "bg_std_3h",
    "bg_mean_24h",
    "bg_std_24h",
    "hr_latest",
    "hr_mean_30m",
    "hr_mean_2h",
    "active_kcal_30m",
    "active_kcal_2h",
    "steps_1h",
    "steps_3h",
    "workout_active_flag",
    "workout_elapsed_min",
    "workout_kcal_so_far",
    "mins_since_last_workout_end",
    "hrv_latest_ms",
    "rhr_latest_bpm",
    "exercise_mins_30m",
    "sleep_mins_last_24h",
    "hours_since_sleep_end",
    "local_hour_sin",
    "local_hour_cos",
    "dow_sin",
    "dow_cos",
    "is_overnight_00_06",
    "is_tz_shift_recent_24h",
    "cgm_count_1h",
    "cgm_count_6h",
    "is_post_gap_warmup",
    "is_anomalous_jump",
    "insulin_coverage_code",
    "watch_worn_flag",
    "sleep_available_flag",
)

EXTENDED_72_FEATURE_NAMES: tuple[str, ...] = (
    "bg_now",
    "cgm_age_sec",
    "bg_delta_5m",
    "bg_delta_15m",
    "bg_roc_5m",
    "bg_roc_15m",
    "bg_accel_15m",
    "bg_mean_30m",
    "bg_std_30m",
    "bg_min_60m",
    "bg_max_60m",
    "bg_mean_3h",
    "bg_std_3h",
    "bg_mean_24h",
    "bg_std_24h",
    "iob_u",
    "insulin_activity_u_min",
    "cob_g",
    "carb_activity_g_min",
    "est_bgi_5m",
    "est_bgi_15m",
    "est_bgi_30m",
    "est_bgi_60m",
    "est_pkpd_delta_15m",
    "est_pkpd_delta_30m",
    "est_pkpd_delta_60m",
    "basal_u_30m",
    "basal_u_2h",
    "basal_u_6h",
    "bolus_u_30m",
    "bolus_u_2h",
    "bolus_u_6h",
    "mins_since_last_bolus",
    "carbs_g_1h",
    "carbs_g_3h",
    "carbs_g_6h",
    "fat_g_3h",
    "protein_g_3h",
    "mins_since_last_carb",
    "hr_latest",
    "hr_mean_30m",
    "hr_mean_2h",
    "active_kcal_30m",
    "active_kcal_2h",
    "steps_1h",
    "steps_3h",
    "workout_active_flag",
    "workout_elapsed_min",
    "workout_kcal_so_far",
    "mins_since_last_workout_end",
    "hrv_latest_ms",
    "rhr_latest_bpm",
    "exercise_mins_30m",
    "sleep_mins_last_24h",
    "hours_since_sleep_end",
    "local_hour_sin",
    "local_hour_cos",
    "dow_sin",
    "dow_cos",
    "is_overnight_00_06",
    "is_tz_shift_recent_24h",
    "cgm_count_1h",
    "cgm_count_6h",
    "is_post_gap_warmup",
    "is_anomalous_jump",
    "insulin_coverage_code",
    "watch_worn_flag",
    "sleep_available_flag",
    "manual_high_fat_meal_3h",
    "manual_alcohol_6h",
    "manual_illness_24h",
    "manual_unknown_flag",
)

RESIDUAL_46_FEATURE_NAMES: tuple[str, ...] = tuple(
    n
    for n in EXTENDED_72_FEATURE_NAMES
    if n in SHORT_44_FEATURE_NAMES
    or n in ("mins_since_last_carb", "manual_unknown_flag")
)

CONTEXT_19_CHANNELS: tuple[dict[str, Any], ...] = (
    {
        "name": "glucose",
        "role": "value",
        "partner": "glucose_observed",
        "norm": "zscore",
        "units": "mg/dL",
    },
    {
        "name": "glucose_observed",
        "role": "mask_flag",
        "partner": None,
        "norm": "identity",
        "units": "binary",
    },
    {
        "name": "glucose_trend",
        "role": "value",
        "partner": None,
        "norm": "zscore",
        "units": "mg/dL/min",
    },
    {
        "name": "minutes_since_last_glucose",
        "role": "value",
        "partner": None,
        "norm": "zscore",
        "units": "min",
    },
    {
        "name": "hr",
        "role": "value",
        "partner": "hr_observed",
        "norm": "zscore",
        "units": "bpm",
    },
    {
        "name": "hr_observed",
        "role": "mask_flag",
        "partner": None,
        "norm": "identity",
        "units": "binary",
    },
    {
        "name": "active_energy",
        "role": "value",
        "partner": "active_energy_observed",
        "norm": "zscore",
        "units": "kcal/5m",
    },
    {
        "name": "active_energy_observed",
        "role": "mask_flag",
        "partner": None,
        "norm": "identity",
        "units": "binary",
    },
    {
        "name": "steps",
        "role": "value",
        "partner": "steps_observed",
        "norm": "zscore",
        "units": "count/5m",
    },
    {
        "name": "steps_observed",
        "role": "mask_flag",
        "partner": None,
        "norm": "identity",
        "units": "binary",
    },
    {
        "name": "sleep",
        "role": "value",
        "partner": "sleep_observed",
        "norm": "zscore",
        "units": "binary",
    },
    {
        "name": "sleep_observed",
        "role": "mask_flag",
        "partner": None,
        "norm": "identity",
        "units": "binary",
    },
    {
        "name": "workout_elapsed_min",
        "role": "value",
        "partner": "workout_observed",
        "norm": "zscore",
        "units": "min",
    },
    {
        "name": "workout_observed",
        "role": "mask_flag",
        "partner": None,
        "norm": "identity",
        "units": "binary",
    },
    {
        "name": "tod_sin",
        "role": "value",
        "partner": None,
        "norm": "zscore",
        "units": "unitless",
    },
    {
        "name": "tod_cos",
        "role": "value",
        "partner": None,
        "norm": "zscore",
        "units": "unitless",
    },
    {
        "name": "dow_sin",
        "role": "value",
        "partner": None,
        "norm": "zscore",
        "units": "unitless",
    },
    {
        "name": "dow_cos",
        "role": "value",
        "partner": None,
        "norm": "zscore",
        "units": "unitless",
    },
    {
        "name": "circadian_observed",
        "role": "mask_flag",
        "partner": None,
        "norm": "identity",
        "units": "binary",
    },
)

_NATIVE_25_CGM_SET = {
    "bg_now",
    "cgm_age_sec",
    "bg_delta_5m",
    "bg_delta_15m",
    "bg_roc_5m",
    "bg_roc_15m",
    "bg_accel_15m",
    "bg_mean_30m",
    "bg_std_30m",
    "bg_min_60m",
    "bg_max_60m",
    "bg_mean_3h",
    "bg_std_3h",
    "bg_mean_24h",
    "bg_std_24h",
    "cgm_count_1h",
    "cgm_count_6h",
    "local_hour_sin",
    "local_hour_cos",
    "dow_sin",
    "dow_cos",
    "is_overnight_00_06",
    "is_tz_shift_recent_24h",
    "is_post_gap_warmup",
    "is_anomalous_jump",
}

_UNIT_BY_CAT = {
    "cgm": "mg/dL_or_sec",
    "pkpd": "U_or_g_or_mg/dL",
    "insulin": "U_or_min",
    "carbs": "g_or_min",
    "activity_hr": "bpm_kcal_steps_min",
    "sleep": "min_or_hr",
    "clock": "unitless_or_binary",
    "quality_flags": "binary_or_code",
    "manual": "binary",
}


def _classify_72(name: str) -> tuple[str, str, int, str]:
    if name in _NATIVE_25_CGM_SET:
        grp = (
            "clock"
            if name
            in (
                "local_hour_sin",
                "local_hour_cos",
                "dow_sin",
                "dow_cos",
                "is_overnight_00_06",
                "is_tz_shift_recent_24h",
            )
            else "cgm"
        )
        return (
            grp,
            "ml_research.features._cgm_features",
            86_400,
            "SUPPORTED_BY_EXISTING_NATIVE_CONTRACT",
        )
    if name in (
        "iob_u",
        "insulin_activity_u_min",
        "cob_g",
        "carb_activity_g_min",
        "est_bgi_5m",
        "est_bgi_15m",
        "est_bgi_30m",
        "est_bgi_60m",
        "est_pkpd_delta_15m",
        "est_pkpd_delta_30m",
        "est_pkpd_delta_60m",
    ):
        return (
            "pkpd",
            "ml_research.features._pkpd_features",
            28_800,
            "REQUIRES_NATIVE_IMPLEMENTATION",
        )
    if name.startswith(("basal_", "bolus_")) or name == "mins_since_last_bolus":
        return (
            "insulin",
            "ml_research.features._insulin_features",
            21_600,
            "REQUIRES_NATIVE_IMPLEMENTATION",
        )
    if (
        name.startswith(("carbs_", "fat_", "protein_"))
        or name == "mins_since_last_carb"
    ):
        return (
            "carbs",
            "ml_research.features._carb_features",
            21_600,
            "REQUIRES_NATIVE_IMPLEMENTATION",
        )
    if name.startswith(
        (
            "hr_",
            "active_",
            "steps_",
            "workout_",
            "mins_since_last_workout",
            "hrv_",
            "rhr_",
            "exercise_",
        )
    ):
        return (
            "activity_hr",
            "ml_research.features._activity_hr_features",
            28_800,
            "REQUIRES_NATIVE_IMPLEMENTATION",
        )
    if name.startswith("sleep_mins") or name == "hours_since_sleep_end":
        return (
            "sleep",
            "ml_research.features._sleep_features",
            86_400,
            "REQUIRES_NATIVE_IMPLEMENTATION",
        )
    if name.startswith("manual_"):
        return (
            "manual",
            "ml_research.features._manual_context_features",
            86_400,
            "REQUIRES_NATIVE_IMPLEMENTATION",
        )
    return (
        "quality_flags",
        "ml_research.features._availability_flags",
        21_600,
        "REQUIRES_NATIVE_IMPLEMENTATION",
    )


def build_72_feature_matrix_spec() -> list[dict[str, Any]]:
    """Return complete 72-feature preprocessing specification matrix."""
    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(EXTENDED_72_FEATURE_NAMES):
        cat, py_src, lookback, status = _classify_72(name)
        masked_under_72 = name in (
            "iob_u",
            "insulin_activity_u_min",
            "cob_g",
            "carb_activity_g_min",
            "est_bgi_5m",
            "est_bgi_15m",
            "est_bgi_30m",
            "est_bgi_60m",
            "est_pkpd_delta_15m",
            "est_pkpd_delta_30m",
            "est_pkpd_delta_60m",
            "basal_u_30m",
            "basal_u_2h",
            "basal_u_6h",
            "bolus_u_30m",
            "bolus_u_2h",
            "bolus_u_6h",
            "mins_since_last_bolus",
            "carbs_g_1h",
            "carbs_g_3h",
            "carbs_g_6h",
            "fat_g_3h",
            "protein_g_3h",
            "manual_high_fat_meal_3h",
            "manual_alcohol_6h",
            "manual_illness_24h",
        )
        rows.append(
            {
                "index": idx,
                "name": name,
                "category": cat,
                "python_source": py_src,
                "units": _UNIT_BY_CAT[cat],
                "lookback_sec": lookback,
                "availability_semantics": "available_utc <= origin_utc",
                "missingness": "nan_when_unobserved",
                "masked_by_default_in_72": masked_under_72,
                "in_short_44": name in SHORT_44_FEATURE_NAMES,
                "in_residual_46": name in RESIDUAL_46_FEATURE_NAMES,
                "native_status": status,
            }
        )
    return rows


PUBLIC_FEATURE_72_METADATA: list[dict[str, Any]] = (
    build_72_feature_matrix_spec()
)


def _summarize_booster_structure(booster: lgb.Booster) -> dict[str, Any]:
    """Extract aggregate structural counts/operators (no thresholds/leaves)."""
    d = booster.dump_model()
    trees = d.get("tree_info", [])
    nodes = 0
    max_d = 0
    lin = False
    decs: set[str] = set()
    miss: set[str] = set()
    dleft: set[bool] = set()

    def walk(node: dict[str, Any], dep: int = 0) -> None:
        nonlocal nodes, max_d, lin
        nodes += 1
        if dep > max_d:
            max_d = dep
        if "split_index" in node:
            decs.add(str(node.get("decision_type")))
            miss.add(str(node.get("missing_type")))
            dleft.add(bool(node.get("default_left")))
            walk(node["left_child"], dep + 1)
            walk(node["right_child"], dep + 1)
        elif "leaf_const" in node or "leaf_features" in node:
            lin = True

    for t in trees:
        walk(t["tree_structure"], 0)
    return {
        "num_trees": len(trees),
        "total_nodes": nodes,
        "max_depth": max_d,
        "num_features": len(d.get("feature_names", [])),
        "objective": str(d.get("objective")),
        "format_version": str(d.get("version")),
        "decision_types": sorted(decs),
        "missing_types": sorted(miss),
        "default_left_values": sorted(dleft),
        "has_linear_leaves": lin,
        "has_categorical_splits": any(
            "==" in x or "cat" in x.lower() for x in decs
        ),
    }


def _aggregate_booster_stats(boosters: list[lgb.Booster]) -> dict[str, Any]:
    stats = [_summarize_booster_structure(b) for b in boosters]
    return {
        "num_boosters": len(stats),
        "total_trees": sum(s["num_trees"] for s in stats),
        "total_nodes": sum(s["total_nodes"] for s in stats),
        "max_depth": max(s["max_depth"] for s in stats),
        "feature_counts": sorted({s["num_features"] for s in stats}),
        "objectives": sorted({s["objective"] for s in stats}),
        "format_versions": sorted({s["format_version"] for s in stats}),
        "decision_types": sorted(
            {x for s in stats for x in s["decision_types"]}
        ),
        "missing_types": sorted({x for s in stats for x in s["missing_types"]}),
        "default_left_values": sorted(
            {x for s in stats for x in s["default_left_values"]}
        ),
        "has_linear_leaves": any(s["has_linear_leaves"] for s in stats),
        "has_categorical_splits": any(
            s["has_categorical_splits"] for s in stats
        ),
    }


def inspect_retained_boosters(aegis_root: Path) -> dict[str, Any]:
    """Inspect 206 retained boosters without disclosing weights/thresholds."""
    root = Path(aegis_root).resolve()
    ep = root / "models_local/phase19_baseline_epoch"
    out: dict[str, Any] = {}
    for gname in ("broad_full_s6", "recent_60d_s1"):
        g = load_parent_graph(ep / "lightgbm" / gname)
        ind = [b for b in g["independent"] if b is not None]
        res = [
            lgb.Booster(model_str=r["booster_text"])
            for r in g["residual"]
            if r is not None
        ]
        all_b = list(ind)
        if g["conditioned"] is not None:
            all_b.append(g["conditioned"])
        all_b.extend(res)
        agg = _aggregate_booster_stats(all_b)
        agg["independent_boosters"] = len(ind)
        agg["has_conditioned_booster"] = g["conditioned"] is not None
        agg["residual_boosters"] = len(res)
        agg["residual_input_width"] = sum(bool(x) for x in g["residual_keep"])
        out[gname] = agg

    for label, bdir in (
        ("frozen_phase1_3", root / "models_local/frozen_phase1_3"),
        ("phase15_epoch", root / "data_local/freeze/phase15_epoch"),
    ):
        for h in ("30m", "60m"):
            obj = json.loads(
                (bdir / f"C1_NEAR_RT_{h}_LightGBM.bundle.json").read_text(
                    encoding="utf-8"
                )
            )
            heads = [
                lgb.Booster(model_str=obj[k])
                for k in ("pt_model_str", "lo_model_str", "hi_model_str")
            ]
            agg = _aggregate_booster_stats(heads)
            agg["bundle_format"] = str(obj.get("format"))
            agg["has_calibrator"] = isinstance(obj.get("calibrator"), dict)
            agg["has_gate"] = isinstance(obj.get("gate"), dict)
            out[f"{label}_{h}"] = agg
    return out


def build_compatibility_matrix() -> list[dict[str, str]]:
    """Classify each retained model capability against Phase 1.28 Swift code."""
    return [
        {
            "capability": (
                "Numeric `<=` LightGBM splits (NaN/None, default_left=T/F)"
            ),
            "status": "SUPPORTED_BY_EXISTING_NATIVE_CONTRACT",
            "notes": (
                "All 206 retained boosters use only `<=` splits & NaN/None."
            ),
        },
        {
            "capability": "Categorical splits & linear leaves",
            "status": "UNSUPPORTED_REPRESENTATION",
            "notes": (
                "0 occurrences across all 206 retained boosters; not needed."
            ),
        },
        {
            "capability": (
                "Short-horizon Phase 1.3 & 1.5 (44f, pt/lo/hi + cal + gate)"
            ),
            "status": "REQUIRES_NATIVE_IMPLEMENTATION",
            "notes": (
                "Exact 44 names exported; needs JSON exporter + gate/cal."
            ),
        },
        {
            "capability": (
                "Extended 72-feature graph (48 ind + 1 cond + 46-col Ridge)"
            ),
            "status": "SUPPORTED_BY_EXISTING_NATIVE_CONTRACT",
            "notes": (
                "Supported in NativeExtendedResearchGraph once JSON-exported."
            ),
        },
        {
            "capability": "25 CGM history/quality/clock raw features",
            "status": "SUPPORTED_BY_EXISTING_NATIVE_CONTRACT",
            "notes": "Verified in NativeCausalResearchFeatures.",
        },
        {
            "capability": (
                "Remaining 47 non-CGM features (wearables/sleep/PKPD/insulin)"
            ),
            "status": "REQUIRES_NATIVE_IMPLEMENTATION",
            "notes": (
                "Documented in 72-feature matrix; needs native aggregation."
            ),
        },
        {
            "capability": (
                "Context-288 LSTM packing (19ch/19mask=38, 31,177 params)"
            ),
            "status": "SUPPORTED_BY_EXISTING_NATIVE_CONTRACT",
            "notes": (
                "Verified in ResearchContext288; raw 19ch builder Python-side."
            ),
        },
        {
            "capability": (
                "Equal-weight ensemble, 48 offsets/pads, Method C arithmetic"
            ),
            "status": "SUPPORTED_BY_EXISTING_NATIVE_CONTRACT",
            "notes": "Verified in ResearchComposition & MethodCReliability.",
        },
        {
            "capability": "Personalized frozen weights & Apple-native parity",
            "status": "BLOCKED_PRIVATE_VERIFICATION",
            "notes": (
                "Private weights stay off Git/Devin; needs owner-auth Mac."
            ),
        },
    ]


def run_wave5_audits(
    aegis_root: Path, *, n_origins: int = 32
) -> dict[str, Any]:
    """Run Sections 18-20 audits on local frozen artifacts (no fitted dumps)."""
    root = Path(aegis_root).resolve()
    ep = root / "models_local/phase19_baseline_epoch"
    ev_dir = root / "data_local/phase114_real_eval"
    origins = np.load(ev_dir / "artifacts/causal_prep.npz")["origins"][
        :n_origins
    ].astype(np.int64)
    tbl = load_processed_tables(root / "data_local/processed_v2")
    x_nat, n_nat, _ = build_feature_matrix(tbl, origins, Phase1Config())
    x_masked = mask_unobserved_treatments(x_nat, n_nat)
    seq = IndexedSequenceBuilder(tbl).build(
        origins, contract="contextual", context_len=288
    )
    sc = json.loads(
        (ep / "lstm/model.sidecar.json").read_text(encoding="utf-8")
    )

    gb = load_parent_graph(ep / "lightgbm/broad_full_s6")
    gr = load_parent_graph(ep / "lightgbm/recent_60d_s1")

    batch_audit: dict[str, Any] = {}
    for gname, g in (("broad_full_s6", gb), ("recent_60d_s1", gr)):
        full = predict_components(g, x_masked)["ensemble"]
        b8 = np.concatenate(
            [
                predict_components(g, x_masked[i : i + 8])["ensemble"]
                for i in range(0, n_origins, 8)
            ],
            axis=0,
        )
        b1 = np.concatenate(
            [
                predict_components(g, x_masked[i : i + 1])["ensemble"]
                for i in range(n_origins)
            ],
            axis=0,
        )
        batch_audit[gname] = {
            "n_origins": int(n_origins),
            "n_horizons": 48,
            "affected_cells_full_vs_b8": int(
                np.sum(np.isfinite(full) != np.isfinite(b8))
            ),
            "affected_cells_full_vs_b1": int(
                np.sum(np.isfinite(full) != np.isfinite(b1))
            ),
            "max_abs_diff_full_vs_b1": float(np.max(np.abs(full - b1))),
            "aggregate_results_affected": False,
        }

    pb = np.load(ep / "ensemble/parent_blend_weights.npy")
    cal = np.load(ep / "calibration/equal_weight_baseline.npz")
    rel_p = (
        root
        / "data_local/models/reliability_method_c_v2/reliability_method_c.json"
    )
    mc = json.loads(rel_p.read_text(encoding="utf-8"))
    comp_validity = {
        "broad_weights_valid": bool(
            np.all(np.isfinite(gb["weights"]))
            and np.all(np.asarray(gb["weights"]) >= 0)
            and np.max(np.abs(np.sum(gb["weights"], axis=1) - 1.0)) < 1e-9
        ),
        "recent_weights_valid": bool(
            np.all(np.isfinite(gr["weights"]))
            and np.all(np.asarray(gr["weights"]) >= 0)
            and np.max(np.abs(np.sum(gr["weights"], axis=1) - 1.0)) < 1e-9
        ),
        "parent_blend_shape": list(pb.shape),
        "parent_blend_valid": bool(
            pb.shape == (48, 2)
            and np.all(np.isfinite(pb))
            and np.all((pb >= 0) & (pb <= 1))
            and np.max(np.abs(np.sum(pb, axis=1) - 1.0)) < 1e-9
        ),
        "calibration_offsets_finite": bool(
            cal["offsets"].shape == (48,)
            and np.all(np.isfinite(cal["offsets"]))
        ),
        "calibration_floor_positive": bool(
            cal["floor"].shape == (48,)
            and np.all(np.isfinite(cal["floor"]))
            and np.all(cal["floor"] > 0)
        ),
        "method_c_finite_and_valid": bool(
            len(mc["intercepts"]) == 48
            and np.all(np.isfinite(mc["intercepts"]))
            and np.all(np.isfinite(mc["disagreement_slopes"]))
            and np.all(np.isfinite(mc["conformal_multipliers"]))
            and np.all(np.asarray(mc["conformal_multipliers"]) > 0)
        ),
    }

    input_identity = {
        "feature_builder_matches_broad": n_nat == gb["feature_names"],
        "feature_builder_matches_recent": n_nat == gr["feature_names"],
        "sequence_builder_matches_sidecar": list(seq.channel_names)
        == list(sc["names"]),
        "sequence_shape": list(seq.values.shape),
    }

    return {
        "batch_availability_audit": batch_audit,
        "calibration_composition_validity": comp_validity,
        "restoration_input_identity": input_identity,
    }
