"""Phase 1.55: treatment-related prepared-input compatibility (research only).

Documents the frozen contract of the 25 treatment-derived features that the
native desktop preparation does not extract from raw events, and verifies the
Python-prepared values on the bounded 32-origin sample.  Aggregate counts only;
no individual values leave local storage.  No operational calculation is
implemented here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.ingest import load_processed_tables
from ml_research.phase18.masking import (
    INSULIN_COLUMNS,
    MEAL_GRAMS,
    mask_unobserved_treatments,
)
from ml_research.phase120.freeze_and_registry import (
    verify_research_freeze,
)
from ml_research.phase129.reference_kit_builder import (
    EXTENDED_72_FEATURE_NAMES,
    SHORT_44_FEATURE_NAMES,
)
from ml_research.phase147.convert_frozen_portfolio import (
    verify_conversion_provenance,
)
from ml_research.phase147.personalized_historical_acceptance import (
    TREATMENT_25_FEATURES,
)

PKPD = "pkpd_iob_cob"
RAW_INS = "insulin_raw"
MEALS = "meals"

# kind: RECORDED_WINDOW_AGGREGATE | DERIVED_MODEL | DERIVED_QUALITY_CODE
# masked_by: INSULIN_COVERAGE | MEAL_SENTINEL | NONE
_C = {
    "iob_u": ("U", "DERIVED_MODEL", PKPD, "insulin table + exponential curve "
              "(peak 55 min, DIA 360 min); basal net of fixed 0.80 U/h",
              "NaN unless coverage code 2", "INSULIN_COVERAGE"),
    "insulin_activity_u_min": ("U/min", "DERIVED_MODEL", PKPD,
              "same doses and curve as iob_u", "NaN unless coverage code 2",
              "INSULIN_COVERAGE"),
    "cob_g": ("g", "DERIVED_MODEL", PKPD, "meals table carbs_g>0 + triangle "
              "kernel (peak 45 min, 180 min)", "0.0 when none logged",
              "MEAL_SENTINEL"),
    "carb_activity_g_min": ("g/min", "DERIVED_MODEL", PKPD,
              "same carbs and kernel as cob_g", "0.0 when none logged",
              "MEAL_SENTINEL"),
    "est_bgi_5m": ("mg/dL", "DERIVED_MODEL", PKPD, "iob difference x fixed "
              "ISF 50 mg/dL/U", "NaN unless coverage code 2",
              "INSULIN_COVERAGE"),
    "est_bgi_15m": ("mg/dL", "DERIVED_MODEL", PKPD, "iob difference x fixed "
              "ISF 50 mg/dL/U", "NaN unless coverage code 2",
              "INSULIN_COVERAGE"),
    "est_bgi_30m": ("mg/dL", "DERIVED_MODEL", PKPD, "iob difference x fixed "
              "ISF 50 mg/dL/U", "NaN unless coverage code 2",
              "INSULIN_COVERAGE"),
    "est_bgi_60m": ("mg/dL", "DERIVED_MODEL", PKPD, "iob difference x fixed "
              "ISF 50 mg/dL/U", "NaN unless coverage code 2",
              "INSULIN_COVERAGE"),
    "est_pkpd_delta_15m": ("mg/dL", "DERIVED_MODEL", PKPD, "est_bgi + "
              "carbs absorbed x fixed CSF 4 mg/dL/g",
              "NaN unless coverage code 2", "INSULIN_COVERAGE"),
    "est_pkpd_delta_30m": ("mg/dL", "DERIVED_MODEL", PKPD, "est_bgi + "
              "carbs absorbed x fixed CSF 4 mg/dL/g",
              "NaN unless coverage code 2", "INSULIN_COVERAGE"),
    "est_pkpd_delta_60m": ("mg/dL", "DERIVED_MODEL", PKPD, "est_bgi + "
              "carbs absorbed x fixed CSF 4 mg/dL/g",
              "NaN unless coverage code 2", "INSULIN_COVERAGE"),
    "basal_u_30m": ("U", "RECORDED_WINDOW_AGGREGATE", RAW_INS,
              "recorded basal intervals prorated over window",
              "populated only when coverage code > 0", "INSULIN_COVERAGE"),
    "basal_u_2h": ("U", "RECORDED_WINDOW_AGGREGATE", RAW_INS,
              "recorded basal intervals prorated over window",
              "populated only when coverage code > 0", "INSULIN_COVERAGE"),
    "basal_u_6h": ("U", "RECORDED_WINDOW_AGGREGATE", RAW_INS,
              "recorded basal intervals prorated over window",
              "populated only when coverage code > 0", "INSULIN_COVERAGE"),
    "bolus_u_30m": ("U", "RECORDED_WINDOW_AGGREGATE", RAW_INS,
              "recorded bolus units in window",
              "populated only when coverage code > 0", "INSULIN_COVERAGE"),
    "bolus_u_2h": ("U", "RECORDED_WINDOW_AGGREGATE", RAW_INS,
              "recorded bolus units in window",
              "populated only when coverage code > 0", "INSULIN_COVERAGE"),
    "bolus_u_6h": ("U", "RECORDED_WINDOW_AGGREGATE", RAW_INS,
              "recorded bolus units in window",
              "populated only when coverage code > 0", "INSULIN_COVERAGE"),
    "mins_since_last_bolus": ("min", "RECORDED_WINDOW_AGGREGATE", RAW_INS,
              "time since latest recorded bolus within 6 h",
              "999.0 sentinel when none; populated only when coverage > 0",
              "INSULIN_COVERAGE"),
    "carbs_g_1h": ("g", "RECORDED_WINDOW_AGGREGATE", MEALS,
              "recorded carbs_g in window", "0.0 default when none logged",
              "MEAL_SENTINEL"),
    "carbs_g_3h": ("g", "RECORDED_WINDOW_AGGREGATE", MEALS,
              "recorded carbs_g in window", "0.0 default when none logged",
              "MEAL_SENTINEL"),
    "carbs_g_6h": ("g", "RECORDED_WINDOW_AGGREGATE", MEALS,
              "recorded carbs_g in window", "0.0 default when none logged",
              "MEAL_SENTINEL"),
    "fat_g_3h": ("g", "RECORDED_WINDOW_AGGREGATE", MEALS,
              "recorded fat_g in window", "0.0 default when none logged",
              "MEAL_SENTINEL"),
    "protein_g_3h": ("g", "RECORDED_WINDOW_AGGREGATE", MEALS,
              "recorded protein_g in window", "0.0 default when none logged",
              "MEAL_SENTINEL"),
    "mins_since_last_carb": ("min", "RECORDED_WINDOW_AGGREGATE", MEALS,
              "time since latest recorded carb entry (<=6 h)",
              "999.0 sentinel when none; itself never masked; drives meal "
              "masking", "NONE"),
    "insulin_coverage_code": ("code {0,1,2}", "DERIVED_QUALITY_CODE",
              "quality_missingness",
              "assess_insulin_history_at_cutoff completeness state",
              "never masked; <2 masks every insulin column", "NONE"),
}

# Trio fields that exist in the app (read-only inspection; none adopted).
# Semantic equivalence is NOT established for any of them.
TRIO_FIELD_CANDIDATES: dict[str, str] = {
    "iob_u": "Determination.iob / IOBEntry.iob (oref curve, unverified)",
    "insulin_activity_u_min": "IOBEntry.activity (unverified)",
    "cob_g": "Determination.cob (oref COB, not the triangle kernel)",
}


def contract_inventory() -> list[dict[str, Any]]:
    """Static frozen-contract inventory for the 25 features."""
    rows = []
    for name in TREATMENT_25_FEATURES:
        unit, kind, grp, source, missing, masked_by = _C[name]
        rows.append(
            {
                "feature": name,
                "unit": unit,
                "kind": kind,
                "group": grp,
                "source_dependency": source,
                "missingness": missing,
                "masked_by": masked_by,
                "trio_field_candidate": TRIO_FIELD_CANDIDATES.get(name),
                "native_extraction": "UNSUPPORTED",
                "equivalence_established": False,
            }
        )
    return rows


def _exact_order_ok(order: list[str], expected: tuple[str, ...]) -> bool:
    return len(order) == len(expected) and order == list(expected)


def run_treatment_input_compatibility(aegis_root: Path) -> dict[str, Any]:
    freeze_res = verify_research_freeze(aegis_root)
    if not freeze_res.get("verified") or not freeze_res.get(
        "epoch_tree_verified"
    ):
        raise ValueError("FROZEN_RESEARCH_PROVENANCE_UNVERIFIED")
    conv = aegis_root / "models_local/phase147_desktop_research"
    verify_conversion_provenance(conv)

    ref_dir = aegis_root / "data_local/phase146_references"
    ref_man = json.loads(
        (ref_dir / "reference_manifest.json").read_text(encoding="utf-8")
    )
    origins = np.asarray([int(o) for o in ref_man["origin_ids"]], np.int64)
    if len(origins) != 32:
        raise ValueError("expected the bounded 32-origin sample")
    tbl = load_processed_tables(aegis_root / "data_local/processed_v2")
    mat, names, _ = build_feature_matrix(tbl, origins, Phase1Config())
    names = list(names)
    masked = mask_unobserved_treatments(mat, names)
    idx = {n: names.index(n) for n in TREATMENT_25_FEATURES}

    cov = mat[:, idx["insulin_coverage_code"]]
    sentinel = mat[:, idx["mins_since_last_carb"]] >= 998.0
    per_feature: dict[str, dict[str, int]] = {}
    for n in TREATMENT_25_FEATURES:
        pre, post = mat[:, idx[n]], masked[:, idx[n]]
        per_feature[n] = {
            "finite_prepared": int(np.isfinite(pre).sum()),
            "finite_after_mask": int(np.isfinite(post).sum()),
            "masked_by_contract": int(
                (np.isfinite(pre) & ~np.isfinite(post)).sum()
            ),
            "observed_zero_after_mask": int((post == 0.0).sum()),
            "unavailable_after_mask": int((~np.isfinite(post)).sum()),
        }

    # Frozen artifact feature orders (local converted artifacts).
    orders: dict[str, bool] = {}
    for art, key, expected_tuple in (
        ("broad_lightgbm.json", "featureOrder72", EXTENDED_72_FEATURE_NAMES),
        ("recent_lightgbm.json", "featureOrder72", EXTENDED_72_FEATURE_NAMES),
        ("phase1_3_30m.json", "featureOrder", SHORT_44_FEATURE_NAMES),
        ("phase1_3_60m.json", "featureOrder", SHORT_44_FEATURE_NAMES),
        ("phase1_5_30m.json", "featureOrder", SHORT_44_FEATURE_NAMES),
        ("phase1_5_60m.json", "featureOrder", SHORT_44_FEATURE_NAMES),
    ):
        order = list(json.loads((conv / art).read_text())[key])
        orders[art] = _exact_order_ok(order, expected_tuple)

    insulin_cols = [c for c in INSULIN_COLUMNS if c in idx]
    meal_cols = [c for c in MEAL_GRAMS if c in idx]
    incomplete = ~np.isfinite(cov) | (cov < 2.0)
    insulin_contract_ok = all(
        bool(np.all(~np.isfinite(masked[incomplete, idx[c]])))
        for c in insulin_cols
    )
    meal_contract_ok = all(
        bool(np.all(~np.isfinite(masked[sentinel, idx[c]])))
        for c in meal_cols
    )
    return {
        "authenticated_provenance": True,
        "evaluation_scope": "BOUNDED_PERSONALIZED_32_ORIGINS",
        "personalized_coverage_codes_observed": {
            str(k): int((cov == k).sum()) for k in (0.0, 1.0, 2.0)
        },
        "synthetic_only_cases": [
            "insulin_coverage_code < 2.0 masking",
        ],
        "origin_count": int(len(origins)),
        "feature_count": len(TREATMENT_25_FEATURES),
        "total_cells": int(len(origins) * len(TREATMENT_25_FEATURES)),
        "coverage_code_counts": {
            str(k): int((cov == k).sum()) for k in (0.0, 1.0, 2.0)
        },
        "origins_without_carb_entry_6h": int(sentinel.sum()),
        "per_feature": per_feature,
        "frozen_order_consistent": orders,
        "insulin_masking_contract_ok": insulin_contract_ok,
        "meal_masking_contract_ok": meal_contract_ok,
        "feature_names_in_extended_72": all(
            n in names for n in TREATMENT_25_FEATURES
        ),
        "remaining_source_provenance": verify_remaining_source_provenance(
            aegis_root
        ),
    }


def verify_remaining_source_provenance(aegis_root: Path) -> dict[str, Any]:
    """Verify frozen bound files for extended graphs and Method C."""
    from ml_research.phase120.freeze_and_registry import (
        load_research_freeze_manifest,
    )
    from ml_research.phase147.run_owner_authorized_parity import _sha256_file

    freeze = load_research_freeze_manifest(aegis_root)
    bound = freeze["bound_files"]
    conv_path = (
        aegis_root
        / "models_local/phase147_desktop_research"
        / "conversion_provenance_manifest.json"
    )
    conv = json.loads(conv_path.read_text(encoding="utf-8"))
    comps = conv["components"]

    ep_lgb = "models_local/phase19_baseline_epoch/lightgbm"
    mc_dir = "data_local/models/reliability_method_c_v2"
    required_bound = {
        "broad_graph": f"{ep_lgb}/broad_full_s6/graph.json",
        "recent_graph": f"{ep_lgb}/recent_60d_s1/graph.json",
        "method_c_model": f"{mc_dir}/reliability_method_c.json",
        "method_c_manifest": f"{mc_dir}/manifest.json",
    }
    bound_verified: dict[str, bool] = {}
    for label, rel in required_bound.items():
        entry = bound.get(rel)
        fpath = aegis_root / rel
        expected_sha = entry.get("sha256") if isinstance(entry, dict) else entry
        bound_verified[label] = bool(
            fpath.is_file()
            and expected_sha
            and _sha256_file(fpath) == expected_sha
        )

    conversion_time_source_sha_present = {
        cid: ("source_sha256" in comps[cid])
        for cid in ("broad_lightgbm", "recent_lightgbm", "method_c_uncertainty")
    }
    return {
        "frozen_bound_sources_verified": bound_verified,
        "all_frozen_bound_sources_ok": all(bound_verified.values()),
        "conversion_time_source_sha_present": (
            conversion_time_source_sha_present
        ),
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    print(json.dumps(run_treatment_input_compatibility(root), indent=2))
