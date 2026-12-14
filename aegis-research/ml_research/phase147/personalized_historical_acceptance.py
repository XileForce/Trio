"""Personalized 32-origin historical input acceptance (Phase 1.51)."""

from __future__ import annotations

import json
import math
import os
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
from ml_research.phase147.run_owner_authorized_parity import (
    _parity_bin,
    _sha256_bytes,
    _sha256_file,
    evaluate_preprocessing_acceptance,
)

TREATMENT_25_FEATURES: tuple[str, ...] = (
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
    "insulin_coverage_code",
)

_WEAR_KIND_MAP: dict[str, str] = {
    "HKQuantityTypeIdentifierHeartRate": "hr",
    "HKQuantityTypeIdentifierActiveEnergyBurned": "energy",
    "HKQuantityTypeIdentifierStepCount": "steps",
    "HKQuantityTypeIdentifierAppleExerciseTime": "exercise",
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": "hrv",
    "HKQuantityTypeIdentifierRestingHeartRate": "resting",
    "HKCategoryTypeIdentifierSleepAnalysis": "sleep",
}


def _slice_tables_for_swift(
    tbl: dict[str, dict[str, list[Any]]],
    min_ts: int,
    max_ts: int,
) -> dict[str, list[dict[str, Any]]]:
    cgm_tbl = tbl.get("cgm_raw") or tbl["cgm"]
    has_prio = "source_priority" in cgm_tbl
    glucose = []
    for i, ev in enumerate(cgm_tbl["event_utc"]):
        ev_i = int(ev)
        if ev_i < min_ts or ev_i > max_ts:
            continue
        av_i = int(cgm_tbl["available_utc"][i])
        if av_i > max_ts:
            continue
        off = cgm_tbl["utc_offset_min"][i]
        glucose.append(
            {
                "event": ev_i,
                "available": av_i,
                "glucose": float(cgm_tbl["glucose_mgdl"][i]),
                "priority": int(cgm_tbl["source_priority"][i])
                if has_prio
                else 1,
                "localHour": float(cgm_tbl["local_hour"][i]),
                "day": int(cgm_tbl["day_of_week"][i]),
                "timeZoneShift": bool(cgm_tbl["is_tz_shift"][i]),
                "offset": None if off is None else int(off),
            }
        )

    wear_tbl = tbl.get("wearables") or {}
    wearables = []
    for i, rt in enumerate(wear_tbl.get("record_type", [])):
        kind = _WEAR_KIND_MAP.get(str(rt))
        if kind is None:
            continue
        st_i = int(wear_tbl["start_utc"][i])
        en_i = int(wear_tbl["end_utc"][i])
        av_i = int(wear_tbl["available_utc"][i])
        if en_i < min_ts or st_i > max_ts or av_i > max_ts:
            continue
        val_f = float(wear_tbl["value"][i])
        if kind != "sleep" and not math.isfinite(val_f):
            continue
        wearables.append(
            {
                "kind": kind,
                "start": st_i,
                "end": en_i,
                "available": av_i,
                "value": val_f if math.isfinite(val_f) else 0.0,
                "category": str(wear_tbl["category"][i]),
            }
        )

    wk_tbl = tbl.get("workouts") or {}
    workouts = []
    for i, st in enumerate(wk_tbl.get("start_utc", [])):
        st_i = int(st)
        en_i = int(wk_tbl["end_utc"][i])
        av_i = int(wk_tbl["available_utc"][i])
        if en_i < min_ts - 604_800 or st_i > max_ts or av_i > max_ts:
            continue
        kcal_f = float(wk_tbl["total_kcal"][i])
        if not math.isfinite(kcal_f):
            raise ValueError(
                "Non-finite workout total_kcal in bounded window; "
                "refusing silent 0.0 substitution"
            )
        workouts.append(
            {
                "kind": str(wk_tbl["activity_type"][i]),
                "start": st_i,
                "end": en_i,
                "available": av_i,
                "value": kcal_f,
                "category": str(wk_tbl["activity_type"][i]),
            }
        )

    man_tbl = tbl.get("manual_context") or {}
    manual = []
    for i, ev in enumerate(man_tbl.get("event_utc", [])):
        ev_i = int(ev)
        av_i = int(man_tbl["available_utc"][i])
        if ev_i < min_ts or ev_i > max_ts or av_i > max_ts:
            continue
        tag = str(man_tbl["tag"][i])
        manual.append(
            {
                "kind": tag,
                "start": ev_i,
                "end": ev_i,
                "available": av_i,
                "value": float(man_tbl["value"][i]),
                "category": tag,
            }
        )

    return {
        "glucose": glucose,
        "wearables": wearables,
        "workouts": workouts,
        "manual": manual,
    }


EXPECTED_47_NATIVE_FEATURES: frozenset[str] = frozenset(
    {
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
        "watch_worn_flag",
        "sleep_available_flag",
        "manual_high_fat_meal_3h",
        "manual_alcohol_6h",
        "manual_illness_24h",
        "manual_unknown_flag",
    }
)

EXPECTED_19_CONTEXT_CHANNELS: tuple[str, ...] = (
    "glucose",
    "glucose_observed",
    "glucose_trend",
    "minutes_since_last_glucose",
    "hr",
    "hr_observed",
    "active_energy",
    "active_energy_observed",
    "steps",
    "steps_observed",
    "sleep",
    "sleep_observed",
    "workout_elapsed_min",
    "workout_observed",
    "tod_sin",
    "tod_cos",
    "dow_sin",
    "dow_cos",
    "circadian_observed",
)


def evaluate_historical_preparation_acceptance(
    summary: dict[str, Any],
    *,
    expected_origins: int = 32,
    expected_raw_features: int = 47,
    expected_channels: int = 19,
    raw_feature_tol: float = 1e-9,
    raw_context_tol: float = 1e-5,
) -> dict[str, Any]:
    """Fail-closed acceptance check for native historical preparation."""
    reasons: list[str] = []
    if expected_origins <= 0 or summary.get("origin_count") != expected_origins:
        reasons.append(
            f"ORIGIN_COUNT_MISMATCH:{summary.get('origin_count')}!={expected_origins}"
        )
    if summary.get("origin_source_verified") is not True:
        reasons.append("ORIGIN_SOURCE_UNVERIFIED")

    hf = summary.get("historical_features") or {}
    if hf.get("supported_count") != expected_raw_features:
        reasons.append(
            f"SUPPORTED_FEATURE_COUNT_MISMATCH:{hf.get('supported_count')}"
        )
    if hf.get("unsupported_count") != 25:
        reasons.append(
            f"UNSUPPORTED_FEATURE_COUNT_MISMATCH:{hf.get('unsupported_count')}"
        )
    supp_ids = hf.get("supported_feature_identities")
    if supp_ids is None or set(supp_ids) != EXPECTED_47_NATIVE_FEATURES:
        reasons.append("SUPPORTED_FEATURE_IDENTITIES_MISMATCH")
    unsupp_ids = hf.get("unsupported_feature_identities")
    if unsupp_ids is None or set(unsupp_ids) != set(TREATMENT_25_FEATURES):
        reasons.append("UNSUPPORTED_FEATURE_IDENTITIES_MISMATCH")
    exp_cells = expected_origins * expected_raw_features
    if hf.get("expected_cells") != exp_cells:
        reasons.append("HISTORICAL_EXPECTED_CELLS_MISMATCH")
    avail_cells = hf.get("compared_available_cells")
    miss_cells = hf.get("missing_cells")
    if (
        not isinstance(avail_cells, int)
        or not isinstance(miss_cells, int)
        or avail_cells <= 0
        or miss_cells < 0
        or avail_cells + miss_cells != exp_cells
    ):
        reasons.append("HISTORICAL_CELL_ACCOUNTING_INCOMPLETE")
    hf_mm = hf.get("missingness_mismatches")
    if not isinstance(hf_mm, int) or hf_mm != 0:
        reasons.append(f"HISTORICAL_MISSINGNESS_MISMATCH:{hf_mm}")
    hf_max = hf.get("max_abs_diff")
    hf_mean = hf.get("mean_abs_diff")
    if (
        hf_max is None
        or hf_mean is None
        or not math.isfinite(float(hf_max))
        or not math.isfinite(float(hf_mean))
        or float(hf_max) < 0.0
        or float(hf_mean) < 0.0
    ):
        reasons.append("INVALID_HISTORICAL_FEATURE_METRICS")
    elif float(hf_max) > raw_feature_tol:
        reasons.append(
            f"HISTORICAL_FEATURE_TOL_EXCEEDED:{hf_max}>{raw_feature_tol}"
        )

    cs = summary.get("contextual_sequence") or {}
    if cs.get("channel_order_verified") is not True:
        reasons.append("CONTEXTUAL_CHANNEL_ORDER_MISMATCH")
    ch_ids = cs.get("channel_identities")
    if ch_ids is None or tuple(ch_ids) != EXPECTED_19_CONTEXT_CHANNELS:
        reasons.append("CONTEXTUAL_CHANNEL_IDENTITIES_MISMATCH")
    if cs.get("raw_shape") != [expected_origins, 288, expected_channels]:
        reasons.append(f"RAW_CONTEXT_SHAPE_MISMATCH:{cs.get('raw_shape')}")
    if (
        cs.get("expected_raw_cells")
        != expected_origins * 288 * expected_channels
    ):
        reasons.append("RAW_CONTEXT_EXPECTED_CELLS_MISMATCH")
    valid_raw = cs.get("compared_valid_raw_cells")
    if not isinstance(valid_raw, int) or valid_raw <= 0:
        reasons.append("NO_VALID_RAW_CONTEXT_CELLS")
    raw_mm = cs.get("raw_nan_mismatches")
    if not isinstance(raw_mm, int) or raw_mm != 0:
        reasons.append(f"RAW_CONTEXT_NAN_MISMATCH:{raw_mm}")
    rc_max = cs.get("raw_max_abs_diff")
    if (
        rc_max is None
        or not math.isfinite(float(rc_max))
        or float(rc_max) < 0.0
    ):
        reasons.append("INVALID_RAW_CONTEXT_DIFF")
    elif float(rc_max) > raw_context_tol:
        reasons.append(
            f"RAW_CONTEXT_TOL_EXCEEDED:{rc_max}>{raw_context_tol}"
        )
    pa = cs.get("packed_acceptance") or {}
    if pa.get("status") != "PREPROCESSING_PARITY_PASS":
        reasons.append(f"PACKED_PREPROCESSING_FAILED:{pa.get('status')}")
    if pa.get("total_cells") != expected_origins * 288 * 38:
        reasons.append("PACKED_PREPROCESSING_CELL_COUNT_MISMATCH")
    if (
        not isinstance(pa.get("mask_mismatches"), int)
        or pa["mask_mismatches"] != 0
    ):
        reasons.append("PACKED_PREPROCESSING_MASK_MISMATCH")

    tb = summary.get("treatment_boundary") or {}
    mp_mm = tb.get("mask_prepared_mismatches_72cols")
    if not isinstance(mp_mm, int) or mp_mm != 0:
        reasons.append(f"MASK_PREPARED_MISMATCH:{mp_mm}")

    return {
        "status": (
            "HISTORICAL_PREPARATION_PASS"
            if not reasons
            else "HISTORICAL_PREPARATION_FAIL"
        ),
        "reasons": reasons,
    }


def _restricted_local_tmpdir(aegis_root: Path) -> Path:
    base = aegis_root / "data_local/.tmp_phase152"
    base.mkdir(parents=True, exist_ok=True)
    os.chmod(base, 0o700)
    return base


def run_personalized_historical_acceptance(aegis_root: Path) -> dict[str, Any]:
    """Run 32-origin personalized historical feature & context differential."""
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
    verify_conversion_provenance(
        conv_dir,
        expected_freeze_receipt=TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
    )
    ref_man = json.loads(
        (ref_dir / "reference_manifest.json").read_text(encoding="utf-8")
    )
    origin_ids = list(ref_man["origin_ids"])
    if len(origin_ids) != 32 or int(ref_man.get("n_origins", -1)) != 32:
        raise ValueError(f"Expected 32 origins, got {len(origin_ids)}")
    if ref_man.get("origin_binding_sha256") != _sha256_bytes(
        "\n".join(origin_ids).encode("utf-8")
    ):
        raise ValueError("Reference manifest origin_binding_sha256 mismatch")
    if ref_man.get("reference_archive_sha256") != _sha256_file(
        ref_dir / "reference_archive.json"
    ):
        raise ValueError("Reference archive digest mismatch")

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
    origin_source_verified = bool(np.array_equal(origins_int, src_origins))
    if not origin_source_verified:
        raise ValueError("Reference origins do not match phase114_real_eval")
    tbl = load_processed_tables(aegis_root / "data_local/processed_v2")
    mat, py_names, _ = build_feature_matrix(tbl, origins_int, Phase1Config())
    masked_py = mask_unobserved_treatments(mat.copy(), list(py_names))

    seq_builder = IndexedSequenceBuilder(tbl)
    seq = seq_builder.build(
        origins_int, contract="contextual", context_len=288
    )

    sc_path = (
        aegis_root
        / "models_local/phase19_baseline_epoch/lstm/model.sidecar.json"
    )
    sidecar_raw = json.loads(sc_path.read_text(encoding="utf-8"))
    roles = roles_for(list(sidecar_raw["names"]))
    obs = observation_mask(seq.values, roles)
    scaled = apply_channel_stats(
        seq.values, obs, roles, list(sidecar_raw["channel_stats"])
    )
    py_packed = np.asarray(pack_typed(scaled, obs), dtype=np.float64)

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

    min_ts = int(origins_int.min()) - 172_800
    max_ts = int(origins_int.max())
    prep_payload = _slice_tables_for_swift(tbl, min_ts=min_ts, max_ts=max_ts)
    mask_rows_input = [
        [None if np.isnan(v) else float(v) for v in row] for row in mat
    ]

    exe, git_head_sha, exe_sha256 = _parity_bin(aegis_root.parent)
    tmp_base = _restricted_local_tmpdir(aegis_root)
    with tempfile.TemporaryDirectory(dir=tmp_base) as td:
        req_path = Path(td) / "personalized_prep.json"
        req_path.write_text(
            json.dumps(
                {
                    "preparation": prep_payload,
                    "cutoffs": [int(o) for o in origins_int],
                    "channelRoles": swift_roles,
                    "channelStats": swift_stats,
                    "maskTest": {
                        "schemaIdentity": "extended_72",
                        "expectedNames": list(py_names),
                        "expectedUnits": ["unit"] * len(py_names),
                        "suppliedNames": list(py_names),
                        "rows": mask_rows_input,
                    },
                },
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        res = subprocess.run(
            [str(exe), "--prepare-offline", str(req_path)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or not res.stdout.strip():
            raise RuntimeError(
                f"--prepare-offline failed (rc={res.returncode}): {res.stderr}"
            )
    out = json.loads(res.stdout)

    # Priority 0: Compare 47 supported raw historical features
    supported_set = set(out["supportedRawFeatures"])
    feat_diffs: list[float] = []
    feat_missing_mismatches = 0
    feat_missing_cells = 0
    per_feature_max: dict[str, float] = {}
    for row_idx in range(len(origins_int)):
        sw_row = out["featureRows"][row_idx]
        for col_idx, name in enumerate(py_names):
            if name not in supported_set:
                continue
            py_val = float(mat[row_idx, col_idx])
            sw_val = sw_row.get(name)
            if np.isnan(py_val):
                feat_missing_cells += 1
                if sw_val is not None:
                    feat_missing_mismatches += 1
            elif sw_val is None:
                feat_missing_mismatches += 1
            else:
                diff = abs(float(sw_val) - py_val)
                feat_diffs.append(diff)
                prev = per_feature_max.get(name, 0.0)
                if diff > prev:
                    per_feature_max[name] = diff

    # Priority 1: Compare [32, 288, 19] raw windows & [32, 288, 38] packed
    raw_swift = np.array(
        [
            [[np.nan if v is None else float(v) for v in row] for row in win]
            for win in out["rawContextWindows"]
        ],
        dtype=np.float64,
    )
    raw_py = seq.values.astype(np.float64)
    raw_nan_mismatches = int(np.sum(np.isnan(raw_swift) != np.isnan(raw_py)))
    valid_raw_mask = (~np.isnan(raw_swift)) & (~np.isnan(raw_py))
    raw_abs_diffs = np.abs(raw_swift[valid_raw_mask] - raw_py[valid_raw_mask])
    raw_max_diff = (
        float(np.max(raw_abs_diffs)) if raw_abs_diffs.size else 0.0
    )
    raw_mean_diff = (
        float(np.mean(raw_abs_diffs)) if raw_abs_diffs.size else 0.0
    )
    raw_f32_max_diff = (
        float(
            np.max(
                np.abs(
                    raw_swift[valid_raw_mask].astype(np.float32)
                    - raw_py[valid_raw_mask].astype(np.float32)
                )
            )
        )
        if raw_abs_diffs.size
        else 0.0
    )
    per_channel_max: dict[str, float] = {}
    for c_idx, ch_name in enumerate(out["contextChannelNames"]):
        cm = valid_raw_mask[:, :, c_idx]
        if np.any(cm):
            ch_diff = np.abs(
                raw_swift[:, :, c_idx][cm] - raw_py[:, :, c_idx][cm]
            )
            per_channel_max[ch_name] = float(np.max(ch_diff))
        else:
            per_channel_max[ch_name] = 0.0

    packed_swift = np.asarray(out["packedWindows"], dtype=np.float64)
    packed_acc = evaluate_preprocessing_acceptance(
        packed_swift,
        py_packed,
        expected_origins=len(origins_int),
        tolerance=1e-6,
    )

    # Priority 2: Treatment-related input boundary & maskPrepared check
    treat_idx = [list(py_names).index(n) for n in TREATMENT_25_FEATURES]
    treat_sub = mat[:, treat_idx]
    treat_masked = masked_py[:, treat_idx]
    treat_total = int(treat_sub.size)
    treat_observed = int(np.sum(~np.isnan(treat_sub)))
    treat_missing = int(np.sum(np.isnan(treat_sub)))
    treat_newly_masked = int(
        np.sum((~np.isnan(treat_sub)) & np.isnan(treat_masked))
    )
    mask_prepared_mismatches = 0
    for row_idx in range(len(origins_int)):
        sw_m = out["maskedRows"][row_idx]
        for col_idx in range(len(py_names)):
            py_m = float(masked_py[row_idx, col_idx])
            if np.isnan(py_m):
                if sw_m[col_idx] is not None:
                    mask_prepared_mismatches += 1
            elif (
                sw_m[col_idx] is None
                or abs(float(sw_m[col_idx]) - py_m) > 1e-9
            ):
                mask_prepared_mismatches += 1

    top_feature_diffs = sorted(
        per_feature_max.items(), key=lambda kv: kv[1], reverse=True
    )[:5]

    summary = {
        "origin_count": len(origins_int),
        "origin_source_verified": origin_source_verified,
        "git_head_sha": git_head_sha,
        "executable_sha256": exe_sha256,
        "historical_features": {
            "supported_count": len(supported_set),
            "supported_feature_identities": sorted(supported_set),
            "unsupported_count": len(TREATMENT_25_FEATURES),
            "unsupported_feature_identities": list(TREATMENT_25_FEATURES),
            "expected_cells": len(origins_int) * len(supported_set),
            "compared_available_cells": len(feat_diffs),
            "missing_cells": feat_missing_cells,
            "missingness_mismatches": feat_missing_mismatches,
            "max_abs_diff": max(feat_diffs) if feat_diffs else 0.0,
            "mean_abs_diff": (
                sum(feat_diffs) / len(feat_diffs) if feat_diffs else 0.0
            ),
            "top_feature_diffs": top_feature_diffs,
        },
        "contextual_sequence": {
            "channel_order_verified": (
                list(out["contextChannelNames"]) == list(sidecar_raw["names"])
            ),
            "channel_identities": list(out["contextChannelNames"]),
            "raw_shape": list(raw_swift.shape),
            "expected_raw_cells": int(raw_py.size),
            "compared_valid_raw_cells": int(raw_abs_diffs.size),
            "raw_nan_mismatches": raw_nan_mismatches,
            "raw_max_abs_diff": raw_max_diff,
            "raw_f32_max_abs_diff": raw_f32_max_diff,
            "raw_mean_abs_diff": raw_mean_diff,
            "per_channel_max_abs_diff": per_channel_max,
            "packed_acceptance": packed_acc,
        },
        "treatment_boundary": {
            "unsupported_raw_feature_count": len(TREATMENT_25_FEATURES),
            "total_cells": treat_total,
            "python_prepared_observed_cells": treat_observed,
            "python_prepared_missing_cells": treat_missing,
            "newly_masked_by_contract_cells": treat_newly_masked,
            "mask_prepared_mismatches_72cols": mask_prepared_mismatches,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    summary["historical_acceptance"] = (
        evaluate_historical_preparation_acceptance(summary)
    )
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    print(
        json.dumps(
            run_personalized_historical_acceptance(root),
            indent=2,
            sort_keys=True,
        )
    )
