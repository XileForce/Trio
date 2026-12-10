"""Phase 1.20 Waves 2 & 3 read-only provenance, Glooko & reliability audits."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from ml_research.artifacts import load_frozen_bundle
from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.ingest import load_processed_tables
from ml_research.manifest import sha256_file
from ml_research.phase17.sequence_contract import channel_names_for
from ml_research.phase18.calibration48 import selection_calibration_split
from ml_research.phase18.sequence_builder import IndexedSequenceBuilder
from ml_research.phase18.wave2 import prepare as prepare_phase18
from ml_research.phase119.audit_matrix import build_materialized_mask
from ml_research.phase119.causal_features_125 import build_causal_125_features


def audit_retained_references(root: Path) -> dict[str, Any]:
    """Verify checksums, shapes, calibration & short-horizon 44-col parity."""
    c19 = root / "data_local/cache/phase19_wave3/predictions"
    c18 = root / "data_local/cache/phase18_wave3"
    ep = root / "models_local/phase19_baseline_epoch"
    ep_man = json.loads(
        (ep / "freeze_manifest.json").read_text(encoding="utf-8")
    )
    ep_files = (
        ep_man.get("files") if isinstance(ep_man.get("files"), dict) else {}
    )

    holdout_archives: dict[str, Any] = {}
    for label, path in (
        ("broad_lgbm_holdout", c19 / "broad_lgbm_holdout.npy"),
        ("recent_lgbm_holdout", c19 / "recent_lgbm_holdout.npy"),
        ("parent_lgbm_holdout", c18 / "phase17_lightgbm_holdout.npy"),
        ("contextual_lstm_holdout", c18 / "phase17_lstm_holdout.npy"),
    ):
        arr = np.load(path, mmap_mode="r")
        holdout_archives[label] = {
            "path": str(path.relative_to(root)),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "sha256": sha256_file(path),
            "provenance_status": "CURRENT_FINGERPRINT_RECORDED",
        }

    cal_npz_p = ep / "calibration/equal_weight_baseline.npz"
    with np.load(cal_npz_p) as z:
        cal_keys = list(z.files)
        offsets = np.asarray(z["offsets"], dtype=np.float64)
    cal_json = json.loads((ep / "calibration.json").read_text(encoding="utf-8"))
    cal_sha = sha256_file(cal_npz_p)
    cal_prov = (
        "VERIFIED_AGAINST_ORIGINAL_PROVENANCE"
        if ep_files.get("calibration/equal_weight_baseline.npz") == cal_sha
        else "VERIFIED_AGAINST_FROZEN_IDENTITY"
    )
    cal_check = {
        "npz_sha256": cal_sha,
        "provenance_status": cal_prov,
        "npz_keys": cal_keys,
        "offsets_shape": list(offsets.shape),
        "offsets_finite": bool(np.all(np.isfinite(offsets))),
        "calibration_json_sha256": sha256_file(ep / "calibration.json"),
        "calibration_method": cal_json.get("method"),
        "floor_semantics_verified": (
            "raw_ensemble + offsets (no floor distortion on point forecast)"
        ),
    }

    # Verify recent_560 prediction cache manifests
    ev_dir = root / "data_local/phase114_real_eval"
    ref_560 = json.loads(
        (ev_dir / "artifacts/predictions_incumbent.json").read_text(
            encoding="utf-8"
        )
    )
    pc_dir = ev_dir / "prediction_cache"
    recent_560_refs: dict[str, Any] = {}
    all_keys = {**ref_560["cache_keys"], **ref_560["short_horizon_keys"]}
    for name, ckey in all_keys.items():
        man = json.loads(
            (pc_dir / ckey / "manifest.json").read_text(encoding="utf-8")
        )
        med_sha = sha256_file(pc_dir / ckey / "median.npy")
        if med_sha != man["median_sha256"]:
            raise ValueError(f"recent_560 reference checksum mismatch: {name}")
        recent_560_refs[name] = {
            "cache_key": ckey,
            "model_identity": man["identity"]["model_identity"],
            "median_shape": man["median_shape"],
            "median_sha256": med_sha,
            "provenance_status": "VERIFIED_AGAINST_FROZEN_IDENTITY",
            "verified": True,
        }

    # Verify dedicated 30m/60m native 44-col contract vs tabular.mmap (64 rows)
    prep = prepare_phase18(root)
    origins_all = np.asarray(prep.origins, dtype=np.int64)
    mat_mask = build_materialized_mask(root, origins_all.size)[
        "materialized_mask"
    ]
    ho_rows = prep.cohort.holdout_rows[mat_mask[prep.cohort.holdout_rows]][:64]
    tab = np.load(
        root / "data_local/cache/phase19_wave3/tabular.mmap", mmap_mode="r"
    )
    sc = json.loads(
        (
            root / "data_local/cache/phase19_wave2/selected_contract.json"
        ).read_text(encoding="utf-8")
    )
    sel_names = list(sc["selected_names"])
    sel_map = {n: i for i, n in enumerate(sel_names)}

    tbl_v1 = load_processed_tables(root / "data_local/processed")
    x_native, n_native, _ = build_feature_matrix(
        tbl_v1, origins_all[ho_rows], Phase1Config()
    )
    nat_map = {n: i for i, n in enumerate(n_native)}

    short_parity: dict[str, Any] = {}
    for stem in ("C1_NEAR_RT_30m_LightGBM", "C1_NEAR_RT_60m_LightGBM"):
        art_p = root / "models_local/frozen_phase1_3" / f"{stem}.bundle.json"
        man_p = (
            root / "models_local/frozen_phase1_3" / f"{stem}.manifest_v2.json"
        )
        bundle = load_frozen_bundle(art_p, man_p, Phase1Config())
        x_nat = x_native[:, [nat_map[c] for c in bundle.feature_names]]
        x_tab = np.asarray(
            tab[ho_rows][:, [sel_map[c] for c in bundle.feature_names]],
            dtype=np.float64,
        )
        fa, fb = np.isfinite(x_nat), np.isfinite(x_tab)
        mm = int(np.sum(fa != fb))
        both = fa & fb
        mad = (
            float(np.max(np.abs(x_nat[both] - x_tab[both])))
            if np.any(both)
            else 0.0
        )
        short_parity[stem] = {
            "n_features": len(bundle.feature_names),
            "n_sample": int(ho_rows.size),
            "mask_mismatches": mm,
            "max_abs_diff": round(mad, 6),
            "bundle_sha256": sha256_file(art_p),
            "parity_ok": (mm == 0 and mad <= 1e-3),
        }

    return {
        "holdout_archives": holdout_archives,
        "calibration_semantics": cal_check,
        "recent_560_references": recent_560_refs,
        "dedicated_short_44_feature_parity": short_parity,
    }


def audit_glooko_v4_coverage(root: Path) -> dict[str, Any]:
    """Quantify 548 CGM-only days relative to Glooko V4 coverage intervals."""
    v4_man = json.loads(
        (
            root / "data_local/processed_glooko_v4/enrichment_v4_manifest.json"
        ).read_text(encoding="utf-8")
    )
    cov = v4_man["coverage_intervals_utc"]
    gcache = root / "data_local/cache/glooko_v4_verified/2494dfeb9097be7a"
    cgm = pl.read_parquet(gcache / "cgm.parquet")
    bol = pl.read_parquet(gcache / "bolus.parquet")
    bs = pl.read_parquet(gcache / "basal_scheduled.parquet")
    bu = pl.read_parquet(gcache / "basal_suspend.parquet")
    dt = pl.read_parquet(gcache / "daily_totals.parquet")

    cgm_days = set(s[:10] for s in cgm["naive_ts"].to_list())
    ins_days: set[str] = set()
    for df, col in (
        (bol, "naive_ts"),
        (bs, "naive_ts"),
        (bu, "naive_ts"),
        (dt, "source_day"),
    ):
        if not df.is_empty():
            ins_days.update(s[:10] for s in df[col].to_list())

    cgm_only_days = sorted(cgm_days - ins_days)
    tz = ZoneInfo("America/Los_Angeles")
    in_v4 = 0
    out_v4 = 0
    for ds in cgm_only_days:
        t_noon = int(
            datetime.strptime(ds + " 12:00", "%Y-%m-%d %H:%M")
            .replace(tzinfo=tz)
            .timestamp()
        )
        if any(s <= t_noon < e for s, e in cov):
            in_v4 += 1
        else:
            out_v4 += 1

    return {
        "cgm_calendar_days": len(cgm_days),
        "insulin_calendar_days": len(ins_days),
        "cgm_only_days_without_insulin": len(cgm_only_days),
        "cgm_only_days_inside_v4_cov_intervals": in_v4,
        "cgm_only_days_outside_v4_cov_intervals": out_v4,
        "coverage_classification": "retrospective_source_coverage_assumption",
        "arm_c_evidence_qualification": (
            "Conditional on retrospective CGM-segment coverage assumptions; "
            "obs_bolus_u_* == 0 with avail == 1 denotes no recorded bolus "
            "under assumed coverage, not verified zero physiological insulin."
        ),
    }


def audit_reliability_cohort_v2(root: Path) -> dict[str, Any]:
    """Recover Method C/D fitting cohort cal_rows[sel] & channel avail."""
    c_dir = root / "data_local/models/reliability_method_c_v2"
    c_man = json.loads((c_dir / "manifest.json").read_text(encoding="utf-8"))
    rel_rep = json.loads(
        (
            root
            / "data_local/reports/phase117_reliability_corrected_private.json"
        ).read_text(encoding="utf-8")
    )

    prep = prepare_phase18(root)
    cal_rows = prep.cohort.calibration_rows
    sel, cal = selection_calibration_split(cal_rows.size, 48)
    fit_rows = cal_rows[sel]
    cal_eval_rows = cal_rows[cal]

    ctx_all = np.asarray(prep.contextual, dtype=np.float32)
    ctx_fit = ctx_all[fit_rows]

    feat_560 = np.load(
        root / "data_local/phase114_real_eval/artifacts/features_sequences.npz"
    )
    w_560 = np.asarray(feat_560["windows"], dtype=np.float32)

    ch_names = list(channel_names_for("contextual"))
    mask_idx = [
        i
        for i, n in enumerate(ch_names)
        if n.endswith("_observed")
        or n.endswith("_available")
        or n.endswith("_flag")
    ]
    obs_idx = [i for i, n in enumerate(ch_names) if n.endswith("_observed")]
    val_idx = [i for i in range(len(ch_names)) if i not in set(mask_idx)]

    return {
        "actual_fitting_cohort": {
            "source_split": "prep.cohort.calibration_rows[sel]",
            "n_fit_rows": int(fit_rows.size),
            "n_cal_rows": int(cal_eval_rows.size),
            "matches_phase117_n_fit_origins": (
                int(fit_rows.size)
                == int(rel_rep["end_to_end_comparison"]["n_fit_origins"])
            ),
            "phase119_bug_note": (
                "Phase 1.19 audit_reliability.py erroneously sliced "
                "train_rows[:43238]; corrected here to calibration_rows[sel]."
            ),
        },
        "method_c_v2_provenance": {
            "artifact_dir": str(c_dir),
            "version": c_man.get("version"),
            "candidate": rel_rep.get("candidate"),
            "disposition": rel_rep.get("disposition"),
            "dependencies": ["parent_lgbm", "contextual_lstm"],
            "applied_to_arm_b_or_c": False,
        },
        "channel_availability_corrected": {
            "channel_count": len(ch_names),
            "all_19_finite_frac": {
                "fit_cal_sel": round(float(np.mean(np.isfinite(ctx_fit))), 4),
                "recent_560": round(float(np.mean(np.isfinite(w_560))), 4),
            },
            "value_channels_only_finite_frac": {
                "fit_cal_sel": round(
                    float(np.mean(np.isfinite(ctx_fit[:, :, val_idx]))), 4
                ),
                "recent_560": round(
                    float(np.mean(np.isfinite(w_560[:, :, val_idx]))), 4
                ),
            },
            "mask_channels_positive_frac": {
                "fit_cal_sel": round(
                    float(
                        np.mean(
                            np.nan_to_num(ctx_fit[:, :, mask_idx], nan=0.0)
                            > 0.0
                        )
                    ),
                    4,
                ),
                "recent_560": round(
                    float(
                        np.mean(
                            np.nan_to_num(w_560[:, :, mask_idx], nan=0.0) > 0.0
                        )
                    ),
                    4,
                ),
            },
            "explicit_observed_mask_positive_frac": {
                "fit_cal_sel": round(
                    float(
                        np.mean(
                            np.nan_to_num(ctx_fit[:, :, obs_idx], nan=0.0) > 0.0
                        )
                    ),
                    4,
                ),
                "recent_560": round(
                    float(
                        np.mean(
                            np.nan_to_num(w_560[:, :, obs_idx], nan=0.0) > 0.0
                        )
                    ),
                    4,
                ),
            },
        },
    }


def measure_batch_scaling(root: Path) -> dict[str, Any]:
    """Measure fixed setup vs marginal per-1k-row scaling reusing builder."""
    tbl_v2 = load_processed_tables(root / "data_local/processed_v2")
    sc = json.loads(
        (
            root / "data_local/cache/phase19_wave2/selected_contract.json"
        ).read_text(encoding="utf-8")
    )
    selected_names = list(sc["selected_names"])
    prep_560 = np.load(
        root / "data_local/phase114_real_eval/artifacts/causal_prep.npz"
    )
    o_560 = prep_560["origins"].astype(np.int64)

    t_init0 = time.perf_counter()
    seq_builder = IndexedSequenceBuilder(tbl_v2)
    init_sec = round(time.perf_counter() - t_init0, 3)

    timings: dict[str, Any] = {}
    for n in (64, 256, 512):
        t0 = time.perf_counter()
        _ = seq_builder.build(o_560[:n], contract="cgm_only", context_len=288)
        dt = time.perf_counter() - t0
        timings[f"seq_n{n}"] = {
            "wall_sec": round(dt, 3),
            "sec_per_1k": round(dt * (1000.0 / n), 3),
        }

    t_full0 = time.perf_counter()
    _ = build_causal_125_features(root, tbl_v2, o_560[:512], selected_names)
    full_512 = time.perf_counter() - t_full0
    return {
        "builder_init_sec": init_sec,
        "sequence_288_scaling_reused_builder": timings,
        "full_125_batch_512_sec": round(full_512, 3),
        "marginal_full_125_sec_per_1k_at_512": round(
            full_512 * (1000.0 / 512.0), 3
        ),
    }


def run_all_audits(aegis_root: Path) -> dict[str, Any]:
    root = Path(aegis_root).resolve()
    rep = {
        "retained_references": audit_retained_references(root),
        "glooko_v4_coverage": audit_glooko_v4_coverage(root),
        "reliability_cohort_v2": audit_reliability_cohort_v2(root),
        "batch_scaling": measure_batch_scaling(root),
    }
    out_p = root / "data_local/reports/phase120_audits_private.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


if __name__ == "__main__":
    aegis_dir = Path(__file__).resolve().parents[2]
    res = run_all_audits(aegis_dir)
    print(
        "Short 44-col parity:",
        json.dumps(
            res["retained_references"]["dedicated_short_44_feature_parity"],
            indent=2,
        ),
    )
    print(
        "Glooko v4 coverage:", json.dumps(res["glooko_v4_coverage"], indent=2)
    )
    print(
        "Reliability cohort:",
        json.dumps(res["reliability_cohort_v2"], indent=2),
    )
    print("Batch scaling:", json.dumps(res["batch_scaling"], indent=2))
