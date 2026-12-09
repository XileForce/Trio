"""Reproducible Phase 1.16 reliability experiment & artifact runner.

Usage:
    uv run --project aegis-research python -m
    ml_research.phase116.run_reliability_final
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.ingest import load_processed_tables
from ml_research.phase18.calibration48 import selection_calibration_split
from ml_research.phase18.wave2 import prepare
from ml_research.phase19.graph import predict_blend
from ml_research.phase115.reliability_estimator import (
    DisagreementReliabilityArtifact,
    dependence_aware_disagreement,
    diagnose_covariate_shift,
    extract_causal_origin_context,
    fit_and_evaluate_reliability_experiment,
)


def _compute_causal_vol_slope(
    origins: np.ndarray, cgm: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    n = origins.size
    vol60 = np.full(n, np.nan, dtype=np.float64)
    slope15 = np.full(n, np.nan, dtype=np.float64)
    for k in range(12, n):
        if origins[k] - origins[k - 12] == 3600:
            w = cgm[k - 11 : k + 1]
            if np.sum(np.isfinite(w)) >= 6:
                vol60[k] = float(np.nanstd(w))
        if (
            origins[k] - origins[k - 3] == 900
            and np.isfinite(cgm[k])
            and np.isfinite(cgm[k - 3])
        ):
            slope15[k] = float((cgm[k] - cgm[k - 3]) / 15.0)
    return vol60, slope15


def run_reliability_experiment(aegis_root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(aegis_root).resolve()
    ep = root / "models_local/phase19_baseline_epoch"
    c19 = root / "data_local/cache/phase19_wave3/predictions"
    c18 = root / "data_local/cache/phase18_wave3"
    req_files = (
        ep / "ensemble/parent_blend_weights.npy",
        ep / "calibration/equal_weight_baseline.npz",
        c19 / "broad_lgbm_cal.npy",
        c19 / "recent_lgbm_cal.npy",
        c18 / "lstm_calibration_wearables_hidden.npy",
        c18 / "phase17_lightgbm_holdout.npy",
        c18 / "phase17_lstm_holdout.npy",
        root
        / "data_local/phase114_real_eval/artifacts/predictions_incumbent.json",
    )
    missing = [str(p) for p in req_files if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"BLOCKED_BY_ARTIFACT_PROVENANCE: missing {missing}"
        )

    prep = prepare(root)
    cohort = prep.cohort
    origins_all = np.asarray(prep.origins, dtype=np.int64)
    targets_all = np.asarray(prep.targets, dtype=np.float64)
    ctx_hist = extract_causal_origin_context(prep.tables["cgm"], origins_all)
    cgm_all = ctx_hist["origin_cgm"]
    vol60 = ctx_hist["volatility_60m"]
    slope15 = ctx_hist["slope_15m"]
    local_hrs = ctx_hist["local_hours"]

    n_all = origins_all.size
    if isinstance(prep.contextual, dict) and prep.contextual:
        cols = [
            np.isfinite(np.asarray(v, dtype=np.float64)).reshape(n_all, -1)
            for v in prep.contextual.values()
            if hasattr(v, "shape") and len(v) == n_all
        ]
        ctx_frac = (
            np.mean(np.hstack(cols), axis=1)
            if cols
            else np.ones(n_all, dtype=np.float64)
        )
    elif hasattr(prep.contextual, "shape") and len(prep.contextual) == n_all:
        ctx_frac = np.mean(
            np.isfinite(np.asarray(prep.contextual, dtype=np.float64)).reshape(
                n_all, -1
            ),
            axis=1,
        )
    else:
        ctx_frac = np.ones(n_all, dtype=np.float64)

    cal_rows = cohort.calibration_rows
    hold_rows = cohort.holdout_rows
    sel, cal = selection_calibration_split(cal_rows.size, 48)

    w = np.load(ep / "ensemble/parent_blend_weights.npy")
    broad_cal = np.load(c19 / "broad_lgbm_cal.npy")
    recent_cal = np.load(c19 / "recent_lgbm_cal.npy")
    parent_cal = predict_blend(broad_cal, recent_cal, w)
    lstm_cal = np.load(c18 / "lstm_calibration_wearables_hidden.npy")[:, :, 1]
    ens_cal = 0.5 * (parent_cal + lstm_cal)

    lgbm_hold = np.load(c18 / "phase17_lightgbm_holdout.npy")
    lstm_hold = np.load(c18 / "phase17_lstm_holdout.npy")
    ens_hold = 0.5 * (lgbm_hold + lstm_hold)

    def _pack(
        rows: np.ndarray,
        lg: np.ndarray,
        ls: np.ndarray,
        yp: np.ndarray,
        ev_cls: str,
    ) -> dict[str, Any]:
        return {
            "origins_utc": origins_all[rows],
            "y_true": targets_all[rows],
            "y_pred": yp,
            "lgbm_pred": lg,
            "lstm_pred": ls,
            "volatility_60m": vol60[rows],
            "slope_15m": slope15[rows],
            "origin_cgm": cgm_all[rows],
            "context_avail_frac": ctx_frac[rows],
            "local_hours": local_hrs[rows],
            "evidence_class": ev_cls,
        }

    fit_data = _pack(
        cal_rows[sel], parent_cal[sel], lstm_cal[sel], ens_cal[sel], "cal_fit"
    )
    cal_data = _pack(
        cal_rows[cal], parent_cal[cal], lstm_cal[cal], ens_cal[cal], "cal_cal"
    )
    hold_data = _pack(
        hold_rows,
        lgbm_hold,
        lstm_hold,
        ens_hold,
        "previously_inspected_historical_holdout",
    )

    ev_dir = root / "data_local/phase114_real_eval"
    ref = json.loads(
        (ev_dir / "artifacts/predictions_incumbent.json").read_text(
            encoding="utf-8"
        )
    )
    prep_560 = np.load(ev_dir / "artifacts/causal_prep.npz")
    feat_560 = np.load(ev_dir / "artifacts/features_sequences.npz")
    o_560 = prep_560["origins"].astype(np.int64)
    tbl_v2 = load_processed_tables(root / "data_local/processed_v2")
    ctx_560 = extract_causal_origin_context(tbl_v2["cgm"], o_560)
    recent_560 = {
        "origins_utc": o_560,
        "y_true": prep_560["targets"].astype(np.float64),
        "y_pred": np.load(
            ev_dir
            / "prediction_cache"
            / ref["cache_keys"]["ensemble"]
            / "median.npy"
        ).astype(np.float64),
        "lgbm_pred": np.load(
            ev_dir
            / "prediction_cache"
            / ref["cache_keys"]["parent"]
            / "median.npy"
        ).astype(np.float64),
        "lstm_pred": np.load(
            ev_dir
            / "prediction_cache"
            / ref["cache_keys"]["lstm"]
            / "median.npy"
        ).astype(np.float64),
        "volatility_60m": ctx_560["volatility_60m"],
        "slope_15m": ctx_560["slope_15m"],
        "origin_cgm": ctx_560["origin_cgm"],
        "context_avail_frac": np.mean(
            np.isfinite(feat_560["windows"]).reshape(o_560.size, -1), axis=1
        ),
        "local_hours": ctx_560["local_hours"],
        "evidence_class": "previously_inspected_recent_trio",
    }

    eval_sets = {
        "historical_holdout_all": hold_data,
        "recent_trio_560": recent_560,
    }
    cal_npz = np.load(ep / "calibration/equal_weight_baseline.npz")

    res_e2e = fit_and_evaluate_reliability_experiment(
        fit_data=fit_data,
        cal_data=cal_data,
        eval_datasets=eval_sets,
        frozen_offsets=cal_npz["offsets"],
        frozen_pads=cal_npz["pads"],
        matched_point_mode=False,
    )
    res_mp = fit_and_evaluate_reliability_experiment(
        fit_data=fit_data,
        cal_data=cal_data,
        eval_datasets=eval_sets,
        frozen_offsets=cal_npz["offsets"],
        frozen_pads=cal_npz["pads"],
        matched_point_mode=True,
    )

    # Save Method C matched-point v2 artifact & verify full array/mask parity
    art_dir = root / "data_local/models/reliability_method_c_v2"
    art: DisagreementReliabilityArtifact = res_mp["method_c_artifact"]
    art.save(art_dir)
    in_out = art.predict_uncertainty(
        recent_560["lgbm_pred"][:16], recent_560["lstm_pred"][:16]
    )
    pc_dir = ev_dir / "prediction_cache"
    lg_p = pc_dir / ref["cache_keys"]["parent"] / "median.npy"
    ls_p = pc_dir / ref["cache_keys"]["lstm"] / "median.npy"
    parity_npz = art_dir / "_parity_tmp.npz"
    check_code = (
        "import sys, numpy as np; from pathlib import Path; "
        f"sys.path.insert(0, {str(root)!r}); "
        "from ml_research.phase115.reliability_estimator import "
        "DisagreementReliabilityArtifact; "
        f"a = DisagreementReliabilityArtifact.load(Path({str(art_dir)!r})); "
        f"lg = np.load({str(lg_p)!r})[:16]; "
        f"ls = np.load({str(ls_p)!r})[:16]; "
        "out = a.predict_uncertainty(lg, ls); "
        f"np.savez({str(parity_npz)!r}, hw=out['half_width'], "
        "eh=out['err_hat'], vm=out['valid_mask'])"
    )
    subprocess.run(
        [sys.executable, "-c", check_code],
        capture_output=True,
        text=True,
        check=True,
    )
    with np.load(parity_npz) as sub_npz:
        cross_proc_diff = float(
            max(
                np.nanmax(np.abs(sub_npz["hw"] - in_out["half_width"])),
                np.nanmax(np.abs(sub_npz["eh"] - in_out["err_hat"])),
            )
        )
        assert np.array_equal(sub_npz["vm"], in_out["valid_mask"])
    parity_npz.unlink(missing_ok=True)

    shift_diag = diagnose_covariate_shift(fit_data, recent_560)
    dep_hold = dependence_aware_disagreement(
        hold_data["origins_utc"],
        hold_data["y_true"],
        hold_data["y_pred"],
        hold_data["lgbm_pred"],
        hold_data["lstm_pred"],
        hold_data["volatility_60m"],
        np.abs(hold_data["slope_15m"]),
        block_hours=(6, 12, 24),
        n_boot=200,
        seed=42,
    )

    # Strip non-JSON dataclass object before serializing
    res_e2e_clean = {
        k: v for k, v in res_e2e.items() if k != "method_c_artifact"
    }
    res_mp_clean = {k: v for k, v in res_mp.items() if k != "method_c_artifact"}

    summary = {
        "disposition": "FROZEN_RESEARCH_CANDIDATE",
        "candidate": "C_disagreement_conformal",
        "total_runtime_sec": round(time.perf_counter() - t0, 3),
        "cross_process_restoration_max_diff": round(cross_proc_diff, 8),
        "artifact_dir": str(art_dir),
        "end_to_end_comparison": res_e2e_clean,
        "matched_point_comparison": res_mp_clean,
        "method_d_covariate_shift_vs_fit": shift_diag,
        "dependence_120m_holdout": dep_hold["horizons"]["120m"],
    }
    out_p = (
        root / "data_local/reports/phase117_reliability_corrected_private.json"
    )
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    aegis_dir = Path(__file__).resolve().parents[2]
    rep = run_reliability_experiment(aegis_dir)
    print(
        f"Disposition: {rep['disposition']} | "
        f"runtime={rep['total_runtime_sec']}s | "
        f"cross_proc_diff={rep['cross_process_restoration_max_diff']}"
    )
    for mode in ("end_to_end_comparison", "matched_point_comparison"):
        print(f"\n=== {mode} ===")
        for dname, dres in rep[mode]["evaluations"].items():
            print(
                f"  {dname} (n={dres['n_origins']}): "
                f"C-A diff={dres['paired_score_diff_C_minus_A']} | "
                f"D-A diff={dres['paired_score_diff_D_minus_A']}"
            )
            for mname, mres in dres["methods"].items():
                c = mres["calibration"]
                print(
                    f"    {mname}: cov={c['marginal_coverage']} "
                    f"width={c['marginal_mean_width']} "
                    f"score={c['marginal_interval_score']} "
                    f"comp_traj={c['complete_trajectory_coverage']} "
                    f"hi_dis={c['high_disagreement_coverage']}"
                )
