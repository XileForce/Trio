"""Phase 1 CLI: streaming ingestion and dual-cohort ML benchmark."""

from __future__ import annotations

import argparse
import json
import pickle
from datetime import date
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import torch

from ml_research.calibration import AbstentionGate, SplitConformalCalibrator
from ml_research.config import Phase1Config, load_config
from ml_research.evaluation import (
    compute_forecast_metrics,
    context_stratified_breakdown,
    evaluate_hypo_episodes,
    evaluate_pre_onset_hypo_episodes,
    make_chronological_splits,
    paired_skill_bootstrap,
    tune_pre_onset_threshold,
)
from ml_research.features import FEATURE_GROUPS, build_feature_matrix
from ml_research.ingest import ingest_export, load_processed_tables
from ml_research.manifest import write_model_manifest
from ml_research.models import (
    BayesianRidgeForecaster,
    CalibratedGBDTClassifier,
    DampedLinearTrendModel,
    LightGBMForecaster,
    PersistenceModel,
    PKPDBaselineModel,
    RidgeARModel,
    SimpleLogisticBaseline,
    XGBoostForecaster,
)
from ml_research.pkpd import fit_pkpd_parameters
from ml_research.sequence_models import CausalTCNForecaster
from ml_research.targets import build_targets


def _save_pickle(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(obj, fh)


def _date_iso(epoch_sec: int) -> str:
    return date.fromtimestamp(epoch_sec).isoformat()


def _eval_regression_suite(
    cutoffs: np.ndarray,
    x_mat: np.ndarray,
    feature_names: list[str],
    y_target: np.ndarray,
    y_pkpd_base: np.ndarray | None,
    y_resid: np.ndarray | None,
    splits: Any,
    cfg: Phase1Config,
    horizon_min: int,
    requires_insulin: bool,
    is_track_b: bool = False,
    include_tcn: bool = False,
    tcn_cols_idx: list[int] | None = None,
    models_dir: Path | None = None,
    cohort_name: str = "cohort",
    track_name: str = "TrackA",
) -> dict[str, Any]:
    """Train, conformal-calibrate, and evaluate all baselines & challengers."""
    idx_map = {n: i for i, n in enumerate(feature_names)}
    tr = splits.train_mask & (~np.isnan(y_target))
    ca = splits.cal_mask & (~np.isnan(y_target))
    ho = splits.holdout_mask & (~np.isnan(y_target))

    if int(np.sum(tr)) < 50 or int(np.sum(ca)) < 20 or int(np.sum(ho)) < 20:
        return {"status": "INSUFFICIENT_DATA", "models": {}}

    max_w = (
        cfg.abstention.max_pi90_width_track_b.get(horizon_min)
        if is_track_b
        else cfg.abstention.max_pi90_width_mgdl.get(horizon_min)
    )
    gate = AbstentionGate(
        cfg, requires_insulin=requires_insulin, max_width_mgdl=max_w
    ).fit_ood_reference(x_mat[tr], feature_names)

    bg_idx = idx_map.get("bg_now")
    roc_idx = idx_map.get("bg_roc_15m")
    pkpd_idx = idx_map.get(f"est_pkpd_delta_{horizon_min}m")

    candidates: list[tuple[str, Any, str]] = []
    if is_track_b:
        candidates.append(
            ("Persistence_Zero", PersistenceModel(None), "direct")
        )
    else:
        candidates.append(("Persistence", PersistenceModel(bg_idx), "direct"))
        if bg_idx is not None and roc_idx is not None:
            candidates.append(
                (
                    "LinearTrend",
                    DampedLinearTrendModel(bg_idx, roc_idx, horizon_min),
                    "direct",
                )
            )
        if bg_idx is not None and pkpd_idx is not None:
            candidates.append(
                ("PKPD", PKPDBaselineModel(bg_idx, pkpd_idx), "direct")
            )

    candidates.append(("RidgeAR", RidgeARModel(), "direct"))
    candidates.append(("BayesianRidge", BayesianRidgeForecaster(), "direct"))
    candidates.append(
        ("LightGBM_Direct", LightGBMForecaster("LightGBM_Direct"), "direct")
    )
    xgb_dev = "cuda" if torch.cuda.is_available() else "cpu"
    candidates.append(
        (
            "XGBoost_Direct",
            XGBoostForecaster("XGBoost_Direct", device=xgb_dev),
            "direct",
        )
    )
    if (
        not is_track_b
        and y_pkpd_base is not None
        and y_resid is not None
        and int(np.sum(tr & ~np.isnan(y_resid))) >= 50
    ):
        candidates.append(
            (
                "LightGBM_Residual",
                LightGBMForecaster("LightGBM_Residual"),
                "residual",
            )
        )
        candidates.append(
            (
                "XGBoost_Residual",
                XGBoostForecaster("XGBoost_Residual", device=xgb_dev),
                "residual",
            )
        )

    results: dict[str, Any] = {}
    ho_preds: dict[
        str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = {}

    for m_name, model, mode in candidates:
        if (
            mode == "residual"
            and y_resid is not None
            and y_pkpd_base is not None
        ):
            tr_m = tr & ~np.isnan(y_resid)
            model.fit(x_mat[tr_m], y_resid[tr_m])
            pt_ca, lo_ca, hi_ca = model.predict_quantiles(x_mat[ca])
            pt_ho, lo_ho, hi_ho = model.predict_quantiles(x_mat[ho])
            pt_ca = pt_ca + y_pkpd_base[ca]
            lo_ca = lo_ca + y_pkpd_base[ca]
            hi_ca = hi_ca + y_pkpd_base[ca]
            pt_ho = pt_ho + y_pkpd_base[ho]
            lo_ho = lo_ho + y_pkpd_base[ho]
            hi_ho = hi_ho + y_pkpd_base[ho]
        else:
            model.fit(x_mat[tr], y_target[tr])
            pt_ca, lo_ca, hi_ca = model.predict_quantiles(x_mat[ca])
            pt_ho, lo_ho, hi_ho = model.predict_quantiles(x_mat[ho])

        abs_ca, _ = gate.evaluate(x_mat[ca], feature_names)
        cal = SplitConformalCalibrator(alpha=0.10).fit(
            y_target[ca][~abs_ca], lo_ca[~abs_ca], hi_ca[~abs_ca]
        )
        lo_ho_c, hi_ho_c = cal.transform(lo_ho, hi_ho)
        abs_ho, reasons_ho = gate.evaluate(
            x_mat[ho],
            feature_names,
            lo=lo_ho_c,
            hi=hi_ho_c,
            expected_n_features=x_mat.shape[1],
        )

        metrics = compute_forecast_metrics(
            y_target[ho], pt_ho, lo_ho_c, hi_ho_c, abs_ho
        )
        reason_counts: dict[str, int] = {}
        for r in reasons_ho:
            if r != "OK":
                reason_counts[r] = reason_counts.get(r, 0) + 1
        metrics["abstention_reasons"] = reason_counts
        metrics["conformal_q_hat"] = round(cal.q_hat, 3)
        results[m_name] = metrics
        ho_preds[m_name] = (pt_ho, lo_ho_c, hi_ho_c, abs_ho)

        if models_dir is not None and m_name in {
            "LightGBM_Direct",
            "LightGBM_Residual",
        }:
            art_path = (
                models_dir
                / f"{cohort_name}_{track_name}_{horizon_min}m_{m_name}.pkl"
            )
            man_path = (
                models_dir
                / f"{cohort_name}_{track_name}_{horizon_min}m_{m_name}"
                ".manifest.json"
            )
            _save_pickle(model, art_path)
            write_model_manifest(
                man_path,
                model_id=f"{cohort_name}_{track_name}_{horizon_min}m_{m_name}",
                cohort=cohort_name,
                track=track_name,
                horizon_min=horizon_min,
                data_cutoff_date=_date_iso(int(cutoffs[-1])),
                feature_names=feature_names,
                artifact_path=art_path,
                calibration_metadata={"q_hat": cal.q_hat, "alpha": 0.10},
            )

    # Optional GPU CausalTCN challenger on Cohort 2
    if include_tcn and tcn_cols_idx:
        x_seq = CausalTCNForecaster.build_sequence_tensor(
            x_mat[:, tcn_cols_idx], seq_len=36
        )
        tcn = CausalTCNForecaster(seq_len=36, epochs=10, batch_size=512)
        tcn.fit(x_seq[tr], y_target[tr])
        _, lo_ca, hi_ca = tcn.predict_quantiles(x_seq[ca])
        pt_ho, lo_ho, hi_ho = tcn.predict_quantiles(x_seq[ho])
        abs_ca, _ = gate.evaluate(x_mat[ca], feature_names)
        cal = SplitConformalCalibrator(alpha=0.10).fit(
            y_target[ca][~abs_ca], lo_ca[~abs_ca], hi_ca[~abs_ca]
        )
        lo_ho_c, hi_ho_c = cal.transform(lo_ho, hi_ho)
        abs_ho, _ = gate.evaluate(
            x_mat[ho], feature_names, lo=lo_ho_c, hi=hi_ho_c
        )
        results["CausalTCN_GPU"] = compute_forecast_metrics(
            y_target[ho], pt_ho, lo_ho_c, hi_ho_c, abs_ho
        )
        ho_preds["CausalTCN_GPU"] = (pt_ho, lo_ho_c, hi_ho_c, abs_ho)

    # Paired skill scores vs Persistence / RidgeAR / PKPD on matched rows
    base_keys = [
        k
        for k in ("Persistence", "Persistence_Zero", "RidgeAR", "PKPD")
        if k in ho_preds
    ]
    for m_name, (pt_m, _, _, abs_m) in ho_preds.items():
        if m_name in base_keys:
            continue
        skills: dict[str, Any] = {}
        for b_name in base_keys:
            pt_b, _, _, abs_b = ho_preds[b_name]
            common = (~abs_m) & (~abs_b)
            skills[f"vs_{b_name}"] = paired_skill_bootstrap(
                y_target[ho], pt_m, pt_b, common
            )
        results[m_name]["paired_skills"] = skills

    return {
        "status": "OK",
        "models": results,
        "ho_preds": ho_preds,
        "ho_mask": ho,
    }


def run_benchmark(
    processed_dir: str | Path,
    models_dir: str | Path,
    report_md: str | Path,
    config: Phase1Config | None = None,
) -> dict[str, Any]:
    """Run dual-cohort Phase 1 benchmark and write Markdown report."""
    cfg = config or load_config()
    tables = load_processed_tables(processed_dir)
    p_dir = Path(models_dir)
    p_dir.mkdir(parents=True, exist_ok=True)

    cgm_ev = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    ins_st = tables["insulin"]["start_utc"]
    first_ins = int(ins_st[0]) if ins_st else int(cgm_ev[-1]) + 1

    # --- COHORT 1: Full Closed-Loop Lyumjev Cohort ---
    c1_cutoffs = cgm_ev[cgm_ev >= first_ins]
    c1_summary: dict[str, Any] = {"status": "INSUFFICIENT_DATA"}
    if len(c1_cutoffs) >= 200:
        c1_splits = make_chronological_splits(
            c1_cutoffs,
            purge_gap_hours=cfg.splits.purge_gap_hours,
            train_frac=cfg.splits.train_frac,
            cal_frac=cfg.splits.cal_frac,
        )
        # Fit PK/PD strictly on train
        cgm_vals = np.asarray(tables["cgm"]["glucose_mgdl"], dtype=np.float64)
        c1_vals = cgm_vals[cgm_ev >= first_ins]
        y30_approx = np.full(len(c1_cutoffs), np.nan)
        for idx in range(len(c1_cutoffs) - 6):
            if abs((c1_cutoffs[idx + 6] - c1_cutoffs[idx]) - 1800) <= 150:
                y30_approx[idx] = c1_vals[idx + 6]
        base_basal, isf_fit, csf_fit = fit_pkpd_parameters(
            c1_cutoffs[c1_splits.train_mask],
            c1_vals[c1_splits.train_mask],
            y30_approx[c1_splits.train_mask],
            tables["insulin"],
            tables["meals"],
            cfg,
        )

        x_c1, names_c1, grp_c1 = build_feature_matrix(
            tables,
            c1_cutoffs,
            cfg,
            baseline_basal_u_hr=base_basal,
            isf=isf_fit,
            csf=csf_fit,
        )
        t_c1 = build_targets(tables, c1_cutoffs, x_c1, names_c1)

        track_a_c1: dict[int, Any] = {}
        for h in (15, 30, 60):
            track_a_c1[h] = _eval_regression_suite(
                c1_cutoffs,
                x_c1,
                names_c1,
                t_c1[f"y_bg_{h}m"],
                t_c1[f"y_pkpd_base_{h}m"],
                t_c1[f"y_resid_pkpd_{h}m"],
                c1_splits,
                cfg,
                horizon_min=h,
                requires_insulin=True,
                models_dir=p_dir,
                cohort_name="cohort1",
                track_name="TrackA",
            )

        track_b_c1: dict[int, Any] = {}
        for h in (5, 15):
            track_b_c1[h] = _eval_regression_suite(
                c1_cutoffs,
                x_c1,
                names_c1,
                t_c1[f"y_unexplained_{h}m"],
                None,
                None,
                c1_splits,
                cfg,
                horizon_min=h,
                requires_insulin=True,
                is_track_b=True,
                models_dir=p_dir,
                cohort_name="cohort1",
                track_name="TrackB",
            )

        # 60m Post-cutoff closed-loop insulin confounding stats
        ho_m = c1_splits.holdout_mask
        bol60 = t_c1["post_cutoff_bolus_u_60m"][ho_m]
        bas60 = t_c1["post_cutoff_basal_u_60m"][ho_m]
        valid_conf = ~np.isnan(bol60) & ~np.isnan(bas60)
        confounding_60m = (
            {
                "n": int(np.sum(valid_conf)),
                "bolus_60m_mean_u": round(float(np.mean(bol60[valid_conf])), 3),
                "basal_60m_mean_u": round(float(np.mean(bas60[valid_conf])), 3),
            }
            if int(np.sum(valid_conf)) > 0
            else {"n": 0}
        )

        # 9-group feature ablation on Cohort 1 Track A 30m LightGBM_Direct
        ablation_c1: dict[str, Any] = {}
        y30 = t_c1["y_bg_30m"]
        tr30 = c1_splits.train_mask & ~np.isnan(y30)
        ho30 = c1_splits.holdout_mask & ~np.isnan(y30)
        if int(np.sum(tr30)) >= 50 and int(np.sum(ho30)) >= 20:
            for grp in FEATURE_GROUPS:
                keep_cols = [
                    i
                    for i in range(x_c1.shape[1])
                    if i not in set(grp_c1.get(grp, []))
                ]
                if not keep_cols:
                    continue
                m_abl = LightGBMForecaster(f"no_{grp}", n_estimators=100)
                m_abl.fit(x_c1[tr30][:, keep_cols], y30[tr30])
                pt_abl, _, _ = m_abl.predict_quantiles(x_c1[ho30][:, keep_cols])
                ablation_c1[f"drop_{grp}"] = round(
                    float(np.mean(np.abs(pt_abl - y30[ho30]))), 3
                )

        # Track C episode risk on Cohort 1
        track_c_c1 = _eval_track_c(c1_cutoffs, x_c1, names_c1, t_c1, c1_splits)

        c1_summary = {
            "status": "OK",
            "n_cutoffs": int(len(c1_cutoffs)),
            "span": [
                _date_iso(int(c1_cutoffs[0])),
                _date_iso(int(c1_cutoffs[-1])),
            ],
            "pkpd_params": {
                "baseline_basal_u_hr": round(base_basal, 3),
                "isf": round(isf_fit, 2),
                "csf": round(csf_fit, 2),
            },
            "track_a": track_a_c1,
            "track_b": track_b_c1,
            "track_c": track_c_c1,
            "confounding_60m": confounding_60m,
            "ablations_30m_mae": ablation_c1,
        }

    # --- COHORT 2: Multi-Year CGM + Apple Watch Cohort ---
    c2_groups = (
        "cgm_history",
        "activity_hr",
        "sleep",
        "circadian_time",
        "quality_missingness",
    )
    c2_summary: dict[str, Any] = {"status": "INSUFFICIENT_DATA"}
    if len(cgm_ev) >= 500:
        c2_splits = make_chronological_splits(
            cgm_ev,
            purge_gap_hours=cfg.splits.purge_gap_hours,
            train_frac=cfg.splits.train_frac,
            cal_frac=cfg.splits.cal_frac,
        )
        x_c2, names_c2, _ = build_feature_matrix(
            tables, cgm_ev, cfg, enabled_groups=c2_groups
        )
        t_c2 = build_targets(tables, cgm_ev, x_c2, names_c2)
        tcn_cols = [
            names_c2.index(c)
            for c in (
                "bg_now",
                "bg_delta_5m",
                "bg_delta_15m",
                "hr_latest",
                "active_kcal_30m",
                "local_hour_sin",
                "local_hour_cos",
                "watch_worn_flag",
            )
            if c in names_c2
        ]

        track_a_c2: dict[int, Any] = {}
        for h in (15, 30, 60):
            track_a_c2[h] = _eval_regression_suite(
                cgm_ev,
                x_c2,
                names_c2,
                t_c2[f"y_bg_{h}m"],
                None,
                None,
                c2_splits,
                cfg,
                horizon_min=h,
                requires_insulin=False,
                include_tcn=(h == 30),
                tcn_cols_idx=tcn_cols,
                models_dir=p_dir,
                cohort_name="cohort2",
                track_name="TrackA",
            )

        track_c_c2 = _eval_track_c(cgm_ev, x_c2, names_c2, t_c2, c2_splits)
        ablations_c2 = _eval_cohort2_ablations(
            x_c2, names_c2, t_c2, c2_splits, track_a_c2
        )

        # Context-stratified breakdown on Cohort 2 30m LightGBM_Direct
        strat_c2: dict[str, Any] = {}
        if (
            30 in track_a_c2
            and track_a_c2[30].get("status") == "OK"
            and "LightGBM_Direct" in track_a_c2[30]["ho_preds"]
            and "Persistence" in track_a_c2[30]["ho_preds"]
        ):
            ho_m2 = track_a_c2[30]["ho_mask"]
            pt_lgb, _, _, abs_lgb = track_a_c2[30]["ho_preds"][
                "LightGBM_Direct"
            ]
            pt_per, _, _, _ = track_a_c2[30]["ho_preds"]["Persistence"]
            strat_c2 = context_stratified_breakdown(
                x_c2[ho_m2],
                names_c2,
                t_c2["y_bg_30m"][ho_m2],
                pt_lgb,
                pt_per,
                abs_lgb,
            )

        # Verify insulin-required gate abstains on pre-insulin Cohort 2 rows
        pre_mask = cgm_ev < first_ins
        ins_abstention_check = {"n_pre_insulin": int(np.sum(pre_mask))}
        if int(np.sum(pre_mask)) > 0:
            g_ins = AbstentionGate(cfg, requires_insulin=True)
            _, r_pre = g_ins.evaluate(x_c2[pre_mask][:100], names_c2)
            ins_abstention_check["sample_abstained_pct"] = round(
                100.0
                * sum(
                    1 for r in r_pre if r == "ABSTAIN_MISSING_REQUIRED_INSULIN"
                )
                / len(r_pre),
                2,
            )

        c2_summary = {
            "status": "OK",
            "n_cutoffs": int(len(cgm_ev)),
            "span": [_date_iso(int(cgm_ev[0])), _date_iso(int(cgm_ev[-1]))],
            "respect_hk_creation_on_cgm": cfg.respect_hk_creation_on_cgm,
            "track_a": track_a_c2,
            "track_c": track_c_c2,
            "ablations_c2": ablations_c2,
            "context_stratified_30m": strat_c2,
            "insulin_abstention_check": ins_abstention_check,
        }

    report = _render_benchmark_markdown(c1_summary, c2_summary, cfg)
    rep_path = Path(report_md)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(report, encoding="utf-8")
    return {"cohort1": c1_summary, "cohort2": c2_summary}


def _eval_cohort2_ablations(
    x_c2: np.ndarray,
    names_c2: list[str],
    t_c2: dict[str, np.ndarray],
    splits: Any,
    track_a_c2: dict[int, Any],
) -> dict[str, Any]:
    """Run modular additive & leave-one-out Cohort 2 ablations at 30m/60m."""
    idx_map = {n: i for i, n in enumerate(names_c2)}
    cgm_cols = [
        i
        for i, n in enumerate(names_c2)
        if n.startswith("bg_") or n == "cgm_age_sec"
    ]
    circ_cols = [
        idx_map[n]
        for n in (
            "local_hour_sin",
            "local_hour_cos",
            "dow_sin",
            "dow_cos",
            "is_overnight_00_06",
            "is_tz_shift_recent_24h",
        )
        if n in idx_map
    ]
    act_no_hrv_cols = [
        idx_map[n]
        for n in (
            "hr_latest",
            "hr_mean_30m",
            "hr_mean_2h",
            "active_kcal_30m",
            "active_kcal_2h",
            "steps_1h",
            "steps_3h",
            "exercise_mins_30m",
            "workout_active_flag",
            "workout_elapsed_min",
            "workout_kcal_so_far",
            "mins_since_last_workout_end",
        )
        if n in idx_map
    ]
    hrv_rhr_cols = [
        idx_map[n] for n in ("hrv_latest_ms", "rhr_latest_bpm") if n in idx_map
    ]
    sleep_cols = [
        idx_map[n]
        for n in ("sleep_mins_last_24h", "hours_since_sleep_end")
        if n in idx_map
    ]
    qual_cols = [
        idx_map[n]
        for n in (
            "cgm_count_1h",
            "cgm_count_6h",
            "is_post_gap_warmup",
            "is_anomalous_jump",
            "insulin_coverage_code",
            "watch_worn_flag",
            "sleep_available_flag",
        )
        if n in idx_map
    ]
    all_cols = list(range(len(names_c2)))

    configs: list[tuple[str, list[int]]] = [
        ("cgm_history_only", cgm_cols),
        ("cgm + circadian_time", sorted(set(cgm_cols + circ_cols))),
        ("cgm + activity_no_hrv", sorted(set(cgm_cols + act_no_hrv_cols))),
        ("cgm + hrv_rhr", sorted(set(cgm_cols + hrv_rhr_cols))),
        ("cgm + sleep", sorted(set(cgm_cols + sleep_cols))),
        ("cgm + quality_missingness", sorted(set(cgm_cols + qual_cols))),
        ("Full_Cohort2", all_cols),
        (
            "drop_activity_no_hrv",
            [i for i in all_cols if i not in set(act_no_hrv_cols)],
        ),
        ("drop_hrv_rhr", [i for i in all_cols if i not in set(hrv_rhr_cols)]),
        ("drop_sleep", [i for i in all_cols if i not in set(sleep_cols)]),
        ("drop_circadian", [i for i in all_cols if i not in set(circ_cols)]),
        ("drop_quality", [i for i in all_cols if i not in set(qual_cols)]),
    ]

    out: dict[str, Any] = {}
    for h in (30, 60):
        y = t_c2[f"y_bg_{h}m"]
        tr = splits.train_mask & ~np.isnan(y)
        ho = splits.holdout_mask & ~np.isnan(y)
        if (
            int(np.sum(tr)) < 50
            or int(np.sum(ho)) < 20
            or h not in track_a_c2
            or "LightGBM_Direct" not in track_a_c2[h].get("ho_preds", {})
        ):
            continue
        _, _, _, abs_ho = track_a_c2[h]["ho_preds"]["LightGBM_Direct"]
        eval_mask = ~abs_ho
        y_ho_eval = y[ho][eval_mask]
        if len(y_ho_eval) < 20:
            continue

        rows: list[dict[str, Any]] = []
        base_mae: float | None = None
        for label, cols in configs:
            if not cols:
                continue
            mdl = lgb.LGBMRegressor(
                n_estimators=150,
                learning_rate=0.05,
                num_leaves=31,
                subsample_for_bin=50000,
                n_jobs=-1,
                verbose=-1,
                random_state=42,
            )
            mdl.fit(x_c2[tr][:, cols], y[tr])
            pred = mdl.predict(x_c2[ho][eval_mask][:, cols])
            mae = float(np.mean(np.abs(pred - y_ho_eval)))
            if base_mae is None:
                base_mae = mae
            d_mae = mae - base_mae
            skill = 100.0 * (1.0 - mae / base_mae) if base_mae > 1e-9 else 0.0
            rows.append(
                {
                    "config": label,
                    "n_features": len(cols),
                    "mae": round(mae, 3),
                    "delta_vs_cgm": round(d_mae, 3),
                    "skill_vs_cgm_pct": round(skill, 2),
                }
            )
        out[h] = {"n_eval": int(len(y_ho_eval)), "rows": rows}
    return out


def _eval_track_c(
    cutoffs: np.ndarray,
    x_mat: np.ndarray,
    feature_names: list[str],
    targets: dict[str, np.ndarray],
    splits: Any,
) -> dict[str, Any]:
    """Evaluate Track C risk, pre-onset hypo lead, and logistic baseline."""
    idx_map = {n: i for i, n in enumerate(feature_names)}
    bg_idx = idx_map.get("bg_now")
    roc_idx = idx_map.get("bg_roc_15m")
    bg_now = (
        x_mat[:, bg_idx]
        if bg_idx is not None
        else np.full(len(cutoffs), np.nan)
    )
    out: dict[str, Any] = {}

    for target_key, h_min in (
        ("hypo_lt70_60m", 60),
        ("hypo_lt54_60m", 60),
        ("hypo_lt70_120m", 120),
        ("delayed_hyper_120m", 120),
        ("downward_drift_240m", 240),
    ):
        y = targets[target_key]
        tr = splits.train_mask & ~np.isnan(y)
        ca = splits.cal_mask & ~np.isnan(y)
        ho = splits.holdout_mask & ~np.isnan(y)
        if (
            int(np.sum(tr)) < 50
            or int(np.sum(ca)) < 20
            or int(np.sum(ho)) < 20
            or len(np.unique(y[tr])) < 2
        ):
            out[target_key] = {"status": "INSUFFICIENT_DATA", "n_episodes": 0}
            continue
        clf = CalibratedGBDTClassifier(backend="lightgbm", method="sigmoid")
        clf.fit(x_mat[tr], y[tr]).calibrate(x_mat[ca], y[ca])
        probs_ho = clf.predict_proba(x_mat[ho])
        res = evaluate_hypo_episodes(
            cutoffs[ho], y[ho], probs_ho, bg_now[ho], horizon_min=h_min
        )
        if (
            bg_idx is not None
            and roc_idx is not None
            and len(np.unique(y[ho])) >= 2
        ):
            lr_base = SimpleLogisticBaseline(bg_idx, roc_idx)
            lr_base.fit(x_mat[tr], y[tr]).calibrate(x_mat[ca], y[ca])
            p_lr = lr_base.predict_proba(x_mat[ho])
            res_lr = evaluate_hypo_episodes(
                cutoffs[ho], y[ho], p_lr, bg_now[ho], horizon_min=h_min
            )
            res["baseline_logistic"] = res_lr
        out[target_key] = res

    # Pre-onset hypo evaluation (strictly excluding cutoffs with bg_now < 70)
    pre_onset: dict[str, Any] = {}
    if bg_idx is not None:
        for target_key, h_min in (
            ("hypo_lt70_60m", 60),
            ("hypo_lt70_120m", 120),
        ):
            y = targets[target_key]
            pre_valid = (~np.isnan(y)) & (~np.isnan(bg_now)) & (bg_now >= 70.0)
            tr = splits.train_mask & pre_valid
            ca = splits.cal_mask & pre_valid
            ho = splits.holdout_mask & pre_valid
            if (
                int(np.sum(tr)) < 50
                or int(np.sum(ca)) < 20
                or int(np.sum(ho)) < 20
                or len(np.unique(y[tr])) < 2
            ):
                pre_onset[target_key] = {"status": "INSUFFICIENT_DATA"}
                continue

            clf = CalibratedGBDTClassifier(backend="lightgbm", method="sigmoid")
            clf.fit(x_mat[tr], y[tr]).calibrate(x_mat[ca], y[ca])
            p_ca = clf.predict_proba(x_mat[ca])
            p_ho = clf.predict_proba(x_mat[ho])

            ho_all = splits.holdout_mask
            ca_all = splits.cal_mask
            p_ca_full = np.full(len(cutoffs), np.nan)
            p_ca_full[ca] = p_ca
            p_ca_slice = p_ca_full[ca_all]
            p_ho_full = np.full(len(cutoffs), np.nan)
            p_ho_full[ho] = p_ho
            p_ho_slice = p_ho_full[ho_all]

            ops: list[dict[str, Any]] = []
            for fp_cap in (0.5, 1.0):
                thr = tune_pre_onset_threshold(
                    cutoffs[ca_all],
                    bg_now[ca_all],
                    y[ca_all],
                    p_ca_slice,
                    horizon_min=h_min,
                    max_fp_per_day=fp_cap,
                )
                ev = evaluate_pre_onset_hypo_episodes(
                    cutoffs[ho_all],
                    bg_now[ho_all],
                    y[ho_all],
                    p_ho_slice,
                    horizon_min=h_min,
                    threshold=thr,
                )
                ev["cal_fp_cap"] = fp_cap
                ops.append(ev)

            lr_ops: list[dict[str, Any]] = []
            if roc_idx is not None:
                lr_base = SimpleLogisticBaseline(bg_idx, roc_idx)
                lr_base.fit(x_mat[tr], y[tr]).calibrate(x_mat[ca], y[ca])
                p_lr_ca = np.full(len(cutoffs), np.nan)
                p_lr_ca[ca] = lr_base.predict_proba(x_mat[ca])
                p_lr_ho = np.full(len(cutoffs), np.nan)
                p_lr_ho[ho] = lr_base.predict_proba(x_mat[ho])
                thr_lr = tune_pre_onset_threshold(
                    cutoffs[ca_all],
                    bg_now[ca_all],
                    y[ca_all],
                    p_lr_ca[ca_all],
                    horizon_min=h_min,
                    max_fp_per_day=1.0,
                )
                lr_ev = evaluate_pre_onset_hypo_episodes(
                    cutoffs[ho_all],
                    bg_now[ho_all],
                    y[ho_all],
                    p_lr_ho[ho_all],
                    horizon_min=h_min,
                    threshold=thr_lr,
                )
                lr_ev["cal_fp_cap"] = 1.0
                lr_ops.append(lr_ev)

            pre_onset[target_key] = {
                "status": "OK",
                "lightgbm_ops": ops,
                "logistic_ops": lr_ops,
            }
    out["pre_onset"] = pre_onset
    return out


def _render_benchmark_markdown(
    c1: dict[str, Any], c2: dict[str, Any], cfg: Phase1Config
) -> str:
    lines: list[str] = [
        "# Phase 1.1 — Offline Baseline, Diagnostics & ML Benchmark",
        "",
        "> **Safety & Privacy Notice:** Offline chronological holdout "
        "evaluation only (`purge_gap = "
        f"{cfg.splits.purge_gap_hours}h`). Zero raw timestamps (`HH:MM:SS`) or "
        "raw PHI rows. Models carry `prohibited_for_treatment: true`.",
        "",
        "## Diagnostic 1 — Trio HealthKit 86,107s (~24h) Glucose Delay",
        "- **Root Cause Found (Read-Only Trio Source Audit):** "
        "In `Model/Helper/GlucoseStored+helper.swift:90-93`, "
        "`glucoseNotYetUploadedToHealth` queries Core Data for the trailing "
        "`oneDayAgo` (`24h`) where `isUploadedToHealth == false`. After "
        "`healthKitStore.save(glucoseSamples)` succeeds in "
        "`Trio/Sources/Services/HealthKit/HealthKitManager.swift:238-260`, "
        "`updateGlucoseAsUploaded` builds "
        "`let ids = glucose.map(\\.id) as NSArray` (`[String]`) and "
        'evaluates `NSPredicate(format: "id IN %@", ids)` against '
        "`GlucoseStored.id: UUID?`. Because `UUID != String` in Core Data, "
        "zero rows match (`PumpEventStored.id` is `String?`, so insulin "
        "marks `isUploadedToHealth = true` properly). Every 5-min CGM cycle "
        "re-uploads the trailing 24h window with identical "
        "`HKMetadataKeySyncIdentifier` (`syncVersion = 1`), causing Apple "
        "Health to replace/update `creationDate` to ~24h after `startDate` "
        "(empirical `min = 4.0s` live writes, `p50 = 86,107s`).",
        "- **Phase 2 Implication:** Trio **does** write live glucose to "
        "HealthKit immediately (`min = 4.0s`), but `creationDate` reflects "
        "the 24h re-save bug; Phase 2 `Aegis Shadow` must key freshness on "
        "`sample.startDate` (not `creationDate` / `HKObjectQuery` anchor "
        "alone) and deduplicate `Dexcom G7` vs `Trio`.",
        "",
    ]

    for label, coh in (
        ("Cohort 1 — Full Closed-Loop Lyumjev", c1),
        ("Cohort 2 — Multi-Year CGM + Apple Watch", c2),
    ):
        lines.append(f"## {label}")
        if coh.get("status") != "OK":
            lines.extend(["- Status: `INSUFFICIENT_DATA`", ""])
            continue
        lines.append(
            f"- **Span:** {coh['span'][0]} to {coh['span'][1]} "
            f"(`{coh['n_cutoffs']:,}` 5-min cutoffs)"
        )
        if "respect_hk_creation_on_cgm" in coh:
            cgm_mode = (
                "creationDate (hk_creation_utc)"
                if coh["respect_hk_creation_on_cgm"]
                else "startDate (event_utc) for CGM; creationDate for Watch"
            )
            lines.append(f"- **Bi-Temporal CGM Availability:** `{cgm_mode}`")
        if "pkpd_params" in coh:
            p = coh["pkpd_params"]
            lines.append(
                "- **Train-Fitted PK/PD:** "
                f"`baseline_basal={p['baseline_basal_u_hr']} U/hr`, "
                f"`ISF={p['isf']} mg/dL/U`, `CSF={p['csf']} mg/dL/g`"
            )
        if "confounding_60m" in coh:
            cf = coh["confounding_60m"]
            lines.append(
                "- **60m Post-Cutoff Closed-Loop Intervention:** "
                f"mean bolus `{cf.get('bolus_60m_mean_u', 'N/A')} U`, "
                f"mean basal `{cf.get('basal_60m_mean_u', 'N/A')} U` "
                f"(n={cf.get('n', 0)})"
            )
        if "insulin_abstention_check" in coh:
            iac = coh["insulin_abstention_check"]
            lines.append(
                "- **Pre-Insulin Abstention Gate Check:** "
                f"`{iac.get('sample_abstained_pct', 'N/A')}%` abstained with "
                "`ABSTAIN_MISSING_REQUIRED_INSULIN` on pre-insulin history."
            )

        lines.extend(["", "### Track A — Short-Horizon Forecasting (mg/dL)"])
        for h, res in coh["track_a"].items():
            lines.append(f"#### Horizon: {h} min")
            if res.get("status") != "OK":
                lines.append("- `INSUFFICIENT_DATA`")
                continue
            lines.extend(
                [
                    "| Model | n_eval | Abstain % | MAE | RMSE | MedAE | Bias "
                    "| P95 AE | PI90 Cov % | PI90 Width | Skill vs Persist |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
                    "| ---: | ---: | --- |",
                ]
            )
            for m_name, m in res["models"].items():
                if m.get("status") == "INSUFFICIENT_DATA":
                    lines.append(
                        f"| {m_name} | 0 | {m['abstention_pct']}% | "
                        "- | - | - | - | - | - | - | INSUFFICIENT_DATA |"
                    )
                    continue
                sk = m.get("paired_skills", {}).get("vs_Persistence", {})
                sk_str = (
                    f"{sk['skill_pct']}% "
                    f"[{sk['ci95_lo_pct']}%, {sk['ci95_hi_pct']}%]"
                    if "skill_pct" in sk
                    else "-"
                )
                lines.append(
                    f"| {m_name} | {m['n_eval']:,} | {m['abstention_pct']}% | "
                    f"{m['mae']} | {m['rmse']} | {m['median_ae']} | "
                    f"{m['bias']} | {m['p95_ae']} | {m['pi90_coverage_pct']}% "
                    f"| {m['pi90_mean_width']} | {sk_str} |"
                )

        # Abstention reason breakdown for 30m LightGBM_Direct
        if 30 in coh["track_a"] and coh["track_a"][30].get("status") == "OK":
            m30 = coh["track_a"][30]["models"].get("LightGBM_Direct", {})
            n_tot = m30.get("n_total", 0)
            n_ev = m30.get("n_eval", 0)
            rc = m30.get("abstention_reasons", {})
            ok_pct = round(100.0 * n_ev / max(n_tot, 1), 2)
            lines.extend(
                [
                    "",
                    f"#### Abstention Breakdown (30m, n_total={n_tot:,})",
                    f"- `OK`: {n_ev:,} ({ok_pct}%)",
                ]
            )
            for rk, rv in sorted(rc.items()):
                pct = round(100.0 * rv / max(n_tot, 1), 2)
                lines.append(f"- `{rk}`: {rv:,} ({pct}%)")

        if "track_b" in coh:
            lines.extend(
                [
                    "",
                    "### Track B — Unexplained Deviation (`actual - est_BGI`)",
                ]
            )
            for h, res in coh["track_b"].items():
                lines.append(f"#### Horizon: {h} min")
                if res.get("status") != "OK":
                    lines.append("- `INSUFFICIENT_DATA`")
                    continue
                lines.extend(
                    [
                        "| Model | n_eval | MAE | RMSE | PI90 Cov % "
                        "| Skill vs Zero (95% CBB CI) |",
                        "| --- | ---: | ---: | ---: | ---: | --- |",
                    ]
                )
                for m_name, m in res["models"].items():
                    if m.get("status") == "INSUFFICIENT_DATA":
                        continue
                    sk = m.get("paired_skills", {}).get(
                        "vs_Persistence_Zero", {}
                    )
                    sk_str = (
                        f"{sk['skill_pct']}% "
                        f"[{sk['ci95_lo_pct']}%, {sk['ci95_hi_pct']}%]"
                        if "skill_pct" in sk
                        else "-"
                    )
                    lines.append(
                        f"| {m_name} | {m['n_eval']:,} | {m['mae']} | "
                        f"{m['rmse']} | {m['pi90_coverage_pct']}% | {sk_str} |"
                    )

        lines.extend(
            [
                "",
                "### Track C — Label Definitions, Episode Risk & Baselines",
                "- `hypo_lt70_60m`: `1` iff `min(BG in (t, t+60m]) < 70 mg/dL` "
                "(>=75% CGM coverage).",
                "- `delayed_hyper_120m`: `1` iff `max(BG in [t+60m, t+120m]) "
                ">= 180 mg/dL` AND `max - bg_now >= 40 mg/dL`.",
                "- `downward_drift_240m`: `1` iff `(BG(t+240m) - bg_now <= "
                "-35 mg/dL)` OR `min(BG in (t, t+240m]) < 70 mg/dL`.",
                "- **Phase 1.0 `0.0m` Lead Fix:** Phase 1.0 clustered episodes "
                "on future lookahead `y == 1` (so the first `y == 1` point "
                "was up to 60m before `BG < 70`, making `ep_st - alarm = 0`). "
                "Below, `Pre-Onset` clusters on actual `bg_now < 70` and "
                "restricts alarms strictly to `bg_now >= 70`.",
                "",
                "| Target | Model | Status | Episodes | Sens | Prec "
                "| AUROC | AUPRC | FP/day | Lead (min) |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: "
                "| ---: | ---: |",
            ]
        )
        for t_name, ev in coh["track_c"].items():
            if t_name == "pre_onset":
                continue
            lines.append(
                f"| `{t_name}` | LightGBM | {ev.get('status')} | "
                f"{ev.get('n_episodes', 0)} | "
                f"{ev.get('event_sensitivity', '-')} | "
                f"{ev.get('event_precision', '-')} | "
                f"{ev.get('auroc', '-')} | {ev.get('auprc', '-')} | "
                f"{ev.get('fp_events_per_day', '-')} | "
                f"{ev.get('median_lead_time_min', '-')} |"
            )
            if "baseline_logistic" in ev:
                bl = ev["baseline_logistic"]
                lines.append(
                    f"| `{t_name}` | SimpleLogistic (BG+Slope) | "
                    f"{bl.get('status')} | {bl.get('n_episodes', 0)} | "
                    f"{bl.get('event_sensitivity', '-')} | "
                    f"{bl.get('event_precision', '-')} | "
                    f"{bl.get('auroc', '-')} | {bl.get('auprc', '-')} | "
                    f"{bl.get('fp_events_per_day', '-')} | "
                    f"{bl.get('median_lead_time_min', '-')} |"
                )

        pre_on = coh["track_c"].get("pre_onset", {})
        if pre_on:
            lines.extend(
                [
                    "",
                    "#### Pre-Onset Hypo Evaluation (`bg_now >= 70` only)",
                    "| Target | Model (Cal Cap) | Thr | Episodes | Sens "
                    "| >=15m Sens | AUROC | AUPRC | FP/day | Lead (min) |",
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: "
                    "| ---: | ---: |",
                ]
            )
            for t_name, pdata in pre_on.items():
                if pdata.get("status") != "OK":
                    lines.append(
                        f"| `{t_name}` | LightGBM | - | "
                        f"{pdata.get('n_episodes', 0)} "
                        "| - | - | - | - | - | - |"
                    )
                    continue
                for op in pdata.get("lightgbm_ops", []):
                    lines.append(
                        f"| `{t_name}` | LightGBM (<={op['cal_fp_cap']} FP/d) "
                        f"| {op.get('threshold', '-')} | {op['n_episodes']} | "
                        f"{op.get('event_sensitivity', '-')} | "
                        f"{op.get('pre_onset_15m_sens', '-')} | "
                        f"{op.get('auroc', '-')} | {op.get('auprc', '-')} | "
                        f"{op.get('fp_events_per_day', '-')} | "
                        f"{op.get('median_lead_time_min', '-')} |"
                    )
                for op in pdata.get("logistic_ops", []):
                    cap = op["cal_fp_cap"]
                    lines.append(
                        f"| `{t_name}` | SimpleLogistic (<={cap} FP/d) "
                        f"| {op.get('threshold', '-')} | {op['n_episodes']} | "
                        f"{op.get('event_sensitivity', '-')} | "
                        f"{op.get('pre_onset_15m_sens', '-')} | "
                        f"{op.get('auroc', '-')} | {op.get('auprc', '-')} | "
                        f"{op.get('fp_events_per_day', '-')} | "
                        f"{op.get('median_lead_time_min', '-')} |"
                    )

        if "ablations_30m_mae" in coh and coh["ablations_30m_mae"]:
            lines.extend(
                ["", "### Feature Group Ablations (30m MAE when dropped)"]
            )
            for k, v in coh["ablations_30m_mae"].items():
                lines.append(f"- `{k}`: `{v}` mg/dL")

        if "ablations_c2" in coh and coh["ablations_c2"]:
            lines.extend(["", "### Cohort 2 Modular Feature-Group Ablations"])
            for h_ab, ab_data in coh["ablations_c2"].items():
                lines.extend(
                    [
                        f"#### Horizon: {h_ab} min "
                        f"(matched n={ab_data['n_eval']:,})",
                        "| Feature Set | #Feats | MAE | Delta vs CGM | "
                        "Skill vs CGM % |",
                        "| --- | ---: | ---: | ---: | ---: |",
                    ]
                )
                for r in ab_data["rows"]:
                    lines.append(
                        f"| `{r['config']}` | {r['n_features']} | "
                        f"{r['mae']} | {r['delta_vs_cgm']:+} | "
                        f"{r['skill_vs_cgm_pct']}% |"
                    )

        if "context_stratified_30m" in coh and coh["context_stratified_30m"]:
            lines.extend(
                [
                    "",
                    "### Context-Stratified 30m (LightGBM vs Persistence)",
                ]
            )
            lines.extend(
                [
                    "| Context Stratum | n | Status | LightGBM MAE "
                    "| Persist MAE | Skill % |",
                    "| --- | ---: | --- | ---: | ---: | ---: |",
                ]
            )
            for st_name, st in coh["context_stratified_30m"].items():
                lines.append(
                    f"| `{st_name}` | {st['n']:,} | {st['status']} | "
                    f"{st['mae']} | {st['base_mae']} | {st['skill_pct']}% |"
                )

        lines.append("")

    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for Phase 1 ingestion and benchmarking."""
    parser = argparse.ArgumentParser(description="Project Aegis Phase 1 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Stream export.xml to Parquet")
    p_ing.add_argument("--input", type=Path, required=True)
    p_ing.add_argument("--output-dir", type=Path, required=True)
    p_ing.add_argument("--manual-csv", type=Path, default=None)

    p_ben = sub.add_parser("benchmark", help="Run dual-cohort ML benchmark")
    p_ben.add_argument("--processed-dir", type=Path, required=True)
    p_ben.add_argument("--models-dir", type=Path, required=True)
    p_ben.add_argument(
        "--report-md",
        type=Path,
        default=Path("data_local/reports/01_BASELINE_PRIVATE.md"),
    )

    p_12 = sub.add_parser("phase12", help="Run Phase 1.2 scientific suite")
    p_12.add_argument("--processed-dir", type=Path, required=True)
    p_12.add_argument("--models-dir", type=Path, required=True)
    p_12.add_argument(
        "--report-md",
        type=Path,
        default=Path("data_local/reports/02_PHASE1_2_BENCHMARK_PRIVATE.md"),
    )
    p_12.add_argument("--fast", action="store_true")

    p_13 = sub.add_parser("phase13", help="Run Phase 1.3 integrity benchmark")
    p_13.add_argument("--processed-dir", type=Path, required=True)
    p_13.add_argument("--models-dir", type=Path, required=True)
    p_13.add_argument(
        "--report-md",
        type=Path,
        default=Path("data_local/reports/03_PHASE1_3_BENCHMARK_PRIVATE.md"),
    )
    p_13.add_argument(
        "--acceptance-md",
        type=Path,
        default=Path("data_local/reports/03_ENGINEERING_ACCEPTANCE_PRIVATE.md"),
    )
    p_13.add_argument("--fast", action="store_true")

    p_frz = sub.add_parser("freeze-models", help="Freeze champion bundles")
    p_frz.add_argument("--processed-dir", type=Path, required=True)
    p_frz.add_argument("--freeze-dir", type=Path, required=True)
    p_frz.add_argument("--epoch-id", type=str, default=None)
    p_frz.add_argument("--embargo-hours", type=float, default=24.0)
    p_frz.add_argument(
        "--research-json",
        type=Path,
        default=None,
        help="Private Phase 1.5 research state sealed into this new epoch",
    )

    p_14 = sub.add_parser(
        "phase14", help="Run Phase 1.4 Chronos-3 Mini foundation benchmark"
    )
    p_14.add_argument("--processed-dir", type=Path, required=True)
    p_14.add_argument("--models-dir", type=Path, required=True)
    p_14.add_argument(
        "--report-md",
        type=Path,
        default=Path(
            "data_local/reports/04_PHASE1_4_FOUNDATION_BENCHMARK_PRIVATE.md"
        ),
    )
    p_14.add_argument(
        "--acceptance-md",
        type=Path,
        default=Path("data_local/reports/04_ENGINEERING_ACCEPTANCE_PRIVATE.md"),
    )
    p_14.add_argument("--max-windows", type=int, default=4000)
    p_14.add_argument(
        "--mode",
        choices=("screening", "finalist"),
        default="screening",
        help=(
            "screening strides the schedule; "
            "finalist scores every holdout cutoff"
        ),
    )

    p_15 = sub.add_parser(
        "phase15-dev",
        help="Phase 1.5B-E development screen. Does not score holdout.",
    )
    p_15.add_argument("--processed-dir", type=Path, required=True)
    p_15.add_argument("--models-dir", type=Path, required=True)
    p_15.add_argument(
        "--report-dir",
        type=Path,
        default=Path("data_local/reports/phase15_dev"),
    )
    p_15.add_argument("--screening-windows", type=int, default=400)
    p_15.add_argument("--iana-zone", type=str, default="America/Los_Angeles")

    p_ho = sub.add_parser(
        "phase15-holdout",
        help=(
            "Phase 1.5A finalist holdout, freeze, and prospective check. "
            "Does not refit on holdout."
        ),
    )
    p_ho.add_argument("--processed-dir", type=Path, required=True)
    p_ho.add_argument("--models-dir", type=Path, required=True)
    p_ho.add_argument(
        "--report-md",
        type=Path,
        default=Path("data_local/reports/05_PHASE15A_HOLDOUT_PRIVATE.md"),
    )
    p_ho.add_argument(
        "--acceptance-md",
        type=Path,
        default=Path(
            "data_local/reports/05_PHASE15A_ACCEPTANCE_PRIVATE.md"
        ),
    )
    p_ho.add_argument(
        "--freeze-dir",
        type=Path,
        default=Path("data_local/freeze"),
    )
    p_ho.add_argument("--epoch-id", type=str, default="phase15_epoch")
    p_ho.add_argument(
        "--prospective-md",
        type=Path,
        default=Path("data_local/reports/05_PHASE15G_PROSPECTIVE_PRIVATE.md"),
    )

    p_fut = sub.add_parser(
        "evaluate-future", help="Evaluate frozen models on post-cutoff export"
    )
    p_fut.add_argument("--freeze-dir", type=Path, required=True)
    p_fut.add_argument("--future-processed-dir", type=Path, required=True)
    p_fut.add_argument(
        "--report-md",
        type=Path,
        default=Path("data_local/reports/03_PROSPECTIVE_EVAL_PRIVATE.md"),
    )

    args = parser.parse_args()
    cfg = load_config()
    if args.cmd == "ingest":
        man = ingest_export(
            args.input, args.output_dir, cfg, manual_csv_path=args.manual_csv
        )
        print(json.dumps(man["tables"]))
    elif args.cmd == "benchmark":
        res = run_benchmark(
            args.processed_dir, args.models_dir, args.report_md, cfg
        )
        print(
            f"Benchmark complete -> {args.report_md} "
            f"(C1={res['cohort1'].get('status')}, "
            f"C2={res['cohort2'].get('status')})"
        )
    elif args.cmd in {"phase12", "phase13"}:
        import subprocess
        import sys

        from ml_research.phase12 import run_phase12

        acc_ev = None
        if args.cmd == "phase13":
            aegis_root = Path(__file__).resolve().parents[1]
            lk_run = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "tests/test_causal_leakage.py",
                    "tests/test_prefix_invariance.py",
                    "-q",
                ],
                cwd=aegis_root,
                capture_output=True,
                text=True,
            )
            acc_ev = {
                "leakage_tests": {
                    "status": "PASS" if lk_run.returncode == 0 else "BLOCKED",
                    "passed": lk_run.returncode == 0,
                    "detail": lk_run.stdout.strip()
                    or lk_run.stderr.strip()
                    or "Leakage & prefix-invariance suite",
                }
            }

        acc_md = getattr(args, "acceptance_md", None)
        res12 = run_phase12(
            args.processed_dir,
            args.models_dir,
            args.report_md,
            cfg,
            run_full_sensitivity=not args.fast,
            acceptance_evidence=acc_ev,
            acceptance_report_md=acc_md,
        )
        print(
            f"{args.cmd} complete -> {args.report_md} "
            f"(Gate1A={res12['gate_1a']}, Decision={res12['final_decision']})"
        )
    elif args.cmd == "freeze-models":
        from ml_research.prospective import freeze_champion_models

        research_state = None
        if args.research_json is not None:
            research_state = json.loads(
                args.research_json.read_text(encoding="utf-8")
            )
        fm = freeze_champion_models(
            args.processed_dir,
            args.freeze_dir,
            cfg,
            embargo_hours=args.embargo_hours,
            epoch_id=args.epoch_id,
            research_state=research_state,
        )
        print(
            f"Frozen {len(fm['models'])} champion bundles -> {args.freeze_dir} "
            f"(epoch={fm['epoch_id']}, earliest_prospective="
            f"{fm['earliest_prospective_cutoff_utc']})"
        )
    elif args.cmd == "phase14":
        import subprocess
        import sys

        from ml_research.foundation.benchmark import (
            run_phase14_foundation_benchmark,
        )

        aegis_root = Path(__file__).resolve().parents[1]
        from ml_research.manifest import current_git_commit

        commit = current_git_commit()
        lk_run = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/test_causal_leakage.py",
                "tests/test_prefix_invariance.py",
                "tests/test_frozen_serialization.py",
                "tests/test_insulin_quality.py",
                "tests/test_cache_integrity.py",
                "tests/test_phase15_python.py",
                "-q",
            ],
            cwd=aegis_root,
            capture_output=True,
            text=True,
        )
        ok_lk = lk_run.returncode == 0
        evidence_detail = (
            f"pytest exit {lk_run.returncode} at commit {commit}. "
            + (lk_run.stdout.strip() or lk_run.stderr.strip())
        )
        acc_ev = {
            "leakage_tests": {
                "status": "PASS" if ok_lk else "BLOCKED",
                "passed": ok_lk,
                "detail": evidence_detail,
                "code_commit": commit,
            },
            "artifact_roundtrip": {
                "status": "PASS" if ok_lk else "BLOCKED",
                "passed": ok_lk,
                "detail": evidence_detail,
                "code_commit": commit,
            },
            "manifest_validation": {
                "status": "PASS" if ok_lk else "BLOCKED",
                "passed": ok_lk,
                "detail": evidence_detail,
                "code_commit": commit,
            },
            "insulin_quality": {
                "status": "PASS" if ok_lk else "BLOCKED",
                "passed": ok_lk,
                "detail": evidence_detail,
                "code_commit": commit,
            },
        }
        res14 = run_phase14_foundation_benchmark(
            args.processed_dir,
            args.models_dir,
            args.report_md,
            acceptance_md=args.acceptance_md,
            config=cfg,
            max_eval_windows=args.max_windows,
            acceptance_evidence=acc_ev,
            evaluation_mode=args.mode,
        )
        print(
            f"Phase 1.4 complete -> {args.report_md} "
            f"(Gate1A={res14['gate_1a']}, Rec={res14['recommendation']})"
        )
    elif args.cmd == "phase15-dev":
        from ml_research.foundation.phase15_run import run_phase15_development

        summary = run_phase15_development(
            args.processed_dir,
            args.models_dir,
            args.report_dir,
            cfg,
            screening_windows=args.screening_windows,
            iana_zone=args.iana_zone,
        )
        finalists = summary.get("finalists", {}).get("modes", {})
        print(
            f"Phase 1.5B-E development screen -> {args.report_dir} "
            f"(finalists={finalists})"
        )
    elif args.cmd == "phase15-holdout":
        from ml_research.foundation.phase15_holdout import (
            run_phase15_holdout_freeze,
        )

        outcome = run_phase15_holdout_freeze(
            args.processed_dir,
            args.models_dir,
            args.report_md,
            args.acceptance_md,
            args.freeze_dir,
            args.epoch_id,
            args.prospective_md,
            cfg,
        )
        print(
            f"Phase 1.5 holdout -> {args.report_md} "
            f"outcome={outcome['outcome']} "
            f"prospective={outcome['prospective_status']}"
        )
    elif args.cmd == "evaluate-future":
        from ml_research.prospective import evaluate_frozen_future_export

        ev = evaluate_frozen_future_export(
            args.freeze_dir,
            args.future_processed_dir,
            args.report_md,
            cfg,
        )
        print(
            f"Future evaluation -> {args.report_md} (status={ev['status']}, "
            f"n_post_freeze={ev['n_post_freeze_cutoffs']})"
        )


if __name__ == "__main__":
    main()
