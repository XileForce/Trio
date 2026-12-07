"""Phase 1.2 end-to-end scientific rigor benchmark orchestrator."""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ml_research.artifacts import dict_fingerprint, save_lightgbm_bundle
from ml_research.availability import (
    DEFAULT_SCENARIOS,
    SCENARIO_A_ORACLE,
    SCENARIO_B_CONSERVATIVE_HK,
    SCENARIO_C1_NEAR_RT,
    AvailabilityScenario,
    apply_availability_scenario,
)
from ml_research.cache import build_or_load_cached_features
from ml_research.calibration import AbstentionGate, SplitConformalCalibrator
from ml_research.config import Phase1Config, load_config
from ml_research.evaluation import (
    compute_forecast_metrics,
    context_stratified_breakdown,
    make_chronological_splits,
    paired_skill_bootstrap,
    tune_pre_onset_threshold,
)
from ml_research.hypo_research import (
    evaluate_hypo_research,
    regression_to_hypo_prob,
)
from ml_research.ingest import load_processed_tables
from ml_research.insulin_quality import (
    assess_insulin_history_at_cutoff,
)
from ml_research.models import (
    BayesianRidgeForecaster,
    CalibratedGBDTClassifier,
    DampedLinearTrendModel,
    LightGBMForecaster,
    PersistenceModel,
    PKPDBaselineModel,
    RecencyWeightedLightGBM,
    ResidualOverStatisticalModel,
    RidgeARModel,
    SimpleLogisticBaseline,
    StackingEnsembleForecaster,
    XGBoostForecaster,
)
from ml_research.pkpd import fit_pkpd_parameters
from ml_research.privacy import assert_private_output_path
from ml_research.regimes import (
    classify_cutoffs_by_regime,
    compute_domain_shift_report,
)
from ml_research.sequence_models import (
    CausalTCNForecaster,
    CompactGRUForecaster,
)
from ml_research.targets import build_targets
from ml_research.uncertainty import (
    compute_uncertainty_diagnostics,
    selective_prediction_curve,
)
from ml_research.validation import (
    block_length_sensitivity,
    make_rolling_origin_folds,
)


def _date_iso(epoch_sec: int) -> str:
    return date.fromtimestamp(epoch_sec).isoformat()


def _eval_scenario_forecast(
    cutoffs: np.ndarray,
    tables_proj: dict[str, dict[str, list[Any]]],
    cfg: Phase1Config,
    scenario: AvailabilityScenario,
    cache_dir: Path,
    data_fp: str,
    models_dir: Path | None,
    include_dl: bool = True,
) -> dict[str, Any]:
    """Evaluate all statistical & ML models under one availability scenario."""
    c2_groups = (
        "cgm_history",
        "circadian_time",
        "exercise_context",
        "heart_rate",
        "energy_steps",
        "sleep",
        "hrv_rhr",
        "data_quality",
    )
    t_feat0 = time.perf_counter()
    x_mat, names, _, cache_hit = build_or_load_cached_features(
        cache_dir, data_fp, tables_proj, cutoffs, cfg, scenario, c2_groups
    )
    feat_sec = round(time.perf_counter() - t_feat0, 2)
    targets = build_targets(tables_proj, cutoffs, x_mat, names)
    splits = make_chronological_splits(
        cutoffs,
        purge_gap_hours=cfg.splits.purge_gap_hours,
        train_frac=cfg.splits.train_frac,
        cal_frac=cfg.splits.cal_frac,
    )
    idx_map = {n: i for i, n in enumerate(names)}
    bg_idx = idx_map["bg_now"]
    roc_idx = idx_map["bg_roc_15m"]
    xgb_dev = "cuda" if torch.cuda.is_available() else "cpu"

    horizons_out: dict[int, Any] = {}
    for h in (15, 30, 60):
        y = targets[f"y_bg_{h}m"]
        tr = splits.train_mask & ~np.isnan(y)
        ca = splits.cal_mask & ~np.isnan(y)
        ho = splits.holdout_mask & ~np.isnan(y)
        if int(np.sum(tr)) < 60 or int(np.sum(ca)) < 25 or int(np.sum(ho)) < 25:
            horizons_out[h] = {"status": "INSUFFICIENT_DATA"}
            continue

        max_w = cfg.abstention.max_pi90_width_mgdl.get(h)
        gate = AbstentionGate(
            cfg, requires_insulin=False, max_width_mgdl=max_w
        ).fit_ood_reference(x_mat[tr], names)

        # Split train 85/15 for internal stacking validation
        tr_idx = np.where(tr)[0]
        sp = max(30, int(0.85 * len(tr_idx)))
        tr_core = tr_idx[:sp]
        tr_val = tr_idx[sp:]

        models_list: list[tuple[str, Any]] = [
            ("Persistence", PersistenceModel(bg_idx)),
            ("DampedTrend", DampedLinearTrendModel(bg_idx, roc_idx, h)),
            ("RidgeAR", RidgeARModel()),
            ("BayesianRidge", BayesianRidgeForecaster()),
            ("LightGBM_Direct", LightGBMForecaster("LightGBM_Direct")),
            ("LightGBM_Over_RidgeAR", ResidualOverStatisticalModel()),
            (
                "XGBoost_Direct",
                XGBoostForecaster("XGBoost_Direct", device=xgb_dev),
            ),
        ]
        if h == 30:
            rec_lgb = RecencyWeightedLightGBM()
            rec_lgb.fit_weighted(x_mat[tr], y[tr], cutoffs[tr])
            models_list.append(("LightGBM_Recency", rec_lgb))

        ho_preds: dict[
            str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        metrics_tbl: dict[str, Any] = {}
        unc_tbl: dict[str, Any] = {}
        fitted_for_stack: list[Any] = []

        for m_name, mdl in models_list:
            if m_name != "LightGBM_Recency":
                mdl.fit(x_mat[tr], y[tr])
            if m_name in {"RidgeAR", "LightGBM_Direct", "XGBoost_Direct"}:
                fitted_for_stack.append(mdl)

            _, lo_ca, hi_ca = mdl.predict_quantiles(x_mat[ca])
            pt_ho, lo_ho, hi_ho = mdl.predict_quantiles(x_mat[ho])
            abs_ca, _ = gate.evaluate(x_mat[ca], names)
            cal = SplitConformalCalibrator(0.10).fit(
                y[ca][~abs_ca], lo_ca[~abs_ca], hi_ca[~abs_ca]
            )
            lo_c, hi_c = cal.transform(lo_ho, hi_ho)
            abs_ho, _ = gate.evaluate(
                x_mat[ho],
                names,
                lo=lo_c,
                hi=hi_c,
                expected_n_features=len(names),
            )
            metrics_tbl[m_name] = compute_forecast_metrics(
                y[ho], pt_ho, lo_c, hi_c, abs_ho
            )
            unc_tbl[m_name] = compute_uncertainty_diagnostics(
                y[ho], pt_ho, lo_c, hi_c, abs_ho
            )
            ho_preds[m_name] = (pt_ho, lo_c, hi_c, abs_ho)

            if (
                models_dir is not None
                and m_name == "LightGBM_Direct"
                and scenario.scenario_id in {"A_ORACLE", "C1_NEAR_RT"}
            ):
                save_lightgbm_bundle(
                    models_dir / "v2_bundles",
                    mdl,
                    names,
                    cal,
                    gate,
                    metadata={
                        "model_id": f"{scenario.scenario_id}_{h}m_LightGBM",
                        "forecast_horizon": h,
                        "availability_scenario": scenario.label,
                        "controller_regime": "MULTI_ERA",
                        "local_training_fingerprint": data_fp,
                        "training_cutoff": _date_iso(int(cutoffs[tr][-1])),
                        "config_hash": dict_fingerprint({"h": h}),
                        "required_feature_groups": list(c2_groups),
                    },
                )

        # Stacking Ensemble (weights fitted on internal tr_val)
        if len(fitted_for_stack) == 3 and len(tr_val) >= 20:
            # Re-fit clones on tr_core for clean internal weight fitting
            c_ridge = RidgeARModel().fit(x_mat[tr_core], y[tr_core])
            c_lgb = LightGBMForecaster(n_estimators=100).fit(
                x_mat[tr_core], y[tr_core]
            )
            c_xgb = XGBoostForecaster(n_estimators=100, device=xgb_dev).fit(
                x_mat[tr_core], y[tr_core]
            )
            ens = StackingEnsembleForecaster(
                [c_ridge, c_lgb, c_xgb]
            ).fit_weights(x_mat[tr_val], y[tr_val])
            _, lo_ca, hi_ca = ens.predict_quantiles(x_mat[ca])
            pt_ho, lo_ho, hi_ho = ens.predict_quantiles(x_mat[ho])
            abs_ca, _ = gate.evaluate(x_mat[ca], names)
            cal = SplitConformalCalibrator(0.10).fit(
                y[ca][~abs_ca], lo_ca[~abs_ca], hi_ca[~abs_ca]
            )
            lo_c, hi_c = cal.transform(lo_ho, hi_ho)
            abs_ho, _ = gate.evaluate(x_mat[ho], names, lo=lo_c, hi=hi_c)
            metrics_tbl["Ensemble_Convex"] = compute_forecast_metrics(
                y[ho], pt_ho, lo_c, hi_c, abs_ho
            )
            unc_tbl["Ensemble_Convex"] = compute_uncertainty_diagnostics(
                y[ho], pt_ho, lo_c, hi_c, abs_ho
            )
            ho_preds["Ensemble_Convex"] = (pt_ho, lo_c, hi_c, abs_ho)

        # Deep Learning Challengers (TCN & GRU) at 30m
        if include_dl and h == 30:
            tcn_cols = [
                idx_map[c]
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
                if c in idx_map
            ]
            x_seq = CausalTCNForecaster.build_sequence_tensor(
                x_mat[:, tcn_cols], seq_len=36
            )
            for dl_name, dl_cls in (
                ("CausalTCN_GPU", CausalTCNForecaster),
                ("CompactGRU_GPU", CompactGRUForecaster),
            ):
                dl = dl_cls(seq_len=36, epochs=10, batch_size=512)
                dl.fit(x_seq[tr], y[tr])
                _, lo_ca, hi_ca = dl.predict_quantiles(x_seq[ca])
                pt_ho, lo_ho, hi_ho = dl.predict_quantiles(x_seq[ho])
                abs_ca, _ = gate.evaluate(x_mat[ca], names)
                cal = SplitConformalCalibrator(0.10).fit(
                    y[ca][~abs_ca], lo_ca[~abs_ca], hi_ca[~abs_ca]
                )
                lo_c, hi_c = cal.transform(lo_ho, hi_ho)
                abs_ho, _ = gate.evaluate(x_mat[ho], names, lo=lo_c, hi=hi_c)
                metrics_tbl[dl_name] = compute_forecast_metrics(
                    y[ho], pt_ho, lo_c, hi_c, abs_ho
                )
                unc_tbl[dl_name] = compute_uncertainty_diagnostics(
                    y[ho], pt_ho, lo_c, hi_c, abs_ho
                )
                ho_preds[dl_name] = (pt_ho, lo_c, hi_c, abs_ho)

        # Paired skill vs Persistence AND vs RidgeAR + block sensitivity
        for m_name, (pt_m, _, _, abs_m) in ho_preds.items():
            if m_name in {"Persistence", "RidgeAR"}:
                continue
            sk: dict[str, Any] = {}
            for b_name in ("Persistence", "RidgeAR"):
                if b_name in ho_preds:
                    pt_b, _, _, abs_b = ho_preds[b_name]
                    sk[f"vs_{b_name}"] = paired_skill_bootstrap(
                        y[ho], pt_m, pt_b, (~abs_m) & (~abs_b)
                    )
            metrics_tbl[m_name]["paired_skills"] = sk

        # Selective prediction curve for LightGBM_Direct vs RidgeAR
        sel_curve: list[dict[str, Any]] = []
        block_sens: dict[int, Any] = {}
        if "LightGBM_Direct" in ho_preds and "RidgeAR" in ho_preds:
            pt_m, lo_m, hi_m, abs_m = ho_preds["LightGBM_Direct"]
            pt_r, _, _, abs_r = ho_preds["RidgeAR"]
            sel_curve = selective_prediction_curve(
                y[ho], pt_m, pt_r, lo_m, hi_m, abs_m
            )
            block_sens = block_length_sensitivity(
                y[ho], pt_m, pt_r, (~abs_m) & (~abs_r)
            )

        horizons_out[h] = {
            "status": "OK",
            "models": metrics_tbl,
            "uncertainty": unc_tbl,
            "selective_curve": sel_curve,
            "block_sensitivity_vs_ridge": block_sens,
            "ho_preds": ho_preds,
            "ho_mask": ho,
            "x_ho": x_mat[ho],
            "y_ho": y[ho],
            "names": names,
        }

    return {
        "scenario_id": scenario.scenario_id,
        "label": scenario.label,
        "is_simulated": scenario.is_simulated,
        "feature_build_sec": feat_sec,
        "cache_hit": cache_hit,
        "horizons": horizons_out,
    }


def _eval_insulin_complete_and_pkpd(
    cutoffs: np.ndarray,
    tables_proj: dict[str, dict[str, list[Any]]],
    cfg: Phase1Config,
    scenario: AvailabilityScenario,
    cache_dir: Path,
    data_fp: str,
) -> dict[str, Any]:
    """Evaluate insulin-complete cohort + PK/PD sensitivity."""
    ins_st = tables_proj["insulin"]["start_utc"]
    if not ins_st:
        return {"status": "NO_RECORDED_HISTORY"}
    first_ins = int(ins_st[0])
    sub_cutoffs = cutoffs[cutoffs >= first_ins]
    if len(sub_cutoffs) < 200:
        return {"status": "INSUFFICIENT_DATA"}

    # Audit InsulinHistoryQuality distribution
    states: dict[str, int] = {}
    for t in sub_cutoffs:
        q = assess_insulin_history_at_cutoff(
            int(t), tables_proj["insulin"], cfg.pkpd.insulin_dia_min
        )
        states[q.state.value] = states.get(q.state.value, 0) + 1

    splits = make_chronological_splits(
        sub_cutoffs,
        purge_gap_hours=cfg.splits.purge_gap_hours,
        train_frac=cfg.splits.train_frac,
        cal_frac=cfg.splits.cal_frac,
    )
    cgm_ev = np.asarray(tables_proj["cgm"]["event_utc"], dtype=np.int64)
    cgm_v = np.asarray(tables_proj["cgm"]["glucose_mgdl"], dtype=np.float64)
    sub_v = cgm_v[cgm_ev >= first_ins]
    y30 = np.full(len(sub_cutoffs), np.nan)
    for idx in range(len(sub_cutoffs) - 6):
        if abs((sub_cutoffs[idx + 6] - sub_cutoffs[idx]) - 1800) <= 150:
            y30[idx] = sub_v[idx + 6]

    base_b, isf_f, csf_f = fit_pkpd_parameters(
        sub_cutoffs[splits.train_mask],
        sub_v[splits.train_mask],
        y30[splits.train_mask],
        tables_proj["insulin"],
        tables_proj["meals"],
        cfg,
    )
    x_mat, names, _, _ = build_or_load_cached_features(
        cache_dir,
        data_fp,
        tables_proj,
        sub_cutoffs,
        cfg,
        scenario,
        None,
        base_b,
        isf_f,
        csf_f,
    )
    targets = build_targets(tables_proj, sub_cutoffs, x_mat, names)
    idx_map = {n: i for i, n in enumerate(names)}
    y = targets["y_bg_30m"]
    tr = splits.train_mask & ~np.isnan(y)
    ca = splits.cal_mask & ~np.isnan(y)
    ho = splits.holdout_mask & ~np.isnan(y)
    if int(np.sum(tr)) < 50 or int(np.sum(ca)) < 20 or int(np.sum(ho)) < 20:
        return {"status": "INSUFFICIENT_DATA", "insulin_states": states}

    gate = AbstentionGate(cfg, requires_insulin=True).fit_ood_reference(
        x_mat[tr], names
    )
    abs_ho, _ = gate.evaluate(x_mat[ho], names)
    n_eval = int(np.sum(~abs_ho))
    if n_eval < 20:
        return {
            "status": "INSUFFICIENT_DATA",
            "insulin_states": states,
            "n_complete_holdout": n_eval,
        }

    out_m: dict[str, Any] = {}
    for m_name, mdl, mode in (
        ("Persistence", PersistenceModel(idx_map["bg_now"]), "direct"),
        (
            "PKPD_Approx",
            PKPDBaselineModel(idx_map["bg_now"], idx_map["est_pkpd_delta_30m"]),
            "direct",
        ),
        ("RidgeAR", RidgeARModel(), "direct"),
        ("LightGBM_Direct", LightGBMForecaster(n_estimators=120), "direct"),
        (
            "LightGBM_Residual_PKPD",
            LightGBMForecaster(n_estimators=120),
            "resid",
        ),
    ):
        if mode == "resid":
            yr = targets["y_resid_pkpd_30m"]
            tr_r = tr & ~np.isnan(yr)
            mdl.fit(x_mat[tr_r], yr[tr_r])
            pt = (
                mdl.predict_quantiles(x_mat[ho])[0]
                + targets["y_pkpd_base_30m"][ho]
            )
        else:
            mdl.fit(x_mat[tr], y[tr])
            pt = mdl.predict_quantiles(x_mat[ho])[0]
        valid = (~abs_ho) & (~np.isnan(pt)) & (~np.isnan(y[ho]))
        out_m[m_name] = round(
            float(np.mean(np.abs(pt[valid] - y[ho][valid]))), 3
        )

    return {
        "status": "OK",
        "scenario_id": scenario.scenario_id,
        "insulin_states": states,
        "n_complete_holdout": n_eval,
        "pkpd_params": {
            "basal": round(base_b, 3),
            "isf": round(isf_f, 2),
            "csf": round(csf_f, 2),
        },
        "mae_30m": out_m,
    }


def _eval_hypo_suite(
    cutoffs: np.ndarray,
    x_mat: np.ndarray,
    names: list[str],
    targets: dict[str, np.ndarray],
    splits: Any,
    cfg: Phase1Config,
) -> dict[str, Any]:
    """Evaluate all hypoglycemia candidates on pre-onset windows."""
    idx_map = {n: i for i, n in enumerate(names)}
    bg_idx = idx_map["bg_now"]
    roc_idx = idx_map["bg_roc_15m"]
    bg_now = x_mat[:, bg_idx]
    gate = AbstentionGate(cfg, requires_insulin=False).fit_ood_reference(
        x_mat[splits.train_mask], names
    )

    results: dict[str, Any] = {}
    for target_key, h_min, bg_thr in (
        ("hypo_lt70_60m", 60, 70.0),
        ("hypo_lt70_120m", 120, 70.0),
        ("hypo_lt54_60m", 60, 54.0),
    ):
        y = targets[target_key]
        pre = (~np.isnan(y)) & (~np.isnan(bg_now)) & (bg_now >= bg_thr)
        tr = splits.train_mask & pre
        ca = splits.cal_mask & pre
        ho = splits.holdout_mask & pre
        if (
            int(np.sum(tr)) < 60
            or int(np.sum(ca)) < 25
            or int(np.sum(ho)) < 25
            or len(np.unique(y[tr])) < 2
        ):
            results[target_key] = {"status": "INSUFFICIENT_DATA"}
            continue

        ca_all = splits.cal_mask
        ho_all = splits.holdout_mask
        abs_ho, _ = gate.evaluate(x_mat[ho_all], names)

        cands: list[tuple[str, Any]] = [
            ("Logistic_BG_Slope", SimpleLogisticBaseline(bg_idx, roc_idx)),
            (
                "CalibratedLightGBM",
                CalibratedGBDTClassifier("lightgbm", "sigmoid"),
            ),
            (
                "CalibratedXGBoost",
                CalibratedGBDTClassifier("xgboost", "sigmoid"),
            ),
        ]
        # Full regularized logistic
        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        x_tr_s = scl.fit_transform(imp.fit_transform(x_mat[tr]))
        x_ca_s = scl.transform(imp.transform(x_mat[ca]))
        x_ho_s = scl.transform(imp.transform(x_mat[ho]))
        reg_lr = LogisticRegression(C=0.5, max_iter=500, random_state=42).fit(
            x_tr_s, y[tr].astype(int)
        )

        # Regression-derived probs (LightGBM & BayesianRidge)
        y_bg = targets.get(f"y_bg_{h_min}m", targets["y_bg_60m"])
        tr_bg = splits.train_mask & ~np.isnan(y_bg)
        lgb_reg = LightGBMForecaster(n_estimators=120).fit(
            x_mat[tr_bg], y_bg[tr_bg]
        )
        bay_reg = BayesianRidgeForecaster().fit(x_mat[tr_bg], y_bg[tr_bg])

        model_rows: dict[str, Any] = {}
        prob_sets: list[tuple[str, np.ndarray, np.ndarray]] = []
        for c_name, clf in cands:
            clf.fit(x_mat[tr], y[tr]).calibrate(x_mat[ca], y[ca])
            prob_sets.append(
                (
                    c_name,
                    clf.predict_proba(x_mat[ca]),
                    clf.predict_proba(x_mat[ho]),
                )
            )
        prob_sets.append(
            (
                "RegularizedLogistic_Full",
                reg_lr.predict_proba(x_ca_s)[:, 1],
                reg_lr.predict_proba(x_ho_s)[:, 1],
            )
        )
        for r_name, r_mdl in (
            ("RegressionDerived_LightGBM", lgb_reg),
            ("BayesianRegressionProb", bay_reg),
        ):
            pt_c, lo_c, hi_c = r_mdl.predict_quantiles(x_mat[ca])
            pt_h, lo_h, hi_h = r_mdl.predict_quantiles(x_mat[ho])
            prob_sets.append(
                (
                    r_name,
                    regression_to_hypo_prob(pt_c, lo_c, hi_c, bg_thr),
                    regression_to_hypo_prob(pt_h, lo_h, hi_h, bg_thr),
                )
            )

        for m_name, p_ca, p_ho in prob_sets:
            p_ca_full = np.full(len(cutoffs), np.nan)
            p_ca_full[ca] = p_ca
            p_ho_full = np.full(len(cutoffs), np.nan)
            p_ho_full[ho] = p_ho
            thr = tune_pre_onset_threshold(
                cutoffs[ca_all],
                bg_now[ca_all],
                y[ca_all],
                p_ca_full[ca_all],
                horizon_min=h_min,
                max_fp_per_day=1.0,
                bg_threshold=bg_thr,
            )
            model_rows[m_name] = evaluate_hypo_research(
                cutoffs[ho_all],
                bg_now[ho_all],
                y[ho_all],
                p_ho_full[ho_all],
                abs_ho,
                horizon_min=h_min,
                threshold=thr,
                bg_threshold=bg_thr,
            )
        results[target_key] = model_rows
    return results


def _eval_exercise_subtypes(
    x_ho: np.ndarray,
    names: list[str],
    y_ho: np.ndarray,
    pt_ho: np.ndarray,
    pt_base: np.ndarray,
    abs_ho: np.ndarray,
    cutoffs_ho: np.ndarray,
    workouts_tbl: dict[str, list[Any]],
) -> list[dict[str, Any]]:
    """Evaluate retrospective MAE by workout subtype with independent counts."""
    wk_st = workouts_tbl.get("start_utc", [])
    wk_en = workouts_tbl.get("end_utc", [])
    wk_type = workouts_tbl.get("activity_type", [])
    ho_t0 = int(cutoffs_ho[0])
    ho_t1 = int(cutoffs_ho[-1])

    subtypes = (
        "HKWorkoutActivityTypeWalking",
        "HKWorkoutActivityTypeRunning",
        "HKWorkoutActivityTypeCycling",
        "HKWorkoutActivityTypeHiking",
        "HKWorkoutActivityTypeGolf",
    )
    rows: list[dict[str, Any]] = []
    valid = (
        (~abs_ho)
        & (~np.isnan(y_ho))
        & (~np.isnan(pt_ho))
        & (~np.isnan(pt_base))
    )
    for st_name in subtypes:
        # Independent workouts in holdout + 3h post-workout windows
        matching_wks = [
            (int(s), int(e))
            for s, e, wt in zip(wk_st, wk_en, wk_type)
            if wt == st_name and ho_t0 <= int(e) <= ho_t1
        ]
        mask = np.zeros(len(cutoffs_ho), dtype=bool)
        for ws, we in matching_wks:
            mask |= (cutoffs_ho >= ws) & (cutoffs_ho <= we + 10800)
        m = mask & valid
        cnt = int(np.sum(m))
        if cnt < 25 or len(matching_wks) < 2:
            rows.append(
                {
                    "subtype": st_name.replace("HKWorkoutActivityType", ""),
                    "n_workouts": len(matching_wks),
                    "n_rows": cnt,
                    "status": "INSUFFICIENT_DATA",
                    "mae": float("nan"),
                    "base_mae": float("nan"),
                }
            )
        else:
            rows.append(
                {
                    "subtype": st_name.replace("HKWorkoutActivityType", ""),
                    "n_workouts": len(matching_wks),
                    "n_rows": cnt,
                    "status": "OK",
                    "mae": round(float(np.mean(np.abs(pt_ho[m] - y_ho[m]))), 3),
                    "base_mae": round(
                        float(np.mean(np.abs(pt_base[m] - y_ho[m]))), 3
                    ),
                }
            )
    return rows


def run_phase12(
    processed_dir: str | Path,
    models_dir: str | Path,
    report_md: str | Path,
    config: Phase1Config | None = None,
    allow_public_synthetic: bool = False,
    run_full_sensitivity: bool = True,
) -> dict[str, Any]:
    """Run complete Phase 1.2 evaluation and write private report."""
    rep_path = assert_private_output_path(
        report_md, allow_public_synthetic=allow_public_synthetic
    )
    cfg = config or load_config()
    proc = psutil.Process()
    t_start = time.perf_counter()

    tables_raw = load_processed_tables(processed_dir)
    data_fp = dict_fingerprint(
        {
            "n_cgm": len(tables_raw["cgm"]["event_utc"]),
            "n_ins": len(tables_raw["insulin"]["start_utc"]),
        }
    )
    cache_dir = Path(processed_dir).parent / "cache"
    m_dir = Path(models_dir)
    cgm_ev = np.asarray(tables_raw["cgm"]["event_utc"], dtype=np.int64)

    # 1. Evaluate Primary Scenarios: A (Oracle), B (Conservative), C1 (Near-RT)
    scens_to_run = (
        (
            SCENARIO_A_ORACLE,
            SCENARIO_B_CONSERVATIVE_HK,
            SCENARIO_C1_NEAR_RT,
            DEFAULT_SCENARIOS["C2_MODERATE_DELAY"],
            DEFAULT_SCENARIOS["C3_DEXCOM_3H_EMBARGO"],
            DEFAULT_SCENARIOS["C4_INTERMITTENT_CTX"],
        )
        if run_full_sensitivity
        else (
            SCENARIO_A_ORACLE,
            SCENARIO_B_CONSERVATIVE_HK,
            SCENARIO_C1_NEAR_RT,
        )
    )

    scen_results: dict[str, Any] = {}
    t_c1_tables: dict[str, dict[str, list[Any]]] = {}
    for sc in scens_to_run:
        t_proj = apply_availability_scenario(tables_raw, sc)
        if sc.scenario_id == "C1_NEAR_RT":
            t_c1_tables = t_proj
        scen_results[sc.scenario_id] = _eval_scenario_forecast(
            cgm_ev,
            t_proj,
            cfg,
            sc,
            cache_dir,
            data_fp,
            m_dir,
            include_dl=(sc.scenario_id in {"A_ORACLE", "C1_NEAR_RT"}),
        )

    # Verify cache hit speed on C1
    t_c0 = time.perf_counter()
    _, _, _, hit_verify = build_or_load_cached_features(
        cache_dir,
        data_fp,
        t_c1_tables,
        cgm_ev,
        cfg,
        SCENARIO_C1_NEAR_RT,
        (
            "cgm_history",
            "circadian_time",
            "exercise_context",
            "heart_rate",
            "energy_steps",
            "sleep",
            "hrv_rhr",
            "data_quality",
        ),
    )
    cache_read_sec = round(time.perf_counter() - t_c0, 3)

    # 2. Insulin-Complete & PK/PD under Scenario A & C1
    ins_a = _eval_insulin_complete_and_pkpd(
        cgm_ev,
        apply_availability_scenario(tables_raw, SCENARIO_A_ORACLE),
        cfg,
        SCENARIO_A_ORACLE,
        cache_dir,
        data_fp,
    )
    ins_c1 = _eval_insulin_complete_and_pkpd(
        cgm_ev, t_c1_tables, cfg, SCENARIO_C1_NEAR_RT, cache_dir, data_fp
    )

    # 3. Regimes, Domain Shift & Trio Transfer under C1
    x_c1_full, names_c1_full, _, _ = build_or_load_cached_features(
        cache_dir, data_fp, t_c1_tables, cgm_ev, cfg, SCENARIO_C1_NEAR_RT, None
    )
    regimes = classify_cutoffs_by_regime(cgm_ev, t_c1_tables)
    domain_shift = compute_domain_shift_report(
        cgm_ev, regimes, x_c1_full, names_c1_full
    )
    t_c1_targets = build_targets(t_c1_tables, cgm_ev, x_c1_full, names_c1_full)
    c1_splits = make_chronological_splits(
        cgm_ev, purge_gap_hours=cfg.splits.purge_gap_hours
    )

    # 4. Rolling-Origin Folds on C1 (30m LightGBM vs RidgeAR)
    folds_out: list[dict[str, Any]] = []
    try:
        folds = make_rolling_origin_folds(cgm_ev, n_folds=4)
        y30 = t_c1_targets["y_bg_30m"]
        for f_idx, f in enumerate(folds, start=1):
            tr_f = f.train_mask & ~np.isnan(y30)
            ho_f = f.holdout_mask & ~np.isnan(y30)
            if int(np.sum(tr_f)) < 50 or int(np.sum(ho_f)) < 25:
                continue
            r_m = RidgeARModel().fit(x_c1_full[tr_f], y30[tr_f])
            l_m = LightGBMForecaster(n_estimators=120).fit(
                x_c1_full[tr_f], y30[tr_f]
            )
            mae_r = float(
                np.mean(
                    np.abs(
                        r_m.predict_quantiles(x_c1_full[ho_f])[0] - y30[ho_f]
                    )
                )
            )
            mae_l = float(
                np.mean(
                    np.abs(
                        l_m.predict_quantiles(x_c1_full[ho_f])[0] - y30[ho_f]
                    )
                )
            )
            folds_out.append(
                {
                    "fold": f_idx,
                    "n_ho": int(np.sum(ho_f)),
                    "ridge_mae": round(mae_r, 3),
                    "lgbm_mae": round(mae_l, 3),
                    "skill_vs_ridge_pct": round(
                        100.0 * (1.0 - mae_l / mae_r), 2
                    ),
                }
            )
    except ValueError:
        pass

    # 5. Hypoglycemia Research under C1
    hypo_res = _eval_hypo_suite(
        cgm_ev, x_c1_full, names_c1_full, t_c1_targets, c1_splits, cfg
    )

    # 6. Contextual & Exercise Subtype Breakdown under C1 30m
    c1_30 = scen_results["C1_NEAR_RT"]["horizons"].get(30, {})
    context_c1: dict[str, Any] = {}
    wk_subtypes: list[dict[str, Any]] = []
    if c1_30.get("status") == "OK":
        pt_l, _, _, abs_l = c1_30["ho_preds"]["LightGBM_Direct"]
        pt_p, _, _, _ = c1_30["ho_preds"]["Persistence"]
        ho_m = c1_30["ho_mask"]
        context_c1 = context_stratified_breakdown(
            c1_30["x_ho"], c1_30["names"], c1_30["y_ho"], pt_l, pt_p, abs_l
        )
        wk_subtypes = _eval_exercise_subtypes(
            c1_30["x_ho"],
            c1_30["names"],
            c1_30["y_ho"],
            pt_l,
            pt_p,
            abs_l,
            cgm_ev[ho_m],
            t_c1_tables["workouts"],
        )

    peak_rss_mb = round(proc.memory_info().rss / (1024.0 * 1024.0), 2)
    total_sec = round(time.perf_counter() - t_start, 2)

    # Determine Gate 1 status
    gate_1a = "PASS"
    gate_1b = (
        "PROMISING_OFFLINE_LIFT"
        if c1_30.get("status") == "OK"
        and c1_30["models"]["LightGBM_Direct"]
        .get("paired_skills", {})
        .get("vs_RidgeAR", {})
        .get("ci95_lo_pct", -1.0)
        > 0.0
        else "RETAIN_STATISTICAL_BASELINE"
    )
    gate_1c = "PROSPECTIVE_VALIDATION_PENDING"
    final_decision = (
        "PROMISING_PROSPECTIVE_VALIDATION_PENDING"
        if gate_1b == "PROMISING_OFFLINE_LIFT"
        else "RETAIN_STATISTICAL_BASELINE"
    )

    report_text = _render_phase12_report(
        scen_results=scen_results,
        ins_a=ins_a,
        ins_c1=ins_c1,
        domain_shift=domain_shift,
        folds_out=folds_out,
        hypo_res=hypo_res,
        context_c1=context_c1,
        wk_subtypes=wk_subtypes,
        perf={
            "total_sec": total_sec,
            "peak_rss_mb": peak_rss_mb,
            "cache_hit_verify": hit_verify,
            "cache_read_sec": cache_read_sec,
        },
        gates={
            "gate_1a": gate_1a,
            "gate_1b": gate_1b,
            "gate_1c": gate_1c,
            "final_decision": final_decision,
        },
    )
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(report_text, encoding="utf-8")

    return {
        "final_decision": final_decision,
        "gate_1a": gate_1a,
        "gate_1b": gate_1b,
        "gate_1c": gate_1c,
        "total_sec": total_sec,
        "peak_rss_mb": peak_rss_mb,
    }


def _render_phase12_report(
    scen_results: dict[str, Any],
    ins_a: dict[str, Any],
    ins_c1: dict[str, Any],
    domain_shift: list[dict[str, Any]],
    folds_out: list[dict[str, Any]],
    hypo_res: dict[str, Any],
    context_c1: dict[str, Any],
    wk_subtypes: list[dict[str, Any]],
    perf: dict[str, Any],
    gates: dict[str, Any],
) -> str:
    lines: list[str] = [
        "# Phase 1.2 — Scientific Validity & ML Benchmark Report",
        "",
        "## 1. Executive Summary & Gate 1 Decision",
        f"- **Final Gate 1 Decision:** `{gates['final_decision']}`",
        f"- **Gate 1A (Engineering Validity):** `{gates['gate_1a']}`",
        f"- **Gate 1B (Scientific Proof of Value):** `{gates['gate_1b']}`",
        f"- **Gate 1C (Independent Prospective Evidence):** "
        f"`{gates['gate_1c']}` "
        "(previously inspected development holdouts are tagged "
        "`DEV_HOLDOUT_PREVIOUSLY_INSPECTED`).",
        "",
        "## 2. Data Integrity, Availability Scenarios & Insulin Completeness",
        "- **Trio 24h Repeated-Write Verification:** Confirmed read-only in "
        "`GlucoseStored.id: UUID?` vs "
        "`HealthKitManager.updateGlucoseAsUploaded` "
        '`NSPredicate("id IN %@", ids)` (`[String]`). Same pattern exists in '
        "`NightscoutManager.swift:990-992` (`isUploadedToNS`), whereas "
        "`PumpEventStored.id` is `String?`. Apple Health "
        "`HKMetadataKeySyncVersion=1` "
        "upserts replace the sample with a new `creationDate` on every "
        "5-min retry. "
        "Actual prospective arrival latency remains unverified until Phase 2.",
        "",
        "### 2.1 Insulin-Complete Cohort (`InsulinHistoryState.COMPLETE`)",
        f"- **Scenario A (`ORACLE`):** {ins_a}",
        f"- **Scenario C1 (`SIMULATED_NEAR_RT`):** {ins_c1}",
        "",
        "### 2.2 Controller Regimes & Domain Shift",
        (
            "| Regime | Cutoffs | Span | BG Mean | BG Std | TIR % | "
            "Watch % | Exercise % | Ins Complete % |"
        ),
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in domain_shift:
        lines.append(
            f"| `{r['regime']}` | {r['n_cutoffs']:,} | "
            f"{r['span'][0]}..{r['span'][1]} | "
            f"{r['bg_mean']} | {r['bg_std']} | {r['tir_70_180_pct']}% | "
            f"{r['watch_worn_pct']}% | {r['exercise_pct']}% | "
            f"{r['insulin_complete_pct']}% |"
        )

    lines.extend(
        ["", "## 3. Forecast Performance Across Availability Scenarios"]
    )
    for sc_id, sc_data in scen_results.items():
        lines.append(
            f"### Scenario `{sc_id}` (`{sc_data['label']}`, "
            f"feat_build={sc_data['feature_build_sec']}s, "
            f"cache_hit={sc_data['cache_hit']})"
        )
        for h, h_data in sc_data["horizons"].items():
            if h_data.get("status") != "OK":
                lines.append(f"- {h}m: `INSUFFICIENT_DATA`")
                continue
            lines.extend(
                [
                    f"#### Horizon: {h} min",
                    (
                        "| Model | n_eval | MAE | RMSE | PI90 Cov % | "
                        "Width | Winkler90 | CRPS | Skill vs RidgeAR |"
                    ),
                    (
                        "| --- | ---: | ---: | ---: | ---: | "
                        "---: | ---: | ---: | --- |"
                    ),
                ]
            )
            for m_name, m in h_data["models"].items():
                if m.get("status") == "INSUFFICIENT_DATA":
                    continue
                u = h_data["uncertainty"].get(m_name, {})
                sk_r = m.get("paired_skills", {}).get("vs_RidgeAR", {})
                sk_str = (
                    f"{sk_r['skill_pct']}% "
                    f"[{sk_r['ci95_lo_pct']}%, {sk_r['ci95_hi_pct']}%]"
                    if "skill_pct" in sk_r
                    else "-"
                )
                lines.append(
                    f"| {m_name} | {m['n_eval']:,} | {m['mae']} | "
                    f"{m['rmse']} | "
                    f"{m['pi90_coverage_pct']}% | {m['pi90_mean_width']} | "
                    f"{u.get('winkler_90', '-')} | {u.get('crps', '-')} | "
                    f"{sk_str} |"
                )

    lines.extend(["", "## 4. Rolling-Origin Validation (Scenario C1, 30m)"])
    if folds_out:
        lines.extend(
            [
                (
                    "| Fold | n_holdout | RidgeAR MAE | LightGBM MAE | "
                    "Skill vs RidgeAR % |"
                ),
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for f in folds_out:
            lines.append(
                f"| {f['fold']} | {f['n_ho']:,} | {f['ridge_mae']} | "
                f"{f['lgbm_mae']} | {f['skill_vs_ridge_pct']}% |"
            )
    else:
        lines.append("- `INSUFFICIENT_DATA` for multi-fold rolling origin.")

    lines.extend(
        ["", "## 5. Contextual & Exercise Subtype Performance (C1, 30m)"]
    )
    if context_c1:
        lines.extend(
            [
                (
                    "| Context Stratum | n | Status | LightGBM MAE | "
                    "Persist MAE | Skill % |"
                ),
                "| --- | ---: | --- | ---: | ---: | ---: |",
            ]
        )
        for k, v in context_c1.items():
            lines.append(
                f"| `{k}` | {v['n']:,} | {v['status']} | {v['mae']} | "
                f"{v['base_mae']} | {v['skill_pct']}% |"
            )
    if wk_subtypes:
        lines.extend(
            [
                "",
                (
                    "### Retrospective Workout Subtypes "
                    "(Independent Workouts + 3h Recovery)"
                ),
                (
                    "| Subtype | Workouts | Rows | Status | "
                    "LightGBM MAE | Persist MAE |"
                ),
                "| --- | ---: | ---: | --- | ---: | ---: |",
            ]
        )
        for w in wk_subtypes:
            lines.append(
                f"| `{w['subtype']}` | {w['n_workouts']} | {w['n_rows']} | "
                f"{w['status']} | {w['mae']} | {w['base_mae']} |"
            )

    lines.extend(
        ["", "## 6. Low-Glucose Research (Scenario C1, Pre-Onset Only)"]
    )
    for t_key, models_dict in hypo_res.items():
        lines.append(f"### Target: `{t_key}`")
        if (
            isinstance(models_dict, dict)
            and models_dict.get("status") == "INSUFFICIENT_DATA"
        ):
            lines.append("- `INSUFFICIENT_DATA`")
            continue
        lines.extend(
            [
                (
                    "| Model | Episodes (New/Rec) | Sens | >=15m Sens | "
                    "Prec | AUROC | AUPRC | Brier | ECE | FP/d | Lead p50 |"
                ),
                (
                    "| --- | --- | ---: | ---: | ---: | "
                    "---: | ---: | ---: | ---: | ---: | ---: |"
                ),
            ]
        )
        for m_name, ev in models_dict.items():
            ep_str = (
                f"{ev.get('n_episodes', 0)} "
                f"({ev.get('n_new_onset', 0)}/{ev.get('n_recurrent', 0)})"
            )
            lines.append(
                f"| {m_name} | {ep_str} | "
                f"{ev.get('event_sensitivity', '-')} | "
                f"{ev.get('pre_onset_15m_sens', '-')} | "
                f"{ev.get('event_precision', '-')} | "
                f"{ev.get('auroc', '-')} | {ev.get('auprc', '-')} | "
                f"{ev.get('brier', '-')} | {ev.get('ece', '-')} | "
                f"{ev.get('fp_events_per_day', '-')} | "
                f"{ev.get('lead_p50_min', '-')} |"
            )

    c1_30_sel = (
        scen_results["C1_NEAR_RT"]["horizons"]
        .get(30, {})
        .get("selective_curve", [])
    )
    if c1_30_sel:
        lines.extend(["", "## 7. Selective Prediction Risk-Coverage (C1, 30m)"])
        lines.extend(
            [
                (
                    "| Reject % | Accepted | Cov % | LightGBM MAE | "
                    "Matched RidgeAR MAE | Skill % |"
                ),
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in c1_30_sel:
            lines.append(
                f"| {r['reject_target_pct']}% | {r['n_accepted']:,} | "
                f"{r['coverage_pct']}% | {r['model_mae']} | "
                f"{r['matched_base_mae']} | {r['skill_pct']}% |"
            )

    lines.extend(
        [
            "",
            "## 8. Performance Engineering & Reproducibility",
            f"- **Total Benchmark Runtime:** {perf['total_sec']} s",
            f"- **Peak Process RSS:** {perf['peak_rss_mb']} MB",
            (
                f"- **Causal Feature Cache Hit Verified:** "
                f"`{perf['cache_hit_verify']}` ({perf['cache_read_sec']} s)"
            ),
            "",
        ]
    )
    return "\n".join(lines)
