"""Phase 1.5 Chronos benchmark with calibrated ensemble intervals."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml_research.acceptance import (
    check_privacy_containment_live,
    check_trio_isolation_git,
    evaluate_engineering_acceptance,
    render_engineering_acceptance_md,
)
from ml_research.availability import (
    SCENARIO_C1_NEAR_RT,
    apply_availability_scenario,
)
from ml_research.cache import build_or_load_cached_features
from ml_research.calibration import AbstentionGate
from ml_research.config import Phase1Config, load_config
from ml_research.evaluation import (
    compute_forecast_metrics,
    make_chronological_splits,
    paired_skill_bootstrap,
)
from ml_research.foundation.calibration import (
    ChronosPersonalCalibrator,
    ChronosResidualForecaster,
)
from ml_research.foundation.chronos3 import (
    CHRONOS3_MINI_REPO_ID,
    CHRONOS3_MINI_REVISION,
    CHRONOS3_MINI_WEIGHTS_SHA256,
    DEFAULT_QUANTILE_LEVELS,
    Chronos3MiniForecaster,
    ChronosUnavailableError,
    verify_cache_identity_contract,
)
from ml_research.foundation.chronos_limits import (
    PHASE15_CONTEXT_STEPS,
    checkpoint_limits,
    context_experiment_plan,
    describe_context_consumption,
)
from ml_research.foundation.context import (
    CONTEXT_EXPERIMENT_MODES,
    build_chronos_batch,
    groups_passed_for_mode,
)
from ml_research.foundation.ensembles import (
    CANDIDATE_NAMES,
    ENSEMBLE_COMPONENTS,
    ENSEMBLE_OBJECTIVE,
    FULL_CHRONOS_ENSEMBLE,
    LIGHTGBM_ONLY_ENSEMBLE,
    PRIMARY_ENSEMBLE_INTERVAL,
    combine_points,
    component_sigma,
    equal_weight_control,
    fit_conformalized_residual_interval,
    fit_convex_weights,
    fit_empirical_residual_interval,
    gaussian_linear_pool,
    interval_quality,
    quantile_average,
    weight_map,
)
from ml_research.foundation.export_feasibility import (
    inspect_chronos3_export_feasibility,
)
from ml_research.foundation.manifest import save_chronos_research_manifest
from ml_research.foundation.performance import PeakResourceTracker
from ml_research.foundation.restoration import prediction_parity
from ml_research.foundation.schedule import (
    account_prediction_opportunities,
    build_prespecified_prediction_schedule,
    evaluation_index_sets,
    screening_indices,
    split_selection_and_calibration,
)
from ml_research.ingest import load_processed_tables
from ml_research.manifest import current_git_commit
from ml_research.models import (
    LightGBMForecaster,
    ResidualOverStatisticalModel,
    RidgeARModel,
)
from ml_research.privacy import assert_private_output_path
from ml_research.provenance import compute_dataset_fingerprint
from ml_research.regimes import classify_cutoffs_by_regime
from ml_research.targets import build_targets
from ml_research.uncertainty import compute_uncertainty_diagnostics

CHRONOS_GROUPS: tuple[str, ...] = (
    "cgm_history",
    "circadian_time",
    "exercise_context",
    "heart_rate",
    "energy_steps",
    "sleep",
    "hrv_rhr",
    "data_quality",
)


def _extract_horizon_quantiles(
    q_arr: np.ndarray, h_min: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (q50, q05, q95) at the 5-minute step for ``h_min``."""
    step_idx = max(0, min(q_arr.shape[2] - 1, (h_min // 5) - 1))
    return q_arr[:, 2, step_idx], q_arr[:, 0, step_idx], q_arr[:, 4, step_idx]


def restore_interval_apply(
    method: str, point: np.ndarray, params: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Local alias so ensemble interval replay has one call site."""
    from ml_research.foundation.restoration import restore_interval

    return restore_interval(method, point, params)


def _fit_predict_tabular(
    x: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    blocks: dict[str, np.ndarray],
) -> dict[str, dict[str, np.ndarray]]:
    """Fit Ridge, direct LightGBM, and hybrid LightGBM on the train block."""
    y_train = y[train_idx]
    ok = ~np.isnan(y_train)
    x_train = x[train_idx][ok]
    y_ok = y_train[ok]
    models = {
        "RidgeAR": RidgeARModel(),
        "LightGBM_Direct": LightGBMForecaster("LightGBM_Direct"),
        "LightGBM_Hybrid": ResidualOverStatisticalModel(),
    }
    out: dict[str, dict[str, np.ndarray]] = {}
    if len(y_ok) < 60:
        return out
    for name, model in models.items():
        model.fit(x_train, y_ok)
        out[name] = {}
        for block, idx in blocks.items():
            pt, lo, hi = model.predict_quantiles(x[idx])
            out[name][block] = np.stack([pt, lo, hi], axis=0)
    return out


def _ensemble_block(
    spec: dict[str, Any],
    columns: dict[str, np.ndarray],
    block: str,
) -> np.ndarray:
    pts = {key: columns[key][block][0] for key in spec["keys"]}
    return combine_points(spec, pts)


def run_phase14_foundation_benchmark(
    processed_dir: str | Path,
    models_dir: str | Path,
    report_md: str | Path,
    acceptance_md: str | Path | None = None,
    config: Phase1Config | None = None,
    allow_public_synthetic: bool = False,
    max_eval_windows: int = 4000,
    screening_windows: int = 400,
    acceptance_evidence: dict[str, dict[str, Any]] | None = None,
    evaluation_mode: str = "screening",
) -> dict[str, Any]:
    """Run the corrected Chronos benchmark in screening or finalist mode."""
    rep_path = assert_private_output_path(
        report_md, allow_public_synthetic=allow_public_synthetic
    )
    cfg = config or load_config()
    tracker = PeakResourceTracker()
    t_start = time.perf_counter()
    tracker.__enter__()
    try:
        result = _run_benchmark_body(
            processed_dir,
            models_dir,
            rep_path,
            acceptance_md,
            cfg,
            allow_public_synthetic,
            max_eval_windows,
            screening_windows,
            acceptance_evidence,
            evaluation_mode,
            t_start,
            tracker,
        )
    finally:
        tracker.__exit__(None, None, None)
    result.update(tracker.snapshot())
    return result


def _run_benchmark_body(
    processed_dir: str | Path,
    models_dir: str | Path,
    rep_path: Path,
    acceptance_md: str | Path | None,
    cfg: Phase1Config,
    allow_public_synthetic: bool,
    max_eval_windows: int,
    screening_windows: int,
    acceptance_evidence: dict[str, dict[str, Any]] | None,
    evaluation_mode: str,
    t_start: float,
    tracker: PeakResourceTracker,
) -> dict[str, Any]:
    tables_raw = load_processed_tables(processed_dir)
    data_fp = compute_dataset_fingerprint(tables_raw)
    cgm_ev = np.asarray(tables_raw["cgm"]["event_utc"], dtype=np.int64)
    schedule = build_prespecified_prediction_schedule(
        int(cgm_ev[0]), int(cgm_ev[-1])
    )
    cache_dir = Path(processed_dir).parent / "cache"
    chronos_cache = cache_dir / "chronos3"
    m_dir = Path(models_dir)
    chronos_dir = m_dir / "chronos-3-mini"
    limits = (
        checkpoint_limits(chronos_dir)
        if (chronos_dir / "config.json").exists()
        else None
    )
    model_ctx = int(limits["context_length"]) if limits else 32768
    context_plan = context_experiment_plan(model_ctx)

    t_c1 = apply_availability_scenario(tables_raw, SCENARIO_C1_NEAR_RT)
    x_c1, names_c1, _, _ = build_or_load_cached_features(
        cache_dir,
        data_fp,
        t_c1,
        schedule,
        cfg,
        SCENARIO_C1_NEAR_RT,
        CHRONOS_GROUPS,
        allow_public_synthetic=allow_public_synthetic,
    )
    targets_c1 = build_targets(t_c1, schedule, x_c1, names_c1)
    splits = make_chronological_splits(
        schedule,
        purge_gap_hours=cfg.splits.purge_gap_hours,
        train_frac=cfg.splits.train_frac,
        cal_frac=cfg.splits.cal_frac,
    )
    selection_mask, interval_mask = split_selection_and_calibration(
        schedule, splits.cal_mask
    )
    context_mask, weight_mask = split_selection_and_calibration(
        schedule, selection_mask
    )
    regimes = classify_cutoffs_by_regime(schedule, t_c1)
    idx_map = {n: i for i, n in enumerate(names_c1)}
    sets = evaluation_index_sets(
        np.flatnonzero(splits.holdout_mask),
        np.flatnonzero(weight_mask),
        np.flatnonzero(interval_mask),
        evaluation_mode,
        max_eval_windows,
        screening_windows,
    )
    ho_sub = sets["holdout"]
    sel_sub = sets["selection"]
    cal_sub = sets["calibration"]
    train_idx = np.flatnonzero(splits.train_mask)
    scr_sub = screening_indices(
        np.flatnonzero(context_mask), screening_windows
    )

    chronos_available = True
    forecaster: Chronos3MiniForecaster | None
    try:
        forecaster = Chronos3MiniForecaster(
            model_dir=chronos_dir,
            device="cuda" if torch.cuda.is_available() else "cpu",
            dtype_name="float32",
        )
        forecaster._load()
    except ChronosUnavailableError:
        chronos_available = False
        forecaster = None

    ctx_screening: list[dict[str, Any]] = []
    mode_ablation: list[dict[str, Any]] = []
    best_ctx = 288
    best_scr_mae = float("inf")
    if chronos_available and forecaster is not None and len(scr_sub) >= 20:
        screen_targets = {
            h: targets_c1[f"y_bg_{h}m"][scr_sub] for h in (15, 30, 60, 120)
        }
        profiled = False
        for label, ctx_len in PHASE15_CONTEXT_STEPS.items():
            consumption = describe_context_consumption(ctx_len, model_ctx)
            if consumption["truncated"]:
                ctx_screening.append(
                    {
                        "label": label,
                        "context_len": ctx_len,
                        "mode": "not_scored",
                        "status": "TRUNCATED_NOT_REPORTED",
                        **consumption,
                    }
                )
                continue
            for mode in ("cgm_only", "wearables"):
                built_at = time.perf_counter()
                inp = build_chronos_batch(
                    t_c1,
                    schedule[scr_sub],
                    context_len=ctx_len,
                    prediction_steps=24,
                    covariate_mode=mode,
                )
                build_sec = time.perf_counter() - built_at
                observed = np.array(
                    [np.mean(np.isfinite(w["target"])) for w in inp]
                )
                q_out, meta = forecaster.predict_quantiles_batched(
                    inp,
                    prediction_length=24,
                    context_length=ctx_len,
                    cache_dir=(
                        chronos_cache if not allow_public_synthetic else None
                    ),
                    profile_single_window=not profiled,
                )
                profiled = True
                row: dict[str, Any] = {
                    "label": label,
                    "context_len": ctx_len,
                    "mode": mode,
                    "hours": round(ctx_len * 5 / 60.0, 1),
                    "construction_sec": round(build_sec, 3),
                    "target_observed_frac": round(float(np.mean(observed)), 4),
                    "single_window_latency_sec": meta.get(
                        "single_window_latency_sec"
                    ),
                    "batched_throughput_per_sec": meta.get(
                        "batched_throughput_per_sec"
                    ),
                    "peak_rss_mb": meta.get("peak_rss_mb"),
                    "peak_vram_mb": meta.get("peak_vram_mb"),
                    "truncated": False,
                    "consumed_length": consumption["consumed_length"],
                }
                mae30 = float("nan")
                for horizon in (15, 30, 60, 120):
                    pred, lo, hi = _extract_horizon_quantiles(q_out, horizon)
                    y_h = screen_targets[horizon]
                    ok = ~np.isnan(y_h) & ~np.isnan(pred)
                    mae = (
                        float(np.mean(np.abs(pred[ok] - y_h[ok])))
                        if np.any(ok)
                        else float("nan")
                    )
                    cov = (
                        float(
                            np.mean(
                                (y_h[ok] >= lo[ok]) & (y_h[ok] <= hi[ok])
                            )
                        )
                        if np.any(ok)
                        else float("nan")
                    )
                    row[f"mae_{horizon}m"] = (
                        None if np.isnan(mae) else round(mae, 3)
                    )
                    row[f"pi90_cov_{horizon}m"] = (
                        None if np.isnan(cov) else round(100.0 * cov, 2)
                    )
                    if horizon == 30:
                        mae30 = mae
                ctx_screening.append(row)
                if (
                    mode == "cgm_only"
                    and not np.isnan(mae30)
                    and mae30 < best_scr_mae
                ):
                    best_scr_mae = mae30
                    best_ctx = ctx_len
        for mode in CONTEXT_EXPERIMENT_MODES:
            built_at = time.perf_counter()
            inp = build_chronos_batch(
                t_c1,
                schedule[scr_sub],
                context_len=best_ctx,
                prediction_steps=24,
                covariate_mode=mode,
            )
            build_sec = time.perf_counter() - built_at
            q_out, meta = forecaster.predict_quantiles_batched(
                inp,
                prediction_length=24,
                context_length=best_ctx,
                cache_dir=chronos_cache if not allow_public_synthetic else None,
            )
            passed = groups_passed_for_mode(mode)
            row = {
                "mode": mode,
                "context_len": best_ctx,
                "groups_passed": list(passed),
                "construction_sec": round(build_sec, 3),
                "peak_rss_mb": meta.get("peak_rss_mb"),
                "peak_vram_mb": meta.get("peak_vram_mb"),
            }
            for horizon in (15, 30, 60, 120):
                pred, lo, hi = _extract_horizon_quantiles(q_out, horizon)
                y_h = screen_targets[horizon]
                ok = ~np.isnan(y_h) & ~np.isnan(pred)
                mae = (
                    float(np.mean(np.abs(pred[ok] - y_h[ok])))
                    if np.any(ok)
                    else float("nan")
                )
                row[f"mae_{horizon}m"] = (
                    None if np.isnan(mae) else round(mae, 3)
                )
                del lo, hi
            mode_ablation.append(row)

    horizons = (15, 30, 60, 120)
    horizon_states: dict[str, Any] = {}
    personal_states: dict[str, dict[str, float]] = {}
    residual_states: dict[str, Any] = {}
    pred_steps = 24
    blocks = {"selection": sel_sub, "calibration": cal_sub, "holdout": ho_sub}
    chronos_q: dict[str, np.ndarray | None] = {
        "cgm_only": None,
        "wearables": None,
    }
    chronos_meta: dict[str, Any] = {}
    if chronos_available and forecaster is not None and len(ho_sub) > 0:
        joined = np.concatenate(
            [idx for idx in (sel_sub, cal_sub, ho_sub) if len(idx)]
        )
        spans = {
            "selection": len(sel_sub),
            "calibration": len(cal_sub),
            "holdout": len(ho_sub),
        }
        for mode in ("cgm_only", "wearables"):
            batch = build_chronos_batch(
                t_c1,
                schedule[joined],
                context_len=best_ctx,
                prediction_steps=pred_steps,
                covariate_mode=mode,
            )
            quant, meta = forecaster.predict_quantiles_batched(
                batch,
                prediction_length=pred_steps,
                context_length=best_ctx,
                cache_dir=chronos_cache if not allow_public_synthetic else None,
            )
            chronos_meta[mode] = meta
            offset = 0
            sliced: dict[str, np.ndarray] = {}
            for name, n_rows in spans.items():
                sliced[name] = quant[offset : offset + n_rows]
                offset += n_rows
            chronos_q[mode] = sliced  # type: ignore[assignment]

    matrix_out: dict[int, dict[str, Any]] = {}
    weight_rows: dict[int, dict[str, Any]] = {}
    interval_rows: dict[int, dict[str, Any]] = {}
    accounting_rows: dict[int, dict[str, int]] = {}
    trio_era_out: list[dict[str, Any]] = []
    marginal: dict[int, Any] = {}

    for h in horizons:
        y = targets_c1[f"y_bg_{h}m"]
        tabular = _fit_predict_tabular(x_c1, y, train_idx, blocks)
        if "LightGBM_Hybrid" not in tabular:
            continue
        preds: dict[str, dict[str, np.ndarray]] = dict(tabular)
        chronos_ready = (
            chronos_q["cgm_only"] is not None
            and chronos_q["wearables"] is not None
        )
        if chronos_ready:
            for mode, label in (
                ("cgm_only", "Chronos3_CGM_Only"),
                ("wearables", "Chronos3_Contextual"),
            ):
                sliced = chronos_q[mode]
                assert isinstance(sliced, dict)
                preds[label] = {}
                for block, arr in sliced.items():
                    pt, lo, hi = _extract_horizon_quantiles(arr, h)
                    preds[label][block] = np.stack([pt, lo, hi], axis=0)

        gate = AbstentionGate(
            cfg,
            requires_insulin=False,
            max_width_mgdl=cfg.abstention.max_pi90_width_mgdl.get(h),
        ).fit_ood_reference(x_c1[train_idx], names_c1)
        abs_ho, _ = gate.evaluate(x_c1[ho_sub], names_c1)
        y_ho = y[ho_sub]
        input_ok = ~np.isnan(x_c1[ho_sub, idx_map["bg_now"]])
        failed = np.zeros(len(ho_sub), dtype=bool)
        accounting_rows[h] = account_prediction_opportunities(
            schedule[ho_sub],
            input_ok,
            y_ho,
            h,
            int(schedule[-1]),
            abs_ho,
            failed,
        )

        fitted: dict[str, dict[str, Any]] = {}
        equal: dict[str, dict[str, Any]] = {}
        for ens_name, members in ENSEMBLE_COMPONENTS.items():
            if any(member not in preds for member in members):
                continue
            sel_cols = {
                member: preds[member]["selection"][0] for member in members
            }
            fitted[ens_name] = fit_convex_weights(y[sel_sub], sel_cols)
            equal[ens_name] = equal_weight_control(members)
        weight_rows[h] = {
            "objective": ENSEMBLE_OBJECTIVE,
            "fitted": fitted,
            "equal_weight": equal,
        }

        def _point(name: str, block: str) -> np.ndarray:
            if name in preds:
                return preds[name][block][0]
            spec = fitted[name]
            return _ensemble_block(spec, preds, block)

        holdout_points: dict[str, np.ndarray] = {}
        holdout_intervals: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name in CANDIDATE_NAMES:
            if name in preds:
                holdout_points[name] = preds[name]["holdout"][0]
                holdout_intervals[name] = (
                    preds[name]["holdout"][1],
                    preds[name]["holdout"][2],
                )
            elif name in fitted:
                holdout_points[name] = _point(name, "holdout")

        interval_rows[h] = {}
        interval_params: dict[str, Any] = {}
        for ens_name, spec in fitted.items():
            pt_sel = _ensemble_block(spec, preds, "selection")
            pt_cal = _ensemble_block(spec, preds, "calibration")
            pt_ho = holdout_points[ens_name]
            empirical = fit_empirical_residual_interval(y[cal_sub], pt_cal)
            conformal = fit_conformalized_residual_interval(
                y[sel_sub], pt_sel, y[cal_sub], pt_cal
            )
            members = tuple(spec["keys"])
            means = {m: preds[m]["holdout"][0] for m in members}
            sigmas = {
                m: component_sigma(
                    preds[m]["holdout"][1], preds[m]["holdout"][2]
                )
                for m in members
            }
            lows = {m: preds[m]["holdout"][1] for m in members}
            highs = {m: preds[m]["holdout"][2] for m in members}
            wmap = weight_map(spec)
            _mu, pool_lo, pool_hi = gaussian_linear_pool(wmap, means, sigmas)
            q_lo, q_hi = quantile_average(wmap, lows, highs)
            lo_emp, hi_emp = restore_interval_apply(
                "empirical_residual", pt_ho, empirical
            )
            lo_cf, hi_cf = restore_interval_apply(
                "conformalized_residual", pt_ho, conformal
            )
            methods = {
                "empirical_residual": (pt_ho, lo_emp, hi_emp),
                "conformalized_residual": (pt_ho, lo_cf, hi_cf),
                "gaussian_linear_pool": (pt_ho, pool_lo, pool_hi),
                "marginal_quantile_average": (pt_ho, q_lo, q_hi),
            }
            interval_rows[h][ens_name] = {
                name: {
                    **interval_quality(y_ho, pt, lo, hi),
                    "joint_distribution": name == "gaussian_linear_pool",
                    "note": (
                        "Averages marginal quantiles; not a joint distribution."
                        if name == "marginal_quantile_average"
                        else ""
                    ),
                }
                for name, (pt, lo, hi) in methods.items()
            }
            for member in members:
                interval_rows[h].setdefault("native_component_quantiles", {})
                interval_rows[h]["native_component_quantiles"][member] = (
                    interval_quality(
                        y_ho,
                        preds[member]["holdout"][0],
                        preds[member]["holdout"][1],
                        preds[member]["holdout"][2],
                    )
                )
            primary = methods[PRIMARY_ENSEMBLE_INTERVAL]
            holdout_intervals[ens_name] = (primary[1], primary[2])
            interval_params[ens_name] = {
                "empirical_residual": empirical,
                "conformalized_residual": conformal,
            }

        for ens_name, eq in equal.items():
            label = ens_name + "_Equal"
            pt_sel = _ensemble_block(eq, preds, "selection")
            pt_cal = _ensemble_block(eq, preds, "calibration")
            pt_ho = _ensemble_block(eq, preds, "holdout")
            holdout_points[label] = pt_ho
            eq_empirical = fit_empirical_residual_interval(y[cal_sub], pt_cal)
            eq_conformal = fit_conformalized_residual_interval(
                y[sel_sub], pt_sel, y[cal_sub], pt_cal
            )
            lo_emp, hi_emp = restore_interval_apply(
                "empirical_residual", pt_ho, eq_empirical
            )
            lo_cf, hi_cf = restore_interval_apply(
                "conformalized_residual", pt_ho, eq_conformal
            )
            holdout_intervals[label] = (lo_cf, hi_cf)
            interval_rows[h][label] = {
                "empirical_residual": interval_quality(
                    y_ho, pt_ho, lo_emp, hi_emp
                ),
                "conformalized_residual": interval_quality(
                    y_ho, pt_ho, lo_cf, hi_cf
                ),
            }
            interval_params[label] = {
                "empirical_residual": eq_empirical,
                "conformalized_residual": eq_conformal,
            }

        if (
            "Chronos3_Contextual" in preds
            and len(sel_sub) >= 30
            and len(cal_sub) >= 20
        ):
            p_sel = preds["Chronos3_Contextual"]["selection"]
            p_ho = preds["Chronos3_Contextual"]["holdout"]
            personal = ChronosPersonalCalibrator(0.10).fit(
                y[sel_sub], p_sel[0], p_sel[1], p_sel[2]
            )
            holdout_points["Chronos3_Calibrated"] = personal.transform(
                p_ho[0], p_ho[1], p_ho[2]
            )[0]
            lo_c, hi_c = personal.transform(p_ho[0], p_ho[1], p_ho[2])[1:]
            holdout_intervals["Chronos3_Calibrated"] = (lo_c, hi_c)
            residual = ChronosResidualForecaster(n_estimators=80).fit(
                x_c1[sel_sub], p_sel[0], y[sel_sub]
            )
            r_pt, r_lo, r_hi = residual.predict_quantiles(
                x_c1[ho_sub], p_ho[0]
            )
            holdout_points["Chronos3_Residual_LGB"] = r_pt
            holdout_intervals["Chronos3_Residual_LGB"] = (r_lo, r_hi)
            residual_artifact = residual.artifact()
            residual_probe = residual.probe_record()
            restored_pt, restored_lo, restored_hi = (
                ChronosResidualForecaster.predict_artifact(
                    residual_artifact,
                    np.asarray(residual_probe["x_tab"], dtype=np.float32),
                    np.asarray(
                        residual_probe["chronos_pt"], dtype=np.float32
                    ),
                )
            )
            residual_diff = max(
                prediction_parity(
                    np.asarray(residual_probe["point"]), restored_pt
                ),
                prediction_parity(
                    np.asarray(residual_probe["lo"]), restored_lo
                ),
                prediction_parity(
                    np.asarray(residual_probe["hi"]), restored_hi
                ),
            )
            if residual_diff >= 1e-4:
                raise RuntimeError(
                    f"Residual restoration diff {residual_diff:.3e} at {h}m"
                )
            personal_states[str(h)] = personal.snapshot()
            residual_states[str(h)] = {
                "artifact": residual_artifact,
                "probe": residual_probe,
                "restore_max_abs_diff": residual_diff,
            }
            horizon_states[str(h)] = {
                "personal_calibration": personal_states[str(h)],
            }

        horizon_states.setdefault(str(h), {})
        horizon_states[str(h)].update(
            {
                "fitted": fitted,
                "equal_weight": equal,
                "intervals": interval_params,
            }
        )

        if (
            LIGHTGBM_ONLY_ENSEMBLE in holdout_points
            and FULL_CHRONOS_ENSEMBLE in holdout_points
        ):
            marginal[h] = paired_skill_bootstrap(
                y_ho,
                holdout_points[FULL_CHRONOS_ENSEMBLE],
                holdout_points[LIGHTGBM_ONLY_ENSEMBLE],
                ~abs_ho,
            )

        h_rows: dict[str, Any] = {}
        base_pt = holdout_points.get(
            LIGHTGBM_ONLY_ENSEMBLE, holdout_points["LightGBM_Hybrid"]
        )
        for name, pt in holdout_points.items():
            lo, hi = holdout_intervals[name]
            fm = compute_forecast_metrics(y_ho, pt, lo, hi, abs_ho)
            ud = compute_uncertainty_diagnostics(y_ho, pt, lo, hi, abs_ho)
            if name != LIGHTGBM_ONLY_ENSEMBLE:
                fm["skill_vs_lightgbm_only_ensemble"] = paired_skill_bootstrap(
                    y_ho, pt, base_pt, ~abs_ho
                )
            h_rows[name] = {**fm, **ud}
        matrix_out[h] = h_rows

        if h == 30:
            trio_m = (regimes[ho_sub] == "TRIO_ERA") & (~abs_ho)
            trio_m = trio_m & ~np.isnan(y_ho)
            if int(np.sum(trio_m)) >= 20:
                for name in (
                    "RidgeAR",
                    "LightGBM_Direct",
                    "LightGBM_Hybrid",
                    LIGHTGBM_ONLY_ENSEMBLE,
                    "Chronos3_CGM_Only",
                    "Chronos3_Contextual",
                    FULL_CHRONOS_ENSEMBLE,
                ):
                    if name in holdout_points:
                        trio_era_out.append(
                            {
                                "model": name,
                                "n": int(np.sum(trio_m)),
                                "mae": round(
                                    float(
                                        np.mean(
                                            np.abs(
                                                holdout_points[name][trio_m]
                                                - y_ho[trio_m]
                                            )
                                        )
                                    ),
                                    3,
                                ),
                            }
                        )

    if horizon_states:
        calibrator_30 = None
        if "30" in personal_states:
            calibrator_30 = ChronosPersonalCalibrator.from_snapshot(
                personal_states["30"]
            )
        save_chronos_research_manifest(
            m_dir / "chronos_bundles",
            f"chronos3_mini_ctx{best_ctx}",
            best_ctx,
            "wearables",
            list(horizons),
            DEFAULT_QUANTILE_LEVELS,
            "float32",
            calibrator=calibrator_30,
            residual_meta=residual_states or None,
            ensemble_meta={
                "objective": ENSEMBLE_OBJECTIVE,
                "primary_interval": PRIMARY_ENSEMBLE_INTERVAL,
                "horizons": horizon_states,
            },
            allow_public_synthetic=allow_public_synthetic,
        )

    export_feas = (
        inspect_chronos3_export_feasibility(chronos_dir)
        if chronos_available
        else {"export_verdict": "MODEL_EXPORT_UNSUPPORTED"}
    )
    repo_root = Path(__file__).resolve().parents[2]
    ev_map: dict[str, dict[str, Any]] = dict(acceptance_evidence or {})
    ev_map.setdefault("privacy_enforcement", check_privacy_containment_live())
    ev_map.setdefault("trio_isolation", check_trio_isolation_git(repo_root))
    if "cache_correctness" not in ev_map:
        ev_map["cache_correctness"] = verify_cache_identity_contract(
            chronos_cache if not allow_public_synthetic else cache_dir
        )
    acc_res = evaluate_engineering_acceptance(ev_map)
    if acceptance_md is not None:
        ap = assert_private_output_path(
            acceptance_md, allow_public_synthetic=allow_public_synthetic
        )
        ap.parent.mkdir(parents=True, exist_ok=True)
        ap.write_text(
            render_engineering_acceptance_md(acc_res), encoding="utf-8"
        )

    rec_status = "INSUFFICIENT_EVIDENCE"
    if 30 in marginal and marginal[30].get("ci95_lo_pct", -1.0) > 0.0:
        rec_status = "CHRONOS_COMPLEMENTARY_VALUE_VERIFIED_OFFLINE"
    elif 30 in matrix_out and "Chronos3_Contextual" in matrix_out[30]:
        rec_status = "RETAIN_CHRONOS_CHALLENGER"
    elif 30 in matrix_out:
        rec_status = "RETAIN_LIGHTGBM_ONLY"

    resources = tracker.snapshot()
    total_sec = round(time.perf_counter() - t_start, 2)
    lines = _render_report(
        rec_status,
        acc_res,
        evaluation_mode,
        schedule,
        ho_sub,
        best_ctx,
        context_plan,
        ctx_screening,
        mode_ablation,
        matrix_out,
        weight_rows,
        interval_rows,
        marginal,
        trio_era_out,
        export_feas,
        total_sec,
        resources,
        chronos_meta,
        accounting_rows,
    )
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "recommendation": rec_status,
        "gate_1a": acc_res["overall_status"],
        "best_context_len": best_ctx,
        "chronos_available": chronos_available,
        "evaluation_mode": evaluation_mode,
        "export_verdict": export_feas.get("export_verdict"),
        "total_sec": total_sec,
        "context_plan": context_plan,
        "context_modes": list(CONTEXT_EXPERIMENT_MODES),
        "mode_ablation": mode_ablation,
        "weights": weight_rows,
        "marginal_chronos_contribution": marginal,
        "accounting": accounting_rows,
        **resources,
    }


def _render_report(
    rec_status: str,
    acc_res: dict[str, Any],
    evaluation_mode: str,
    schedule: np.ndarray,
    ho_sub: np.ndarray,
    best_ctx: int,
    context_plan: list[dict[str, Any]],
    ctx_screening: list[dict[str, Any]],
    mode_ablation: list[dict[str, Any]],
    matrix_out: dict[int, dict[str, Any]],
    weight_rows: dict[int, dict[str, Any]],
    interval_rows: dict[int, dict[str, Any]],
    marginal: dict[int, Any],
    trio_era_out: list[dict[str, Any]],
    export_feas: dict[str, Any],
    total_sec: float,
    resources: dict[str, float],
    chronos_meta: dict[str, Any],
    accounting_rows: dict[int, dict[str, int]],
) -> list[str]:
    lines = [
        "# Phase 1.5 — Chronos Benchmark",
        "",
        f"- **Recommendation:** `{rec_status}`",
        f"- **Gate 1A:** `{acc_res['overall_status']}`",
        f"- **Evaluation mode:** `{evaluation_mode}`",
        (
            f"- **Ensemble objective:** `{ENSEMBLE_OBJECTIVE}` "
            "on the selection partition"
        ),
        f"- **Primary ensemble interval:** `{PRIMARY_ENSEMBLE_INTERVAL}`",
        f"- **Git commit:** `{current_git_commit()}`",
        f"- **Scheduled cutoffs:** {len(schedule):,}",
        f"- **Scored holdout cutoffs:** {len(ho_sub):,}",
        f"- **Selected context steps:** {best_ctx}",
        "",
        "## Provenance",
        f"- Repo `{CHRONOS3_MINI_REPO_ID}` revision `{CHRONOS3_MINI_REVISION}`",
        f"- Weights SHA-256 `{CHRONOS3_MINI_WEIGHTS_SHA256}`",
        "- Batch isolation: `cross_learning=False`",
        "",
        "## Context lengths the checkpoint can consume",
        "| Label | Steps | Consumed | Reportable |",
        "| --- | ---: | ---: | --- |",
    ]
    for row in context_plan:
        lines.append(
            f"| {row['label']} | {row['steps']} | {row['consumed_length']} | "
            f"{row['reportable_as_requested_context']} |"
        )
    lines.extend(
        [
            "",
            "## Screening context (only untruncated lengths are scored)",
            "Length is chosen by CGM-only 30-minute MAE on the context screen.",
            "| Mode | Steps | MAE15 | MAE30 | MAE60 | MAE120 | Lat s | VRAM |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in ctx_screening:
        if row.get("status") == "TRUNCATED_NOT_REPORTED":
            lines.append(
                f"| {row.get('label')} | {row['context_len']} | truncated |"
            )
            continue
        lines.append(
            f"| {row.get('mode')} | {row['context_len']} | "
            f"{row.get('mae_15m')} | {row.get('mae_30m')} | "
            f"{row.get('mae_60m')} | {row.get('mae_120m')} | "
            f"{row.get('single_window_latency_sec')} | "
            f"{row.get('peak_vram_mb')} |"
        )
    if mode_ablation:
        lines.extend(
            [
                "",
                "## Feature-group ablation at the selected context",
                "| Mode | Groups | MAE30 | MAE60 |",
                "| --- | --- | ---: | ---: |",
            ]
        )
        for row in mode_ablation:
            groups = ", ".join(row.get("groups_passed") or []) or "cgm"
            lines.append(
                f"| {row['mode']} | {groups} | "
                f"{row.get('mae_30m')} | {row.get('mae_60m')} |"
            )
    lines.append("")
    lines.append("## Candidates")
    for h, h_rows in sorted(matrix_out.items()):
        lines.append(f"### {h} min")
        lines.append(f"- Accounting: `{accounting_rows.get(h, {})}`")
        marg = marginal.get(h, {})
        if "skill_pct" in marg:
            lines.append(
                "- Chronos marginal skill vs LightGBM-only ensemble: "
                f"{marg['skill_pct']}% "
                f"[{marg['ci95_lo_pct']}%, {marg['ci95_hi_pct']}%]"
            )
        lines.append("| Model | n | MAE | PI90 % | Width |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for name, metrics in h_rows.items():
            lines.append(
                f"| {name} | {metrics.get('n_eval', 0)} | "
                f"{metrics.get('mae', '-')} | "
                f"{metrics.get('pi90_coverage_pct', '-')} | "
                f"{metrics.get('pi90_mean_width', '-')} |"
            )
        fitted = weight_rows.get(h, {}).get("fitted", {})
        for ens_name, spec in fitted.items():
            lines.append(
                f"- Weights `{ens_name}` ({spec.get('weight_source')}): "
                f"{dict(zip(spec['keys'], spec['weights']))}"
            )
        lines.append("")
    if interval_rows:
        lines.append("## Ensemble intervals (holdout)")
        for h, by_model in sorted(interval_rows.items()):
            lines.append(f"### {h} min")
            for model_name, methods in by_model.items():
                if model_name == "native_component_quantiles":
                    continue
                for method, stats in methods.items():
                    lines.append(
                        f"- `{model_name}` / `{method}`: "
                        f"cov {stats.get('coverage_pct')}% "
                        f"width {stats.get('mean_width')} "
                        f"score {stats.get('interval_score')} "
                        f"pinball50 {stats.get('pinball_q50')} "
                        f"cal_err {stats.get('calibration_error')}"
                    )
        lines.append("")
    if trio_era_out:
        lines.append("## Trio-era holdout, 30 min")
        for row in trio_era_out:
            lines.append(f"- `{row['model']}` n={row['n']} MAE={row['mae']}")
        lines.append("")
    lines.extend(
        [
            "## Resources",
            f"- Runtime {total_sec} s",
            f"- Peak RSS {resources.get('peak_rss_mb')} MB "
            f"(end RSS {resources.get('end_rss_mb')} MB)",
            f"- Peak VRAM {resources.get('peak_vram_mb')} MB",
            f"- Chronos calls: `{chronos_meta}`",
            f"- Export: `{export_feas.get('export_verdict')}`",
            "",
        ]
    )
    return lines
