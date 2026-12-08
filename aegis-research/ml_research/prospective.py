"""Executable immutable freeze epochs & post-cutoff prospective evaluation."""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.artifacts import (
    dict_fingerprint,
    load_frozen_bundle,
    save_lightgbm_bundle,
    save_residual_over_ridge_bundle,
    save_ridge_ar_bundle,
)
from ml_research.availability import (
    SCENARIO_C1_NEAR_RT,
    AvailabilityScenario,
    apply_availability_scenario,
)
from ml_research.cache import (
    PREPROCESSING_VERSION,
    build_or_load_cached_features,
    compute_feature_code_version,
)
from ml_research.calibration import AbstentionGate, SplitConformalCalibrator
from ml_research.config import Phase1Config, load_config
from ml_research.evaluation import (
    compute_forecast_metrics,
    make_chronological_splits,
    paired_skill_bootstrap,
)
from ml_research.foundation.restoration import (
    assert_epoch_writable,
    load_research_manifest,
    probe_record,
    save_research_manifest,
    validate_restored_probe,
)
from ml_research.foundation.schedule import (
    build_prespecified_prediction_schedule,
)
from ml_research.ingest import load_processed_tables
from ml_research.manifest import current_git_commit
from ml_research.models import (
    DampedLinearTrendModel,
    LightGBMForecaster,
    PersistenceModel,
    ResidualOverStatisticalModel,
    RidgeARModel,
)
from ml_research.privacy import assert_private_output_path
from ml_research.provenance import compute_dataset_fingerprint
from ml_research.targets import build_targets

CHAMPION_GROUPS: tuple[str, ...] = (
    "cgm_history",
    "circadian_time",
    "exercise_context",
    "heart_rate",
    "energy_steps",
    "sleep",
    "hrv_rhr",
    "data_quality",
)


def _iso_utc(epoch_sec: int) -> str:
    return datetime.fromtimestamp(epoch_sec, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def freeze_champion_models(
    processed_dir: str | Path,
    freeze_dir: str | Path,
    config: Phase1Config | None = None,
    scenario: AvailabilityScenario = SCENARIO_C1_NEAR_RT,
    horizons: tuple[int, ...] = (15, 30, 60),
    embargo_hours: float = 24.0,
    allow_public_synthetic: bool = False,
    epoch_id: str | None = None,
    min_observation_days: float = 14.0,
    min_eval_rows: int = 2000,
    research_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train & freeze immutable epoch of champion bundles."""
    base_fdir = assert_private_output_path(
        freeze_dir, allow_public_synthetic=allow_public_synthetic
    )
    fdir = base_fdir / epoch_id if epoch_id else base_fdir
    assert_epoch_writable(fdir, epoch_id)
    fm_path = fdir / "freeze_manifest.json"
    if fm_path.exists():
        raise FileExistsError(
            f"Freeze epoch already exists and is immutable: {fm_path}"
        )
    fdir.mkdir(parents=True, exist_ok=True)

    cfg = config or load_config()
    tables_raw = load_processed_tables(processed_dir)
    cgm_ev = np.asarray(tables_raw["cgm"]["event_utc"], dtype=np.int64)
    if len(cgm_ev) == 0:
        raise ValueError("Cannot freeze models on empty CGM dataset.")

    data_fp = compute_dataset_fingerprint(tables_raw)
    dev_last_epoch = int(cgm_ev[-1])
    schedule = build_prespecified_prediction_schedule(
        int(cgm_ev[0]), dev_last_epoch
    )
    if len(schedule) < 10:
        raise ValueError("Prespecified schedule is too short to freeze.")
    t_proj = apply_availability_scenario(tables_raw, scenario)
    cache_dir = Path(processed_dir).parent / "cache"
    x_mat, names, _, _ = build_or_load_cached_features(
        cache_dir,
        data_fp,
        t_proj,
        schedule,
        cfg,
        scenario,
        CHAMPION_GROUPS,
        allow_public_synthetic=allow_public_synthetic,
    )
    targets = build_targets(t_proj, schedule, x_mat, names)
    splits = make_chronological_splits(
        schedule,
        purge_gap_hours=cfg.splits.purge_gap_hours,
        train_frac=cfg.splits.train_frac,
        cal_frac=cfg.splits.cal_frac,
    )

    cfg_hash = dict_fingerprint(dataclasses.asdict(cfg))
    feat_code_hash = compute_feature_code_version()
    frozen_entries: list[dict[str, Any]] = []
    max_parity_diff = 0.0

    for h in horizons:
        y = targets[f"y_bg_{h}m"]
        tr = splits.train_mask & ~np.isnan(y)
        ca = splits.cal_mask & ~np.isnan(y)
        if int(np.sum(tr)) < 60 or int(np.sum(ca)) < 25:
            continue

        tr_last_utc = _iso_utc(int(schedule[tr][-1]))
        ca_last_utc = _iso_utc(int(schedule[ca][-1]))
        max_w = cfg.abstention.max_pi90_width_mgdl.get(h)
        gate = AbstentionGate(
            cfg, requires_insulin=False, max_width_mgdl=max_w
        ).fit_ood_reference(x_mat[tr], names)
        abs_ca, _ = gate.evaluate(x_mat[ca], names)

        for fam, arch_id, mdl_cls, saver in (
            ("RidgeAR", "ridge_ar_l2_v1", RidgeARModel, save_ridge_ar_bundle),
            (
                "LightGBM",
                "lgbm_direct_quantile_v1",
                LightGBMForecaster,
                save_lightgbm_bundle,
            ),
            (
                "LightGBM_Over_RidgeAR",
                "lgbm_residual_over_ridge_v1",
                ResidualOverStatisticalModel,
                save_residual_over_ridge_bundle,
            ),
        ):
            mdl = mdl_cls().fit(x_mat[tr], y[tr])
            _, lo_ca, hi_ca = mdl.predict_quantiles(x_mat[ca])
            cal = SplitConformalCalibrator(0.10).fit(
                y[ca][~abs_ca], lo_ca[~abs_ca], hi_ca[~abs_ca]
            )
            meta = {
                "model_id": f"{scenario.scenario_id}_{h}m_{fam}",
                "architecture_id": arch_id,
                "feature_code_version": feat_code_hash,
                "forecast_horizon": h,
                "availability_scenario": scenario.label,
                "controller_regime": "MULTI_ERA",
                "local_training_fingerprint": data_fp,
                "training_cutoff_utc": tr_last_utc,
                "calibration_cutoff_utc": ca_last_utc,
                "dev_holdout_end_utc": _iso_utc(dev_last_epoch),
                "config_hash": cfg_hash,
                "required_feature_groups": list(CHAMPION_GROUPS),
            }
            art_p, man_p = saver(
                fdir,
                mdl,
                names,
                cal,
                gate,
                meta,
                allow_public_synthetic=allow_public_synthetic,
            )
            loaded = load_frozen_bundle(
                art_p,
                man_p,
                cfg,
                expected_config_hash=cfg_hash,
                expected_feature_names=names,
            )
            probe = x_mat[ca][: min(50, len(ca))]
            pt_o, lo_o, hi_o = mdl.predict_quantiles(probe)
            lo_oc, hi_oc = cal.transform(lo_o, hi_o)
            pt_r, lo_rc, hi_rc, _, _ = loaded.predict(probe)
            diff = float(
                max(
                    np.max(np.abs(pt_o - pt_r)),
                    np.max(np.abs(lo_oc - lo_rc)),
                    np.max(np.abs(hi_oc - hi_rc)),
                )
            )
            max_parity_diff = max(max_parity_diff, diff)
            if diff >= 1e-4:
                raise RuntimeError(
                    f"Round-trip parity failed for {meta['model_id']}: {diff}"
                )
            frozen_entries.append(
                {
                    "model_id": meta["model_id"],
                    "model_family": fam,
                    "architecture_id": arch_id,
                    "horizon_min": h,
                    "artifact_path": str(art_p.name),
                    "manifest_path": str(man_p.name),
                    "roundtrip_max_abs_diff": diff,
                }
            )

    freeze_manifest = {
        "freeze_version": "phase1.4_v1",
        "epoch_id": epoch_id or "default",
        "code_commit": current_git_commit(),
        "feature_code_version": feat_code_hash,
        "preprocessing_version": PREPROCESSING_VERSION,
        "dataset_fingerprint": data_fp,
        "config_hash": cfg_hash,
        "scenario": dataclasses.asdict(scenario),
        "feature_names": names,
        "required_feature_groups": list(CHAMPION_GROUPS),
        "dev_data_last_inspected_epoch": dev_last_epoch,
        "dev_data_last_inspected_utc": _iso_utc(dev_last_epoch),
        "embargo_hours": float(embargo_hours),
        "earliest_prospective_cutoff_epoch": dev_last_epoch
        + int(embargo_hours * 3600),
        "earliest_prospective_cutoff_utc": _iso_utc(
            dev_last_epoch + int(embargo_hours * 3600)
        ),
        "sufficiency_criteria": {
            "min_observation_days": min_observation_days,
            "min_eval_rows": min_eval_rows,
        },
        "max_roundtrip_parity_diff": max_parity_diff,
        "models": frozen_entries,
        "prediction_schedule": "prespecified_5min_utc",
        "prohibited_for_treatment": True,
    }
    if research_state is not None:
        research_payload = dict(research_state)
        research_payload["prohibited_for_treatment"] = True
        research_payload["epoch_id"] = epoch_id or "default"
        if (
            "probe" not in research_payload
            and research_payload.get("weights")
            and research_payload.get("interval_method")
            and research_payload.get("interval_params") is not None
        ):
            research_payload["probe"] = probe_record(
                research_payload["weights"],
                research_payload["interval_method"],
                research_payload["interval_params"],
            )
        save_research_manifest(
            fdir,
            research_payload,
            allow_public_synthetic=allow_public_synthetic,
        )
        checked = validate_restored_probe(research_payload)
        if checked.get("passed") is not True:
            raise RuntimeError(
                "Phase 1.5 research state failed restoration check: "
                f"{checked}"
            )
        freeze_manifest["phase15_research_manifest"] = (
            "phase15_research_manifest.json"
        )
        freeze_manifest["phase15_restoration"] = checked
    fm_path.write_text(json.dumps(freeze_manifest, indent=2), encoding="utf-8")
    return freeze_manifest


EVIDENCE_CRITERIA: tuple[str, ...] = (
    "observation_duration",
    "matured_outcomes",
    "data_coverage",
    "matched_comparison_coverage",
    "forecasting_uncertainty",
    "performance_30_and_60",
    "contextual_robustness",
)


def _criterion(passed: bool, detail: str) -> dict[str, Any]:
    return {"passed": bool(passed), "detail": detail}


def assess_evidence_sufficiency(
    observation_days: float,
    min_days: float,
    min_rows: int,
    accounting: dict[int, dict[str, int]],
    results: dict[int, dict[str, Any]],
    coverage_floor: float = 0.80,
) -> dict[str, Any]:
    """Require all seven criteria. One positive horizon is not enough.

    ``RESEARCH_EVIDENCE_SUFFICIENT`` is returned only when every criterion
    passes. A single model at 30 minutes cannot open that status.
    """
    def _acc(horizon: int, key: str) -> int:
        return int(accounting.get(horizon, {}).get(key, 0))

    duration_ok = float(observation_days) >= float(min_days)
    matured_ok = all(
        _acc(horizon, "successful_predictions") >= int(min_rows)
        for horizon in (30, 60)
    )
    coverage_ok = True
    for horizon in (30, 60):
        total = _acc(horizon, "total_scheduled")
        usable = _acc(horizon, "usable_input")
        if total <= 0 or usable / total < coverage_floor:
            coverage_ok = False
    matched_ok = True
    uncertainty_ok = True
    skill_ok = True
    families: set[str] = set()
    for horizon in (30, 60):
        models = results.get(horizon) or {}
        if len(models) < 2:
            matched_ok = False
        families.update(models)
        horizon_skill = False
        for metrics in models.values():
            skill = metrics.get("skill_vs_ridge_ar") or metrics.get(
                "skill_vs_lightgbm_only_ensemble"
            ) or {}
            n_common = int(skill.get("n_common") or metrics.get("n_eval") or 0)
            if n_common < int(min_rows):
                matched_ok = False
            if metrics.get("pi90_coverage_pct") is None:
                uncertainty_ok = False
            lo = skill.get("ci95_lo_pct")
            if lo is not None and float(lo) > 0.0:
                horizon_skill = True
        if not horizon_skill:
            skill_ok = False
    contextual_ok = (
        len(families) >= 2
        and any("Chronos" in name or "chronos" in name for name in families)
        and all(len(results.get(horizon) or {}) >= 2 for horizon in (30, 60))
    )
    criteria = {
        "observation_duration": _criterion(
            duration_ok, f"{observation_days} days vs minimum {min_days}"
        ),
        "matured_outcomes": _criterion(
            matured_ok, f"both 30 and 60 minutes need {min_rows} matured rows"
        ),
        "data_coverage": _criterion(
            coverage_ok, f"usable input fraction at least {coverage_floor}"
        ),
        "matched_comparison_coverage": _criterion(
            matched_ok, "comparison rows at both 30 and 60 minutes"
        ),
        "forecasting_uncertainty": _criterion(
            uncertainty_ok, "interval coverage is present at both horizons"
        ),
        "performance_30_and_60": _criterion(
            skill_ok, "skill confidence interval is positive at both horizons"
        ),
        "contextual_robustness": _criterion(
            contextual_ok,
            "at least two families, including Chronos, at both horizons",
        ),
    }
    all_pass = all(item["passed"] for item in criteria.values())
    return {
        "status": (
            "RESEARCH_EVIDENCE_SUFFICIENT"
            if all_pass
            else "RESEARCH_EVIDENCE_INCONCLUSIVE"
        ),
        "criteria": criteria,
        "single_horizon_cannot_pass": True,
    }


def evaluate_frozen_future_export(
    freeze_dir: str | Path,
    future_processed_dir: str | Path,
    report_md: str | Path,
    config: Phase1Config | None = None,
    allow_public_synthetic: bool = False,
) -> dict[str, Any]:
    """Evaluate frozen models strictly after dev_holdout + embargo."""
    rep_path = assert_private_output_path(
        report_md, allow_public_synthetic=allow_public_synthetic
    )
    fdir = Path(freeze_dir)
    fm = json.loads((fdir / "freeze_manifest.json").read_text(encoding="utf-8"))
    if fm.get("prohibited_for_treatment") is not True:
        raise ValueError(
            "freeze_manifest prohibited_for_treatment must be True"
        )

    cfg = config or load_config()
    cfg_hash = dict_fingerprint(dataclasses.asdict(cfg))
    if fm.get("config_hash") != cfg_hash:
        raise ValueError("Frozen config_hash mismatch against current config.")
    if (
        fm.get("feature_code_version") is not None
        and fm.get("feature_code_version") != compute_feature_code_version()
    ):
        raise ValueError(
            "Feature-generation code hash mismatch vs frozen epoch."
        )

    tables_raw = load_processed_tables(future_processed_dir)
    cgm_ev = np.asarray(tables_raw["cgm"]["event_utc"], dtype=np.int64)
    min_cutoff = int(fm["earliest_prospective_cutoff_epoch"])

    # UTC-aligned 5-minute grid strictly after embargo
    grid_start = ((min_cutoff // 300) + 1) * 300
    grid_end = int(cgm_ev[-1]) if len(cgm_ev) else min_cutoff
    grid_cutoffs = build_prespecified_prediction_schedule(
        grid_start, grid_end, step_sec=300
    )

    if len(grid_cutoffs) == 0:
        research = load_research_manifest(fdir)
        out = {
            "status": "NO_POST_FREEZE_DATA_AVAILABLE",
            "sufficiency_status": "NO_POST_FREEZE_DATA_AVAILABLE",
            "earliest_prospective_cutoff_utc": fm[
                "earliest_prospective_cutoff_utc"
            ],
            "n_post_freeze_cutoffs": 0,
            "opportunity_accounting": {"total_scheduled": 0},
            "results": {},
            "chronos_restoration": (
                validate_restored_probe(research)
                if research is not None
                else None
            ),
            "evidence_criteria": {
                name: {
                    "passed": False,
                    "detail": (
                        "No post-embargo cutoff. The historical holdout "
                        "is not a prospective score."
                    ),
                }
                for name in EVIDENCE_CRITERIA
            },
            "historical_holdout_is_not_prospective": True,
        }
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(
            "# Phase 1.4 Prospective Evaluation Report\n\n"
            f"- **Status:** `{out['status']}`\n"
            "- One model at one horizon cannot mark evidence sufficient.\n"
            "- Historical holdout scores are not prospective predictions.\n"
            f"- **Criteria:** `{out['evidence_criteria']}`\n"
            f"- **Earliest Eligible Cutoff:** "
            f"`{out['earliest_prospective_cutoff_utc']}`\n"
            "- **Eligible Scheduled Opportunities Found:** 0\n",
            encoding="utf-8",
        )
        return out

    sc_dict = fm["scenario"]
    scenario = AvailabilityScenario(**sc_dict)
    t_proj = apply_availability_scenario(tables_raw, scenario)
    cache_dir = Path(future_processed_dir).parent / "cache"
    data_fp = compute_dataset_fingerprint(tables_raw)
    x_mat, names, _, _ = build_or_load_cached_features(
        cache_dir,
        data_fp,
        t_proj,
        grid_cutoffs,
        cfg,
        scenario,
        tuple(fm["required_feature_groups"]),
        allow_public_synthetic=allow_public_synthetic,
    )
    if names != list(fm["feature_names"]):
        raise ValueError("Prospective feature schema mismatch vs frozen model.")

    targets = build_targets(t_proj, grid_cutoffs, x_mat, names)
    bg_idx = names.index("bg_now")
    roc_idx = names.index("bg_roc_15m")
    pers = PersistenceModel(bg_idx)
    eval_results: dict[int, dict[str, Any]] = {}
    accounting: dict[int, dict[str, int]] = {}
    crit = fm.get("sufficiency_criteria", {})
    min_days = float(crit.get("min_observation_days", 14.0))
    min_rows = int(crit.get("min_eval_rows", 2000))
    obs_days = (int(grid_cutoffs[-1]) - int(grid_cutoffs[0])) / 86400.0

    for entry in fm["models"]:
        h = int(entry["horizon_min"])
        loaded = load_frozen_bundle(
            fdir / entry["artifact_path"],
            fdir / entry["manifest_path"],
            cfg,
            expected_config_hash=cfg_hash,
            expected_feature_names=names,
        )
        y = targets[f"y_bg_{h}m"]
        matured = (grid_cutoffs + h * 60) <= grid_end
        unmatured_cnt = int(np.sum(~matured))
        missing_out_cnt = int(np.sum(matured & np.isnan(y)))
        valid_out = matured & ~np.isnan(y)

        try:
            pt, lo_c, hi_c, ab, _ = loaded.predict(x_mat)
            pred_fail = 0
        except Exception:  # noqa: BLE001
            pred_fail = len(grid_cutoffs)
            accounting[h] = {
                "total_scheduled": len(grid_cutoffs),
                "usable_input": 0,
                "successful_predictions": 0,
                "abstentions": len(grid_cutoffs),
                "missing_outcomes": missing_out_cnt,
                "unmatured_outcomes": unmatured_cnt,
                "prediction_failures": pred_fail,
            }
            continue

        usable_mask = ~ab
        succ_mask = valid_out & usable_mask
        accounting[h] = {
            "total_scheduled": len(grid_cutoffs),
            "usable_input": int(np.sum(usable_mask)),
            "successful_predictions": int(np.sum(succ_mask)),
            "abstentions": int(np.sum(ab)),
            "missing_outcomes": missing_out_cnt,
            "unmatured_outcomes": unmatured_cnt,
            "prediction_failures": pred_fail,
        }
        if int(np.sum(succ_mask)) < 25:
            continue

        m_dict = compute_forecast_metrics(
            y[valid_out],
            pt[valid_out],
            lo_c[valid_out],
            hi_c[valid_out],
            ab[valid_out],
        )
        pt_p, _, _ = pers.predict_quantiles(x_mat[valid_out])
        pt_d, _, _ = DampedLinearTrendModel(
            bg_idx, roc_idx, h
        ).predict_quantiles(x_mat[valid_out])
        m_dict["skill_vs_persistence"] = paired_skill_bootstrap(
            y[valid_out], pt[valid_out], pt_p, ~ab[valid_out]
        )
        m_dict["skill_vs_damped_trend"] = paired_skill_bootstrap(
            y[valid_out], pt[valid_out], pt_d, ~ab[valid_out]
        )
        eval_results.setdefault(h, {})[entry["model_family"]] = m_dict

    # Matched RidgeAR comparison on each horizon
    for h, models_map in eval_results.items():
        if "RidgeAR" in models_map:
            y = targets[f"y_bg_{h}m"]
            matured = (grid_cutoffs + h * 60) <= grid_end
            valid_out = matured & ~np.isnan(y)
            ridge_entry = next(
                e
                for e in fm["models"]
                if int(e["horizon_min"]) == h and e["model_family"] == "RidgeAR"
            )
            r_bundle = load_frozen_bundle(
                fdir / ridge_entry["artifact_path"],
                fdir / ridge_entry["manifest_path"],
                cfg,
                expected_config_hash=cfg_hash,
                expected_feature_names=names,
            )
            pt_r, _, _, ab_r, _ = r_bundle.predict(x_mat[valid_out])
            for fam, fam_entry in [
                (
                    f,
                    next(
                        e
                        for e in fm["models"]
                        if int(e["horizon_min"]) == h and e["model_family"] == f
                    ),
                )
                for f in models_map
                if f != "RidgeAR"
            ]:
                fb = load_frozen_bundle(
                    fdir / fam_entry["artifact_path"],
                    fdir / fam_entry["manifest_path"],
                    cfg,
                    expected_config_hash=cfg_hash,
                    expected_feature_names=names,
                )
                pt_f, _, _, ab_f, _ = fb.predict(x_mat[valid_out])
                models_map[fam]["skill_vs_ridge_ar"] = paired_skill_bootstrap(
                    y[valid_out],
                    pt_f,
                    pt_r,
                    (~ab_f) & (~ab_r),
                )

    judged = assess_evidence_sufficiency(
        obs_days, min_days, min_rows, accounting, eval_results
    )
    evidence_criteria = judged["criteria"]
    max_succ = max(
        (v["successful_predictions"] for v in accounting.values()), default=0
    )
    if not eval_results:
        suff_status = (
            "INSUFFICIENT_MATURED_OUTCOMES"
            if obs_days < 1.0
            else "POST_FREEZE_DATA_ACCUMULATING"
        )
    elif obs_days < min_days or max_succ < min_rows:
        suff_status = "POST_FREEZE_DATA_ACCUMULATING"
    else:
        suff_status = judged["status"]

    research = load_research_manifest(fdir)
    restoration = (
        validate_restored_probe(research) if research is not None else None
    )
    out = {
        "status": "EVALUATION_EXECUTED",
        "sufficiency_status": suff_status,
        "chronos_restoration": restoration,
        "earliest_prospective_cutoff_utc": fm[
            "earliest_prospective_cutoff_utc"
        ],
        "n_post_freeze_cutoffs": len(grid_cutoffs),
        "observation_days": round(obs_days, 2),
        "opportunity_accounting": accounting,
        "results": eval_results,
        "evidence_criteria": evidence_criteria,
        "historical_holdout_is_not_prospective": True,
        "single_horizon_cannot_pass": True,
    }
    lines = [
        "# Phase 1.4 Prospective Evaluation Report",
        "",
        f"- **Execution Status:** `{out['status']}`",
        f"- **Evidence Sufficiency:** `{suff_status}`",
        "- One model at one horizon cannot mark evidence sufficient.",
        "- Historical holdout scores are not prospective predictions.",
        f"- **Criteria:** `{evidence_criteria}`",
        f"- **Earliest Eligible Cutoff:** "
        f"`{out['earliest_prospective_cutoff_utc']}`",
        f"- **Scheduled 5-Min Opportunities:** {len(grid_cutoffs):,} "
        f"({out['observation_days']} days)",
        "",
    ]
    for h, models_map in sorted(eval_results.items()):
        lines.extend(
            [
                f"## Horizon {h}m",
                f"- Accounting: {accounting.get(h, {})}",
                (
                    "| Model | n_eval | MAE | RMSE | PI90 Cov % | "
                    "Skill vs Persist | Skill vs RidgeAR |"
                ),
                "| --- | ---: | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for fam, m in models_map.items():
            sk_p = m.get("skill_vs_persistence", {})
            sk_ps = (
                f"{sk_p['skill_pct']}% "
                f"[{sk_p['ci95_lo_pct']}%, {sk_p['ci95_hi_pct']}%]"
                if "skill_pct" in sk_p
                else "-"
            )
            sk_r = m.get("skill_vs_ridge_ar", {})
            sk_rs = (
                f"{sk_r['skill_pct']}% "
                f"[{sk_r['ci95_lo_pct']}%, {sk_r['ci95_hi_pct']}%]"
                if "skill_pct" in sk_r
                else "-"
            )
            lines.append(
                f"| {fam} | {m['n_eval']:,} | {m['mae']} | {m['rmse']} | "
                f"{m['pi90_coverage_pct']}% | {sk_ps} | {sk_rs} |"
            )
        lines.append("")
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text("\n".join(lines), encoding="utf-8")
    return out
