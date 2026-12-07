"""Executable frozen-model freeze & post-cutoff prospective evaluation."""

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
from ml_research.cache import build_or_load_cached_features
from ml_research.calibration import AbstentionGate, SplitConformalCalibrator
from ml_research.config import Phase1Config, load_config
from ml_research.evaluation import (
    compute_forecast_metrics,
    make_chronological_splits,
    paired_skill_bootstrap,
)
from ml_research.ingest import load_processed_tables
from ml_research.manifest import current_git_commit
from ml_research.models import (
    LightGBMForecaster,
    PersistenceModel,
    ResidualOverStatisticalModel,
    RidgeARModel,
)
from ml_research.privacy import assert_private_output_path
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
) -> dict[str, Any]:
    """Train & freeze RidgeAR, LightGBM_Direct, and LightGBM_Over_RidgeAR."""
    fdir = assert_private_output_path(
        freeze_dir, allow_public_synthetic=allow_public_synthetic
    )
    fdir.mkdir(parents=True, exist_ok=True)
    cfg = config or load_config()
    tables_raw = load_processed_tables(processed_dir)
    cgm_ev = np.asarray(tables_raw["cgm"]["event_utc"], dtype=np.int64)
    if len(cgm_ev) == 0:
        raise ValueError("Cannot freeze models on empty CGM dataset.")

    dev_last_epoch = int(cgm_ev[-1])
    t_proj = apply_availability_scenario(tables_raw, scenario)
    cache_dir = Path(processed_dir).parent / "cache"
    data_fp = dict_fingerprint({"n_cgm": len(cgm_ev)})
    x_mat, names, _, _ = build_or_load_cached_features(
        cache_dir,
        data_fp,
        t_proj,
        cgm_ev,
        cfg,
        scenario,
        CHAMPION_GROUPS,
        allow_public_synthetic=allow_public_synthetic,
    )
    targets = build_targets(t_proj, cgm_ev, x_mat, names)
    splits = make_chronological_splits(
        cgm_ev,
        purge_gap_hours=cfg.splits.purge_gap_hours,
        train_frac=cfg.splits.train_frac,
        cal_frac=cfg.splits.cal_frac,
    )

    cfg_hash = dict_fingerprint(dataclasses.asdict(cfg))
    frozen_entries: list[dict[str, Any]] = []
    max_parity_diff = 0.0

    for h in horizons:
        y = targets[f"y_bg_{h}m"]
        tr = splits.train_mask & ~np.isnan(y)
        ca = splits.cal_mask & ~np.isnan(y)
        if int(np.sum(tr)) < 60 or int(np.sum(ca)) < 25:
            continue

        tr_last_utc = _iso_utc(int(cgm_ev[tr][-1]))
        ca_last_utc = _iso_utc(int(cgm_ev[ca][-1]))
        max_w = cfg.abstention.max_pi90_width_mgdl.get(h)
        gate = AbstentionGate(
            cfg, requires_insulin=False, max_width_mgdl=max_w
        ).fit_ood_reference(x_mat[tr], names)
        abs_ca, _ = gate.evaluate(x_mat[ca], names)

        for fam, mdl_cls, saver in (
            ("RidgeAR", RidgeARModel, save_ridge_ar_bundle),
            ("LightGBM", LightGBMForecaster, save_lightgbm_bundle),
            (
                "LightGBM_Over_RidgeAR",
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
            # Immediate round-trip parity check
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
                    "horizon_min": h,
                    "artifact_path": str(art_p.name),
                    "manifest_path": str(man_p.name),
                    "roundtrip_max_abs_diff": diff,
                }
            )

    freeze_manifest = {
        "freeze_version": "phase1.3_v1",
        "code_commit": current_git_commit(),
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
        "max_roundtrip_parity_diff": max_parity_diff,
        "models": frozen_entries,
        "prohibited_for_treatment": True,
    }
    fm_path = fdir / "freeze_manifest.json"
    fm_path.write_text(json.dumps(freeze_manifest, indent=2), encoding="utf-8")
    return freeze_manifest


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

    tables_raw = load_processed_tables(future_processed_dir)
    cgm_ev = np.asarray(tables_raw["cgm"]["event_utc"], dtype=np.int64)
    min_cutoff = int(fm["earliest_prospective_cutoff_epoch"])
    post_mask = cgm_ev > min_cutoff

    if int(np.sum(post_mask)) < 25:
        out = {
            "status": "NO_POST_FREEZE_DATA_AVAILABLE",
            "earliest_prospective_cutoff_utc": fm[
                "earliest_prospective_cutoff_utc"
            ],
            "n_post_freeze_cutoffs": int(np.sum(post_mask)),
            "results": {},
        }
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(
            "# Phase 1.3 Prospective Evaluation Report\n\n"
            f"- **Status:** `{out['status']}`\n"
            f"- **Earliest Eligible Cutoff:** "
            f"`{out['earliest_prospective_cutoff_utc']}`\n"
            f"- **Eligible Post-Freeze Cutoffs Found:** "
            f"{out['n_post_freeze_cutoffs']}\n",
            encoding="utf-8",
        )
        return out

    sc_dict = fm["scenario"]
    scenario = AvailabilityScenario(**sc_dict)
    t_proj = apply_availability_scenario(tables_raw, scenario)
    cache_dir = Path(future_processed_dir).parent / "cache"
    data_fp = dict_fingerprint({"n_cgm": len(cgm_ev), "prospective": True})
    x_mat, names, _, _ = build_or_load_cached_features(
        cache_dir,
        data_fp,
        t_proj,
        cgm_ev,
        cfg,
        scenario,
        tuple(fm["required_feature_groups"]),
        allow_public_synthetic=allow_public_synthetic,
    )
    if names != list(fm["feature_names"]):
        raise ValueError("Prospective feature schema mismatch vs frozen model.")

    targets = build_targets(t_proj, cgm_ev, x_mat, names)
    bg_idx = names.index("bg_now")
    pers = PersistenceModel(bg_idx)
    eval_results: dict[int, dict[str, Any]] = {}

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
        valid = post_mask & ~np.isnan(y)
        if int(np.sum(valid)) < 25:
            continue
        pt, lo_c, hi_c, ab, _ = loaded.predict(x_mat[valid])
        m_dict = compute_forecast_metrics(y[valid], pt, lo_c, hi_c, ab)
        pt_p, _, _ = pers.predict_quantiles(x_mat[valid])
        m_dict["skill_vs_persistence"] = paired_skill_bootstrap(
            y[valid], pt, pt_p, ~ab
        )
        eval_results.setdefault(h, {})[entry["model_family"]] = m_dict

    out = {
        "status": "PROSPECTIVE_EVALUATION_COMPLETE",
        "earliest_prospective_cutoff_utc": fm[
            "earliest_prospective_cutoff_utc"
        ],
        "n_post_freeze_cutoffs": int(np.sum(post_mask)),
        "results": eval_results,
    }
    lines = [
        "# Phase 1.3 Prospective Evaluation Report",
        "",
        f"- **Status:** `{out['status']}`",
        f"- **Earliest Eligible Cutoff:** "
        f"`{out['earliest_prospective_cutoff_utc']}`",
        f"- **Eligible Post-Freeze Cutoffs:** {out['n_post_freeze_cutoffs']:,}",
        "",
    ]
    for h, models_map in sorted(eval_results.items()):
        lines.extend(
            [
                f"## Horizon {h}m",
                (
                    "| Model | n_eval | MAE | RMSE | PI90 Cov % | "
                    "Skill vs Persist |"
                ),
                "| --- | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for fam, m in models_map.items():
            sk = m.get("skill_vs_persistence", {})
            sk_s = (
                f"{sk['skill_pct']}% "
                f"[{sk['ci95_lo_pct']}%, {sk['ci95_hi_pct']}%]"
                if "skill_pct" in sk
                else "-"
            )
            lines.append(
                f"| {fam} | {m['n_eval']:,} | {m['mae']} | {m['rmse']} | "
                f"{m['pi90_coverage_pct']}% | {sk_s} |"
            )
        lines.append("")
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text("\n".join(lines), encoding="utf-8")
    return out
