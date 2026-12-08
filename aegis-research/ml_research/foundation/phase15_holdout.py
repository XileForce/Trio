"""Finalist holdout, immutable Phase 1.5 freeze, and prospective check.

Ensemble weights come from the benchmark's development partitions.
The historical holdout is scored and then left out of every fit.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.config import Phase1Config
from ml_research.foundation.benchmark import run_phase14_foundation_benchmark
from ml_research.foundation.phase15_dev import holdout_operating_point
from ml_research.privacy import assert_private_output_path
from ml_research.prospective import (
    evaluate_frozen_future_export,
    freeze_champion_models,
)

FULL_ENSEMBLE = "Ensemble_LGB_Chronos"


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.floating):
        number = float(value)
        return None if not math.isfinite(number) else number
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def research_state_from_holdout(result: dict[str, Any]) -> dict[str, Any]:
    """30-minute full ensemble, fit before the holdout was scored."""
    states = result.get("horizon_states") or {}
    horizon = states.get("30") or states.get(30) or {}
    fitted = (horizon.get("fitted") or {}).get(FULL_ENSEMBLE)
    intervals = (horizon.get("intervals") or {}).get(FULL_ENSEMBLE) or {}
    if not fitted or "conformalized_residual" not in intervals:
        raise RuntimeError("Holdout result has no 30-minute ensemble to freeze")
    calls = result.get("chronos_calls") or {}
    return {
        "weights": _plain(fitted),
        "interval_method": "conformalized_residual",
        "interval_params": _plain(intervals["conformalized_residual"]),
        "operating_point": _plain(result.get("operating_point")),
        "chronos_restoration_max_abs": calls.get("restoration_max_abs"),
        "chronos_restoration_passed": calls.get("restoration_passed"),
        "prohibited_for_treatment": True,
    }


def synthesize_outcome(forecast_recommendation: str) -> dict[str, str]:
    """Keep the offline forecasting result and the mobile block distinct.

    Phase 1.5H already established that on-device Chronos is
    ``MOBILE_EXPORT_BLOCKED``. That deployment fact does not erase a
    holdout result, and a holdout result does not clear the phone.
    """
    allowed = {
        "RETAIN_CHRONOS_CHALLENGER",
        "CHRONOS_COMPLEMENTARY_VALUE_VERIFIED_OFFLINE",
        "RETAIN_LIGHTGBM_ONLY",
        "INSUFFICIENT_EVIDENCE",
    }
    research = (
        forecast_recommendation
        if forecast_recommendation in allowed
        else "INSUFFICIENT_EVIDENCE"
    )
    return {
        "outcome": research,
        "deployment": "MOBILE_EXPORT_BLOCKED",
        "deployment_source": "phase15h",
    }


def run_phase15_holdout_freeze(
    processed_dir: str | Path,
    models_dir: str | Path,
    report_md: str | Path,
    acceptance_md: str | Path,
    freeze_dir: str | Path,
    epoch_id: str,
    prospective_md: str | Path,
    config: Phase1Config,
) -> dict[str, Any]:
    """Score every holdout cutoff, freeze the epoch, then check the future."""
    point = holdout_operating_point()
    result = run_phase14_foundation_benchmark(
        processed_dir,
        models_dir,
        report_md,
        acceptance_md=acceptance_md,
        config=config,
        evaluation_mode="finalist",
        operating_point=point,
    )
    research = research_state_from_holdout(result)
    manifest = freeze_champion_models(
        processed_dir,
        freeze_dir,
        config,
        epoch_id=epoch_id,
        research_state=research,
    )
    epoch = Path(freeze_dir) / epoch_id
    bundle = (
        Path(models_dir)
        / "chronos_bundles"
        / f"chronos3_mini_ctx{point['context_len']}.chronos_manifest.json"
    )
    if bundle.exists():
        shutil.copyfile(bundle, epoch / bundle.name)
    prospective = evaluate_frozen_future_export(
        epoch,
        processed_dir,
        prospective_md,
        config,
    )
    decision = synthesize_outcome(str(result.get("recommendation")))
    summary = {
        **decision,
        "recommendation_rule": result.get("recommendation"),
        "evaluation_mode": result.get("evaluation_mode"),
        "best_context_len": result.get("best_context_len"),
        "operating_point": point,
        "total_sec": result.get("total_sec"),
        "peak_rss_mb": result.get("peak_rss_mb"),
        "peak_vram_mb": result.get("peak_vram_mb"),
        "marginal_chronos_contribution": _plain(
            result.get("marginal_chronos_contribution")
        ),
        "weights": _plain(result.get("weights")),
        "intervals": _plain(result.get("intervals")),
        "matrix": _plain(result.get("matrix")),
        "accounting": _plain(result.get("accounting")),
        "trio_era": _plain(result.get("trio_era")),
        "trio_interval_min": _plain(result.get("trio_interval_min")),
        "chronos_calls": _plain(result.get("chronos_calls")),
        "freeze_epoch": manifest.get("epoch_id"),
        "freeze_parity": manifest.get("max_roundtrip_parity_diff"),
        "freeze_restoration": manifest.get("phase15_restoration"),
        "prospective_status": prospective.get("status"),
        "prospective_sufficiency": prospective.get("sufficiency_status"),
        "prospective_criteria": prospective.get("evidence_criteria"),
        "n_post_freeze_cutoffs": prospective.get("n_post_freeze_cutoffs"),
        "holdout_scored": True,
        "holdout_used_for_fitting": False,
    }
    out = assert_private_output_path(
        Path(report_md).with_name("phase15_holdout_summary.json")
    )
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["outcome"] = decision["outcome"]
    summary["prospective_status"] = prospective.get("status")
    return summary
