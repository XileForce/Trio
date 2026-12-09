"""Phase 1.10 Wave 3 failure audit. Exploratory, and not a refit.

Legacy prediction arrays are checksum-verified file bytes. They are not
phase110 content-addressed hits. This module does not train, does not
edit a frozen epoch, and does not change the inputs of the incumbent.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.phase16.screen_data import damped_path, persistence_path
from ml_research.phase18.paired import (
    error_summary,
    row_path_mae,
    time_block_ci,
)
from ml_research.phase110.paired_match import emitted_steps

ENGINEERING_DEFECT = "engineering_defect"
GENERALIZATION_FAILURE = "generalization_failure"
UNRESOLVED = "unresolved"
SENTINEL_MINUTES = 999.0
PRESPECIFIED_LINEAR_DAMP = 0.85
_SIX_HOURS = 6 * 3600
_FORBIDDEN_ATLAS = ("alcohol", "inferred_meal", "physiology")

# Blends and calibrators that consume the hybrid head. The frozen
# ensemble, the feature LSTM, and the tree models are not in this list.
HYBRID_DEPENDENTS = (
    "hybrid_lstm point and quantile caches",
    "enhanced_lgbm_plus_hybrid",
    "baseline_lgbm_plus_hybrid",
    "calibrators fit on a hybrid-member forecast",
)
RETAINED_ARTIFACTS = (
    "equal_weight_baseline",
    "contextual_lstm",
    "extended_lightgbm",
    "short_horizon_lightgbm",
    "feature_lstm",
    "enhanced_lightgbm",
    "phase19_baseline_epoch",
)
WORKOUT_FLAG_DEPENDENTS = (
    "contextual LSTM channel workout_observed",
    "feature LSTM, which keeps that channel",
    "hybrid sequence tower, which keeps that channel",
)


def incumbent_workout_observed(
    elapsed: np.ndarray, since: np.ndarray
) -> np.ndarray:
    """Production flag: 1 when elapsed or minutes-since is finite.

    This is the rule already used to build incumbent sequences. Calling
    it does not rewrite those sequences. A missing pair stays 0. A 0
    with a non-finite elapsed value is missing history, not inactivity.
    """
    left = np.asarray(elapsed, dtype=np.float64)
    right = np.asarray(since, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError("Workout elapsed and minutes-since differ.")
    return (np.isfinite(left) | np.isfinite(right)).astype(np.float64)


def describe_workout_flag(
    observed: np.ndarray, elapsed: np.ndarray
) -> dict[str, Any]:
    """Summarize a flag read. Does not relabel missing rows as rest."""
    flag = np.asarray(observed, dtype=np.float64)
    duration = np.asarray(elapsed, dtype=np.float64)
    if flag.shape != duration.shape:
        raise ValueError("Workout flag and elapsed differ in shape.")
    true = flag > 0.5
    missing_elapsed = ~np.isfinite(duration)
    coded_inactive = (flag <= 0.5) & np.isfinite(duration) & (duration == 0.0)
    return {
        "n": int(flag.size),
        "fraction_true": _rate(true),
        "fraction_true_with_elapsed_missing": _rate(true & missing_elapsed),
        "missing_coded_as_zero_elapsed": bool(np.any(coded_inactive)),
        "missing_is_inactivity": False,
        "incumbent_inputs_changed": False,
        "dependents": list(WORKOUT_FLAG_DEPENDENTS),
    }


def judge_hybrid_failure(evidence: dict[str, Any]) -> dict[str, Any]:
    """Separate a broken tabular scale from an era shift.

    The stored probe and the sentinel split are inputs. Nothing here is
    fit on them. A matched cache plus a sentinel whose scale collapsed
    to 1 is an engineering defect. A higher era error with ordinary
    scales and glucose-range forecasts is a generalization failure.
    """
    required = (
        "cache_max_abs",
        "sentinel_center",
        "sentinel_scale",
        "real_minutes_mae",
        "sentinel_row_mae",
        "stored_probe_mae",
        "tabular_missing_mae",
        "peer_mae",
        "peer_in_glucose_range",
        "predictions_in_glucose_range",
    )
    missing = [key for key in required if key not in evidence]
    if missing:
        return {
            "verdict": UNRESOLVED,
            "reason": "missing_evidence",
            "missing": missing,
            "invalidates": [],
        }
    cache = float(evidence["cache_max_abs"])
    if cache > 1.0:
        return _defect("cache_mismatch")
    sentinel = _collapsed_sentinel(
        float(evidence["sentinel_center"]),
        float(evidence["sentinel_scale"]),
    )
    real = float(evidence["real_minutes_mae"])
    at_sentinel = float(evidence["sentinel_row_mae"])
    drop = float(evidence["stored_probe_mae"]) - float(
        evidence["tabular_missing_mae"]
    )
    peer = float(evidence["peer_mae"])
    peer_ok = bool(evidence["peer_in_glucose_range"]) and peer < 40.0
    if (
        cache <= 1e-3
        and sentinel
        and real > at_sentinel + 50.0
        and drop > 50.0
        and peer_ok
        and not bool(evidence["predictions_in_glucose_range"])
    ):
        return _defect("collapsed_sentinel_scale")
    if (
        cache <= 1e-3
        and not sentinel
        and peer_ok
        and bool(evidence["predictions_in_glucose_range"])
        and real > peer + 5.0
    ):
        return {
            "verdict": GENERALIZATION_FAILURE,
            "reason": "era_shift_without_scale_collapse",
            "invalidates": [],
            "does_not_invalidate": list(RETAINED_ARTIFACTS),
        }
    return {
        "verdict": UNRESOLVED,
        "reason": "evidence_does_not_separate",
        "invalidates": [],
    }


def score_atlas(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    origins: np.ndarray,
    masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Counts, error, and a 6-hour block interval. No new labels."""
    for name in masks:
        lowered = name.lower()
        if any(token in lowered for token in _FORBIDDEN_ATLAS):
            raise ValueError(f"Atlas refuses an inferred label: {name}")
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    times = np.asarray(origins, dtype=np.int64)
    path_err = row_path_mae(truth, pred)
    total = float(np.nansum(path_err))
    out: dict[str, Any] = {}
    for name, mask in masks.items():
        use = np.asarray(mask, dtype=bool) & np.isfinite(path_err)
        n = int(np.sum(use))
        entry: dict[str, Any] = {"n_origins": n}
        if n == 0 or total <= 0.0:
            entry["status"] = "EMPTY"
            out[name] = entry
            continue
        entry["share_of_absolute_error"] = round(
            float(np.nansum(path_err[use]) / total), 4
        )
        entry["path"] = error_summary(truth[use], pred[use])
        entry["elapsed_6h"] = time_block_ci(
            path_err[use], times[use], _SIX_HOURS, n_boot=400, seed=42
        )
        out[name] = entry
    finite = np.isfinite(path_err)
    if int(np.sum(finite)) == 0 or total <= 0.0:
        return {"groups": out, "concentration": {"status": "EMPTY"}}
    cut = float(np.quantile(path_err[finite], 0.90))
    worst = finite & (path_err >= cut)
    return {
        "groups": out,
        "concentration": {
            "worst_decile_origin_fraction": 0.1,
            "share_of_absolute_error": round(
                float(np.nansum(path_err[worst]) / total), 4
            ),
        },
    }


def reference_forecasts(
    history: np.ndarray, observed: np.ndarray, horizon: int
) -> dict[str, np.ndarray]:
    """Persistence and the prespecified damped line. Neither is fit."""
    if float(PRESPECIFIED_LINEAR_DAMP) != 0.85:
        raise RuntimeError("The prespecified damp was changed.")
    return {
        "persistence": persistence_path(history, observed, horizon),
        "prespecified_linear": damped_path(
            history, observed, horizon, damp=PRESPECIFIED_LINEAR_DAMP
        ),
    }


def score_reference(
    y_true: np.ndarray, y_pred: np.ndarray, origins: np.ndarray
) -> dict[str, Any]:
    """Score the steps a forecast actually emits. Do not pad the rest."""
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    steps = emitted_steps(pred)
    full = tuple(range(truth.shape[1]))
    return {
        "emitted_steps": list(steps),
        "pooled_with_full_horizon": steps == full,
        "path": error_summary(truth, pred),
        "elapsed_6h": time_block_ci(
            row_path_mae(truth, pred),
            np.asarray(origins, dtype=np.int64),
            _SIX_HOURS,
            n_boot=400,
            seed=42,
        ),
    }


def assert_native_scenarios_separate(
    *, reconstructed: bool, pooled: bool
) -> None:
    """Native Trio scenarios are not rebuilt and not mixed into replay."""
    if reconstructed or pooled:
        raise RuntimeError(
            "Native Trio scenarios stay separate from this replay."
        )


def _collapsed_sentinel(center: float, scale: float) -> bool:
    return (
        abs(center - SENTINEL_MINUTES) < 1e-6 and abs(scale - 1.0) < 1e-9
    )


def _defect(reason: str) -> dict[str, Any]:
    return {
        "verdict": ENGINEERING_DEFECT,
        "reason": reason,
        "invalidates": list(HYBRID_DEPENDENTS),
        "does_not_invalidate": list(RETAINED_ARTIFACTS),
        "promoted": False,
        "retrained": False,
    }


def _rate(mask: np.ndarray) -> float | None:
    if mask.size == 0:
        return None
    return round(float(np.mean(mask)), 6)
