"""Forecast objectives, scores, and capacity / fit diagnoses.

Short, extended, shared, and horizon-weighted heads all score the same
glucose outcomes. Delta heads are reconstructed to mg/dL before scoring.
Holdout columns are not an input to selection.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.phase17.lightgbm_trajectories import _score_split
from ml_research.phase17.protocol import (
    PREVIOUSLY_INSPECTED_DEVELOPMENT,
    ProtocolIdentity,
)

HORIZON_STEPS = 48
STEP_MINUTES = 5
REPORT_MINUTES: tuple[int, ...] = (15, 30, 60, 120, 180, 240)
ALL_INDICES: tuple[int, ...] = tuple(range(HORIZON_STEPS))
SHORT_INDICES: tuple[int, ...] = (2, 5, 11)
EXTENDED_INDICES: tuple[int, ...] = (23, 35, 47)
SHORT_MINUTES: tuple[int, ...] = (15, 30, 60)
EXTENDED_MINUTES: tuple[int, ...] = (120, 180, 240)
WINDOW_ID = "bounded_recent_60d_stride_6"
CLEAR_DEV_GAIN_MGDL = 1.0
MILLION_MIN_PARAMS = 900_000
LARGE_TIER_MIN_PARAMS = 2_000_000
OVERFIT_GAP_MGDL = 5.0
CONTEXT_GAIN_MGDL = 1.0

# Prespecified. Not tuned on development or holdout.
ENDPOINT_EMPHASIS: dict[int, float] = {
    15: 2.0,
    30: 3.0,
    60: 3.0,
    120: 2.0,
    180: 2.0,
    240: 2.0,
}


def endpoint_weights() -> np.ndarray:
    weights = np.ones(HORIZON_STEPS, dtype=np.float32)
    for minute, weight in ENDPOINT_EMPHASIS.items():
        weights[minute // STEP_MINUTES - 1] = np.float32(weight)
    return weights


def objective_indices(mode: str) -> tuple[int, ...]:
    if mode == "short":
        return SHORT_INDICES
    if mode == "extended":
        return EXTENDED_INDICES
    if mode in {"shared", "weighted"}:
        return ALL_INDICES
    raise ValueError(f"Unknown objective mode {mode}.")


def objective_loss_weights(mode: str) -> np.ndarray:
    indices = objective_indices(mode)
    if mode == "weighted":
        return endpoint_weights()
    return np.ones(len(indices), dtype=np.float32)


def wave2b_protocol(contract: str, split_id: str) -> ProtocolIdentity:
    """Same origins as Wave 1. Eligibility records the sequence contract."""
    return PREVIOUSLY_INSPECTED_DEVELOPMENT.derive(
        split_id=split_id,
        window_id=WINDOW_ID,
        origin_stride_steps=6,
        horizon_steps=HORIZON_STEPS,
        input_contract=f"sequence_{contract}",
        eligibility_id=f"wave2b_matched_{contract}",
        cohort_rule="same_bounded_origins_finite_glucose_targets",
    )


def finite_mae(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, int]:
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    count = int(np.sum(finite))
    if count == 0:
        return float("nan"), 0
    err = np.abs(y_pred[finite] - y_true[finite])
    return float(np.mean(err)), count


def score_prediction(
    targets: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
    contract: str,
    split_id: str,
    emitted_indices: tuple[int, ...],
) -> dict[str, Any]:
    """Endpoint and trajectory MAE. Unemitted horizons are NOT_PROVIDED."""
    protocol = wave2b_protocol(contract, split_id)
    scored = _score_split(targets, prediction, mask, protocol, contract)
    emitted = set(emitted_indices)
    for minute in REPORT_MINUTES:
        step = minute // STEP_MINUTES - 1
        if step not in emitted:
            scored[str(minute)] = {
                "status": "NOT_PROVIDED",
                "mae": None,
                "n_eval": 0,
            }
    full = len(emitted) == HORIZON_STEPS
    scored["full_trajectory"] = (
        scored["trajectory"]
        if full
        else {"status": "NOT_PROVIDED", "mae": None}
    )
    if not full:
        scored["emitted_trajectory"] = scored["trajectory"]
    return scored


def endpoint_maes(scored: dict[str, Any]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for minute in REPORT_MINUTES:
        row = scored[str(minute)]
        mae = row.get("mae")
        out[str(minute)] = None if mae is None else float(mae)
    return out


def macro_mae(
    endpoints: dict[str, float | None], minutes: tuple[int, ...]
) -> float:
    values = [endpoints[str(minute)] for minute in minutes]
    finite = [value for value in values if value is not None]
    if not finite:
        return float("nan")
    return float(np.mean(finite))


def raw_endpoint_mae(
    targets: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
    minute: int,
) -> tuple[float, int]:
    step = minute // STEP_MINUTES - 1
    return finite_mae(targets[mask, step], prediction[mask, step])


def select_best(
    rows: list[dict[str, Any]], key: str = "dev_path_mae"
) -> dict[str, Any]:
    """Lowest development score. Holdout fields are ignored."""
    usable = [
        row
        for row in rows
        if row.get(key) is not None and np.isfinite(row[key])
    ]
    if not usable:
        raise RuntimeError(f"No finite {key} to select.")
    return min(usable, key=lambda row: float(row[key]))


def larger_tier_warranted(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Open the 2M-5M tier only after a clear 1 mg/dL development gain."""
    smaller = [
        row
        for row in rows
        if int(row["params"]) < MILLION_MIN_PARAMS
        and row.get("dev_path_mae") is not None
        and np.isfinite(row["dev_path_mae"])
    ]
    million = [
        row
        for row in rows
        if MILLION_MIN_PARAMS <= int(row["params"]) < LARGE_TIER_MIN_PARAMS
        and row.get("dev_path_mae") is not None
        and np.isfinite(row["dev_path_mae"])
    ]
    if not smaller or not million:
        return {
            "allowed": False,
            "reason": "missing_tier",
            "threshold_mgdl": CLEAR_DEV_GAIN_MGDL,
        }
    best_small = min(smaller, key=lambda row: float(row["dev_path_mae"]))
    best_million = min(million, key=lambda row: float(row["dev_path_mae"]))
    gain = float(best_small["dev_path_mae"]) - float(
        best_million["dev_path_mae"]
    )
    allowed = gain >= CLEAR_DEV_GAIN_MGDL
    return {
        "allowed": allowed,
        "gain_mgdl": gain,
        "best_smaller_tier": best_small.get("tier"),
        "best_million_tier": best_million.get("tier"),
        "best_smaller_mae": float(best_small["dev_path_mae"]),
        "best_million_mae": float(best_million["dev_path_mae"]),
        "threshold_mgdl": CLEAR_DEV_GAIN_MGDL,
        "reason": "clear_dev_gain" if allowed else "gain_below_threshold",
    }


def curve_diagnosis(
    curve: list[dict[str, float]],
    train_mae: float,
    dev_mae: float,
    stopped_early: bool,
    epochs_ran: int,
    max_epochs: int,
) -> dict[str, Any]:
    """Separate a generalization gap from an epoch cap that is still falling."""
    gap = float(dev_mae) - float(train_mae)
    tags: list[str] = []
    if np.isfinite(gap) and gap >= OVERFIT_GAP_MGDL:
        tags.append("overfitting")
    losses = [float(row["train_loss"]) for row in curve]
    still_falling = False
    if len(losses) >= 3 and losses[-3] > 0:
        still_falling = losses[-1] < losses[-3] * 0.98
    hit_cap = (not stopped_early) and epochs_ran >= max_epochs
    if hit_cap and still_falling and gap < OVERFIT_GAP_MGDL:
        tags.append("underfitting_stopped_by_epoch_cap")
    if stopped_early and gap < OVERFIT_GAP_MGDL:
        tags.append("early_stopped_without_large_generalization_gap")
    if not tags:
        tags.append("no_dominant_fit_failure")
    return {
        "tags": tags,
        "train_path_mae": train_mae,
        "dev_path_mae": dev_mae,
        "generalization_gap_mgdl": gap,
    }


def context_contrast(cgm_mae: float, contextual_mae: float) -> dict[str, Any]:
    gap = float(cgm_mae) - float(contextual_mae)
    if gap >= CONTEXT_GAIN_MGDL:
        tag = "contextual_inputs_help"
    elif gap <= -CONTEXT_GAIN_MGDL:
        tag = "cgm_only_better"
    else:
        tag = "limited_input_gain"
    return {
        "tag": tag,
        "cgm_minus_contextual_mgdl": gap,
        "threshold_mgdl": CONTEXT_GAIN_MGDL,
    }


def capacity_contrast(smaller_mae: float, larger_mae: float) -> dict[str, Any]:
    gain = float(smaller_mae) - float(larger_mae)
    if gain >= CLEAR_DEV_GAIN_MGDL:
        tag = "capacity_helps"
    else:
        tag = "capacity_not_limiting"
    return {
        "tag": tag,
        "gain_mgdl": gain,
        "threshold_mgdl": CLEAR_DEV_GAIN_MGDL,
    }


def inner_fit_val_indices(
    origins: np.ndarray,
    train_mask: np.ndarray,
    *,
    purge_hours: float = 30.0,
    val_hours: float = 72.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Chronological fit / validation cut inside the training split.

    The gap is the purge. Development and holdout are not in either index.
    """
    origins = np.asarray(origins, dtype=np.int64)
    train_idx = np.flatnonzero(np.asarray(train_mask, dtype=bool))
    if train_idx.size < 20:
        raise RuntimeError("Train split is too small for an inner purge.")
    end = int(origins[train_idx[-1]])
    val_start = end - int(val_hours * 3600)
    fit_end = val_start - int(purge_hours * 3600)
    fit = train_idx[origins[train_idx] <= fit_end]
    val = train_idx[origins[train_idx] >= val_start]
    if fit.size < 16 or val.size < 8:
        raise RuntimeError(
            f"Inner split is too small: fit={fit.size}, val={val.size}."
        )
    gap = int(origins[val[0]]) - int(origins[fit[-1]])
    if gap < int(purge_hours * 3600):
        raise RuntimeError("Inner validation is not purged from the fit rows.")
    return fit.astype(np.int64), val.astype(np.int64)
