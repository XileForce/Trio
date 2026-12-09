"""Retained LightGBM trajectories on masked treatment columns.

Ensemble weights are fit on the inner validation slice, not on the
calibration period and not on the holdout. Unlogged meals and incomplete
insulin streams stay missing. They are not stored as zero intake or
zero delivery.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import nnls

from ml_research.features import (
    FEATURE_GROUPS,
    build_feature_matrix,
    select_feature_columns,
)
from ml_research.phase17.lightgbm_trajectories import (
    HORIZON_STEPS,
    _ensemble_weights,
    _fit_conditioned,
    _fit_independent,
    _fit_residual,
    _predict_conditioned,
    _predict_ensemble,
    _predict_independent,
    _predict_residual,
    wave1_bounded_config,
)
from ml_research.phase18.masking import mask_unobserved_treatments

TrajectoryConfig = wave1_bounded_config


def masked_feature_contracts(
    tables: dict[str, dict[str, list[Any]]],
    origins: np.ndarray,
    config: Any,
) -> tuple[dict[str, np.ndarray], dict[str, list[str]], dict[str, float]]:
    """One feature build, then NaN for unlogged treatments."""
    matrix, names, _groups = build_feature_matrix(tables, origins, config)
    masked = mask_unobserved_treatments(matrix, names)
    cgm, cgm_names, _cgm_groups = select_feature_columns(
        masked, names, ("cgm_history",)
    )
    contextual, contextual_names, _ctx_groups = select_feature_columns(
        masked, names, FEATURE_GROUPS
    )
    meal_rate = _nan_rate(masked, names, "carbs_g_1h")
    insulin_rate = _nan_rate(masked, names, "basal_u_30m")
    rates = {
        "unlogged_meal_nan_fraction": meal_rate,
        "incomplete_insulin_nan_fraction": insulin_rate,
    }
    return (
        {
            "cgm_only": np.asarray(cgm, dtype=np.float64),
            "contextual": np.asarray(contextual, dtype=np.float64),
        },
        {"cgm_only": cgm_names, "contextual": contextual_names},
        rates,
    )


def _nan_rate(matrix: np.ndarray, names: list[str], column: str) -> float:
    if column not in names:
        return float("nan")
    values = matrix[:, names.index(column)]
    if values.size == 0:
        return float("nan")
    return round(float(np.mean(~np.isfinite(values))), 4)


def fit_retained_ensemble(
    features: np.ndarray,
    targets: np.ndarray,
    fit_rows: np.ndarray,
    weight_rows: np.ndarray,
) -> dict[str, Any]:
    """Direct 48-step ensemble. Weights see only ``weight_rows``."""
    n_rows = features.shape[0]
    train = _mask(n_rows, fit_rows)
    inner = _mask(n_rows, weight_rows)
    if int(np.sum(train & inner)):
        raise ValueError("Ensemble weights overlap the fit rows.")
    config = wave1_bounded_config()
    independent = _fit_independent(features, targets, train, config)
    conditioned = _fit_conditioned(features, targets, train, config)
    residual, columns = _fit_residual(features, targets, train, config)
    pred_i = _predict_independent(independent, features)
    pred_c = _predict_conditioned(conditioned, features)
    pred_r = _predict_residual(residual, features, columns)
    weights, source = _ensemble_weights(
        [pred_i, pred_c, pred_r], targets, inner
    )
    ensemble = _predict_ensemble([pred_i, pred_c, pred_r], weights)
    return {
        "ensemble": ensemble,
        "weight_source": source,
        "weights": np.asarray(weights, dtype=np.float64),
        "config": config.as_dict(),
        "models": {
            "independent": independent,
            "conditioned": conditioned,
            "residual": residual,
        },
    }


def blend_recent(
    broad: np.ndarray,
    recent: np.ndarray,
    targets: np.ndarray,
    weight_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Non-negative blend. ``weight_rows`` must already be out of both fits."""
    if broad.shape != recent.shape or broad.shape != targets.shape:
        raise ValueError("Blend inputs must share a row and horizon shape.")
    weights = np.full((HORIZON_STEPS, 2), 0.5, dtype=np.float64)
    source = "equal_weight"
    fitted = 0
    left = broad[weight_rows]
    right = recent[weight_rows]
    truth = targets[weight_rows]
    for step in range(HORIZON_STEPS):
        finite = np.isfinite(truth[:, step])
        finite &= np.isfinite(left[:, step]) & np.isfinite(right[:, step])
        if int(np.sum(finite)) < 5:
            continue
        design = np.column_stack(
            [left[finite, step], right[finite, step]]
        )
        coef, _residual = nnls(design, truth[finite, step])
        total = float(np.sum(coef))
        if total > 0.0:
            weights[step] = coef / total
            fitted += 1
    if fitted:
        source = "inner_val_nnls_simplex"
    mixed = np.full(broad.shape, np.nan, dtype=np.float64)
    for step in range(HORIZON_STEPS):
        finite = np.isfinite(broad[:, step]) & np.isfinite(recent[:, step])
        mixed[finite, step] = (
            weights[step, 0] * broad[finite, step]
            + weights[step, 1] * recent[finite, step]
        )
    return mixed, weights, source


def _mask(n_rows: int, rows: np.ndarray) -> np.ndarray:
    out = np.zeros(n_rows, dtype=bool)
    chosen = np.asarray(rows, dtype=np.int64)
    if np.any(chosen < 0) or np.any(chosen >= n_rows):
        raise ValueError("Row index is outside the feature matrix.")
    out[chosen] = True
    return out
