"""Refit the missing LightGBM pieces on the original training rows.

Independent boosters may be recovered from the persisted text. The
horizon-conditioned booster, residual boosters, Ridge coefficients, and
per-horizon weights are fit with the Phase 1.8 configuration. Holdout
rows are not an input.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.phase17.lightgbm_trajectories import (
    HORIZON_STEPS,
    _ensemble_weights,
    _fit_conditioned,
    _fit_independent,
    _fit_residual,
    _predict_conditioned,
    _predict_independent,
    _predict_residual,
    wave1_bounded_config,
)
from ml_research.phase18.lightgbm_broad import blend_recent
from ml_research.phase19.graph import (
    booster_from_text,
    booster_text,
    graph_from_parts,
    predict_blend,
    residual_payload,
)


def _positions(n_rows: int, rows: np.ndarray) -> np.ndarray:
    chosen = np.asarray(rows, dtype=np.int64)
    if chosen.size and (np.any(chosen < 0) or np.any(chosen >= n_rows)):
        raise ValueError("Row index is outside the feature matrix.")
    return chosen


def assert_disjoint(left: np.ndarray, right: np.ndarray, label: str) -> int:
    """Return the overlap count and reject a non-zero overlap."""
    if left.size == 0 or right.size == 0:
        return 0
    overlap = int(np.intersect1d(left, right).size)
    if overlap:
        raise ValueError(f"{label} overlaps by {overlap} rows.")
    return overlap


def predict_recovered_independent(
    texts: list[str | None], features: np.ndarray
) -> np.ndarray:
    """Predict with recovered boosters, one horizon at a time."""
    out = np.full((features.shape[0], HORIZON_STEPS), np.nan, dtype=np.float64)
    matrix = np.asarray(features, dtype=np.float32)
    for step, text in enumerate(texts):
        if text is None:
            continue
        booster = booster_from_text(text)
        out[:, step] = np.asarray(booster.predict(matrix), dtype=np.float64)
    return out


def fit_parent_graph(
    features: np.ndarray,
    targets: np.ndarray,
    fit_rows: np.ndarray,
    weight_rows: np.ndarray,
    feature_names: list[str],
    *,
    recovered_independent: list[str | None] | None = None,
) -> dict[str, Any]:
    """Fit or recover one parent ensemble. Weights see ``weight_rows`` only."""
    matrix = np.asarray(features, dtype=np.float64)
    truth = np.asarray(targets, dtype=np.float64)
    fit = _positions(matrix.shape[0], fit_rows)
    inner = _positions(matrix.shape[0], weight_rows)
    assert_disjoint(fit, inner, "Weight rows")
    if matrix.shape[0] != truth.shape[0] or truth.shape[1] != HORIZON_STEPS:
        raise ValueError("Features and 48-step targets must share rows.")
    if len(feature_names) != matrix.shape[1]:
        raise ValueError("Feature names do not match the matrix width.")
    config = wave1_bounded_config()
    n_rows = matrix.shape[0]
    train = np.zeros(n_rows, dtype=bool)
    train[fit] = True
    dev = np.zeros(n_rows, dtype=bool)
    dev[inner] = True
    if recovered_independent is None:
        fitted = _fit_independent(matrix, truth, train, config)
        texts = [
            None if model is None else booster_text(model) for model in fitted
        ]
    else:
        if len(recovered_independent) != HORIZON_STEPS:
            raise ValueError("Recovered boosters must cover 48 horizons.")
        texts = list(recovered_independent)
        pred_i = np.full((n_rows, HORIZON_STEPS), np.nan, dtype=np.float64)
        pred_i[inner] = predict_recovered_independent(texts, matrix[inner])
    conditioned = _fit_conditioned(matrix, truth, train, config)
    residual_models, keep = _fit_residual(matrix, truth, train, config)
    # Weights use the inner rows only. The holdout is predicted later,
    # from the reloaded graph, not from these fit-time arrays.
    pred_c = np.full((n_rows, HORIZON_STEPS), np.nan, dtype=np.float64)
    pred_r = np.full((n_rows, HORIZON_STEPS), np.nan, dtype=np.float64)
    pred_c[inner] = _predict_conditioned(conditioned, matrix[inner])
    pred_r[inner] = _predict_residual(residual_models, matrix[inner], keep)
    if recovered_independent is None:
        pred_i = np.full((n_rows, HORIZON_STEPS), np.nan, dtype=np.float64)
        pred_i[inner] = _predict_independent(fitted, matrix[inner])
    weights, source = _ensemble_weights(
        [pred_i, pred_c, pred_r], truth, dev
    )
    residual = [
        None if model is None else residual_payload(model)
        for model in residual_models
    ]
    conditioned_text = (
        None if conditioned is None else booster_text(conditioned)
    )
    graph = graph_from_parts(
        feature_names=feature_names,
        independent_text=texts,
        conditioned_text=conditioned_text,
        residual=residual,
        residual_keep=keep,
        weights=weights,
        weight_source=source,
    )
    return {
        "graph": graph,
        "predictions": {
            "independent": pred_i,
            "conditioned": pred_c,
            "residual": pred_r,
        },
        "fit_rows": fit,
        "weight_rows": inner,
        "config": config.as_dict(),
        "recovered_independent": recovered_independent is not None,
    }


def blend_parents(
    broad: np.ndarray,
    recent: np.ndarray,
    targets: np.ndarray,
    weight_rows: np.ndarray,
) -> dict[str, Any]:
    """Per-horizon simplex blend. ``weight_rows`` already exclude both fits."""
    mixed, weights, source = blend_recent(
        np.asarray(broad, dtype=np.float64),
        np.asarray(recent, dtype=np.float64),
        np.asarray(targets, dtype=np.float64),
        np.asarray(weight_rows, dtype=np.int64),
    )
    replay = predict_blend(broad, recent, weights)
    return {
        "prediction": mixed,
        "weights": np.asarray(weights, dtype=np.float64),
        "weight_source": source,
        "replay": replay,
    }
