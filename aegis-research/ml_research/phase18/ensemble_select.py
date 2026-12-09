"""Development-only ensemble weights for two or more full trajectories.

Fixed weights are one vector applied at every horizon. Horizon-specific
weights are a separate research fit. Both see only the selection rows.
The historical holdout is not an argument of the fit.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.phase17.ensembles import (
    SCHEME_NAMES,
    apply_horizon_weights,
    apply_scheme,
    fit_schemes,
    horizon_specific_weights,
    select_scheme,
)
from ml_research.phase18.paired import error_summary

HORIZON = 48


def _as_rows(n_rows: int, rows: np.ndarray) -> np.ndarray:
    mask = np.zeros(int(n_rows), dtype=bool)
    mask[np.asarray(rows, dtype=np.int64)] = True
    return mask


def fit_fixed_schemes(
    y_true: np.ndarray,
    paths: dict[str, np.ndarray],
    rows: np.ndarray,
) -> dict[str, Any]:
    """One convex bank, pooled across horizons, on ``rows`` only."""
    chosen = np.asarray(rows, dtype=np.int64)
    names = list(paths)
    blocks_y = [
        np.asarray(y_true, dtype=np.float64)[chosen, step]
        for step in range(HORIZON)
    ]
    blocks = {
        name: [
            np.asarray(paths[name], dtype=np.float64)[chosen, step]
            for step in range(HORIZON)
        ]
        for name in names
    }
    target = np.concatenate(blocks_y)
    columns = {
        name: np.concatenate(parts) for name, parts in blocks.items()
    }
    use = np.ones(target.shape[0], dtype=bool)
    return fit_schemes(target, columns, use)


def apply_fixed_scheme(
    schemes: dict[str, Any],
    scheme: str,
    paths: dict[str, np.ndarray],
) -> np.ndarray:
    names = list(paths)
    count = next(iter(paths.values())).shape[0]
    out = np.full((count, HORIZON), np.nan, dtype=np.float64)
    for step in range(HORIZON):
        columns = {
            name: np.asarray(paths[name], dtype=np.float64)[:, step]
            for name in names
        }
        out[:, step] = apply_scheme(schemes, scheme, columns)
    return out


def _path_mae(
    y_true: np.ndarray, pred: np.ndarray, rows: np.ndarray
) -> float | None:
    chosen = np.asarray(rows, dtype=np.int64)
    scored = error_summary(y_true[chosen], pred[chosen])
    return scored["mae"]


def select_portfolio(
    y_true: np.ndarray,
    paths: dict[str, np.ndarray],
    selection_rows: np.ndarray,
) -> dict[str, Any]:
    """Pick fixed versus horizon weights on the selection rows alone."""
    if len(paths) < 2:
        raise ValueError("An ensemble needs two components.")
    y = np.asarray(y_true, dtype=np.float64)
    for name, values in paths.items():
        if values.shape != y.shape:
            raise ValueError(f"{name} does not match the label shape.")
    fixed = fit_fixed_schemes(y, paths, selection_rows)
    fixed_mae = {
        scheme: _path_mae(
            y, apply_fixed_scheme(fixed, scheme, paths), selection_rows
        )
        for scheme in SCHEME_NAMES
    }
    fixed_scheme = select_scheme(fixed_mae)
    mask = _as_rows(y.shape[0], selection_rows)
    horizon_state = horizon_specific_weights(y, paths, mask)
    horizon_pred = apply_horizon_weights(horizon_state, paths, fixed_scheme)
    fixed_pred = apply_fixed_scheme(fixed, fixed_scheme, paths)
    horizon_mae = _path_mae(y, horizon_pred, selection_rows)
    chosen_fixed = fixed_mae[fixed_scheme]
    use_horizon = (
        horizon_mae is not None
        and chosen_fixed is not None
        and horizon_mae + 1e-9 < chosen_fixed
    )
    return {
        "components": list(paths),
        "fixed_scheme": fixed_scheme,
        "fixed_weights": fixed[fixed_scheme]["weights"],
        "fixed_weight_source": fixed[fixed_scheme]["weight_source"],
        "fixed_selection_mae": fixed_mae,
        "horizon_scheme": fixed_scheme,
        "horizon_selection_mae": horizon_mae,
        "selected_weighting": "horizon" if use_horizon else "fixed",
        "selection_rows_only": True,
        "holdout_used_for_weights": False,
        "fixed_prediction": fixed_pred,
        "horizon_prediction": horizon_pred,
        "horizon_state": horizon_state,
        "schemes": {
            scheme: {
                "weights": fixed[scheme]["weights"],
                "weight_source": fixed[scheme]["weight_source"],
            }
            for scheme in SCHEME_NAMES
        },
    }
