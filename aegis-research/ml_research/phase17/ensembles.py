"""Incumbent-inclusive ensembles. Weights see development rows only.

Equal-weight, regularized, and convex schemes are fit on the development
mask. Horizon-specific weights use that same mask. Holdout columns are
replaced with NaN before the fit, so a holdout label cannot move a weight.
Interval pads are fit on a later slice of the development rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.phase16.tier4_metrics import (
    apply_independent_interval,
    apply_weight_state,
    dev_selection_calibration,
    endpoint_table,
    fit_independent_interval,
    fit_weight_bank,
)

RETAIN_MARGIN_MGDL = 0.5
EXPENSIVE_RETAIN_MARGIN_MGDL = 1.0
EXPENSIVE_COMPONENTS = frozenset(
    {
        "chronos2_14d_lora",
        "chronos3",
        "chronos3_tiny",
        "chronos3_mini",
    }
)
SCHEME_NAMES = ("equal", "regularized", "mse")


def _masked(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.array(values, dtype=np.float64, copy=True)
    out[~np.asarray(mask, dtype=bool)] = np.nan
    return out


def path_mae(
    y: np.ndarray, pred: np.ndarray, mask: np.ndarray
) -> dict[str, Any]:
    """Mean absolute error over finite steps inside ``mask``."""
    truth = np.asarray(y, dtype=np.float64)
    hat = np.asarray(pred, dtype=np.float64)
    use = np.asarray(mask, dtype=bool)
    if truth.shape != hat.shape:
        raise ValueError(f"Shape mismatch {truth.shape} vs {hat.shape}")
    finite = use[:, None] & np.isfinite(truth) & np.isfinite(hat)
    n = int(np.sum(finite))
    if n == 0:
        return {"mae": None, "n": 0, "status": "INSUFFICIENT_DATA"}
    err = np.abs(hat[finite] - truth[finite])
    return {
        "mae": round(float(np.mean(err)), 4),
        "n": n,
        "n_rows": int(np.sum(use & np.any(finite, axis=1))),
        "status": "SCORED",
    }


def fit_schemes(
    y: np.ndarray,
    columns: dict[str, np.ndarray],
    dev_mask: np.ndarray,
    *,
    regularize: float = 0.25,
) -> dict[str, Any]:
    """Fit every scheme on development rows. Other rows become NaN."""
    masked_y = _masked(y, dev_mask)
    masked = {key: _masked(values, dev_mask) for key, values in columns.items()}
    bank = fit_weight_bank(masked_y, masked, regularize=regularize)
    return {
        "equal": bank["equal"],
        "regularized": bank["regularized"],
        "mse": bank["mse"],
        "mae": bank["mae"],
        "dev_rows_only": True,
        "n_dev": int(np.sum(dev_mask)),
    }


def apply_scheme(
    schemes: dict[str, Any],
    scheme: str,
    columns: dict[str, np.ndarray],
) -> np.ndarray:
    return apply_weight_state(schemes[scheme], columns)


def horizon_specific_weights(
    y: np.ndarray,
    paths: dict[str, np.ndarray],
    dev_mask: np.ndarray,
    *,
    steps: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """One convex bank per forecast step, fit on development rows."""
    names = list(paths)
    width = next(iter(paths.values())).shape[1]
    chosen = tuple(range(width)) if steps is None else steps
    banks: dict[str, Any] = {}
    for step in chosen:
        columns = {name: paths[name][:, step] for name in names}
        banks[str(int(step))] = fit_schemes(y[:, step], columns, dev_mask)
    return {
        "steps": [int(step) for step in chosen],
        "banks": banks,
        "components": names,
        "dev_rows_only": True,
    }


def apply_horizon_weights(
    state: dict[str, Any],
    paths: dict[str, np.ndarray],
    scheme: str = "mse",
) -> np.ndarray:
    names = list(state["components"])
    count = next(iter(paths.values())).shape[0]
    width = next(iter(paths.values())).shape[1]
    out = np.full((count, width), np.nan, dtype=np.float64)
    for step in state["steps"]:
        bank = state["banks"][str(int(step))]
        columns = {name: paths[name][:, int(step)] for name in names}
        out[:, int(step)] = apply_scheme(bank, scheme, columns)
    return out


def leave_one_out_names(
    components: list[str], held_out: str
) -> list[str]:
    """Drop one newly introduced model. The incumbent stays."""
    if held_out not in components:
        raise KeyError(f"{held_out} is not an ensemble component")
    kept = [name for name in components if name != held_out]
    if len(kept) < 1:
        raise ValueError("Leave-one-out removed every component")
    return kept


def select_scheme(dev_path_mae: dict[str, float | None]) -> str:
    """Lowest development path MAE. Ties keep the earlier scheme name."""
    scored = [
        (name, float(dev_path_mae[name]))
        for name in SCHEME_NAMES
        if dev_path_mae.get(name) is not None
    ]
    if not scored:
        raise ValueError(
            "No development score was available to select a scheme"
        )
    best = min(
        scored,
        key=lambda item: (item[1], SCHEME_NAMES.index(item[0])),
    )
    return best[0]


def retention_decision(
    full_dev_mae: float,
    without_dev_mae: float,
    component: str,
) -> dict[str, Any]:
    """Keep a component only when the development gain clears its margin."""
    margin = (
        EXPENSIVE_RETAIN_MARGIN_MGDL
        if component in EXPENSIVE_COMPONENTS
        else RETAIN_MARGIN_MGDL
    )
    gain = float(without_dev_mae) - float(full_dev_mae)
    keep = bool(gain >= margin)
    return {
        "component": component,
        "gain_mgdl": round(gain, 4),
        "margin_mgdl": margin,
        "retain": keep,
        "reason": (
            "development gain clears the prespecified margin"
            if keep
            else "development gain is below the prespecified margin"
        ),
        "selection_split": "development",
    }


def calibrate_on_dev(
    y: np.ndarray,
    pred: np.ndarray,
    dev_mask: np.ndarray,
    *,
    embargo: int = 4,
) -> dict[str, Any]:
    """Split-conformal pad fit on the later development slice only."""
    index = np.flatnonzero(np.asarray(dev_mask, dtype=bool))
    selection, calibration = dev_selection_calibration(len(index), embargo)
    if not np.any(selection) or not np.any(calibration):
        return {"status": "INSUFFICIENT_DATA", "n_dev": int(len(index))}
    sel = index[selection]
    cal = index[calibration]
    params = fit_independent_interval(y[sel], pred[sel], y[cal], pred[cal])
    return {
        "status": "FIT",
        "n_selection": int(np.sum(selection)),
        "n_calibration": int(np.sum(calibration)),
        "holdout_used": False,
        "params": params,
    }


def apply_calibration(
    pred: np.ndarray, params: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    return apply_independent_interval(pred, params)


def score_split(
    y: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    return {
        "path": path_mae(y, pred, mask),
        "endpoints": endpoint_table(y, pred, mask),
    }
