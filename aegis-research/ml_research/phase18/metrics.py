"""Scores and dev-only selection. Holdout columns are not inputs."""

from __future__ import annotations

from typing import Any

import numpy as np

CLEAR_GAIN_MGDL = 1.0
OVERFIT_GAP_MGDL = 5.0
ENDPOINT_STEPS: dict[str, int] = {
    "min_30": 5,
    "min_60": 11,
    "min_120": 23,
}


def _round(value: float, digits: int = 3) -> float | None:
    if not np.isfinite(value):
        return None
    return round(float(value), digits)


def path_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Cell-wise path errors. Non-finite pairs are ignored."""
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if truth.shape != pred.shape:
        raise ValueError("Prediction and target shapes differ.")
    error = pred - truth
    ok = np.isfinite(error)
    count = int(np.sum(ok))
    if count == 0:
        return {
            "n": 0,
            "mae": None,
            "rmse": None,
            "bias": None,
            "median_ae": None,
            "p90_ae": None,
        }
    residual = error[ok]
    absolute = np.abs(residual)
    return {
        "n": count,
        "mae": _round(float(np.mean(absolute))),
        "rmse": _round(float(np.sqrt(np.mean(residual * residual)))),
        "bias": _round(float(np.mean(residual))),
        "median_ae": _round(float(np.median(absolute))),
        "p90_ae": _round(float(np.quantile(absolute, 0.90))),
    }


def endpoint_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, step in ENDPOINT_STEPS.items():
        if step >= y_true.shape[1] or step >= y_pred.shape[1]:
            out[name] = {"status": "NOT_PROVIDED", "n": 0}
            continue
        scored = path_metrics(
            y_true[:, step : step + 1], y_pred[:, step : step + 1]
        )
        scored["status"] = "SCORED" if scored["n"] else "NOT_PROVIDED"
        out[name] = scored
    return out


def score_split(
    y_true: np.ndarray, y_pred: np.ndarray, rows: np.ndarray
) -> dict[str, Any]:
    chosen = np.asarray(rows, dtype=np.int64)
    return {
        "path": path_metrics(y_true[chosen], y_pred[chosen]),
        "endpoints": endpoint_metrics(y_true[chosen], y_pred[chosen]),
    }


def mae_of(scored: dict[str, Any] | None) -> float | None:
    if not scored:
        return None
    value = scored.get("path", {}).get("mae")
    if value is None:
        return None
    return float(value)


def select_eligible(
    runs: list[dict[str, Any]], family: str
) -> dict[str, Any] | None:
    """Lowest calibration path MAE. Holdout is not read."""
    pool = [
        row
        for row in runs
        if row.get("family") == family
        and row.get("eligible") is True
        and mae_of(row.get("calibration")) is not None
    ]
    if not pool:
        return None
    return min(pool, key=lambda row: float(mae_of(row["calibration"])))


def promote_sensitivity(
    control: dict[str, Any], variants: list[dict[str, Any]]
) -> dict[str, Any]:
    """Replace the control only on a same-history calibration gain.

    The gain is at least 1 mg/dL. A better holdout cannot promote a run.
    """
    base = mae_of(control.get("calibration"))
    if base is None:
        return control
    best = control
    best_mae = base
    for row in variants:
        if row.get("eligible") is True:
            continue
        if row.get("strategy") != control.get("strategy"):
            continue
        if row.get("stride") != control.get("stride"):
            continue
        if row.get("family") != control.get("family"):
            continue
        candidate = mae_of(row.get("calibration"))
        if candidate is None:
            continue
        if base - candidate >= CLEAR_GAIN_MGDL and candidate < best_mae:
            best = row
            best_mae = candidate
    return best


def overfit_flag(
    train_mae: float | None, calibration_mae: float | None
) -> bool:
    if train_mae is None or calibration_mae is None:
        return False
    return (train_mae + OVERFIT_GAP_MGDL) < calibration_mae


def dropout_helps_missingness(
    trained_full: dict[str, float | None],
    trained_dropout: dict[str, float | None],
    *,
    full_context_full: float | None,
    full_context_dropout: float | None,
) -> bool:
    """True when dropout lowers missing-context error without a large loss.

    This is an offline comparison. It does not install a fallback.
    """
    keys = [
        key
        for key in trained_full
        if key != "full" and key in trained_dropout
    ]
    if not keys or full_context_full is None or full_context_dropout is None:
        return False
    gains: list[float] = []
    for key in keys:
        left = trained_full[key]
        right = trained_dropout[key]
        if left is None or right is None:
            continue
        gains.append(float(left) - float(right))
    if not gains:
        return False
    mean_gain = float(np.mean(gains))
    full_penalty = float(full_context_dropout) - float(full_context_full)
    return mean_gain >= CLEAR_GAIN_MGDL and full_penalty <= CLEAR_GAIN_MGDL


def mean_width(low: np.ndarray, high: np.ndarray) -> float | None:
    width = np.asarray(high, dtype=np.float64) - np.asarray(
        low, dtype=np.float64
    )
    ok = np.isfinite(width)
    if not np.any(ok):
        return None
    return float(np.mean(width[ok]))


def missing_width_correlation(
    missing_fraction: np.ndarray, width: np.ndarray
) -> float | None:
    left = np.asarray(missing_fraction, dtype=np.float64)
    right = np.asarray(width, dtype=np.float64)
    ok = np.isfinite(left) & np.isfinite(right)
    if int(np.sum(ok)) < 8:
        return None
    if float(np.std(left[ok])) < 1e-8 or float(np.std(right[ok])) < 1e-8:
        return None
    return float(np.corrcoef(left[ok], right[ok])[0, 1])
