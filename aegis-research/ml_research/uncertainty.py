"""Uncertainty quantification, Winkler/CRPS/ECE, and selective prediction."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def pinball_loss(
    y_true: np.ndarray, y_pred: np.ndarray, quantile: float
) -> float:
    """Compute pinball loss for a single quantile level."""
    err = y_true - y_pred
    return float(np.mean(np.maximum(quantile * err, (quantile - 1.0) * err)))


def winkler_interval_score(
    y_true: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Compute mean Winkler interval score (lower is better)."""
    width = hi - lo
    below = np.maximum(0.0, lo - y_true)
    above = np.maximum(0.0, y_true - hi)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def gaussian_crps(
    y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray
) -> float:
    """Closed-form Gaussian CRPS averaged across samples."""
    s = np.maximum(1e-3, sigma)
    z = (y_true - mu) / s
    scores: list[float] = []
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    inv_sqrt_2 = 1.0 / math.sqrt(2.0)
    for zi, si in zip(z, s):
        zf = float(zi)
        phi = inv_sqrt_2pi * math.exp(-0.5 * zf * zf)
        cdf = 0.5 * (1.0 + math.erf(zf * inv_sqrt_2))
        scores.append(
            float(si) * (zf * (2.0 * cdf - 1.0) + 2.0 * phi - inv_sqrt_pi)
        )
    return float(np.mean(scores))


def expected_calibration_error(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    if n == 0:
        return float("nan")
    ece = 0.0
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (probs >= edges[b]) & (probs <= edges[b + 1])
        else:
            mask = (probs >= edges[b]) & (probs < edges[b + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def compute_uncertainty_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    abstained: np.ndarray,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Compute full regression uncertainty & interval diagnostics."""
    valid = (
        (~abstained)
        & (~np.isnan(y_true))
        & (~np.isnan(y_pred))
        & (~np.isnan(lo))
        & (~np.isnan(hi))
    )
    if int(np.sum(valid)) == 0:
        return {"status": "INSUFFICIENT_DATA"}

    yt = y_true[valid]
    yp = y_pred[valid]
    lv = lo[valid]
    hv = hi[valid]
    width = hv - lv
    cov = 100.0 * float(np.mean((yt >= lv) & (yt <= hv)))
    nom = 100.0 * (1.0 - alpha)
    sigma_est = np.maximum(1.0, width / (2.0 * 1.64485))

    return {
        "n_eval": int(np.sum(valid)),
        "empirical_coverage_pct": round(cov, 2),
        "coverage_error_pct": round(cov - nom, 2),
        "mean_width": round(float(np.mean(width)), 2),
        "median_width": round(float(np.median(width)), 2),
        "width_p90": round(float(np.quantile(width, 0.90)), 2),
        "winkler_90": round(winkler_interval_score(yt, lv, hv, alpha), 3),
        "pinball_q05": round(pinball_loss(yt, lv, 0.05), 3),
        "pinball_q50": round(pinball_loss(yt, yp, 0.50), 3),
        "pinball_q95": round(pinball_loss(yt, hv, 0.95), 3),
        "crps": round(gaussian_crps(yt, yp, sigma_est), 3),
    }


def selective_prediction_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_base: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    abstained: np.ndarray,
    reject_fracs: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20, 0.30),
) -> list[dict[str, Any]]:
    """Risk-coverage curve rejecting widest-interval predictions."""
    valid = (
        (~abstained)
        & (~np.isnan(y_true))
        & (~np.isnan(y_pred))
        & (~np.isnan(y_base))
        & (~np.isnan(lo))
        & (~np.isnan(hi))
    )
    n_elig = len(y_true)
    n_eval = int(np.sum(valid))
    if n_eval < 20:
        return []

    yt = y_true[valid]
    yp = y_pred[valid]
    yb = y_base[valid]
    width = hi[valid] - lo[valid]

    rows: list[dict[str, Any]] = []
    for rf in reject_fracs:
        keep_n = max(1, int(round(n_eval * (1.0 - rf))))
        if rf <= 0.0:
            mask = np.ones(n_eval, dtype=bool)
        else:
            thr = float(np.quantile(width, 1.0 - rf))
            mask = width <= thr
            if int(np.sum(mask)) == 0:
                mask = np.argsort(width)[:keep_n]
        mae_m = float(np.mean(np.abs(yp[mask] - yt[mask])))
        mae_b = float(np.mean(np.abs(yb[mask] - yt[mask])))
        skill = 100.0 * (1.0 - mae_m / mae_b) if mae_b > 1e-9 else 0.0
        rows.append(
            {
                "reject_target_pct": round(100.0 * rf, 1),
                "n_eligible": n_elig,
                "n_accepted": int(np.sum(mask)),
                "coverage_pct": round(100.0 * int(np.sum(mask)) / n_elig, 2),
                "model_mae": round(mae_m, 3),
                "matched_base_mae": round(mae_b, 3),
                "skill_pct": round(skill, 2),
            }
        )
    return rows
