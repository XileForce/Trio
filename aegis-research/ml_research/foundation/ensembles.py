"""Phase 1.5A ensemble controls and independent interval calibration.

The optimization objective is prespecified as mean squared error of a
convex combination on the selection partition. Interval parameters are
fit on a later calibration partition. Holdout rows are never used for
either fit.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.calibration import SplitConformalCalibrator
from ml_research.uncertainty import pinball_loss, winkler_interval_score

# Prespecified. Do not retune this on holdout observations.
ENSEMBLE_OBJECTIVE = "mse"

CANDIDATE_NAMES: tuple[str, ...] = (
    "RidgeAR",
    "LightGBM_Direct",
    "LightGBM_Hybrid",
    "Ensemble_LGB_Direct_Hybrid",
    "Chronos3_CGM_Only",
    "Chronos3_Contextual",
    "Ensemble_Direct_Chronos",
    "Ensemble_Hybrid_Chronos",
    "Ensemble_LGB_Chronos",
)

LIGHTGBM_ONLY_ENSEMBLE = "Ensemble_LGB_Direct_Hybrid"
FULL_CHRONOS_ENSEMBLE = "Ensemble_LGB_Chronos"

ENSEMBLE_COMPONENTS: dict[str, tuple[str, ...]] = {
    "Ensemble_LGB_Direct_Hybrid": ("LightGBM_Direct", "LightGBM_Hybrid"),
    "Ensemble_Direct_Chronos": ("LightGBM_Direct", "Chronos3_Contextual"),
    "Ensemble_Hybrid_Chronos": ("LightGBM_Hybrid", "Chronos3_Contextual"),
    "Ensemble_LGB_Chronos": (
        "LightGBM_Direct",
        "LightGBM_Hybrid",
        "Chronos3_Contextual",
    ),
}

# Primary interval for ensemble reporting. Chosen before holdout scoring.
PRIMARY_ENSEMBLE_INTERVAL = "conformalized_residual"

_Z90 = 1.6448536269514722


def fit_convex_weights(
    y: np.ndarray,
    columns: dict[str, np.ndarray],
    objective: str = ENSEMBLE_OBJECTIVE,
    min_rows: int = 30,
) -> dict[str, Any]:
    """Non-negative weights that sum to 1, fit only on the given rows."""
    if objective != ENSEMBLE_OBJECTIVE:
        raise ValueError(
            f"Ensemble objective is prespecified as {ENSEMBLE_OBJECTIVE}"
        )
    keys = list(columns.keys())
    if not keys:
        raise ValueError("Ensemble requires at least one component")
    mat = np.column_stack(
        [np.asarray(columns[k], dtype=np.float64) for k in keys]
    )
    y_arr = np.asarray(y, dtype=np.float64)
    valid = ~np.isnan(y_arr) & ~np.any(np.isnan(mat), axis=1)
    equal = np.full(len(keys), 1.0 / len(keys))
    if int(np.sum(valid)) < min_rows:
        return {
            "keys": keys,
            "weights": [round(float(w), 6) for w in equal],
            "objective": objective,
            "weight_source": "equal_fallback_insufficient_selection",
            "n_selection": int(np.sum(valid)),
        }
    from scipy.optimize import minimize

    mv = mat[valid]
    yv = y_arr[valid]

    def _mse(w: np.ndarray) -> float:
        resid = mv @ w - yv
        return float(np.mean(resid * resid))

    res = minimize(
        _mse,
        equal,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(keys),
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
    )
    w_opt = np.asarray(res.x if res.success else equal, dtype=np.float64)
    w_opt = np.clip(w_opt, 0.0, 1.0)
    total = float(np.sum(w_opt))
    if total <= 0.0:
        w_opt = equal
    else:
        w_opt = w_opt / total
    return {
        "keys": keys,
        "weights": [round(float(w), 6) for w in w_opt],
        "objective": objective,
        "weight_source": (
            "fitted_convex_mse" if res.success else "equal_optimizer_failed"
        ),
        "n_selection": int(np.sum(valid)),
    }


def equal_weight_control(keys: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """Equal-weight convex control. Weights are not fit to outcomes."""
    if not keys:
        raise ValueError("Equal-weight control requires components")
    w = 1.0 / len(keys)
    return {
        "keys": list(keys),
        "weights": [round(w, 6)] * len(keys),
        "objective": ENSEMBLE_OBJECTIVE,
        "weight_source": "equal_weight_control",
        "n_selection": 0,
    }


def combine_points(
    weight_state: dict[str, Any], columns: dict[str, np.ndarray]
) -> np.ndarray:
    """Apply serialized convex weights to component point forecasts."""
    acc: np.ndarray | None = None
    for key, weight in zip(weight_state["keys"], weight_state["weights"]):
        col = np.asarray(columns[key], dtype=np.float64)
        term = float(weight) * col
        acc = term if acc is None else acc + term
    if acc is None:
        raise ValueError("No component columns to combine")
    return acc


def _valid_residual(
    y: np.ndarray, pt: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=np.float64)
    pt_arr = np.asarray(pt, dtype=np.float64)
    ok = ~np.isnan(y_arr) & ~np.isnan(pt_arr)
    return y_arr[ok], pt_arr[ok]


def fit_empirical_residual_interval(
    y_cal: np.ndarray, pt_cal: np.ndarray, alpha: float = 0.10
) -> dict[str, Any]:
    """Additive residual quantiles fit on the calibration partition only."""
    y_ok, pt_ok = _valid_residual(y_cal, pt_cal)
    if len(y_ok) < 20:
        return {
            "lo_add": float("nan"),
            "hi_add": float("nan"),
            "n_cal": float(len(y_ok)),
            "status": "insufficient_calibration",
        }
    resid = y_ok - pt_ok
    return {
        "lo_add": float(np.quantile(resid, alpha / 2.0)),
        "hi_add": float(np.quantile(resid, 1.0 - alpha / 2.0)),
        "n_cal": float(len(y_ok)),
    }


def apply_empirical_residual_interval(
    pt: np.ndarray, params: dict[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    pt_arr = np.asarray(pt, dtype=np.float64)
    return pt_arr + params["lo_add"], pt_arr + params["hi_add"]


def fit_conformalized_residual_interval(
    y_selection: np.ndarray,
    pt_selection: np.ndarray,
    y_cal: np.ndarray,
    pt_cal: np.ndarray,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Base residual interval on selection, conformal pad on calibration."""
    base = fit_empirical_residual_interval(y_selection, pt_selection, alpha)
    lo_cal, hi_cal = apply_empirical_residual_interval(pt_cal, base)
    conformal = SplitConformalCalibrator(alpha).fit(y_cal, lo_cal, hi_cal)
    return {
        "base": base,
        "q_hat": float(conformal.q_hat),
        "alpha": alpha,
        "n_selection": base["n_cal"],
        "n_cal": float(np.sum(~np.isnan(y_cal) & ~np.isnan(pt_cal))),
    }


def apply_conformalized_residual_interval(
    pt: np.ndarray, params: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = apply_empirical_residual_interval(pt, params["base"])
    q_hat = float(params["q_hat"])
    return lo - q_hat, hi + q_hat


def gaussian_linear_pool(
    weights: dict[str, float],
    means: dict[str, np.ndarray],
    sigmas: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian mixture of component predictive distributions.

    Quantile averaging is not used. The ensemble mean is the convex
    combination. Variance is the law of total variance.
    """
    keys = list(weights.keys())
    w = np.asarray([weights[k] for k in keys], dtype=np.float64)
    mu_cols = np.column_stack(
        [np.asarray(means[k], dtype=np.float64) for k in keys]
    )
    sig_cols = np.column_stack(
        [np.asarray(sigmas[k], dtype=np.float64) for k in keys]
    )
    mu = mu_cols @ w
    spread = mu_cols - mu[:, None]
    var = np.sum(w * (sig_cols**2 + spread**2), axis=1)
    sigma = np.sqrt(np.maximum(var, 1e-8))
    return mu, mu - _Z90 * sigma, mu + _Z90 * sigma


def component_sigma(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Gaussian sigma implied by a component's 90% interval."""
    width = np.asarray(hi, dtype=np.float64) - np.asarray(lo, dtype=np.float64)
    return np.maximum(width / (2.0 * _Z90), 1e-3)


def quantile_average(
    weights: dict[str, float],
    lows: dict[str, np.ndarray],
    highs: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Average marginal quantiles. Not a joint predictive distribution."""
    keys = list(weights.keys())
    w = np.asarray([weights[k] for k in keys], dtype=np.float64)
    lo = np.column_stack(
        [np.asarray(lows[k], dtype=np.float64) for k in keys]
    ) @ w
    hi = np.column_stack(
        [np.asarray(highs[k], dtype=np.float64) for k in keys]
    ) @ w
    return lo, hi


def interval_quality(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Coverage, width, interval score, quantile loss, and calibration error."""
    y = np.asarray(y_true, dtype=np.float64)
    pt = np.asarray(y_pred, dtype=np.float64)
    lv = np.asarray(lo, dtype=np.float64)
    hv = np.asarray(hi, dtype=np.float64)
    ok = ~np.isnan(y) & ~np.isnan(pt) & ~np.isnan(lv) & ~np.isnan(hv)
    n = int(np.sum(ok))
    if n == 0:
        return {"n": 0, "status": "INSUFFICIENT_DATA"}
    yt, yp, lo_v, hi_v = y[ok], pt[ok], lv[ok], hv[ok]
    covered = (yt >= lo_v) & (yt <= hi_v)
    cov = float(np.mean(covered))
    nominal = 1.0 - alpha
    return {
        "n": n,
        "status": "OK",
        "coverage": round(cov, 4),
        "coverage_pct": round(100.0 * cov, 2),
        "mean_width": round(float(np.mean(hi_v - lo_v)), 3),
        "interval_score": round(
            winkler_interval_score(yt, lo_v, hi_v, alpha), 3
        ),
        "pinball_q05": round(pinball_loss(yt, lo_v, alpha / 2.0), 3),
        "pinball_q50": round(pinball_loss(yt, yp, 0.50), 3),
        "pinball_q95": round(pinball_loss(yt, hi_v, 1.0 - alpha / 2.0), 3),
        "calibration_error": round(cov - nominal, 4),
        "joint_distribution": False,
    }


def weight_map(state: dict[str, Any]) -> dict[str, float]:
    return {
        str(k): float(w) for k, w in zip(state["keys"], state["weights"])
    }


def lightgbm_only_keys(state: dict[str, Any]) -> bool:
    """True when every component is a LightGBM candidate, with no Chronos."""
    return all(not str(k).startswith("Chronos") for k in state["keys"])
