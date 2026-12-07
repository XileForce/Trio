"""Personal calibration, residual stacking & ensembles for Chronos-3."""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.calibration import SplitConformalCalibrator
from ml_research.models import LightGBMForecaster, StackingEnsembleForecaster


class ChronosPersonalCalibrator:
    """Personal conformal + bias-shift calibration without touching weights."""

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.median_bias: float = 0.0
        self.conformal = SplitConformalCalibrator(alpha=alpha)

    def fit(
        self,
        y_cal: np.ndarray,
        pt_cal: np.ndarray,
        lo_cal: np.ndarray,
        hi_cal: np.ndarray,
    ) -> ChronosPersonalCalibrator:
        valid = (
            ~np.isnan(y_cal)
            & ~np.isnan(pt_cal)
            & ~np.isnan(lo_cal)
            & ~np.isnan(hi_cal)
        )
        if np.any(valid):
            self.median_bias = float(np.median(y_cal[valid] - pt_cal[valid]))
        self.conformal.fit(
            y_cal, lo_cal + self.median_bias, hi_cal + self.median_bias
        )
        return self

    def transform(
        self, pt: np.ndarray, lo: np.ndarray, hi: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pt_c = pt + self.median_bias
        lo_c, hi_c = self.conformal.transform(
            lo + self.median_bias, hi + self.median_bias
        )
        return pt_c, np.minimum(lo_c, pt_c), np.maximum(hi_c, pt_c)


class ChronosResidualForecaster:
    """Lightweight personal LightGBM residual model over Chronos forecasts."""

    name = "Chronos3_Residual_LightGBM"

    def __init__(self, n_estimators: int = 120) -> None:
        self.resid_model = LightGBMForecaster(
            name=self.name, n_estimators=n_estimators
        )

    @staticmethod
    def _augment(x_tab: np.ndarray, pt_chronos: np.ndarray) -> np.ndarray:
        return np.column_stack([x_tab, pt_chronos])

    def fit(
        self, x_tab: np.ndarray, pt_chronos: np.ndarray, y: np.ndarray
    ) -> ChronosResidualForecaster:
        valid = (~np.isnan(pt_chronos)) & (~np.isnan(y))
        x_aug = self._augment(x_tab[valid], pt_chronos[valid])
        self.resid_model.fit(x_aug, y[valid] - pt_chronos[valid])
        return self

    def predict_quantiles(
        self, x_tab: np.ndarray, pt_chronos: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_aug = self._augment(x_tab, pt_chronos)
        pr, lr, hr = self.resid_model.predict_quantiles(x_aug)
        pt = pt_chronos + pr
        return (
            pt,
            np.minimum(pt_chronos + lr, pt),
            np.maximum(pt_chronos + hr, pt),
        )


def fit_chronos_lightgbm_ensemble(
    y_val: np.ndarray,
    preds_val: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Fit non-negative convex ensemble weights over model predictions."""
    from scipy.optimize import minimize

    keys = sorted(preds_val.keys())
    mat = np.column_stack([preds_val[k] for k in keys])
    valid = ~np.isnan(y_val) & ~np.any(np.isnan(mat), axis=1)
    if int(np.sum(valid)) < 30:
        w = np.full(len(keys), 1.0 / len(keys))
        return {"keys": keys, "weights": w.tolist()}

    mv = mat[valid]
    yv = y_val[valid]
    w0 = np.full(len(keys), 1.0 / len(keys))
    res = minimize(
        lambda w: float(np.mean((mv @ w - yv) ** 2)),
        w0,
        bounds=[(0.0, 1.0)] * len(keys),
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
    )
    w_opt = res.x if res.success else w0
    _ = StackingEnsembleForecaster
    return {"keys": keys, "weights": [round(float(x), 4) for x in w_opt]}
