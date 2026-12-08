"""Personal calibration, residual stacking & ensembles for Chronos-3."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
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

    def snapshot(self) -> dict[str, float]:
        """Parameters required to replay this calibrator without refitting."""
        return {
            "alpha": float(self.alpha),
            "median_bias": float(self.median_bias),
            "q_hat": float(self.conformal.q_hat),
        }

    @classmethod
    def from_snapshot(cls, snap: dict[str, float]) -> ChronosPersonalCalibrator:
        """Restore a calibrator from ``snapshot``."""
        restored = cls(float(snap["alpha"]))
        restored.median_bias = float(snap["median_bias"])
        restored.conformal.q_hat = float(snap["q_hat"])
        return restored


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

    def artifact(self) -> dict[str, str]:
        """Native LightGBM text models. No pickle and no training rows."""
        model = self.resid_model
        if model.m_lo is None or model.m_hi is None:
            raise ValueError("Residual model has no quantile heads")
        return {
            "format": "aegis_chronos_residual_lgbm_v1",
            "name": self.name,
            "pt_model_str": model.m_pt.booster_.model_to_string(),
            "lo_model_str": model.m_lo.booster_.model_to_string(),
            "hi_model_str": model.m_hi.booster_.model_to_string(),
        }

    def probe_record(self, n: int = 6, seed: int = 0) -> dict[str, Any]:
        """Synthetic probe predictions used to check a restored residual."""
        width = int(self.resid_model.m_pt.n_features_in_)
        rng = np.random.default_rng(seed)
        x_tab = np.round(rng.normal(size=(n, width - 1)), 6).astype(np.float32)
        chronos_pt = np.round(rng.normal(120.0, 1.0, n), 6).astype(np.float32)
        point, lo, hi = self.predict_quantiles(x_tab, chronos_pt)
        return {
            "x_tab": x_tab.round(6).tolist(),
            "chronos_pt": chronos_pt.round(6).tolist(),
            "point": [round(float(v), 6) for v in point],
            "lo": [round(float(v), 6) for v in lo],
            "hi": [round(float(v), 6) for v in hi],
        }

    @staticmethod
    def predict_artifact(
        artifact: dict[str, str],
        x_tab: np.ndarray,
        pt_chronos: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Replay a saved residual model on tabular features plus Chronos."""
        x_aug = np.column_stack(
            [
                np.asarray(x_tab, dtype=np.float32),
                np.asarray(pt_chronos, dtype=np.float32),
            ]
        )
        pt_r = lgb.Booster(model_str=artifact["pt_model_str"]).predict(x_aug)
        lo_r = lgb.Booster(model_str=artifact["lo_model_str"]).predict(x_aug)
        hi_r = lgb.Booster(model_str=artifact["hi_model_str"]).predict(x_aug)
        pt = np.asarray(pt_chronos, dtype=np.float64) + pt_r
        return (
            pt,
            np.minimum(np.asarray(pt_chronos, dtype=np.float64) + lo_r, pt),
            np.maximum(np.asarray(pt_chronos, dtype=np.float64) + hi_r, pt),
        )


def fit_chronos_lightgbm_ensemble(
    y_val: np.ndarray,
    preds_val: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Fit prespecified MSE convex weights. Selection rows only."""
    from ml_research.foundation.ensembles import fit_convex_weights

    _ = StackingEnsembleForecaster
    return fit_convex_weights(y_val, preds_val)
