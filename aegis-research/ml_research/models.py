"""Champion-challenger tabular baselines, GBDT models, and classifiers."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import BayesianRidge, LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


class PersistenceModel:
    """Forecast y(t+H) = bg_now(t) (or 0.0 for deviation tracks)."""

    name = "Persistence"

    def __init__(self, bg_col_idx: int | None) -> None:
        self.bg_col_idx = bg_col_idx

    def fit(self, x: np.ndarray, y: np.ndarray) -> PersistenceModel:
        """No-op fit for persistence baseline."""
        return self

    def predict_quantiles(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (point, q05, q95) predictions."""
        if self.bg_col_idx is None:
            pt = np.zeros(x.shape[0], dtype=np.float64)
        else:
            pt = x[:, self.bg_col_idx].astype(np.float64)
        return pt, pt - 20.0, pt + 20.0


class DampedLinearTrendModel:
    """Damped linear extrapolation from recent 15m glucose RoC."""

    name = "LinearTrend"

    def __init__(
        self, bg_col_idx: int, roc15_col_idx: int, horizon_min: int
    ) -> None:
        self.bg_col_idx = bg_col_idx
        self.roc15_col_idx = roc15_col_idx
        self.horizon_min = horizon_min
        self.damp = 0.7 if horizon_min >= 30 else 0.9

    def fit(self, x: np.ndarray, y: np.ndarray) -> DampedLinearTrendModel:
        """No-op fit for damped linear trend."""
        return self

    def predict_quantiles(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (point, q05, q95) predictions."""
        bg = x[:, self.bg_col_idx]
        roc = np.nan_to_num(x[:, self.roc15_col_idx], nan=0.0)
        pt = np.clip(bg + roc * self.horizon_min * self.damp, 35.0, 450.0)
        return pt, pt - 25.0, pt + 25.0


class PKPDBaselineModel:
    """Deterministic causal PK/PD baseline prediction."""

    name = "PKPD"

    def __init__(self, bg_col_idx: int, pkpd_delta_col_idx: int) -> None:
        self.bg_col_idx = bg_col_idx
        self.pkpd_delta_col_idx = pkpd_delta_col_idx

    def fit(self, x: np.ndarray, y: np.ndarray) -> PKPDBaselineModel:
        """No-op fit (PK/PD parameters fitted separately on train)."""
        return self

    def predict_quantiles(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (point, q05, q95) predictions."""
        bg = x[:, self.bg_col_idx]
        delta = x[:, self.pkpd_delta_col_idx]
        pt = bg + delta
        return pt, pt - 25.0, pt + 25.0


class RidgeARModel:
    """Regularized AR linear baseline fitted strictly on train."""

    name = "RidgeAR"

    def __init__(self, alpha: float = 10.0) -> None:
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=alpha, random_state=42)

    def fit(self, x: np.ndarray, y: np.ndarray) -> RidgeARModel:
        """Fit imputer, scaler, and Ridge on train."""
        xt = self.scaler.fit_transform(self.imputer.fit_transform(x))
        self.model.fit(xt, y)
        return self

    def predict_quantiles(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (point, q05, q95) predictions."""
        xt = self.scaler.transform(self.imputer.transform(x))
        pt = self.model.predict(xt)
        return pt, pt - 25.0, pt + 25.0


class BayesianRidgeForecaster:
    """Regularized Bayesian linear model with analytic predictive std."""

    name = "BayesianRidge"

    def __init__(self) -> None:
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.model = BayesianRidge()

    def fit(self, x: np.ndarray, y: np.ndarray) -> BayesianRidgeForecaster:
        """Fit imputer, scaler, and BayesianRidge on train."""
        xt = self.scaler.fit_transform(self.imputer.fit_transform(x))
        self.model.fit(xt, y)
        return self

    def predict_quantiles(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (point, q05, q95) predictions using analytic std."""
        xt = self.scaler.transform(self.imputer.transform(x))
        pt, std = self.model.predict(xt, return_std=True)
        z = 1.64485
        return pt, pt - z * std, pt + z * std


class LightGBMForecaster:
    """LightGBM point + quantile (0.05, 0.95) forecaster."""

    def __init__(
        self,
        name: str = "LightGBM",
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        fit_quantiles: bool = True,
    ) -> None:
        self.name = name
        self.fit_quantiles = fit_quantiles
        self.params: dict[str, Any] = {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "subsample_for_bin": 50000,
            "min_child_samples": 20,
            "force_col_wise": True,
            "n_jobs": -1,
            "verbose": -1,
            "random_state": 42,
        }
        self.m_pt = lgb.LGBMRegressor(**self.params)
        self.m_lo = (
            lgb.LGBMRegressor(objective="quantile", alpha=0.05, **self.params)
            if fit_quantiles
            else None
        )
        self.m_hi = (
            lgb.LGBMRegressor(objective="quantile", alpha=0.95, **self.params)
            if fit_quantiles
            else None
        )

    def fit(self, x: np.ndarray, y: np.ndarray) -> LightGBMForecaster:
        """Fit point and optional quantile LightGBM heads on train."""
        x32 = np.asarray(x, dtype=np.float32)
        self.m_pt.fit(x32, y)
        if (
            self.fit_quantiles
            and self.m_lo is not None
            and self.m_hi is not None
        ):
            self.m_lo.fit(x32, y)
            self.m_hi.fit(x32, y)
        return self

    def predict_quantiles(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (point, q05, q95) predictions with crossing protection."""
        x32 = np.asarray(x, dtype=np.float32)
        pt = self.m_pt.predict(x32)
        if not self.fit_quantiles or self.m_lo is None or self.m_hi is None:
            return pt, pt.copy(), pt.copy()
        lo = np.minimum(self.m_lo.predict(x32), pt)
        hi = np.maximum(self.m_hi.predict(x32), pt)
        return pt, lo, hi


class XGBoostForecaster:
    """XGBoost point + quantile (0.05, 0.95) forecaster (CUDA/CPU)."""

    def __init__(
        self,
        name: str = "XGBoost",
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        max_depth: int = 5,
        device: str = "cpu",
    ) -> None:
        self.name = name
        self.params: dict[str, Any] = {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "tree_method": "hist",
            "device": device,
            "n_jobs": -1,
            "random_state": 42,
        }
        self.m_pt = xgb.XGBRegressor(**self.params)
        self.m_q = xgb.XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=[0.05, 0.95],
            **self.params,
        )

    def fit(self, x: np.ndarray, y: np.ndarray) -> XGBoostForecaster:
        """Fit point and multi-quantile XGBoost heads on train."""
        x32 = np.asarray(x, dtype=np.float32)
        self.m_pt.fit(x32, y)
        self.m_q.fit(x32, y)
        return self

    def predict_quantiles(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (point, q05, q95) predictions."""
        x32 = np.asarray(x, dtype=np.float32)
        if self.params.get("device") == "cuda":
            dmat = xgb.DMatrix(x32)
            pt = np.asarray(
                self.m_pt.get_booster().predict(dmat), dtype=np.float64
            )
            qs = np.asarray(
                self.m_q.get_booster().predict(dmat), dtype=np.float64
            )
        else:
            pt = self.m_pt.predict(x32)
            qs = self.m_q.predict(x32)
        lo = np.minimum(qs[:, 0], pt)
        hi = np.maximum(qs[:, 1], pt)
        return pt, lo, hi


class CalibratedGBDTClassifier:
    """Binary risk/regime classifier with calibration-set Platt/Isotonic."""

    def __init__(
        self,
        backend: str = "lightgbm",
        method: str = "sigmoid",
        n_estimators: int = 150,
        device: str = "cpu",
    ) -> None:
        self.name = f"{backend.upper()}_Calibrated"
        self.backend = backend
        self.method = method
        if backend == "lightgbm":
            self.clf: Any = lgb.LGBMClassifier(
                n_estimators=n_estimators,
                learning_rate=0.05,
                num_leaves=31,
                force_col_wise=True,
                n_jobs=-1,
                verbose=-1,
                random_state=42,
            )
        else:
            self.clf = xgb.XGBClassifier(
                n_estimators=n_estimators,
                learning_rate=0.05,
                max_depth=4,
                tree_method="hist",
                device=device,
                n_jobs=-1,
                random_state=42,
            )
        self._cal_lr: LogisticRegression | None = None
        self._cal_iso: IsotonicRegression | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> CalibratedGBDTClassifier:
        """Fit base classifier on train."""
        self.clf.fit(x, y.astype(int))
        return self

    def calibrate(
        self, x_cal: np.ndarray, y_cal: np.ndarray
    ) -> CalibratedGBDTClassifier:
        """Fit probability calibrator strictly on calibration partition."""
        raw = self.clf.predict_proba(x_cal)[:, 1]
        y_int = y_cal.astype(int)
        if len(np.unique(y_int)) < 2:
            return self
        if self.method == "isotonic" and len(y_int) >= 100:
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(raw, y_int)
            self._cal_iso = iso
        else:
            lr = LogisticRegression(random_state=42)
            lr.fit(raw.reshape(-1, 1), y_int)
            self._cal_lr = lr
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Return calibrated positive-class probabilities."""
        raw = self.clf.predict_proba(x)[:, 1]
        if self._cal_iso is not None:
            return self._cal_iso.predict(raw)
        if self._cal_lr is not None:
            return self._cal_lr.predict_proba(raw.reshape(-1, 1))[:, 1]
        return raw


class SimpleLogisticBaseline:
    """Two-feature logistic baseline using only [bg_now, bg_roc_15m]."""

    name = "SimpleLogistic_BG_Slope"

    def __init__(self, bg_idx: int, roc15_idx: int) -> None:
        self.bg_idx = bg_idx
        self.roc15_idx = roc15_idx
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(random_state=42)
        self._cal_lr: LogisticRegression | None = None

    def _slice(self, x: np.ndarray) -> np.ndarray:
        return x[:, [self.bg_idx, self.roc15_idx]]

    def fit(self, x: np.ndarray, y: np.ndarray) -> SimpleLogisticBaseline:
        """Fit logistic regression on [bg_now, bg_roc_15m]."""
        xs = self.scaler.fit_transform(
            self.imputer.fit_transform(self._slice(x))
        )
        self.clf.fit(xs, y.astype(int))
        return self

    def calibrate(
        self, x_cal: np.ndarray, y_cal: np.ndarray
    ) -> SimpleLogisticBaseline:
        """Fit Platt calibrator strictly on calibration partition."""
        xs = self.scaler.transform(self.imputer.transform(self._slice(x_cal)))
        raw = self.clf.predict_proba(xs)[:, 1]
        y_int = y_cal.astype(int)
        if len(np.unique(y_int)) >= 2:
            lr = LogisticRegression(random_state=42)
            lr.fit(raw.reshape(-1, 1), y_int)
            self._cal_lr = lr
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Return calibrated positive-class probabilities."""
        xs = self.scaler.transform(self.imputer.transform(self._slice(x)))
        raw = self.clf.predict_proba(xs)[:, 1]
        if self._cal_lr is not None:
            return self._cal_lr.predict_proba(raw.reshape(-1, 1))[:, 1]
        return raw


class RecencyWeightedLightGBM(LightGBMForecaster):
    """LightGBM forecaster with exponential recency sample weights."""

    def __init__(
        self,
        name: str = "LightGBM_Recency",
        half_life_days: float = 180.0,
        n_estimators: int = 200,
    ) -> None:
        super().__init__(name=name, n_estimators=n_estimators)
        self.half_life_days = half_life_days

    def fit_weighted(
        self,
        x: np.ndarray,
        y: np.ndarray,
        cutoffs_utc: np.ndarray,
    ) -> RecencyWeightedLightGBM:
        """Fit with exponential decay weights relative to train end."""
        t_max = float(cutoffs_utc[-1])
        age_days = np.maximum(0.0, (t_max - cutoffs_utc) / 86400.0)
        weights = np.exp(-np.log(2.0) * age_days / self.half_life_days)
        self.m_pt.fit(x, y, sample_weight=weights)
        self.m_lo.fit(x, y, sample_weight=weights)
        self.m_hi.fit(x, y, sample_weight=weights)
        return self


class ResidualOverStatisticalModel:
    """LightGBM residual forecaster stacked over RidgeAR statistical base."""

    name = "LightGBM_Over_RidgeAR"

    def __init__(self, n_estimators: int = 150) -> None:
        self.base = RidgeARModel()
        self.resid = LightGBMForecaster(
            "LightGBM_Over_RidgeAR", n_estimators=n_estimators
        )

    def fit(self, x: np.ndarray, y: np.ndarray) -> ResidualOverStatisticalModel:
        """Fit RidgeAR on first 70% of train, residual GBDT on full train."""
        split = max(30, int(0.70 * len(x)))
        self.base.fit(x[:split], y[:split])
        pt_b, _, _ = self.base.predict_quantiles(x)
        self.resid.fit(x, y - pt_b)
        return self

    def predict_quantiles(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (point, q05, q95) predictions."""
        pt_b, _, _ = self.base.predict_quantiles(x)
        pt_r, lo_r, hi_r = self.resid.predict_quantiles(x)
        return pt_b + pt_r, pt_b + lo_r, pt_b + hi_r


class StackingEnsembleForecaster:
    """Convex non-negative linear combination fitted on internal val."""

    name = "Ensemble_Convex"

    def __init__(self, components: list[Any]) -> None:
        self.components = components
        self.weights: np.ndarray | None = None

    def fit_weights(
        self, x_val: np.ndarray, y_val: np.ndarray
    ) -> StackingEnsembleForecaster:
        """Solve non-negative least-squares weights on internal val slice."""
        from scipy.optimize import minimize

        preds = np.column_stack(
            [m.predict_quantiles(x_val)[0] for m in self.components]
        )
        k = preds.shape[1]
        init_w = np.full(k, 1.0 / k)

        def _loss(w: np.ndarray) -> float:
            return float(np.mean((preds @ w - y_val) ** 2))

        res = minimize(
            _loss,
            init_w,
            bounds=[(0.0, 1.0)] * k,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        )
        self.weights = (
            res.x / np.sum(res.x)
            if res.success and np.sum(res.x) > 0
            else init_w
        )
        return self

    def predict_quantiles(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return weighted (point, q05, q95) predictions."""
        assert self.weights is not None
        pts, los, his = [], [], []
        for m in self.components:
            p, l_q, h_q = m.predict_quantiles(x)
            pts.append(p)
            los.append(l_q)
            his.append(h_q)
        pt = np.column_stack(pts) @ self.weights
        lo = np.column_stack(los) @ self.weights
        hi = np.column_stack(his) @ self.weights
        return pt, np.minimum(lo, pt), np.maximum(hi, pt)
