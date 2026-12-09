"""Lightweight offline Aegis Reliability Estimator & adaptive calibration.

Investigates context-dependent forecast uncertainty using archived out-of-sample
calibration/holdout predictions without retraining underlying glucose models.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from ml_research.phase114.reliability_and_temporal import (
    HORIZON_STEPS,
    _partial_corr_over_two,
    _safe_corr,
    calibration_quality_analysis,
)

EVAL_HORIZON_STEPS = HORIZON_STEPS
COMPACT_FEATURE_NAMES: tuple[str, ...] = (
    "disagreement_abs",
    "horizon_min",
    "volatility_60m",
    "slope_15m",
    "abs_slope_15m",
    "origin_cgm",
    "context_avail_frac",
    "local_hour_sin",
    "local_hour_cos",
)


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok], y[ok]
    if xv.size < 10:
        return None
    rx = np.argsort(np.argsort(xv)).astype(np.float64)
    ry = np.argsort(np.argsort(yv)).astype(np.float64)
    return _safe_corr(rx, ry)


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    s = scores[np.isfinite(scores)]
    n = s.size
    if n == 0:
        return 1.0
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(s, level, method="higher"))


def _build_step_features(
    disagreement: np.ndarray,
    volatility_60m: np.ndarray,
    slope_15m: np.ndarray,
    origin_cgm: np.ndarray,
    context_avail_frac: np.ndarray,
    local_hours: np.ndarray,
    steps: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble compact causal features across (origin, selected steps)."""
    n_orig = disagreement.shape[0]
    n_s = len(steps)
    vol = np.asarray(volatility_60m, dtype=np.float64)
    sl = np.asarray(slope_15m, dtype=np.float64)
    c0 = np.asarray(origin_cgm, dtype=np.float64)
    ctx = np.asarray(context_avail_frac, dtype=np.float64)
    hrs = np.asarray(local_hours, dtype=np.float64)
    ang = 2.0 * np.pi * (hrs / 24.0)
    h_sin = np.sin(ang)
    h_cos = np.cos(ang)

    X = np.empty((n_orig * n_s, len(COMPACT_FEATURE_NAMES)), dtype=np.float64)
    step_idx = np.empty(n_orig * n_s, dtype=np.int64)
    row_idx = np.empty(n_orig * n_s, dtype=np.int64)
    for k, st in enumerate(steps):
        slc = slice(k * n_orig, (k + 1) * n_orig)
        X[slc, 0] = disagreement[:, st]
        X[slc, 1] = float((st + 1) * 5)
        X[slc, 2] = vol
        X[slc, 3] = sl
        X[slc, 4] = np.abs(sl)
        X[slc, 5] = c0
        X[slc, 6] = ctx
        X[slc, 7] = h_sin
        X[slc, 8] = h_cos
        step_idx[slc] = st
        row_idx[slc] = np.arange(n_orig, dtype=np.int64)
    return X, step_idx, row_idx


def _fit_ridge_log1p(
    X: np.ndarray,
    abs_err: np.ndarray,
    *,
    l2: float = 10.0,
) -> dict[str, Any]:
    """Fit Ridge estimator for log1p(|err|) strictly on fit split."""
    ok = np.isfinite(abs_err)
    Xf = X[ok]
    yf = np.log1p(np.maximum(abs_err[ok], 0.0))
    med = np.nanmedian(Xf, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xc = np.where(np.isfinite(Xf), Xf, med)
    mean = np.mean(Xc, axis=0)
    std = np.std(Xc, axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    Z = (Xc - mean) / std
    Zd = np.column_stack([np.ones(Z.shape[0]), Z])
    reg = np.eye(Zd.shape[1]) * l2
    reg[0, 0] = 0.0
    beta = np.linalg.solve(Zd.T @ Zd + reg, Zd.T @ yf)
    return {"median": med, "mean": mean, "std": std, "beta": beta}


def _predict_ridge_log1p(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    Xc = np.where(np.isfinite(X), X, model["median"])
    Z = (Xc - model["mean"]) / model["std"]
    Zd = np.column_stack([np.ones(Z.shape[0]), Z])
    raw = Zd @ model["beta"]
    return np.maximum(np.expm1(np.clip(raw, 0.0, 7.0)), 1.0)


def evaluate_uncertainty_method(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    lgbm_pred: np.ndarray,
    lstm_pred: np.ndarray,
    origin_cgm: np.ndarray,
    *,
    err_hat: np.ndarray | None = None,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Compute primary and secondary uncertainty metrics for one method."""
    cal = calibration_quality_analysis(
        y_true,
        y_pred,
        low,
        high,
        lgbm_pred,
        lstm_pred,
        origin_cgm,
        alpha=alpha,
    )
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    lo = np.asarray(low, dtype=np.float64)
    hi = np.asarray(high, dtype=np.float64)
    valid = (
        np.isfinite(yt)
        & np.isfinite(yp)
        & np.isfinite(lo)
        & np.isfinite(hi)
        & (hi >= lo)
    )
    half_w = 0.5 * (hi - lo)
    abs_err = np.abs(yt - yp)
    overconf = (
        round(float(np.mean(abs_err[valid] > half_w[valid])), 4)
        if np.any(valid)
        else None
    )

    sec: dict[str, Any] = {"overconfidence_freq": overconf}
    if err_hat is not None:
        eh = np.asarray(err_hat, dtype=np.float64)
        m = valid & np.isfinite(eh)
        if np.any(m):
            sec["error_estimator_mae"] = round(
                float(np.mean(np.abs(eh[m] - abs_err[m]))), 4
            )
            sec["error_estimator_spearman"] = _spearman_corr(eh[m], abs_err[m])
            step_120 = 23
            if step_120 < yt.shape[1]:
                m120 = m[:, step_120]
                if int(np.sum(m120)) >= 20:
                    rc = []
                    for req in (0.25, 0.5, 0.75, 1.0):
                        thr = float(np.quantile(eh[m120, step_120], req))
                        keep = eh[m120, step_120] <= thr
                        rc.append(
                            {
                                "requested_coverage": req,
                                "actual_coverage": round(
                                    float(np.mean(keep)), 4
                                ),
                                "n_retained": int(np.sum(keep)),
                                "selective_mae_120m": round(
                                    float(
                                        np.mean(abs_err[m120, step_120][keep])
                                    ),
                                    4,
                                ),
                            }
                        )
                    sec["risk_coverage_120m"] = rc

    return {"method": name, "calibration": cal, "secondary": sec}


def dependence_aware_disagreement(
    origins_utc: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lgbm_pred: np.ndarray,
    lstm_pred: np.ndarray,
    volatility_60m: np.ndarray,
    abs_slope_15m: np.ndarray,
    *,
    block_hours: tuple[int, ...] = (6, 12, 24),
    n_boot: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Elapsed-time block-bootstrap CIs across multiple block lengths."""
    origins = np.asarray(origins_utc, dtype=np.int64)
    duration_days = (
        round(float(origins.max() - origins.min()) / 86400.0, 2)
        if origins.size > 1
        else 0.0
    )
    out: dict[str, Any] = {
        "effective_duration_days": duration_days,
        "n_origins": int(origins.size),
        "horizons": {},
    }
    rng = np.random.default_rng(seed)

    for label, step in EVAL_HORIZON_STEPS:
        if step >= y_true.shape[1]:
            continue
        m = (
            np.isfinite(y_true[:, step])
            & np.isfinite(y_pred[:, step])
            & np.isfinite(lgbm_pred[:, step])
            & np.isfinite(lstm_pred[:, step])
        )
        n = int(np.sum(m))
        if n < 20:
            out["horizons"][label] = {"n": n, "status": "INSUFFICIENT_DATA"}
            continue
        ts = origins[m]
        abs_err = np.abs(y_pred[m, step] - y_true[m, step])
        dis = np.abs(lgbm_pred[m, step] - lstm_pred[m, step])
        vol = np.asarray(volatility_60m, dtype=np.float64)[m]
        trd = np.asarray(abs_slope_15m, dtype=np.float64)[m]

        point_corr = _safe_corr(dis, abs_err)
        point_partial = _partial_corr_over_two(abs_err, dis, vol, trd)
        by_block: dict[str, Any] = {}
        for bh in block_hours:
            b_ids = ts // (bh * 3600)
            uniq_b, inv = np.unique(b_ids, return_inverse=True)
            nb = uniq_b.size
            if nb < 5:
                by_block[f"{bh}h"] = {
                    "n_blocks": int(nb),
                    "status": "INSUFFICIENT_BLOCKS",
                }
                continue
            groups = [np.flatnonzero(inv == b) for b in range(nb)]
            corrs: list[float] = []
            partials: list[float] = []
            for _ in range(n_boot):
                picks = rng.integers(0, nb, size=nb)
                idx = np.concatenate([groups[b] for b in picks])
                c = _safe_corr(dis[idx], abs_err[idx])
                p = _partial_corr_over_two(
                    abs_err[idx], dis[idx], vol[idx], trd[idx]
                )
                if c is not None:
                    corrs.append(c)
                if p is not None:
                    partials.append(p)
            by_block[f"{bh}h"] = {
                "n_blocks": int(nb),
                "corr_ci95": (
                    [
                        round(float(np.quantile(corrs, 0.025)), 4),
                        round(float(np.quantile(corrs, 0.975)), 4),
                    ]
                    if len(corrs) >= 20
                    else None
                ),
                "partial_corr_ci95": (
                    [
                        round(float(np.quantile(partials, 0.025)), 4),
                        round(float(np.quantile(partials, 0.975)), 4),
                    ]
                    if len(partials) >= 20
                    else None
                ),
            }
        out["horizons"][label] = {
            "n": n,
            "disagreement_corr": point_corr,
            "partial_corr": point_partial,
            "blocks": by_block,
        }
    return out


def fit_and_evaluate_reliability_experiment(
    *,
    fit_data: dict[str, np.ndarray],
    cal_data: dict[str, np.ndarray],
    eval_datasets: dict[str, dict[str, np.ndarray]],
    frozen_offsets: np.ndarray,
    frozen_pads: np.ndarray,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Fit Methods B, C, D on fit_data/cal_data and score eval_datasets."""
    t0 = time.perf_counter()
    horizon = fit_data["y_true"].shape[1]
    steps = tuple(range(horizon))

    # Fit Method B (horizon-only empirical residual quantile on cal_data)
    cal_err = np.abs(cal_data["y_true"] - cal_data["y_pred"])
    b_pads = np.zeros(horizon, dtype=np.float64)
    for st in steps:
        b_pads[st] = _conformal_quantile(cal_err[:, st], alpha)

    # Fit Method C (disagreement OLS on fit_data, conformalized on cal_data)
    fit_dis = np.abs(fit_data["lgbm_pred"] - fit_data["lstm_pred"])
    fit_err = np.abs(fit_data["y_true"] - fit_data["y_pred"])
    cal_dis = np.abs(cal_data["lgbm_pred"] - cal_data["lstm_pred"])
    c_params: list[tuple[float, float, float]] = []
    for st in steps:
        m_f = np.isfinite(fit_err[:, st]) & np.isfinite(fit_dis[:, st])
        if int(np.sum(m_f)) >= 20 and np.std(fit_dis[m_f, st]) > 1e-6:
            X_f = np.column_stack([np.ones(int(np.sum(m_f))), fit_dis[m_f, st]])
            a, b = np.linalg.lstsq(X_f, fit_err[m_f, st], rcond=None)[0]
            b = max(float(b), 0.0)
            a = max(float(a), 1.0)
        else:
            a = float(np.nanmedian(fit_err[:, st])) if np.any(m_f) else 15.0
            b = 0.0
        hat_c = np.maximum(a + b * cal_dis[:, st], 1.0)
        m_c = np.isfinite(cal_err[:, st]) & np.isfinite(hat_c)
        q_c = _conformal_quantile(cal_err[m_c, st] / hat_c[m_c], alpha)
        c_params.append((a, b, q_c))

    # Fit Method D (compact Ridge on fit_data, conformalized on cal_data)
    X_fit, _, _ = _build_step_features(
        fit_dis,
        fit_data["volatility_60m"],
        fit_data["slope_15m"],
        fit_data["origin_cgm"],
        fit_data["context_avail_frac"],
        fit_data["local_hours"],
        steps,
    )
    y_fit_flat = np.concatenate([fit_err[:, st] for st in steps])
    d_model = _fit_ridge_log1p(X_fit, y_fit_flat)

    X_cal, _, _ = _build_step_features(
        cal_dis,
        cal_data["volatility_60m"],
        cal_data["slope_15m"],
        cal_data["origin_cgm"],
        cal_data["context_avail_frac"],
        cal_data["local_hours"],
        steps,
    )
    hat_d_cal_flat = _predict_ridge_log1p(d_model, X_cal)
    n_cal = cal_data["y_true"].shape[0]
    hat_d_cal = np.column_stack(
        [hat_d_cal_flat[k * n_cal : (k + 1) * n_cal] for k in range(horizon)]
    )
    d_scales = np.ones(horizon, dtype=np.float64)
    for st in steps:
        m_c = np.isfinite(cal_err[:, st]) & np.isfinite(hat_d_cal[:, st])
        d_scales[st] = _conformal_quantile(
            cal_err[m_c, st] / hat_d_cal[m_c, st], alpha
        )

    fit_runtime_s = round(time.perf_counter() - t0, 4)

    # Evaluate across all eval_datasets
    results: dict[str, Any] = {}
    for dname, d in eval_datasets.items():
        n_ev = d["y_true"].shape[0]
        yp = np.asarray(d["y_pred"], dtype=np.float64)
        yt = np.asarray(d["y_true"], dtype=np.float64)
        lg = np.asarray(d["lgbm_pred"], dtype=np.float64)
        ls = np.asarray(d["lstm_pred"], dtype=np.float64)
        dis = np.abs(lg - ls)

        # Method A: Frozen intervals
        a_pt = yp + frozen_offsets.reshape(1, -1)
        a_lo = a_pt - frozen_pads.reshape(1, -1)
        a_hi = a_pt + frozen_pads.reshape(1, -1)

        # Method B: Horizon empirical
        b_lo = yp - b_pads.reshape(1, -1)
        b_hi = yp + b_pads.reshape(1, -1)

        # Method C: Disagreement-aware
        c_hat = np.empty_like(yp)
        c_hw = np.empty_like(yp)
        for st in steps:
            a, b, q_c = c_params[st]
            c_hat[:, st] = np.maximum(a + b * dis[:, st], 1.0)
            c_hw[:, st] = q_c * c_hat[:, st]
        c_lo = yp - c_hw
        c_hi = yp + c_hw

        # Method D: Multivariable compact feature estimator
        X_ev, _, _ = _build_step_features(
            dis,
            d["volatility_60m"],
            d["slope_15m"],
            d["origin_cgm"],
            d["context_avail_frac"],
            d["local_hours"],
            steps,
        )
        hat_d_flat = _predict_ridge_log1p(d_model, X_ev)
        d_hat = np.column_stack(
            [hat_d_flat[k * n_ev : (k + 1) * n_ev] for k in range(horizon)]
        )
        d_hw = d_hat * d_scales.reshape(1, -1)
        d_lo = yp - d_hw
        d_hi = yp + d_hw

        results[dname] = {
            "n_origins": int(n_ev),
            "methods": {
                "A_frozen_intervals": evaluate_uncertainty_method(
                    "A_frozen_intervals",
                    yt,
                    a_pt,
                    a_lo,
                    a_hi,
                    lg,
                    ls,
                    d["origin_cgm"],
                    alpha=alpha,
                ),
                "B_horizon_empirical": evaluate_uncertainty_method(
                    "B_horizon_empirical",
                    yt,
                    yp,
                    b_lo,
                    b_hi,
                    lg,
                    ls,
                    d["origin_cgm"],
                    alpha=alpha,
                ),
                "C_disagreement_conformal": evaluate_uncertainty_method(
                    "C_disagreement_conformal",
                    yt,
                    yp,
                    c_lo,
                    c_hi,
                    lg,
                    ls,
                    d["origin_cgm"],
                    err_hat=c_hat,
                    alpha=alpha,
                ),
                "D_multivariable_conformal": evaluate_uncertainty_method(
                    "D_multivariable_conformal",
                    yt,
                    yp,
                    d_lo,
                    d_hi,
                    lg,
                    ls,
                    d["origin_cgm"],
                    err_hat=d_hat,
                    alpha=alpha,
                ),
            },
        }

    return {
        "fit_runtime_sec": fit_runtime_s,
        "feature_names": list(COMPACT_FEATURE_NAMES),
        "n_fit_origins": int(fit_data["y_true"].shape[0]),
        "n_cal_origins": int(cal_data["y_true"].shape[0]),
        "evaluations": results,
    }
