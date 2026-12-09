"""Offline predictive intelligence evaluation on existing frozen forecasts.

Computes cell-weighted vs origin-weighted scorecards, circadian performance,
noise-resistant turning-point intelligence, uncertainty risk-coverage, and
internal LightGBM-vs-LSTM complementarity without retraining or tuning.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def scorecard_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    origin_cgm: np.ndarray,
    *,
    low: np.ndarray | None = None,
    high: np.ndarray | None = None,
) -> dict[str, Any]:
    """Cell-weighted & origin-weighted metrics plus directional accuracy."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    c0 = np.asarray(origin_cgm, dtype=np.float64).reshape(-1, 1)
    valid = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(valid):
        return {"n_cells": 0, "cell_mae": None, "origin_mae": None}
    err = yp - yt
    abs_err = np.abs(err)
    cell_mae = float(np.mean(abs_err[valid]))
    row_means = [
        float(np.mean(abs_err[i, valid[i]]))
        for i in range(yt.shape[0])
        if np.any(valid[i])
    ]
    origin_mae = float(np.mean(row_means)) if row_means else None

    dir_ok = valid & np.isfinite(c0) & (np.abs(yt - c0) >= 5.0)
    dir_acc = (
        float(
            np.mean(
                np.sign(yp[dir_ok] - c0.repeat(yt.shape[1], 1)[dir_ok])
                == np.sign(yt[dir_ok] - c0.repeat(yt.shape[1], 1)[dir_ok])
            )
        )
        if np.any(dir_ok)
        else None
    )

    horizons: dict[str, Any] = {}
    for label, step in (("30m", 5), ("60m", 11), ("120m", 23), ("240m", 47)):
        if step < yt.shape[1]:
            m = valid[:, step]
            if np.any(m):
                eh = err[m, step]
                dh = (
                    m
                    & np.isfinite(c0[:, 0])
                    & (np.abs(yt[:, step] - c0[:, 0]) >= 5.0)
                )
                d_acc_h = (
                    float(
                        np.mean(
                            np.sign(yp[dh, step] - c0[dh, 0])
                            == np.sign(yt[dh, step] - c0[dh, 0])
                        )
                    )
                    if np.any(dh)
                    else None
                )
                horizons[label] = {
                    "n": int(np.sum(m)),
                    "mae": round(float(np.mean(np.abs(eh))), 4),
                    "rmse": round(float(np.sqrt(np.mean(eh**2))), 4),
                    "bias": round(float(np.mean(eh)), 4),
                    "directional_acc": (
                        round(d_acc_h, 4) if d_acc_h is not None else None
                    ),
                }

    cov = None
    width = None
    if low is not None and high is not None:
        lo = np.asarray(low, dtype=np.float64)
        hi = np.asarray(high, dtype=np.float64)
        iv = valid & np.isfinite(lo) & np.isfinite(hi)
        if np.any(iv):
            cov = round(
                float(np.mean((yt[iv] >= lo[iv]) & (yt[iv] <= hi[iv]))), 4
            )
            width = round(float(np.mean(hi[iv] - lo[iv])), 4)

    return {
        "n_cells": int(np.sum(valid)),
        "n_origins": len(row_means),
        "cell_mae": round(cell_mae, 4),
        "origin_mae": round(origin_mae, 4) if origin_mae is not None else None,
        "rmse": round(float(np.sqrt(np.mean(err[valid] ** 2))), 4),
        "bias": round(float(np.mean(err[valid])), 4),
        "p95_abs": round(float(np.percentile(abs_err[valid], 95)), 4),
        "directional_acc": round(dir_acc, 4) if dir_acc is not None else None,
        "interval_coverage": cov,
        "interval_width": width,
        "horizons": horizons,
    }


def circadian_breakdown(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lgbm_pred: np.ndarray,
    lstm_pred: np.ndarray,
    local_hours: np.ndarray,
) -> dict[str, Any]:
    """Stratify existing forecasts across causal local-time periods."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    lg = np.asarray(lgbm_pred, dtype=np.float64)
    ls = np.asarray(lstm_pred, dtype=np.float64)
    hrs = np.asarray(local_hours, dtype=np.float64)
    buckets = {
        "morning": (hrs >= 6.0) & (hrs < 12.0),
        "afternoon": (hrs >= 12.0) & (hrs < 18.0),
        "evening": (hrs >= 18.0) & (hrs < 22.0),
        "overnight": (hrs >= 22.0) | (hrs < 6.0),
    }
    out: dict[str, Any] = {}
    for name, rmask in buckets.items():
        if not np.any(rmask):
            out[name] = {"n_origins": 0, "mae": None}
            continue
        valid = np.isfinite(yt[rmask]) & np.isfinite(yp[rmask])
        if not np.any(valid):
            out[name] = {"n_origins": int(np.sum(rmask)), "mae": None}
            continue
        err = yp[rmask][valid] - yt[rmask][valid]
        disagree = np.abs(lg[rmask][valid] - ls[rmask][valid])
        out[name] = {
            "n_origins": int(np.sum(rmask)),
            "n_cells": int(np.sum(valid)),
            "mae": round(float(np.mean(np.abs(err))), 4),
            "bias": round(float(np.mean(err)), 4),
            "large_error_ge50_rate": round(
                float(np.mean(np.abs(err) >= 50.0)), 4
            ),
            "model_disagreement_mean": round(float(np.mean(disagree)), 4),
        }
    return out


def turning_point_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pre_slope_15m: np.ndarray,
    origin_cgm: np.ndarray,
    *,
    slope_thresh: float = 0.5,
    reversal_mgdl: float = 10.0,
) -> dict[str, Any]:
    """Retrospective outcome-defined trajectory reversal evaluation."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    sl = np.asarray(pre_slope_15m, dtype=np.float64)
    c0 = np.asarray(origin_cgm, dtype=np.float64)
    step_30 = min(5, yt.shape[1] - 1)
    step_60 = min(11, yt.shape[1] - 1)

    cats: dict[str, list[int]] = {
        "rising_level_off": [],
        "rising_fall": [],
        "falling_stabilize": [],
        "falling_rise": [],
    }
    for i in range(yt.shape[0]):
        if not (
            np.isfinite(sl[i])
            and np.isfinite(c0[i])
            and np.isfinite(yt[i, step_30])
            and np.isfinite(yt[i, step_60])
            and np.isfinite(yp[i, step_60])
        ):
            continue
        d_post = yt[i, step_60] - c0[i]
        if sl[i] >= slope_thresh:
            if d_post <= -reversal_mgdl:
                cats["rising_fall"].append(i)
            elif abs(d_post) < reversal_mgdl:
                cats["rising_level_off"].append(i)
        elif sl[i] <= -slope_thresh:
            if d_post >= reversal_mgdl:
                cats["falling_rise"].append(i)
            elif abs(d_post) < reversal_mgdl:
                cats["falling_stabilize"].append(i)

    summary: dict[str, Any] = {"outcome_defined_retrospective": True}
    for name, idxs in cats.items():
        if not idxs:
            summary[name] = {
                "n": 0,
                "mae_60m": None,
                "directional_agreement": None,
            }
            continue
        arr = np.asarray(idxs, dtype=np.int64)
        err = yp[arr, step_60] - yt[arr, step_60]
        true_dir = np.sign(yt[arr, step_60] - c0[arr])
        pred_dir = np.sign(yp[arr, step_60] - c0[arr])
        summary[name] = {
            "n": int(arr.size),
            "mae_60m": round(float(np.mean(np.abs(err))), 4),
            "bias_60m": round(float(np.mean(err)), 4),
            "directional_agreement": round(
                float(np.mean(true_dir == pred_dir)), 4
            ),
        }
    return summary


def uncertainty_reliability(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lgbm_pred: np.ndarray,
    lstm_pred: np.ndarray,
) -> dict[str, Any]:
    """Evaluate selective risk-vs-coverage across disagreement quartiles."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    dis = np.abs(
        np.asarray(lgbm_pred, dtype=np.float64)
        - np.asarray(lstm_pred, dtype=np.float64)
    )
    valid = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(dis)
    if not np.any(valid):
        return {"n_cells": 0, "risk_coverage": []}
    abs_err = np.abs(yp[valid] - yt[valid])
    dis_flat = dis[valid]
    corr = (
        float(np.corrcoef(dis_flat, abs_err)[0, 1])
        if abs_err.size >= 2 and np.std(dis_flat) > 1e-9
        else None
    )
    rc: list[dict[str, Any]] = []
    for cov in (0.25, 0.5, 0.75, 1.0):
        thresh = float(np.quantile(dis_flat, cov))
        keep = dis_flat <= thresh
        rc.append(
            {
                "coverage": cov,
                "max_disagreement_mgdl": round(thresh, 4),
                "selective_mae": round(float(np.mean(abs_err[keep])), 4),
            }
        )
    return {
        "n_cells": int(abs_err.size),
        "disagreement_error_corr": round(corr, 4)
        if corr is not None
        else None,
        "risk_coverage": rc,
    }


def internal_complementarity(
    y_true: np.ndarray,
    lgbm_pred: np.ndarray,
    lstm_pred: np.ndarray,
    ens_pred: np.ndarray,
) -> dict[str, Any]:
    """Compare LightGBM vs LSTM errors by horizon and ensemble lift."""
    yt = np.asarray(y_true, dtype=np.float64)
    lg = np.asarray(lgbm_pred, dtype=np.float64)
    ls = np.asarray(lstm_pred, dtype=np.float64)
    en = np.asarray(ens_pred, dtype=np.float64)
    valid = (
        np.isfinite(yt) & np.isfinite(lg) & np.isfinite(ls) & np.isfinite(en)
    )
    if not np.any(valid):
        return {"n_cells": 0, "horizons": {}}
    out_h: dict[str, Any] = {}
    for label, step in (("30m", 5), ("60m", 11), ("120m", 23), ("240m", 47)):
        if step >= yt.shape[1]:
            continue
        m = valid[:, step]
        if not np.any(m):
            continue
        e_lg = lg[m, step] - yt[m, step]
        e_ls = ls[m, step] - yt[m, step]
        e_en = en[m, step] - yt[m, step]
        a_lg, a_ls, a_en = np.abs(e_lg), np.abs(e_ls), np.abs(e_en)
        corr = (
            float(np.corrcoef(e_lg, e_ls)[0, 1])
            if a_lg.size >= 2 and np.std(e_lg) > 1e-9 and np.std(e_ls) > 1e-9
            else None
        )
        p90_lg = np.percentile(a_lg, 90)
        p90_ls = np.percentile(a_ls, 90)
        overlap = float(
            np.sum((a_lg >= p90_lg) & (a_ls >= p90_ls))
            / max(int(np.sum(a_lg >= p90_lg)), 1)
        )
        out_h[label] = {
            "n": int(np.sum(m)),
            "lgbm_mae": round(float(np.mean(a_lg)), 4),
            "lstm_mae": round(float(np.mean(a_ls)), 4),
            "ensemble_mae": round(float(np.mean(a_en)), 4),
            "error_corr": round(corr, 4) if corr is not None else None,
            "disagreement_mean": round(
                float(np.mean(np.abs(lg[m, step] - ls[m, step]))), 4
            ),
            "large_error_overlap": round(overlap, 4),
            "lstm_win_rate": round(float(np.mean(a_ls < a_lg)), 4),
        }
    return {"n_cells": int(np.sum(valid)), "horizons": out_h}
