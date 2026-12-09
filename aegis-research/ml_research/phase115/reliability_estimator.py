"""Lightweight offline Aegis Reliability Estimator & adaptive calibration.

Investigates context-dependent forecast uncertainty using archived out-of-sample
calibration/holdout predictions without retraining underlying glucose models.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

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
RELIABILITY_IMPL_VERSION = "phase117.disagreement_reliability.v2"


def extract_causal_origin_context(
    cgm_table: dict[str, Any],
    origins_utc: np.ndarray,
    *,
    fallback_tz: str = "America/Los_Angeles",
    max_stale_sec: int = 900,
) -> dict[str, np.ndarray]:
    """Extract causal origin CGM, 60m volatility, 15m slope, and local hour.

    Strictly enforces both ``event_utc <= origin_utc`` and
    ``available_utc <= origin_utc`` using canonical CGM records.
    """
    origins = np.asarray(origins_utc, dtype=np.int64)
    n_o = origins.size
    origin_cgm = np.full(n_o, np.nan, dtype=np.float64)
    vol60 = np.full(n_o, np.nan, dtype=np.float64)
    slope15 = np.full(n_o, np.nan, dtype=np.float64)
    local_hours = np.full(n_o, np.nan, dtype=np.float64)

    ev = np.asarray(cgm_table["event_utc"], dtype=np.int64)
    av = np.asarray(cgm_table.get("available_utc", ev), dtype=np.int64)
    val = np.asarray(cgm_table["glucose_mgdl"], dtype=np.float64)
    ok = np.isfinite(val) & (ev > 0)
    ev, av, val = ev[ok], av[ok], val[ok]

    if "utc_offset_min" in cgm_table:
        off_min = np.asarray(cgm_table["utc_offset_min"], dtype=np.float64)[ok]
    else:
        off_min = np.full(ev.size, np.nan, dtype=np.float64)

    order = np.argsort(ev, kind="mergesort")
    ev, av, val, off_min = ev[order], av[order], val[order], off_min[order]
    tz = ZoneInfo(fallback_tz)

    # Sort origins for a fast causal sweep (maintaining original output order)
    o_order = np.argsort(origins, kind="mergesort")
    n_ev = ev.size
    hi = 0
    for oi in o_order:
        t = int(origins[oi])
        while hi < n_ev and ev[hi] <= t:
            hi += 1
        # Scan backward within 1h window (typically <= 15 rows)
        lo = hi - 1
        vals_60: list[float] = []
        t_now: int | None = None
        g_now: float | None = None
        off_now: float = float("nan")
        t_15: int | None = None
        g_15: float | None = None
        best_15_dist = 10_000
        while lo >= 0 and (t - ev[lo]) <= 3600:
            if av[lo] <= t:
                v_cur = float(val[lo])
                dt = t - int(ev[lo])
                vals_60.append(v_cur)
                if t_now is None and dt <= max_stale_sec:
                    t_now = int(ev[lo])
                    g_now = v_cur
                    off_now = float(off_min[lo])
                if 600 <= dt <= 1200:
                    d15 = abs(dt - 900)
                    if d15 < best_15_dist:
                        best_15_dist = d15
                        t_15 = int(ev[lo])
                        g_15 = v_cur
            lo -= 1
        if g_now is not None:
            origin_cgm[oi] = g_now
        if len(vals_60) >= 3:
            vol60[oi] = float(np.std(vals_60))
        if (
            t_now is not None
            and g_now is not None
            and t_15 is not None
            and g_15 is not None
            and t_now > t_15
        ):
            slope15[oi] = float((g_now - g_15) / ((t_now - t_15) / 60.0))
        if np.isfinite(off_now):
            local_sec = t + int(round(off_now * 60.0))
            local_hours[oi] = float((local_sec // 3600) % 24)
        else:
            dt_loc = datetime.fromtimestamp(t, tz=timezone.utc).astimezone(tz)
            local_hours[oi] = float(dt_loc.hour + dt_loc.minute / 60.0)

    return {
        "origin_cgm": origin_cgm,
        "volatility_60m": vol60,
        "slope_15m": slope15,
        "local_hours": local_hours,
    }


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with proper tie handling."""
    n = x.size
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sx[j] == sx[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok], y[ok]
    if xv.size < 10:
        return None
    return _safe_corr(_average_ranks(xv), _average_ranks(yv))


def _conformal_quantile(
    scores: np.ndarray, alpha: float, *, min_samples: int = 20
) -> float:
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    s = scores[np.isfinite(scores)]
    n = s.size
    if n < min_samples:
        raise ValueError(
            f"INSUFFICIENT_CALIBRATION_EVIDENCE: need >= {min_samples}, got {n}"
        )
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(s, level, method="higher"))


def validate_chronological_partitions(
    fit_data: dict[str, np.ndarray],
    cal_data: dict[str, np.ndarray],
    eval_datasets: dict[str, dict[str, np.ndarray]],
    *,
    horizon_steps: int = 48,
    step_sec: int = 300,
) -> dict[str, Any]:
    """Enforce chronological ordering, elapsed-time purge, and zero overlap."""
    req = ("origins_utc", "y_true", "y_pred", "lgbm_pred", "lstm_pred")
    for name, ds in [("fit_data", fit_data), ("cal_data", cal_data)]:
        for k in req:
            if k not in ds:
                raise ValueError(f"{name} missing required key: {k}")
        o = np.asarray(ds["origins_utc"], dtype=np.int64)
        if o.ndim != 1 or o.size < 20:
            raise ValueError(f"{name} origins_utc must be 1D with >= 20 rows.")
        if not np.all(np.diff(o) > 0):
            raise ValueError(f"{name} origins_utc must be strictly increasing.")
        for k in ("y_true", "y_pred", "lgbm_pred", "lstm_pred"):
            arr = np.asarray(ds[k])
            if arr.shape != (o.size, horizon_steps):
                raise ValueError(
                    f"{name}.{k} shape {arr.shape} != "
                    f"({o.size}, {horizon_steps})"
                )

    fit_o = np.asarray(fit_data["origins_utc"], dtype=np.int64)
    cal_o = np.asarray(cal_data["origins_utc"], dtype=np.int64)
    purge_sec = horizon_steps * step_sec
    actual_gap = int(cal_o[0] - fit_o[-1])
    if actual_gap < purge_sec:
        raise ValueError(
            f"Chronological purge violation: cal_start - fit_end = "
            f"{actual_gap}s < {purge_sec}s"
        )

    dev_set = set(fit_o.tolist()) | set(cal_o.tolist())
    eval_summary: dict[str, Any] = {}
    for ename, eds in eval_datasets.items():
        eo = np.asarray(eds["origins_utc"], dtype=np.int64)
        if not np.all(np.diff(eo) > 0):
            raise ValueError(
                f"{ename} origins_utc must be strictly increasing."
            )
        overlap = dev_set & set(eo.tolist())
        if overlap:
            raise ValueError(
                f"Partition leakage: {ename} shares {len(overlap)} origins "
                "with fit/cal partitions."
            )
        eval_summary[ename] = {
            "n_origins": int(eo.size),
            "evidence_class": str(
                eds.get("evidence_class", "previously_inspected_replay")
            ),
        }

    return {
        "fit_origins": int(fit_o.size),
        "cal_origins": int(cal_o.size),
        "fit_cal_purge_sec": actual_gap,
        "required_purge_sec": purge_sec,
        "eval_partitions": eval_summary,
    }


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
    X: np.ndarray, abs_err: np.ndarray, *, l2: float = 10.0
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


@dataclass
class DisagreementReliabilityArtifact:
    """Reusable, serializable offline Method C reliability candidate."""

    intercepts: list[float]
    disagreement_slopes: list[float]
    conformal_multipliers: list[float]
    horizon: int
    alpha: float
    forecast_component_ids: dict[str, str]
    point_forecast_id: str
    normalization_id: str
    fit_population_id: str
    cal_population_id: str
    training_data_fingerprint: str
    calibration_id: str = "equal_weight_baseline"
    dependency_versions: dict[str, str] = field(default_factory=dict)
    implementation_version: str = RELIABILITY_IMPL_VERSION
    research_only: bool = True
    prohibited_for_treatment: bool = True

    @classmethod
    def fit_and_calibrate(
        cls,
        fit_data: dict[str, np.ndarray],
        cal_data: dict[str, np.ndarray],
        *,
        alpha: float = 0.10,
        point_offsets: np.ndarray | None = None,
        forecast_component_ids: dict[str, str] | None = None,
        point_forecast_id: str = "phase19_equal_weight_ensemble",
        normalization_id: str = "sealed_epoch_sidecar",
        calibration_id: str = "equal_weight_baseline",
        dependency_versions: dict[str, str] | None = None,
        fit_population_id: str = "cal_fit",
        cal_population_id: str = "cal_cal",
    ) -> DisagreementReliabilityArtifact:
        horizon = fit_data["y_true"].shape[1]
        off = (
            np.zeros(horizon, dtype=np.float64)
            if point_offsets is None
            else np.asarray(point_offsets, dtype=np.float64).reshape(-1)
        )
        fit_dis = np.abs(fit_data["lgbm_pred"] - fit_data["lstm_pred"])
        fit_err = np.abs(
            fit_data["y_true"] - (fit_data["y_pred"] + off[None, :])
        )
        cal_dis = np.abs(cal_data["lgbm_pred"] - cal_data["lstm_pred"])
        cal_err = np.abs(
            cal_data["y_true"] - (cal_data["y_pred"] + off[None, :])
        )

        intercepts: list[float] = []
        slopes: list[float] = []
        mults: list[float] = []
        for st in range(horizon):
            m_f = np.isfinite(fit_err[:, st]) & np.isfinite(fit_dis[:, st])
            if int(np.sum(m_f)) >= 20 and np.std(fit_dis[m_f, st]) > 1e-6:
                X_f = np.column_stack(
                    [np.ones(int(np.sum(m_f))), fit_dis[m_f, st]]
                )
                a, b = np.linalg.lstsq(X_f, fit_err[m_f, st], rcond=None)[0]
                a = max(float(a), 1.0)
                b = max(float(b), 0.0)
            else:
                if not np.any(m_f):
                    raise ValueError(f"INSUFFICIENT_FIT_EVIDENCE at step {st}")
                a = max(float(np.nanmedian(fit_err[:, st])), 1.0)
                b = 0.0
            hat_c = np.maximum(a + b * cal_dis[:, st], 1.0)
            m_c = np.isfinite(cal_err[:, st]) & np.isfinite(hat_c)
            q_c = _conformal_quantile(cal_err[m_c, st] / hat_c[m_c], alpha)
            intercepts.append(round(a, 6))
            slopes.append(round(b, 6))
            mults.append(round(q_c, 6))

        comp_ids = dict(
            forecast_component_ids
            or {"lgbm": "lgbm_parent", "lstm": "contextual_lstm"}
        )
        dep_vers = dict(dependency_versions or {"numpy": np.__version__})
        fp_h = hashlib.sha256()
        for ds in (fit_data, cal_data):
            for k in (
                "origins_utc",
                "y_true",
                "y_pred",
                "lgbm_pred",
                "lstm_pred",
            ):
                fp_h.update(
                    np.ascontiguousarray(
                        np.asarray(ds[k], dtype=np.float64)
                    ).tobytes()
                )
        fp_h.update(
            json.dumps(
                {
                    "comp": comp_ids,
                    "point": point_forecast_id,
                    "norm": normalization_id,
                    "cal_id": calibration_id,
                    "deps": dep_vers,
                    "horizon": int(horizon),
                    "alpha": float(alpha),
                    "impl": RELIABILITY_IMPL_VERSION,
                },
                sort_keys=True,
            ).encode("utf-8")
        )
        return cls(
            intercepts=intercepts,
            disagreement_slopes=slopes,
            conformal_multipliers=mults,
            horizon=int(horizon),
            alpha=float(alpha),
            forecast_component_ids=comp_ids,
            point_forecast_id=point_forecast_id,
            normalization_id=normalization_id,
            fit_population_id=fit_population_id,
            cal_population_id=cal_population_id,
            training_data_fingerprint=fp_h.hexdigest(),
            calibration_id=calibration_id,
            dependency_versions=dep_vers,
        )

    def predict_uncertainty(
        self,
        lgbm_pred: np.ndarray,
        lstm_pred: np.ndarray,
        *,
        forecast_component_ids: dict[str, str] | None = None,
        normalization_id: str | None = None,
    ) -> dict[str, np.ndarray]:
        if not self.research_only or not self.prohibited_for_treatment:
            raise ValueError(
                "Reliability artifact violates research-only safety."
            )
        if (
            forecast_component_ids is not None
            and forecast_component_ids != self.forecast_component_ids
        ):
            raise ValueError("Forecast component identity mismatch.")
        if (
            normalization_id is not None
            and normalization_id != self.normalization_id
        ):
            raise ValueError("Normalization identity mismatch.")
        lg = np.asarray(lgbm_pred, dtype=np.float64)
        ls = np.asarray(lstm_pred, dtype=np.float64)
        if lg.ndim != 2 or ls.shape != lg.shape or lg.shape[1] != self.horizon:
            raise ValueError(
                f"Expected shape (N, {self.horizon}), "
                f"got {lg.shape} and {ls.shape}"
            )
        dis = np.abs(lg - ls)
        valid = np.isfinite(dis)
        a = np.asarray(self.intercepts, dtype=np.float64).reshape(1, -1)
        b = np.asarray(self.disagreement_slopes, dtype=np.float64).reshape(
            1, -1
        )
        q = np.asarray(self.conformal_multipliers, dtype=np.float64).reshape(
            1, -1
        )
        err_hat = np.where(valid, np.maximum(a + b * dis, 1.0), np.nan)
        half_width = np.where(valid, q * err_hat, np.nan)
        return {
            "err_hat": err_hat,
            "half_width": half_width,
            "valid_mask": valid,
        }

    def save(self, out_dir: Path) -> Path:
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        payload = {
            "intercepts": self.intercepts,
            "disagreement_slopes": self.disagreement_slopes,
            "conformal_multipliers": self.conformal_multipliers,
            "horizon": self.horizon,
            "alpha": self.alpha,
            "forecast_component_ids": self.forecast_component_ids,
            "point_forecast_id": self.point_forecast_id,
            "normalization_id": self.normalization_id,
            "fit_population_id": self.fit_population_id,
            "cal_population_id": self.cal_population_id,
            "training_data_fingerprint": self.training_data_fingerprint,
            "calibration_id": self.calibration_id,
            "dependency_versions": self.dependency_versions,
            "implementation_version": self.implementation_version,
            "research_only": self.research_only,
            "prohibited_for_treatment": self.prohibited_for_treatment,
        }
        raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
        art_p = root / "reliability_method_c.json"
        tmp = root / "reliability_method_c.json.tmp"
        tmp.write_bytes(raw)
        os.replace(tmp, art_p)
        manifest = {
            "artifact_sha256": hashlib.sha256(raw).hexdigest(),
            "implementation_version": self.implementation_version,
        }
        m_tmp = root / "manifest.json.tmp"
        m_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(m_tmp, root / "manifest.json")
        return art_p

    @classmethod
    def load(cls, out_dir: Path) -> DisagreementReliabilityArtifact:
        root = Path(out_dir)
        raw = (root / "reliability_method_c.json").read_bytes()
        man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if man.get("artifact_sha256") != hashlib.sha256(raw).hexdigest():
            raise ValueError("Reliability artifact checksum mismatch.")
        data = json.loads(raw.decode("utf-8"))
        if (
            data.get("research_only") is not True
            or data.get("prohibited_for_treatment") is not True
        ):
            raise ValueError("Reliability artifact must remain research-only.")
        h = int(data["horizon"])
        if h <= 0 or not (0.0 < float(data["alpha"]) < 1.0):
            raise ValueError("Invalid reliability artifact horizon or alpha.")
        for key, lo_bound in (
            ("intercepts", 1.0),
            ("disagreement_slopes", 0.0),
            ("conformal_multipliers", 1e-6),
        ):
            arr = np.asarray(data[key], dtype=np.float64)
            if arr.shape != (h,) or not np.all(np.isfinite(arr)):
                raise ValueError(f"Invalid or nonfinite {key} in artifact.")
            if np.any(arr < lo_bound):
                raise ValueError(f"Out-of-range {key} in artifact.")
        return cls(**data)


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


def _paired_score_diff_ci(
    origins_utc: np.ndarray,
    y_true: np.ndarray,
    lo_a: np.ndarray,
    hi_a: np.ndarray,
    lo_b: np.ndarray,
    hi_b: np.ndarray,
    *,
    alpha: float = 0.10,
    block_hours: int = 6,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired interval score difference (B - A) with block-bootstrap 95% CI."""
    yt = np.asarray(y_true, dtype=np.float64)
    valid = (
        np.isfinite(yt)
        & np.isfinite(lo_a)
        & np.isfinite(hi_a)
        & np.isfinite(lo_b)
        & np.isfinite(hi_b)
        & (hi_a >= lo_a)
        & (hi_b >= lo_b)
    )
    if not np.any(valid):
        return {"mean_diff": None, "ci95": None}
    wa = (hi_a - lo_a) + (2.0 / alpha) * (
        np.maximum(lo_a - yt, 0.0) + np.maximum(yt - hi_a, 0.0)
    )
    wb = (hi_b - lo_b) + (2.0 / alpha) * (
        np.maximum(lo_b - yt, 0.0) + np.maximum(yt - hi_b, 0.0)
    )
    diff = np.where(valid, wb - wa, np.nan)
    row_mean = np.nanmean(diff, axis=1)
    row_cnt = np.sum(valid, axis=1)
    ok_r = row_cnt > 0
    if not np.any(ok_r):
        return {"mean_diff": None, "ci95": None}
    pt_diff = float(
        np.sum(row_mean[ok_r] * row_cnt[ok_r]) / np.sum(row_cnt[ok_r])
    )

    ts = np.asarray(origins_utc, dtype=np.int64)[ok_r]
    rm = row_mean[ok_r]
    rc = row_cnt[ok_r]
    b_ids = ts // (block_hours * 3600)
    uniq_b, inv = np.unique(b_ids, return_inverse=True)
    nb = uniq_b.size
    if nb < 5:
        return {
            "mean_diff": round(pt_diff, 4),
            "ci95": None,
            "n_blocks": int(nb),
        }
    groups = [np.flatnonzero(inv == b) for b in range(nb)]
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        picks = rng.integers(0, nb, size=nb)
        idx = np.concatenate([groups[b] for b in picks])
        boots.append(float(np.sum(rm[idx] * rc[idx]) / np.sum(rc[idx])))
    return {
        "mean_diff": round(pt_diff, 4),
        "ci95": [
            round(float(np.quantile(boots, 0.025)), 4),
            round(float(np.quantile(boots, 0.975)), 4),
        ],
        "n_blocks": int(nb),
    }


def diagnose_covariate_shift(
    ref_data: dict[str, np.ndarray],
    target_data: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Quantify distribution shift across the compact reliability covariates."""
    ref_dis = np.abs(ref_data["lgbm_pred"] - ref_data["lstm_pred"])[:, 23]
    tgt_dis = np.abs(target_data["lgbm_pred"] - target_data["lstm_pred"])[:, 23]
    covs = {
        "disagreement_120m": (ref_dis, tgt_dis),
        "volatility_60m": (
            ref_data["volatility_60m"],
            target_data["volatility_60m"],
        ),
        "slope_15m": (ref_data["slope_15m"], target_data["slope_15m"]),
        "origin_cgm": (ref_data["origin_cgm"], target_data["origin_cgm"]),
        "context_avail_frac": (
            ref_data["context_avail_frac"],
            target_data["context_avail_frac"],
        ),
        "local_hours": (ref_data["local_hours"], target_data["local_hours"]),
    }
    report: dict[str, Any] = {}
    for cname, (r_arr, t_arr) in covs.items():
        r = np.asarray(r_arr, dtype=np.float64)
        t = np.asarray(t_arr, dtype=np.float64)
        rf, tf = r[np.isfinite(r)], t[np.isfinite(t)]
        rm = float(np.mean(rf)) if rf.size else None
        rs = float(np.std(rf)) if rf.size else None
        tm = float(np.mean(tf)) if tf.size else None
        ts = float(np.std(tf)) if tf.size else None
        smd = (
            round((tm - rm) / rs, 4)
            if (rm is not None and tm is not None and rs and rs > 1e-6)
            else None
        )
        report[cname] = {
            "ref_mean": round(rm, 4) if rm is not None else None,
            "ref_std": round(rs, 4) if rs is not None else None,
            "target_mean": round(tm, 4) if tm is not None else None,
            "target_std": round(ts, 4) if ts is not None else None,
            "standardized_mean_diff": smd,
            "ref_missing_rate": round(float(np.mean(~np.isfinite(r))), 4),
            "target_missing_rate": round(float(np.mean(~np.isfinite(t))), 4),
        }
    return report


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
    matched_point_mode: bool = False,
) -> dict[str, Any]:
    """Fit Methods B, C, D on fit_data/cal_data and score eval_datasets."""
    partition_check = validate_chronological_partitions(
        fit_data,
        cal_data,
        eval_datasets,
        horizon_steps=fit_data["y_true"].shape[1],
    )
    t0 = time.perf_counter()
    horizon = fit_data["y_true"].shape[1]
    steps = tuple(range(horizon))
    off = np.asarray(frozen_offsets, dtype=np.float64).reshape(1, -1)
    fit_pt = fit_data["y_pred"] + (off if matched_point_mode else 0.0)
    cal_pt = cal_data["y_pred"] + (off if matched_point_mode else 0.0)

    # Fit Method B (horizon-only empirical residual quantile on cal_data)
    cal_err = np.abs(cal_data["y_true"] - cal_pt)
    b_pads = np.zeros(horizon, dtype=np.float64)
    for st in steps:
        b_pads[st] = _conformal_quantile(cal_err[:, st], alpha)

    # Fit Method C (disagreement OLS on fit_data, conformalized on cal_data)
    c_art = DisagreementReliabilityArtifact.fit_and_calibrate(
        fit_data,
        cal_data,
        alpha=alpha,
        point_offsets=frozen_offsets if matched_point_mode else None,
    )

    # Fit Method D (compact Ridge on fit_data, conformalized on cal_data)
    fit_dis = np.abs(fit_data["lgbm_pred"] - fit_data["lstm_pred"])
    fit_err = np.abs(fit_data["y_true"] - fit_pt)
    cal_dis = np.abs(cal_data["lgbm_pred"] - cal_data["lstm_pred"])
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

    results: dict[str, Any] = {}
    for dname, d in eval_datasets.items():
        n_ev = d["y_true"].shape[0]
        yp_raw = np.asarray(d["y_pred"], dtype=np.float64)
        a_pt = yp_raw + off
        eval_pt = a_pt if matched_point_mode else yp_raw
        yt = np.asarray(d["y_true"], dtype=np.float64)
        lg = np.asarray(d["lgbm_pred"], dtype=np.float64)
        ls = np.asarray(d["lstm_pred"], dtype=np.float64)
        dis = np.abs(lg - ls)

        a_lo = a_pt - frozen_pads.reshape(1, -1)
        a_hi = a_pt + frozen_pads.reshape(1, -1)

        b_lo = eval_pt - b_pads.reshape(1, -1)
        b_hi = eval_pt + b_pads.reshape(1, -1)

        c_out = c_art.predict_uncertainty(lg, ls)
        c_hat = c_out["err_hat"]
        c_lo = eval_pt - c_out["half_width"]
        c_hi = eval_pt + c_out["half_width"]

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
        d_lo = eval_pt - d_hw
        d_hi = eval_pt + d_hw

        results[dname] = {
            "n_origins": int(n_ev),
            "paired_score_diff_C_minus_A": _paired_score_diff_ci(
                d["origins_utc"], yt, a_lo, a_hi, c_lo, c_hi, alpha=alpha
            ),
            "paired_score_diff_D_minus_A": _paired_score_diff_ci(
                d["origins_utc"], yt, a_lo, a_hi, d_lo, d_hi, alpha=alpha
            ),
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
                    eval_pt,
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
                    eval_pt,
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
                    eval_pt,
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
        "matched_point_mode": matched_point_mode,
        "partition_validation": partition_check,
        "fit_runtime_sec": fit_runtime_s,
        "feature_names": list(COMPACT_FEATURE_NAMES),
        "n_fit_origins": int(fit_data["y_true"].shape[0]),
        "n_cal_origins": int(cal_data["y_true"].shape[0]),
        "method_c_artifact": c_art,
        "evaluations": results,
    }
