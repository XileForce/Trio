"""Tier 4 scores, ensembles, and prespecified gate rules.

Weights and calibrators see only the rows the caller passes. The historical
holdout is not an argument of any fit. Thresholds below were fixed before
the holdout was scored.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ml_research.evaluation import paired_skill_bootstrap
from ml_research.foundation.ensembles import (
    apply_conformalized_residual_interval,
    combine_points,
    equal_weight_control,
    fit_conformalized_residual_interval,
    fit_convex_weights,
)
from ml_research.uncertainty import pinball_loss, winkler_interval_score

ENDPOINT_STEPS: dict[int, int] = {
    30: 5,
    60: 11,
    120: 23,
    180: 35,
    240: 47,
}
PRIMARY_HORIZONS: tuple[int, ...] = (30, 60)
BLOCK_LENGTHS: tuple[int, ...] = (12, 24, 48, 72)
NW_LAGS: tuple[int, ...] = (12, 24, 48, 72)
HYPO_MGDL = 70.0
HYPER_MGDL = 180.0
RAPID_DELTA_MGDL = 30.0
DISTILLATION_MARGIN_MGDL = 1.0
MIN_PAIRED_ROWS = 200
ABSTAIN_MAX_WIDTH: dict[int, float] = {30: 160.0, 60: 220.0}
WIDTH_OBSERVATION_MIN = 0.5

_Z95 = 1.959963984540054


def _finite(values: np.ndarray) -> np.ndarray:
    return np.isfinite(np.asarray(values, dtype=np.float64))


def pad_steps(values: np.ndarray, steps: int = 48) -> np.ndarray:
    """Right-pad a path with NaN. Does not interpolate missing steps."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("A path must have shape (n, steps).")
    if arr.shape[1] == steps:
        return arr
    if arr.shape[1] > steps:
        return arr[:, :steps]
    out = np.full((arr.shape[0], steps), np.nan, dtype=np.float64)
    out[:, : arr.shape[1]] = arr
    return out


def dev_selection_calibration(
    n_rows: int, embargo: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Chronological dev split. The two masks do not overlap."""
    n = int(n_rows)
    selection = np.zeros(n, dtype=bool)
    calibration = np.zeros(n, dtype=bool)
    if n < 8:
        return selection, calibration
    mid = n // 2
    selection[: max(0, mid - int(embargo))] = True
    calibration[mid:] = True
    return selection, calibration


def endpoint_table(
    labels: np.ndarray,
    point: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """MAE, RMSE, and bias at each prespecified horizon."""
    y = np.asarray(labels, dtype=np.float64)
    pred = np.asarray(point, dtype=np.float64)
    if y.shape != pred.shape:
        raise ValueError(f"Shape mismatch {y.shape} vs {pred.shape}")
    use = np.ones(y.shape[0], dtype=bool) if mask is None else np.asarray(
        mask, dtype=bool
    )
    out: dict[str, Any] = {}
    for minute, step in ENDPOINT_STEPS.items():
        key = f"min_{minute}"
        if step >= y.shape[1]:
            out[key] = {"status": "NOT_PROVIDED"}
            continue
        ok = use & _finite(y[:, step]) & _finite(pred[:, step])
        if not np.any(ok):
            out[key] = {"status": "INSUFFICIENT_DATA", "n": 0}
            continue
        err = pred[ok, step] - y[ok, step]
        out[key] = {
            "status": "SCORED",
            "n": int(np.sum(ok)),
            "mae": round(float(np.mean(np.abs(err))), 4),
            "rmse": round(float(np.sqrt(np.mean(err * err))), 4),
            "bias": round(float(np.mean(err)), 4),
        }
    return out


def _column(values: np.ndarray, step: int, mask: np.ndarray) -> np.ndarray:
    col = np.full(mask.shape[0], np.nan, dtype=np.float64)
    if step >= values.shape[1]:
        return col
    picked = np.asarray(values[:, step], dtype=np.float64)
    col[mask] = picked[mask]
    return col


def skill_against(
    labels: np.ndarray,
    point: np.ndarray,
    baseline: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    block_lengths: tuple[int, ...] = BLOCK_LENGTHS,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Paired skill and Newey-West intervals on the absolute-error gap."""
    y = np.asarray(labels, dtype=np.float64)
    pred = np.asarray(point, dtype=np.float64)
    base = np.asarray(baseline, dtype=np.float64)
    use = np.ones(y.shape[0], dtype=bool) if mask is None else np.asarray(
        mask, dtype=bool
    )
    out: dict[str, Any] = {}
    for minute, step in ENDPOINT_STEPS.items():
        key = f"min_{minute}"
        if step >= y.shape[1] or step >= pred.shape[1] or step >= base.shape[1]:
            out[key] = {"status": "NOT_PROVIDED"}
            continue
        common = use & _finite(y[:, step]) & _finite(pred[:, step])
        common = common & _finite(base[:, step])
        y_col = _column(y, step, common)
        p_col = _column(pred, step, common)
        b_col = _column(base, step, common)
        blocks = {
            str(length): paired_skill_bootstrap(
                y_col,
                p_col,
                b_col,
                common,
                block_size=int(length),
                n_boot=int(n_boot),
            )
            for length in block_lengths
        }
        gap = np.abs(p_col[common] - y_col[common]) - np.abs(
            b_col[common] - y_col[common]
        )
        out[key] = {
            "block_bootstrap": blocks,
            "newey_west_abs_error_gap": newey_west_mean_ci(gap),
            "n_common": int(np.sum(common)),
        }
    return out


def newey_west_mean_ci(
    values: np.ndarray,
    lags: tuple[int, ...] = NW_LAGS,
) -> dict[str, Any]:
    """HAC interval for the mean, Bartlett weights, fixed lag set."""
    x = np.asarray(values, dtype=np.float64)
    x = x[_finite(x)]
    n = int(x.shape[0])
    if n < 8:
        return {"status": "INSUFFICIENT_DATA", "n": n}
    mean = float(np.mean(x))
    demean = x - mean
    gamma0 = float(np.dot(demean, demean) / n)
    out: dict[str, Any] = {"status": "SCORED", "n": n}
    for lag in lags:
        width = min(int(lag), n - 1)
        variance = gamma0
        for k in range(1, width + 1):
            weight = 1.0 - k / (width + 1.0)
            gamma = float(np.dot(demean[k:], demean[:-k]) / n)
            variance += 2.0 * weight * gamma
        se = math.sqrt(max(variance, 0.0) / n)
        out[str(int(lag))] = {
            "mean": round(mean, 4),
            "se": round(se, 6),
            "ci95_lo": round(mean - _Z95 * se, 4),
            "ci95_hi": round(mean + _Z95 * se, 4),
        }
    return out


def _event_counts(truth: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    true = np.asarray(truth, dtype=bool)
    hat = np.asarray(pred, dtype=bool)
    tp = int(np.sum(true & hat))
    fp = int(np.sum(~true & hat))
    fn = int(np.sum(true & ~hat))
    precision = None if tp + fp == 0 else round(tp / (tp + fp), 4)
    recall = None if tp + fn == 0 else round(tp / (tp + fn), 4)
    return {
        "n": int(true.shape[0]),
        "n_positive": int(np.sum(true)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "status": "THIN" if int(np.sum(true)) < 5 else "SCORED",
    }


def rare_event_table(
    labels: np.ndarray,
    point: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Prespecified hypo, hyper, rapid-change, and interval-minimum events.

    Hypoglycemia is a value under 70 mg/dL inside the first 60 minutes.
    Hyperglycemia is a value over 180. Rapid change is a 30 mg/dL move
    across the first 30 minutes of the horizon. Thresholds are not tuned.
    """
    y = np.asarray(labels, dtype=np.float64)
    pred = np.asarray(point, dtype=np.float64)
    use = np.ones(y.shape[0], dtype=bool) if mask is None else np.asarray(
        mask, dtype=bool
    )
    if y.shape[1] < 12 or pred.shape[1] < 12:
        return {"status": "NOT_PROVIDED"}
    y60 = y[:, :12]
    p60 = pred[:, :12]
    finite = np.all(_finite(y60), axis=1) & np.all(_finite(p60), axis=1) & use
    if not np.any(finite):
        return {"status": "INSUFFICIENT_DATA", "n": 0}
    truth = y60[finite]
    hat = p60[finite]
    true_min = np.min(truth, axis=1)
    pred_min = np.min(hat, axis=1)
    interval_err = np.abs(pred_min - true_min)
    rapid_y = np.abs(truth[:, 5] - truth[:, 0]) >= RAPID_DELTA_MGDL
    rapid_p = np.abs(hat[:, 5] - hat[:, 0]) >= RAPID_DELTA_MGDL
    return {
        "status": "SCORED",
        "hypoglycemia_60m": _event_counts(
            true_min < HYPO_MGDL, pred_min < HYPO_MGDL
        ),
        "hyperglycemia_60m": _event_counts(
            np.max(truth, axis=1) > HYPER_MGDL,
            np.max(hat, axis=1) > HYPER_MGDL,
        ),
        "rapid_change_30m": _event_counts(rapid_y, rapid_p),
        "interval_minimum_60m": {
            "mae": round(float(np.mean(interval_err)), 4),
            "n": int(truth.shape[0]),
            **_event_counts(true_min < HYPO_MGDL, pred_min < HYPO_MGDL),
        },
    }


def quantile_table(
    labels: np.ndarray,
    point: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Coverage, pinball, and Winkler score at each endpoint."""
    y = np.asarray(labels, dtype=np.float64)
    pred = np.asarray(point, dtype=np.float64)
    lo = np.asarray(low, dtype=np.float64)
    hi = np.asarray(high, dtype=np.float64)
    use = np.ones(y.shape[0], dtype=bool) if mask is None else np.asarray(
        mask, dtype=bool
    )
    out: dict[str, Any] = {}
    for minute, step in ENDPOINT_STEPS.items():
        key = f"min_{minute}"
        if min(y.shape[1], pred.shape[1], lo.shape[1], hi.shape[1]) <= step:
            out[key] = {"status": "NOT_PROVIDED"}
            continue
        ok = (
            use
            & _finite(y[:, step])
            & _finite(pred[:, step])
            & _finite(lo[:, step])
            & _finite(hi[:, step])
        )
        if not np.any(ok):
            out[key] = {"status": "INSUFFICIENT_DATA", "n": 0}
            continue
        yt = y[ok, step]
        pt = pred[ok, step]
        lo_v = np.minimum(lo[ok, step], hi[ok, step])
        hi_v = np.maximum(lo[ok, step], hi[ok, step])
        covered = (yt >= lo_v) & (yt <= hi_v)
        coverage = float(np.mean(covered))
        out[key] = {
            "status": "SCORED",
            "n": int(np.sum(ok)),
            "coverage": round(coverage, 4),
            "coverage_gap_vs_90": round(coverage - 0.90, 4),
            "mean_width": round(float(np.mean(hi_v - lo_v)), 4),
            "pinball_50": round(pinball_loss(yt, pt, 0.5), 4),
            "winkler_90": round(winkler_interval_score(yt, lo_v, hi_v), 4),
        }
    return out


def _simplex(raw: np.ndarray) -> np.ndarray:
    weights = np.clip(np.asarray(raw, dtype=np.float64), 0.0, 1.0)
    total = float(np.sum(weights))
    if total <= 0.0:
        return np.full(weights.shape[0], 1.0 / weights.shape[0])
    return weights / total


def fit_weight_bank(
    y: np.ndarray,
    columns: dict[str, np.ndarray],
    *,
    regularize: float = 0.25,
    min_rows: int = 30,
) -> dict[str, Any]:
    """MAE, MSE, regularized, and equal weights on the given rows only."""
    keys = list(columns.keys())
    mse = fit_convex_weights(y, columns, min_rows=min_rows)
    equal = equal_weight_control(keys)
    mat = np.column_stack(
        [np.asarray(columns[key], dtype=np.float64) for key in keys]
    )
    target = np.asarray(y, dtype=np.float64)
    valid = _finite(target) & np.all(_finite(mat), axis=1)
    n_valid = int(np.sum(valid))
    if n_valid < min_rows:
        fallback = {
            "keys": keys,
            "weights": equal["weights"],
            "n_selection": n_valid,
            "weight_source": "equal_fallback_insufficient_selection",
        }
        return {
            "mse": mse,
            "mae": {**fallback, "objective": "mae"},
            "regularized": {**fallback, "objective": "mse_regularized"},
            "equal": equal,
        }
    mv = mat[valid]
    yv = target[valid]
    start = np.full(len(keys), 1.0 / len(keys))
    from scipy.optimize import minimize

    def _mae(w: np.ndarray) -> float:
        return float(np.mean(np.abs(mv @ w - yv)))

    def _reg(w: np.ndarray) -> float:
        resid = mv @ w - yv
        penalty = float(regularize) * float(np.sum((w - start) ** 2))
        return float(np.mean(resid * resid) + penalty)

    bounds = [(0.0, 1.0)] * len(keys)
    constraint = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}
    mae_res = minimize(
        _mae, start, method="SLSQP", bounds=bounds, constraints=constraint
    )
    reg_res = minimize(
        _reg, start, method="SLSQP", bounds=bounds, constraints=constraint
    )
    mae_w = _simplex(mae_res.x if mae_res.success else start)
    reg_w = _simplex(reg_res.x if reg_res.success else start)
    return {
        "mse": mse,
        "mae": {
            "keys": keys,
            "weights": [round(float(w), 6) for w in mae_w],
            "objective": "mae",
            "weight_source": (
                "fitted_convex_mae"
                if mae_res.success
                else "equal_optimizer_failed"
            ),
            "n_selection": n_valid,
            "regularize": 0.0,
        },
        "regularized": {
            "keys": keys,
            "weights": [round(float(w), 6) for w in reg_w],
            "objective": "mse_regularized",
            "weight_source": (
                "fitted_convex_mse_regularized"
                if reg_res.success
                else "equal_optimizer_failed"
            ),
            "n_selection": n_valid,
            "regularize": float(regularize),
        },
        "equal": equal,
    }


def apply_weight_state(
    state: dict[str, Any], columns: dict[str, np.ndarray]
) -> np.ndarray:
    return combine_points(state, columns)


def fit_independent_interval(
    y_selection: np.ndarray,
    pred_selection: np.ndarray,
    y_calibration: np.ndarray,
    pred_calibration: np.ndarray,
) -> dict[str, Any]:
    """Interval fit on the calibration slice, after weights were chosen."""
    return fit_conformalized_residual_interval(
        y_selection,
        pred_selection,
        y_calibration,
        pred_calibration,
    )


def apply_independent_interval(
    point: np.ndarray, params: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    return apply_conformalized_residual_interval(point, params)


def abstain_mask(
    low: np.ndarray,
    high: np.ndarray,
    observed_fraction: np.ndarray,
    minute: int,
) -> np.ndarray:
    """Width and missingness abstention. Thresholds are the Phase 1 values."""
    lo = np.asarray(low, dtype=np.float64)
    hi = np.asarray(high, dtype=np.float64)
    frac = np.asarray(observed_fraction, dtype=np.float64)
    width = hi - lo
    missing = ~_finite(lo) | ~_finite(hi) | ~_finite(frac)
    thin = frac < WIDTH_OBSERVATION_MIN
    cap = ABSTAIN_MAX_WIDTH.get(int(minute))
    if cap is None:
        return missing | thin
    return missing | thin | (width > cap)


def promote_chronos2_120m(
    mae60_120m: float | None,
    mae60_small: float | None,
    mae60_persistence: float | None,
    n_matched: int,
) -> dict[str, Any]:
    """Promote only when the 120M zero-shot beats Chronos-2 small on one cut.

    The cut must be the same dev rows and at least 256 windows. A 64-window
    screen is not enough. Beating persistence alone is not enough.
    """
    if n_matched < 256 or mae60_120m is None or mae60_small is None:
        return {
            "promote": False,
            "reason": "matched dev cut is missing or shorter than 256",
            "n_matched": int(n_matched),
        }
    beats_small = float(mae60_120m) < float(mae60_small)
    beats_persistence = (
        mae60_persistence is not None
        and float(mae60_120m) < float(mae60_persistence)
    )
    promote = bool(beats_small and beats_persistence)
    if promote:
        reason = "120M zero-shot beats Chronos-2 small and persistence at 60m"
    elif not beats_small:
        reason = "120M zero-shot does not beat Chronos-2 small at 60m"
    else:
        reason = "120M zero-shot does not beat matched persistence at 60m"
    return {
        "promote": promote,
        "reason": reason,
        "n_matched": int(n_matched),
        "mae60_120m": round(float(mae60_120m), 4),
        "mae60_small": round(float(mae60_small), 4),
        "mae60_persistence": (
            None
            if mae60_persistence is None
            else round(float(mae60_persistence), 4)
        ),
    }


def _ci_positive(skill: dict[str, Any] | None) -> bool:
    if not skill:
        return False
    lo = skill.get("ci95_lo_pct")
    return lo is not None and float(lo) > 0.0


def _mae(table: dict[str, Any], minute: int) -> float | None:
    row = table.get(f"min_{minute}") or {}
    if row.get("status") != "SCORED":
        return None
    value = row.get("mae")
    return None if value is None else float(value)


def distillation_gate(
    name: str,
    challenger: dict[str, Any],
    lightgbm: dict[str, Any],
    patchtst: dict[str, Any],
    skill_vs_lightgbm: dict[str, Any],
    skill_vs_patchtst: dict[str, Any],
    *,
    license_id: str | None,
    license_allows_distillation: bool,
) -> dict[str, Any]:
    """Open distillation only for a clear, licensed holdout gain.

    The teacher or ensemble must beat both the LightGBM incumbent and
    compact PatchTST by at least 1 mg/dL at 30 and 60 minutes, with the
    block-72 skill interval above zero against both.
    """
    gaps: dict[str, float | None] = {}
    clear = True
    for minute in PRIMARY_HORIZONS:
        left = _mae(challenger, minute)
        lgb = _mae(lightgbm, minute)
        patch = _mae(patchtst, minute)
        if left is None or lgb is None or patch is None:
            clear = False
            gaps[str(minute)] = None
            continue
        gaps[str(minute)] = round(min(lgb - left, patch - left), 4)
        if left > lgb - DISTILLATION_MARGIN_MGDL:
            clear = False
        if left > patch - DISTILLATION_MARGIN_MGDL:
            clear = False
        block = (skill_vs_lightgbm.get(f"min_{minute}") or {}).get(
            "block_bootstrap", {}
        ).get("72")
        patch_block = (skill_vs_patchtst.get(f"min_{minute}") or {}).get(
            "block_bootstrap", {}
        ).get("72")
        if not _ci_positive(block) or not _ci_positive(patch_block):
            clear = False
    run = bool(clear and license_allows_distillation and license_id)
    if run:
        reason = "holdout gain clears the prespecified distillation margin"
    elif not license_allows_distillation or not license_id:
        reason = "teacher license does not permit distillation"
    else:
        reason = (
            "no teacher or ensemble beats LightGBM and compact PatchTST "
            "by 1 mg/dL at both 30 and 60 minutes"
        )
    return {
        "candidate": name,
        "run": run,
        "reason": reason,
        "margin_mgdl": DISTILLATION_MARGIN_MGDL,
        "gap_vs_both_mgdl": gaps,
        "license": license_id,
    }


def gate_1b(
    candidates: list[dict[str, Any]],
    incumbent_mae: dict[int, float | None],
) -> dict[str, Any]:
    """Model-superiority verdict. A tie keeps the LightGBM incumbent.

    ``candidates`` items need name, family, mae30, mae60, n30, n60,
    skill30, and skill60. ``skill*`` is the block-72 paired skill dict
    against the incumbent. Family is sequence, chronos, glucose_fm,
    or ensemble.
    """
    labels = {
        "ensemble": "HYBRID_ENSEMBLE_PROMISING",
        "sequence": "PERSONALIZED_SEQUENCE_MODEL_PROMISING",
        "chronos": "PERSONALIZED_CHRONOS_PROMISING",
        "glucose_fm": "GLUCOSE_FOUNDATION_MODEL_PROMISING",
    }
    if incumbent_mae.get(30) is None or incumbent_mae.get(60) is None:
        return {
            "verdict": "INSUFFICIENT_EVIDENCE",
            "reason": (
                "LightGBM incumbent has no matched 30 and 60 minute score"
            ),
        }
    winners = []
    for row in candidates:
        n_ok = (
            int(row.get("n30") or 0) >= MIN_PAIRED_ROWS
            and int(row.get("n60") or 0) >= MIN_PAIRED_ROWS
        )
        better = (
            row.get("mae30") is not None
            and row.get("mae60") is not None
            and float(row["mae30"]) < float(incumbent_mae[30])
            and float(row["mae60"]) < float(incumbent_mae[60])
        )
        intervals = _ci_positive(row.get("skill30")) and _ci_positive(
            row.get("skill60")
        )
        if n_ok and better and intervals and row.get("family") in labels:
            winners.append(row)
    if not winners:
        return {
            "verdict": "RETAIN_LIGHTGBM_INCUMBENT",
            "reason": (
                "No finalist beat the LightGBM incumbent at both 30 and "
                "60 minutes with a paired interval above zero"
            ),
            "min_paired_rows": MIN_PAIRED_ROWS,
        }
    best = min(winners, key=lambda row: float(row["mae60"]))
    return {
        "verdict": labels[str(best["family"])],
        "winner": best["name"],
        "family": best["family"],
        "mae60": best["mae60"],
        "min_paired_rows": MIN_PAIRED_ROWS,
    }


def gate_1c(
    manifest_ok: bool,
    restoration_ok: bool,
    synthetic_future_ok: bool,
    protected_unchanged: bool,
    n_post_freeze_cutoffs: int,
) -> dict[str, Any]:
    """Freeze engineering can pass while prospective evidence stays pending."""
    engineering = bool(
        manifest_ok
        and restoration_ok
        and synthetic_future_ok
        and protected_unchanged
    )
    if not engineering:
        return {
            "verdict": "BLOCKED",
            "prospective_evidence": "UNVERIFIED",
            "historical_holdout_is_not_prospective": True,
        }
    prospective = (
        "NO_POST_FREEZE_DATA_AVAILABLE"
        if int(n_post_freeze_cutoffs) <= 0
        else "PENDING_REVIEW"
    )
    return {
        "verdict": "PASS_FREEZE_READY",
        "prospective_evidence": prospective,
        "historical_holdout_is_not_prospective": True,
    }
