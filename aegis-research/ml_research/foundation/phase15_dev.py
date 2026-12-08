"""Development-partition metrics for Phase 1.5B through 1.5E.

These functions do not read private data and do not choose a result
from the historical holdout. Context finalists are selected before any
holdout score exists.
"""

from __future__ import annotations

import bisect
import math
from typing import Any

import numpy as np

from ml_research.foundation.context import CONTEXT_PREPROCESSING_VERSION
from ml_research.foundation.ensembles import (
    combine_points,
    fit_convex_weights,
)
from ml_research.hypo_research import (
    evaluate_hypo_research,
    regression_to_hypo_prob,
)
from ml_research.targets import _match_cgm_value
from ml_research.uncertainty import pinball_loss, winkler_interval_score

# Prespecified before any development score is inspected.
PRIMARY_HORIZON_MIN = 30
MAE_ABS_BAND = 0.5
MAE_REL_BAND = 0.05
GAIN_EQUAL_BAND = 1.0
MIN_CORR_ROWS = 30
MIN_REGIME_ROWS = 30


def batch_size_for_context(steps: int) -> int:
    """Batch size that stayed under 1 GiB on the 8 GiB screening GPU."""
    if steps <= 576:
        return 64
    return 32


# RTX 4060 wearables sweep: context 2,016, native float16,
# cross_learning=False, 256 windows, prediction length 24.
# Peak reserved VRAM is the CUDA allocator footprint.
FLOAT16_2016_BATCH_SWEEP: tuple[dict[str, Any], ...] = (
    {
        "batch_size": 64,
        "windows_per_sec": 46.57,
        "peak_allocated_mb": 273.3,
        "peak_reserved_mb": 344.0,
        "max_abs_vs_batch1": 1.0,
        "median_mae_delta_vs_batch1": 0.020833,
        "cross_learning": False,
    },
    {
        "batch_size": 128,
        "windows_per_sec": 46.27,
        "peak_allocated_mb": 440.6,
        "peak_reserved_mb": 608.0,
        "max_abs_vs_batch1": 1.0,
        "median_mae_delta_vs_batch1": 0.0,
        "cross_learning": False,
    },
    {
        "batch_size": 256,
        "windows_per_sec": 46.86,
        "peak_allocated_mb": 786.4,
        "peak_reserved_mb": 1140.0,
        "max_abs_vs_batch1": 1.0,
        "median_mae_delta_vs_batch1": 0.010417,
        "cross_learning": False,
    },
)
EVENT_VRAM_LIMIT_MB = 4096.0
EVENT_ISOLATION_MAX_ABS = 1.0
EVENT_ISOLATION_MEDIAN_MEAN = 0.05
EVENT_SPEED_TIE = 0.02


def select_event_batch(
    rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pick the dense-pass batch from a float16 isolation sweep.

    A batch is eligible when ``cross_learning`` is off, reserved VRAM is
    under 4 GB, and every quantile stays within one integer mg/dL of the
    same window predicted alone. Float16 Chronos outputs are integers, so
    that bound is one rounding bin. Throughput within 2% is a tie and the
    smaller batch wins, because a larger batch did not buy speed.
    """
    pool = list(FLOAT16_2016_BATCH_SWEEP if rows is None else rows)
    eligible: list[dict[str, Any]] = []
    for row in pool:
        if row.get("cross_learning") is not False:
            continue
        vram = row.get("peak_reserved_mb", row.get("peak_allocated_mb"))
        if vram is None or float(vram) >= EVENT_VRAM_LIMIT_MB:
            continue
        max_abs = row.get("max_abs_vs_batch1")
        median_delta = row.get("median_mae_delta_vs_batch1")
        if max_abs is None or float(max_abs) > EVENT_ISOLATION_MAX_ABS:
            continue
        if (
            median_delta is None
            or float(median_delta) > EVENT_ISOLATION_MEDIAN_MEAN
        ):
            continue
        eligible.append(row)
    if not eligible:
        raise ValueError(
            "No batch stayed under 4 GB and within one mg/dL of batch 1"
        )
    fastest = max(float(row["windows_per_sec"]) for row in eligible)
    tied = [
        row
        for row in eligible
        if float(row["windows_per_sec"]) >= fastest * (1.0 - EVENT_SPEED_TIE)
    ]
    chosen = min(tied, key=lambda row: int(row["batch_size"]))
    return {
        "batch_size": int(chosen["batch_size"]),
        "windows_per_sec": float(chosen["windows_per_sec"]),
        "peak_reserved_mb": chosen.get("peak_reserved_mb"),
        "peak_allocated_mb": chosen.get("peak_allocated_mb"),
        "max_abs_vs_batch1": float(chosen["max_abs_vs_batch1"]),
        "median_mae_delta_vs_batch1": float(
            chosen["median_mae_delta_vs_batch1"]
        ),
        "vram_limit_mb": EVENT_VRAM_LIMIT_MB,
        "tie_break": "within 2 percent of the fastest, smallest batch",
    }


def holdout_operating_point() -> dict[str, Any]:
    """Resource-finalist point for both Chronos modes on the holdout."""
    batch = select_event_batch()
    return {
        "context_len": 2016,
        "dtype_name": "float16",
        "batch_size": int(batch["batch_size"]),
        "cross_learning": False,
        "chunk_size": 128,
        "iana_zone": "America/Los_Angeles",
        "source": "phase15b_resource_finalist",
    }


def event_pass_plan(finalists: dict[str, Any]) -> list[dict[str, Any]]:
    """Dense interval jobs. Wearables uses the resource finalist.

    CGM-only keeps the performance length and float32 so an already
    finished 30-day pass is reloaded instead of recomputed. Wearables
    uses native float16 at the resource length. Float32 jobs are first.
    """
    batch = select_event_batch()
    jobs: list[dict[str, Any]] = []
    for mode, info in finalists.get("modes", {}).items():
        if mode == "wearables":
            jobs.append(
                {
                    "mode": mode,
                    "context_len": int(info["resource_context_len"]),
                    "dtype_name": "float16",
                    "batch_size": int(batch["batch_size"]),
                    "cross_learning": False,
                    "context_role": "resource_finalist",
                }
            )
        else:
            jobs.append(
                {
                    "mode": mode,
                    "context_len": int(info["performance_context_len"]),
                    "dtype_name": "float32",
                    "batch_size": None,
                    "cross_learning": False,
                    "context_role": "performance_finalist",
                }
            )
    jobs.sort(key=lambda job: (job["dtype_name"] != "float32", job["mode"]))
    return jobs


def matched_interval_jobs() -> list[dict[str, Any]]:
    """1.5E at the same 7-day float16 point as the holdout, both modes."""
    point = holdout_operating_point()
    return [
        {
            "mode": mode,
            "context_len": int(point["context_len"]),
            "dtype_name": str(point["dtype_name"]),
            "batch_size": int(point["batch_size"]),
            "cross_learning": False,
            "context_role": "matched_holdout_finalist",
        }
        for mode in ("cgm_only", "wearables")
    ]


def event_quantile_stem(
    mode: str, context_len: int, n: int, dtype_name: str
) -> str:
    """Artifact name, including the builder version so a stale file misses."""
    if dtype_name == "float32":
        base = f"{mode}_{context_len}_{n}"
    else:
        base = f"{mode}_{context_len}_{dtype_name}_{n}"
    return f"{base}_{CONTEXT_PREPROCESSING_VERSION}"


def probabilistic_scores(
    y_true: np.ndarray,
    q05: np.ndarray,
    q50: np.ndarray,
    q95: np.ndarray,
) -> dict[str, Any]:
    """Coverage, width, interval score, and pinball loss on finite rows."""
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(q05, dtype=np.float64)
    mid = np.asarray(q50, dtype=np.float64)
    hi = np.asarray(q95, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(mid) & np.isfinite(hi)
    n = int(np.sum(ok))
    if n == 0:
        return {"n": 0, "status": "INSUFFICIENT_DATA"}
    yt, lo_v, mid_v, hi_v = y[ok], lo[ok], mid[ok], hi[ok]
    covered = (yt >= lo_v) & (yt <= hi_v)
    cov = float(np.mean(covered))
    return {
        "n": n,
        "status": "OK",
        "mae": round(float(np.mean(np.abs(yt - mid_v))), 3),
        "coverage_90": round(cov, 4),
        "coverage_90_pct": round(100.0 * cov, 2),
        "mean_width": round(float(np.mean(hi_v - lo_v)), 3),
        "interval_score": round(
            winkler_interval_score(yt, lo_v, hi_v, 0.10), 3
        ),
        "pinball_q05": round(pinball_loss(yt, lo_v, 0.05), 3),
        "pinball_q50": round(pinball_loss(yt, mid_v, 0.50), 3),
        "pinball_q95": round(pinball_loss(yt, hi_v, 0.95), 3),
    }


def missingness_sensitivity(
    observed_frac: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_n: int = 30,
    high_frac: float = 0.90,
) -> dict[str, Any]:
    """MAE when the context is mostly observed versus mostly missing."""
    obs = np.asarray(observed_frac, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    finite = np.isfinite(y) & np.isfinite(pred) & np.isfinite(obs)

    def _mae(mask: np.ndarray) -> dict[str, Any]:
        m = mask & finite
        n = int(np.sum(m))
        if n < min_n:
            return {"n": n, "status": "INSUFFICIENT_DATA", "mae": None}
        return {
            "n": n,
            "status": "OK",
            "mae": round(float(np.mean(np.abs(y[m] - pred[m]))), 3),
        }

    high = _mae(obs >= high_frac)
    low = _mae(obs < high_frac)
    delta = None
    if high["mae"] is not None and low["mae"] is not None:
        delta = round(float(low["mae"] - high["mae"]), 3)
    return {
        "high_observed": high,
        "low_observed": low,
        "mae_increase_when_sparse": delta,
    }


def select_context_finalists(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick a performance finalist and a resource finalist per mode.

    The resource finalist is the cheapest screened length whose 30-minute
    MAE is within ``max(0.5, 5%)`` of the best MAE for that mode. Truncated
    lengths are not candidates.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("truncated") or row.get("mae_30m") is None:
            continue
        grouped.setdefault(str(row["mode"]), []).append(row)
    modes: dict[str, Any] = {}
    for mode, group in grouped.items():
        performance = min(group, key=lambda r: (r["mae_30m"], r["context_len"]))
        band = float(performance["mae_30m"]) + max(
            MAE_ABS_BAND, MAE_REL_BAND * float(performance["mae_30m"])
        )
        pool = [r for r in group if float(r["mae_30m"]) <= band + 1e-9]

        def _cost(row: dict[str, Any]) -> tuple[float, float, int]:
            vram = row.get("peak_vram_mb")
            latency = row.get("single_window_latency_sec")
            return (
                float(vram) if vram is not None else 1e18,
                float(latency) if latency is not None else 1e18,
                int(row["context_len"]),
            )

        resource = min(pool, key=_cost)
        ordered = sorted(group, key=lambda r: int(r["context_len"]))
        gain = round(
            float(ordered[0]["mae_30m"]) - float(ordered[-1]["mae_30m"]), 3
        )
        modes[mode] = {
            "performance_context_len": int(performance["context_len"]),
            "performance_mae_30m": performance["mae_30m"],
            "resource_context_len": int(resource["context_len"]),
            "resource_mae_30m": resource["mae_30m"],
            "resource_peak_vram_mb": resource.get("peak_vram_mb"),
            "long_minus_short_mae_gain": gain,
            "mae_vs_length_spearman": _spearman(
                [int(r["context_len"]) for r in ordered],
                [float(r["mae_30m"]) for r in ordered],
            ),
            "n_lengths": len(group),
        }
    benefit = _longer_context_agreement(modes)
    return {"modes": modes, "longer_context": benefit}


def _rank(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=np.float64)
    i = 0
    while i < len(arr):
        j = i
        while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    """Rank correlation. Constant input has no association to report."""
    if len(xs) < 3:
        return None
    rx = _rank(xs)
    ry = _rank(ys)
    if float(np.std(rx)) == 0.0 or float(np.std(ry)) == 0.0:
        return None
    return round(float(np.corrcoef(rx, ry)[0, 1]), 4)


def _longer_context_agreement(modes: dict[str, Any]) -> dict[str, Any]:
    cgm = modes.get("cgm_only")
    contextual = modes.get("wearables")
    if cgm is None or contextual is None:
        return {"status": "INSUFFICIENT_DATA", "benefits_equally": None}
    gap = abs(
        float(cgm["long_minus_short_mae_gain"])
        - float(contextual["long_minus_short_mae_gain"])
    )
    return {
        "status": "OK",
        "cgm_only_gain_mgdl": cgm["long_minus_short_mae_gain"],
        "contextual_gain_mgdl": contextual["long_minus_short_mae_gain"],
        "gain_gap_mgdl": round(gap, 3),
        "benefits_equally": gap <= GAIN_EQUAL_BAND,
        "equality_band_mgdl": GAIN_EQUAL_BAND,
    }


def residual_correlations(
    named_residuals: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Pearson correlation of paired finite residuals."""
    keys = list(named_residuals)
    rows: list[dict[str, Any]] = []
    for i, left in enumerate(keys):
        for right in keys[i:]:
            a = np.asarray(named_residuals[left], dtype=np.float64)
            b = np.asarray(named_residuals[right], dtype=np.float64)
            ok = np.isfinite(a) & np.isfinite(b)
            n = int(np.sum(ok))
            corr: float | None
            if n < MIN_CORR_ROWS or left == right:
                corr = 1.0 if left == right and n >= MIN_CORR_ROWS else None
            else:
                corr = round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 4)
            rows.append(
                {"left": left, "right": right, "n": n, "pearson": corr}
            )
    return rows


def fit_regime_ensemble(
    y: np.ndarray,
    columns: dict[str, np.ndarray],
    regime: np.ndarray,
    min_rows: int = MIN_REGIME_ROWS,
) -> dict[str, Any]:
    """Fit a pooled convex ensemble and, separately, each regime.

    ``regime`` is true on the rows that belong to the named context.
    A regime with fewer than ``min_rows`` keeps the pooled weights.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    mask = np.asarray(regime, dtype=bool)
    pooled = fit_convex_weights(y_arr, columns)

    def _side(side: np.ndarray) -> dict[str, Any] | None:
        if int(np.sum(side)) < min_rows:
            return None
        subset = {key: np.asarray(val)[side] for key, val in columns.items()}
        return fit_convex_weights(y_arr[side], subset)

    return {
        "pooled": pooled,
        "regime": _side(mask),
        "complement": _side(~mask),
        "n_regime": int(np.sum(mask)),
        "n_complement": int(np.sum(~mask)),
    }


def apply_regime_ensemble(
    fitted: dict[str, Any],
    columns: dict[str, np.ndarray],
    regime: np.ndarray,
) -> np.ndarray:
    """Apply regime weights. Rows outside a fitted regime use the pool."""
    mask = np.asarray(regime, dtype=bool)
    out = combine_points(fitted["pooled"], columns)
    if fitted["regime"] is not None and np.any(mask):
        side = {
            key: np.asarray(val)[mask] for key, val in columns.items()
        }
        out = out.copy()
        out[mask] = combine_points(fitted["regime"], side)
    complement = ~mask
    if fitted["complement"] is not None and np.any(complement):
        side = {
            key: np.asarray(val)[complement] for key, val in columns.items()
        }
        out = out.copy()
        out[complement] = combine_points(fitted["complement"], side)
    return out


def interval_outcomes(
    events: list[int],
    values: list[float],
    cutoffs: np.ndarray,
    horizon_min: int,
) -> dict[str, np.ndarray]:
    """Endpoint glucose and the minimum inside ``(t, t+horizon]``.

    The 75% coverage rule matches ``build_targets``. The minimum is not
    the endpoint, and points at or before ``t`` are not inside the interval.
    """
    n = len(cutoffs)
    endpoint = np.full(n, np.nan, dtype=np.float64)
    interval_min = np.full(n, np.nan, dtype=np.float64)
    hypo70 = np.full(n, np.nan, dtype=np.float64)
    hypo54 = np.full(n, np.nan, dtype=np.float64)
    bg_now = np.full(n, np.nan, dtype=np.float64)
    expected = max(1, int(0.75 * (horizon_min / 5.0)))
    horizon_sec = int(horizon_min) * 60
    for i, raw_t in enumerate(cutoffs):
        t = int(raw_t)
        bg_now[i] = _match_cgm_value(events, values, t)
        endpoint[i] = _match_cgm_value(events, values, t + horizon_sec)
        lo = bisect.bisect_right(events, t)
        hi = bisect.bisect_right(events, t + horizon_sec)
        if hi - lo < expected:
            continue
        window = values[lo:hi]
        lowest = min(window)
        interval_min[i] = float(lowest)
        hypo70[i] = 1.0 if lowest < 70.0 else 0.0
        hypo54[i] = 1.0 if lowest < 54.0 else 0.0
    return {
        "bg_now": bg_now,
        "endpoint": endpoint,
        "interval_min": interval_min,
        "hypo70": hypo70,
        "hypo54": hypo54,
    }


def path_minimum(median_path: np.ndarray, horizon_min: int) -> np.ndarray:
    """Minimum of stepwise medians. This is not the aggregation head."""
    steps = max(1, int(horizon_min) // 5)
    width = min(steps, median_path.shape[1])
    return np.min(median_path[:, :width], axis=1)


def trim_future_covariates(
    windows: list[dict[str, Any]], prediction_length: int
) -> list[dict[str, Any]]:
    """Keep the first ``prediction_length`` future steps.

    Windows are built for the longest horizon. A shorter aggregation
    request must see a future covariate of that same length. The original
    window is left unchanged.
    """
    trimmed: list[dict[str, Any]] = []
    for window in windows:
        future = window.get("future_covariates")
        if not future:
            trimmed.append(window)
            continue
        copied = dict(window)
        copied["future_covariates"] = {
            key: np.asarray(values)[:prediction_length]
            for key, values in future.items()
        }
        trimmed.append(copied)
    return trimmed


def audit_model_window(window: dict[str, Any], mode: str) -> dict[str, Any]:
    """Check that a built window only passes the declared covariates."""
    from ml_research.foundation.context import (
        ALLOWED_FUTURE_COVARIATES,
        FORBIDDEN_FUTURE_COVARIATES,
        groups_passed_for_mode,
    )

    expected = groups_passed_for_mode(mode)
    past = window.get("past_covariates") or {}
    future = window.get("future_covariates") or {}
    leaked = sorted(set(future) & FORBIDDEN_FUTURE_COVARIATES)
    extra_future = sorted(set(future) - ALLOWED_FUTURE_COVARIATES)
    past_ok = set(past) == set(expected)
    return {
        "mode": mode,
        "past_matches_declared": past_ok,
        "future_leak_keys": leaked + extra_future,
        "passed": past_ok and not leaked and not extra_future,
    }


def slice_mae(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    min_n: int = 30,
) -> dict[str, Any]:
    """MAE on one regime. Fewer than ``min_n`` rows is not a finding."""
    y = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    ok = np.asarray(mask, dtype=bool) & np.isfinite(y) & np.isfinite(pred)
    n = int(np.sum(ok))
    mae = None
    if n > 0:
        mae = round(float(np.mean(np.abs(y[ok] - pred[ok]))), 3)
    return {
        "n": n,
        "status": "OK" if n >= min_n else "INSUFFICIENT_DATA",
        "mae": mae,
    }


def circadian_bin(local_hour: float | None) -> str | None:
    """Four prespecified local-time bins. Missing clocks stay missing."""
    if local_hour is None or not math.isfinite(float(local_hour)):
        return None
    hour = int(local_hour)
    if 0 <= hour <= 5:
        return "night_00_05"
    if 6 <= hour <= 11:
        return "morning_06_11"
    if 12 <= hour <= 17:
        return "afternoon_12_17"
    if 18 <= hour <= 23:
        return "evening_18_23"
    return None


def roc_mgdl_per_min(target: np.ndarray) -> float | None:
    """Glucose rate over the last 15 minutes of a 5-minute context."""
    series = np.asarray(target, dtype=np.float64)
    if series.shape[0] < 4:
        return None
    now = float(series[-1])
    prev = float(series[-4])
    if not (np.isfinite(now) and np.isfinite(prev)):
        return None
    return (now - prev) / 15.0


def window_regime_flags(
    window: dict[str, Any],
    roc: float | None,
    local_hour: float | None,
) -> dict[str, bool]:
    """Prespecified physiology slices. No treatment inputs."""
    past = window.get("past_covariates") or {}
    elapsed = past.get("workout_elapsed_min")
    since = past.get("mins_since_workout_end")
    hr = past.get("hr")
    exercise = False
    if elapsed is not None and np.isfinite(elapsed[-1]):
        exercise = float(elapsed[-1]) > 0.0
    post = False
    if since is not None and np.isfinite(since[-1]):
        minutes = float(since[-1])
        post = 0.0 < minutes <= 180.0 and not exercise
    if hr is None:
        missing_hr = True
    else:
        tail = np.asarray(hr[-6:], dtype=np.float64)
        missing_hr = not bool(np.any(np.isfinite(tail)))
    overnight = local_hour is not None and 0 <= int(local_hour) <= 5
    rising = roc is not None and roc >= 2.0
    falling = roc is not None and roc <= -2.0
    return {
        "rapidly_rising": bool(rising),
        "rapidly_falling": bool(falling),
        "overnight": bool(overnight),
        "exercise": bool(exercise),
        "post_exercise": bool(post),
        "missing_recent_hr": bool(missing_hr),
        "active_context": bool(rising or falling or exercise or post),
    }


def quantile_event_probability(
    point: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    bg_threshold: float,
) -> np.ndarray:
    """Gaussian tail probability. Non-finite quantiles stay missing."""
    pt = np.asarray(point, dtype=np.float64)
    lo_v = np.asarray(lo, dtype=np.float64)
    hi_v = np.asarray(hi, dtype=np.float64)
    out = np.full(pt.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(pt) & np.isfinite(lo_v) & np.isfinite(hi_v)
    if np.any(ok):
        out[ok] = regression_to_hypo_prob(
            pt[ok], lo_v[ok], hi_v[ok], bg_threshold
        )
    return out


def event_report(
    cutoffs_utc: np.ndarray,
    bg_now: np.ndarray,
    y_lookahead: np.ndarray,
    point: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    horizon_min: int,
    bg_threshold: float,
    estimand: str,
) -> dict[str, Any]:
    """Canonical episode metrics. The alarm threshold stays at 0.20.

    ``estimand`` labels an endpoint forecast, an interval minimum, or an
    event probability. This function does not search thresholds.
    """
    probs = quantile_event_probability(point, lo, hi, bg_threshold)
    abstained = np.zeros(len(cutoffs_utc), dtype=bool)
    report = evaluate_hypo_research(
        np.asarray(cutoffs_utc),
        np.asarray(bg_now, dtype=np.float64),
        np.asarray(y_lookahead, dtype=np.float64),
        probs,
        abstained,
        horizon_min,
        bg_threshold=bg_threshold,
    )
    report["estimand"] = estimand
    report["bg_threshold"] = bg_threshold
    report["threshold_policy"] = "prespecified_0.20_not_tuned"
    report["probability"] = "gaussian_from_q05_q50_q95"
    return report


def residual_adaptation_conclusion(
    small_mae: float | None,
    broad_mae: float | None,
    chronos_mae: float | None,
    small_n: int,
    broad_n: int,
    material_gap: float = MAE_ABS_BAND,
) -> dict[str, Any]:
    """Compare a small residual fit with a broader out-of-sample fit.

    A gap of ``material_gap`` mg/dL is the same band used for context
    finalists. The text does not claim a mechanism beyond that comparison.
    """
    if (
        small_mae is None
        or broad_mae is None
        or small_n < MIN_REGIME_ROWS
        or broad_n <= small_n
    ):
        return {
            "status": "INSUFFICIENT_DATA",
            "broad_materially_better": None,
            "small_n": small_n,
            "broad_n": broad_n,
        }
    better = float(broad_mae) + material_gap < float(small_mae)
    if better:
        text = (
            "The broader out-of-sample residual fit lowered held-out "
            "development MAE by more than "
            f"{material_gap} mg/dL. That is consistent with the smaller "
            "fit having had too few adaptation rows."
        )
    else:
        text = (
            "The broader out-of-sample residual fit did not lower held-out "
            f"development MAE by more than {material_gap} mg/dL. Limited "
            "adaptation rows are not, by themselves, a sufficient "
            "explanation of the smaller model's error."
        )
    return {
        "status": "OK",
        "small_mae": small_mae,
        "broad_mae": broad_mae,
        "chronos_mae": chronos_mae,
        "small_n": small_n,
        "broad_n": broad_n,
        "material_gap_mgdl": material_gap,
        "broad_materially_better": better,
        "interpretation": text,
    }
