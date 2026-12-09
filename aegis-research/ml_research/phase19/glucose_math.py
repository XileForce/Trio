"""Vectorized causal glucose features for families A–G.

Every statistic reads a trailing window whose last column is the
cutoff. Missing samples stay missing. Denominators near zero stay
missing. Nothing in this module reads past the last column.
"""

from __future__ import annotations

import math
import time
import warnings
from typing import Any

import numpy as np

from ml_research.phase19.causality import assert_causal_transform
from ml_research.phase19.parameters import (
    ACF_LAGS,
    BOLLINGER_K,
    CHANGE_MINUTES,
    DENOM_EPS,
    ENTROPY_EDGES,
    HAAR_STEPS,
    MACD_FAST_MIN,
    MACD_SIGNAL_MIN,
    MACD_SLOW_MIN,
    MIN_OBS_ACF,
    MIN_OBS_CHANGE,
    MIN_OBS_OLS,
    MIN_OBS_SMOOTH,
    MIN_OBS_STD,
    OLS_MINUTES,
    RSI_STEPS,
    SMOOTH_MINUTES,
    STEP_MINUTES,
    VOL_MINUTES,
    WT_D_SPAN,
    WT_ESA_SPAN,
    WT_SIGNAL_STEPS,
    WT_T_SPAN,
)

assert_causal_transform(
    centered=False,
    interpolation="none",
    normalization="trailing",
    peak="trailing_observed",
    wavelet="trailing_haar",
)


def _steps(minutes: int) -> int:
    if int(minutes) % STEP_MINUTES:
        raise ValueError(f"{minutes} is not a multiple of {STEP_MINUTES}")
    return int(minutes) // STEP_MINUTES


def glucose_names() -> tuple[str, ...]:
    """Ordered names. The order is part of the cache identity."""
    names: list[str] = []
    for minutes in CHANGE_MINUTES:
        names.append(f"a_change_{minutes}m")
    for minutes in CHANGE_MINUTES:
        names.append(f"a_roc_{minutes}m")
    for minutes in OLS_MINUTES:
        names.append(f"a_ols_{minutes}m")
    names.extend(
        [
            "a_slope_diff_30_120",
            "a_momentum_consistency",
            "a_directional_persistence_60m",
            "a_fraction_rising_60m",
            "a_fraction_falling_60m",
            "a_trend_duration_min",
        ]
    )
    for minutes in SMOOTH_MINUTES:
        names.append(f"b_sma_{minutes}m")
    for minutes in SMOOTH_MINUTES:
        names.append(f"b_ema_{minutes}m")
    for minutes in SMOOTH_MINUTES:
        names.append(f"b_ewa_{minutes}m")
    names.extend(
        [
            "b_minus_sma_60m",
            "b_minus_ewa_60m",
            "b_minus_sma_180m",
            "b_fast_slow_sma_15_60",
            "b_fast_slow_ewa_30_120",
            "b_sma_slope_60m",
            "b_divergence_sma_60",
        ]
    )
    names.extend(
        [
            "c_macd",
            "c_macd_signal",
            "c_macd_hist",
            "c_macd_hist_change",
            "c_macd_divergence",
        ]
    )
    for minutes in VOL_MINUTES:
        names.append(f"d_std_{minutes}m")
    names.extend(
        [
            "d_mad_60m",
            "d_iqr_60m",
            "d_range_60m",
            "d_ewa_vol_60m",
            "d_vol_ratio_30_180",
            "d_zscore_60m",
            "d_zscore_180m",
            "d_range_pos_60m",
            "d_boll_dist_60m",
            "d_boll_width_60m",
            "d_boll_expansion_60m",
        ]
    )
    names.extend(
        [
            "e_d1",
            "e_d2",
            "e_smoothed_slope_change",
            "e_curvature",
            "e_accel_diff",
            "e_slope_sign_persistence",
            "e_consistency_change",
            "e_min_since_trail_max",
            "e_min_since_trail_min",
            "e_dist_trail_max",
            "e_dist_trail_min",
            "e_rise_duration_min",
            "e_decline_duration_min",
            "e_elevation_duration_min",
            "e_trend_deviation_60m",
        ]
    )
    names.extend(["f_rsi_14", "f_wt1", "f_wt2", "f_stoch_60m"])
    names.extend(
        [
            "g_acf_lag1",
            "g_acf_lag12",
            "g_regularity",
            "g_haar_detail_1",
            "g_haar_detail_2",
            "g_diff_entropy",
        ]
    )
    return tuple(names)


def family_of(name: str) -> str:
    return {
        "a": "A",
        "b": "B",
        "c": "C",
        "d": "D",
        "e": "E",
        "f": "F",
        "g": "G",
    }[name[0]]


def _quiet(func, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return func(*args, **kwargs)


def _blank(n: int) -> np.ndarray:
    return np.full(n, np.nan, dtype=np.float64)


def _finite_count(block: np.ndarray) -> np.ndarray:
    return np.sum(np.isfinite(block), axis=1)


def _change(window: np.ndarray, steps: int) -> np.ndarray:
    out = _blank(window.shape[0])
    if steps < 1 or window.shape[1] <= steps:
        return out
    now = window[:, -1]
    prev = window[:, -1 - steps]
    ok = np.isfinite(now) & np.isfinite(prev)
    out[ok] = now[ok] - prev[ok]
    return out


def _divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = _blank(num.shape[0])
    ok = np.isfinite(num) & np.isfinite(den) & (np.abs(den) >= DENOM_EPS)
    out[ok] = num[ok] / den[ok]
    return out


def _sma(window: np.ndarray, steps: int) -> np.ndarray:
    out = _blank(window.shape[0])
    if window.shape[1] < 1:
        return out
    width = min(steps, window.shape[1])
    block = window[:, -width:]
    mask = np.isfinite(block)
    count = np.sum(mask, axis=1)
    total = np.sum(np.where(mask, block, 0.0), axis=1)
    ok = count >= MIN_OBS_SMOOTH
    out[ok] = total[ok] / count[ok]
    return out


def _std(window: np.ndarray, steps: int) -> np.ndarray:
    out = _blank(window.shape[0])
    if window.shape[1] < 2:
        return out
    width = min(steps, window.shape[1])
    block = window[:, -width:]
    mask = np.isfinite(block)
    count = np.sum(mask, axis=1)
    centered = np.where(mask, block, 0.0)
    mean = np.sum(centered, axis=1) / np.maximum(count, 1)
    var = np.sum(np.where(mask, (block - mean[:, None]) ** 2, 0.0), axis=1)
    ok = count >= MIN_OBS_STD
    sample = var[ok] / (count[ok] - 1.0)
    out[ok] = np.sqrt(np.maximum(sample, 0.0))
    return out


def _ols(window: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Trailing slope in mg/dL per minute, and the intercept at x=0."""
    n = window.shape[0]
    slope = _blank(n)
    intercept = _blank(n)
    if window.shape[1] < MIN_OBS_OLS:
        return slope, intercept
    width = min(steps, window.shape[1])
    block = window[:, -width:]
    x = np.arange(width, dtype=np.float64)
    mask = np.isfinite(block)
    count = np.sum(mask, axis=1).astype(np.float64)
    y = np.where(mask, block, 0.0)
    x_masked = np.where(mask, x, 0.0)
    sx = np.sum(x_masked, axis=1)
    sy = np.sum(y, axis=1)
    sxx = np.sum(np.where(mask, x * x, 0.0), axis=1)
    sxy = np.sum(x * y, axis=1)
    denom = count * sxx - sx * sx
    ok = (count >= MIN_OBS_OLS) & (np.abs(denom) >= DENOM_EPS)
    raw = (count[ok] * sxy[ok] - sx[ok] * sy[ok]) / denom[ok]
    slope[ok] = raw / STEP_MINUTES
    intercept[ok] = (sy[ok] - raw * sx[ok]) / count[ok]
    return slope, intercept


def _ema_state(window: np.ndarray, span_steps: int) -> np.ndarray:
    alpha = 2.0 / (float(span_steps) + 1.0)
    state = _blank(window.shape[0])
    seen = np.zeros(window.shape[0], dtype=bool)
    count = np.zeros(window.shape[0], dtype=np.int64)
    for index in range(window.shape[1]):
        value = window[:, index]
        finite = np.isfinite(value)
        init = finite & ~seen
        state[init] = value[init]
        update = finite & seen
        state[update] = alpha * value[update] + (1.0 - alpha) * state[update]
        seen |= finite
        count += finite.astype(np.int64)
    state[count < MIN_OBS_SMOOTH] = np.nan
    return state


def _ewa_state(window: np.ndarray, tau_min: float) -> np.ndarray:
    state = _blank(window.shape[0])
    last = np.full(window.shape[0], -1, dtype=np.int64)
    count = np.zeros(window.shape[0], dtype=np.int64)
    for index in range(window.shape[1]):
        value = window[:, index]
        finite = np.isfinite(value)
        seen = last >= 0
        init = finite & ~seen
        state[init] = value[init]
        cont = finite & seen
        if np.any(cont):
            dt = (index - last[cont]) * STEP_MINUTES
            alpha = 1.0 - np.exp(-dt / float(tau_min))
            state[cont] = alpha * value[cont] + (1.0 - alpha) * state[cont]
        last[finite] = index
        count += finite.astype(np.int64)
    state[count < MIN_OBS_SMOOTH] = np.nan
    return state


def _directional_fraction(
    block: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    diff = block[:, 1:] - block[:, :-1]
    finite = np.isfinite(diff)
    count = np.sum(finite, axis=1)
    rising = np.sum((diff > 0.0) & finite, axis=1)
    falling = np.sum((diff < 0.0) & finite, axis=1)
    frac_up = _blank(block.shape[0])
    frac_down = _blank(block.shape[0])
    ok = count >= MIN_OBS_CHANGE
    frac_up[ok] = rising[ok] / count[ok]
    frac_down[ok] = falling[ok] / count[ok]
    sign = np.sign(np.where(finite, diff, 0.0))
    latest = sign[:, -1]
    latest_ok = finite[:, -1] & (latest != 0.0)
    match = (sign == latest[:, None]) & finite & latest_ok[:, None]
    usable = finite & latest_ok[:, None]
    persist = _blank(block.shape[0])
    used = np.sum(usable, axis=1)
    good = used >= MIN_OBS_CHANGE
    persist[good] = np.sum(match, axis=1)[good] / used[good]
    return frac_up, frac_down, persist


def _run_length(diff: np.ndarray, sign_value: float) -> np.ndarray:
    finite = np.isfinite(diff)
    sign = np.sign(np.where(finite, diff, 0.0))
    active = finite[:, -1] & (sign[:, -1] == sign_value)
    duration = np.zeros(diff.shape[0], dtype=np.float64)
    for index in range(diff.shape[1] - 1, -1, -1):
        step = active & finite[:, index] & (sign[:, index] == sign_value)
        duration += step.astype(np.float64)
        active = step
    out = _blank(diff.shape[0])
    latest_match = finite[:, -1] & (sign[:, -1] == sign_value)
    out[latest_match] = duration[latest_match] * STEP_MINUTES
    return out


def _extremum(
    window: np.ndarray, steps: int, *, high: bool
) -> tuple[np.ndarray, np.ndarray]:
    n = window.shape[0]
    age = _blank(n)
    dist = _blank(n)
    if window.shape[1] < 1:
        return age, dist
    width = min(steps, window.shape[1])
    block = window[:, -width:]
    finite = np.isfinite(block)
    any_finite = np.any(finite, axis=1)
    filled = np.where(finite, block, -np.inf if high else np.inf)
    if not high:
        filled = np.where(finite, -block, -np.inf)
    reverse = filled[:, ::-1]
    pos_from_end = np.argmax(reverse, axis=1)
    now = window[:, -1]
    chosen = block[np.arange(n), width - 1 - pos_from_end]
    ok = any_finite & np.isfinite(now)
    age[ok] = pos_from_end[ok] * STEP_MINUTES
    dist[ok] = now[ok] - chosen[ok]
    return age, dist


def _range_position(window: np.ndarray, steps: int) -> np.ndarray:
    out = _blank(window.shape[0])
    width = min(steps, window.shape[1])
    block = window[:, -width:]
    finite = np.isfinite(block)
    count = np.sum(finite, axis=1)
    high = np.max(np.where(finite, block, -np.inf), axis=1)
    low = np.min(np.where(finite, block, np.inf), axis=1)
    now = window[:, -1]
    span = high - low
    ok = (count >= MIN_OBS_SMOOTH) & np.isfinite(now) & (span >= DENOM_EPS)
    out[ok] = (now[ok] - low[ok]) / span[ok]
    return out


def _mad(window: np.ndarray, steps: int) -> np.ndarray:
    out = _blank(window.shape[0])
    width = min(steps, window.shape[1])
    block = window[:, -width:]
    median = _quiet(np.nanmedian, block, axis=1)
    deviation = np.abs(block - median[:, None])
    mad = _quiet(np.nanmedian, deviation, axis=1)
    count = _finite_count(block)
    ok = count >= MIN_OBS_STD
    out[ok] = mad[ok]
    return out


def _iqr(window: np.ndarray, steps: int) -> np.ndarray:
    out = _blank(window.shape[0])
    width = min(steps, window.shape[1])
    block = window[:, -width:]
    count = _finite_count(block)
    q75 = _quiet(np.nanpercentile, block, 75, axis=1)
    q25 = _quiet(np.nanpercentile, block, 25, axis=1)
    ok = count >= MIN_OBS_STD
    out[ok] = q75[ok] - q25[ok]
    return out


def _acf(window: np.ndarray, lag: int) -> np.ndarray:
    out = _blank(window.shape[0])
    if window.shape[1] <= lag:
        return out
    left = window[:, :-lag]
    right = window[:, lag:]
    both = np.isfinite(left) & np.isfinite(right)
    count = np.sum(both, axis=1).astype(np.float64)
    x = np.where(both, left, 0.0)
    y = np.where(both, right, 0.0)
    sx = np.sum(x, axis=1)
    sy = np.sum(y, axis=1)
    sxx = np.sum(x * x, axis=1)
    syy = np.sum(y * y, axis=1)
    sxy = np.sum(x * y, axis=1)
    num = count * sxy - sx * sy
    left_var = count * sxx - sx * sx
    right_var = count * syy - sy * sy
    den = np.sqrt(np.maximum(left_var, 0.0) * np.maximum(right_var, 0.0))
    ok = (count >= MIN_OBS_ACF) & (den >= DENOM_EPS)
    out[ok] = num[ok] / den[ok]
    return out


def _regularity(window: np.ndarray) -> np.ndarray:
    n, width = window.shape
    out = _blank(n)
    last = np.full(n, -1, dtype=np.int64)
    count = np.zeros(n, dtype=np.float64)
    total = np.zeros(n, dtype=np.float64)
    squares = np.zeros(n, dtype=np.float64)
    for index in range(width):
        finite = np.isfinite(window[:, index])
        has_prev = finite & (last >= 0)
        gap = (index - last).astype(np.float64)
        total[has_prev] += gap[has_prev]
        squares[has_prev] += gap[has_prev] ** 2
        count[has_prev] += 1.0
        last[finite] = index
    ok = count >= MIN_OBS_ACF
    mean = _blank(n)
    mean[ok] = total[ok] / count[ok]
    var = _blank(n)
    var[ok] = squares[ok] / count[ok] - mean[ok] ** 2
    std = _blank(n)
    std[ok] = np.sqrt(np.maximum(var[ok], 0.0))
    cv = _divide(std, mean)
    finite_cv = ok & np.isfinite(cv)
    out[finite_cv] = 1.0 / (1.0 + cv[finite_cv])
    return out


def _haar(window: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = window.shape[0]
    detail_1 = _blank(n)
    detail_2 = _blank(n)
    width = min(HAAR_STEPS, window.shape[1])
    if width < 8:
        return detail_1, detail_2
    block = window[:, -width:]
    if block.shape[1] % 2:
        block = block[:, 1:]
    even = block[:, 0::2]
    odd = block[:, 1::2]
    both = np.isfinite(even) & np.isfinite(odd)
    detail = np.where(both, (even - odd) / math.sqrt(2.0), np.nan)
    approx = np.where(both, (even + odd) / math.sqrt(2.0), np.nan)
    count = np.sum(both, axis=1)
    energy = _quiet(np.nanmean, detail * detail, axis=1)
    ok = count >= 4
    detail_1[ok] = energy[ok]
    if approx.shape[1] < 2:
        return detail_1, detail_2
    level = approx if approx.shape[1] % 2 == 0 else approx[:, 1:]
    left = level[:, 0::2]
    right = level[:, 1::2]
    both_2 = np.isfinite(left) & np.isfinite(right)
    second = np.where(both_2, (left - right) / math.sqrt(2.0), np.nan)
    count_2 = np.sum(both_2, axis=1)
    energy_2 = _quiet(np.nanmean, second * second, axis=1)
    ok_2 = count_2 >= 2
    detail_2[ok_2] = energy_2[ok_2]
    return detail_1, detail_2


def _entropy(window: np.ndarray) -> np.ndarray:
    out = _blank(window.shape[0])
    if window.shape[1] < 2:
        return out
    diff = window[:, 1:] - window[:, :-1]
    finite = np.isfinite(diff)
    edges = np.asarray(ENTROPY_EDGES, dtype=np.float64)
    bins = len(edges) - 1
    index = np.digitize(np.where(finite, diff, edges[0]), edges) - 1
    index = np.clip(index, 0, bins - 1)
    counts = np.zeros((window.shape[0], bins), dtype=np.float64)
    for bin_id in range(bins):
        counts[:, bin_id] = np.sum((index == bin_id) & finite, axis=1)
    total = np.sum(counts, axis=1)
    ok = total >= MIN_OBS_ACF
    prob = np.zeros_like(counts)
    prob[ok] = counts[ok] / total[ok, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(prob > 0.0, prob * np.log(prob), 0.0)
    out[ok] = -np.sum(term[ok], axis=1)
    return out


def _rsi(window: np.ndarray) -> np.ndarray:
    n, width = window.shape
    out = _blank(n)
    period = RSI_STEPS
    if width <= period:
        return out
    buffer_g = np.zeros((n, period), dtype=np.float64)
    buffer_l = np.zeros((n, period), dtype=np.float64)
    filled = np.zeros(n, dtype=np.int64)
    ready = np.zeros(n, dtype=bool)
    avg_gain = _blank(n)
    avg_loss = _blank(n)
    for index in range(1, width):
        delta = window[:, index] - window[:, index - 1]
        finite = np.isfinite(delta)
        gain = np.maximum(delta, 0.0)
        loss = np.maximum(-delta, 0.0)
        ready_before = ready.copy()
        warming = finite & ~ready_before
        if np.any(warming):
            rows = np.flatnonzero(warming)
            cols = filled[rows]
            buffer_g[rows, cols] = gain[rows]
            buffer_l[rows, cols] = loss[rows]
            filled[rows] += 1
        just = warming & (filled >= period)
        if np.any(just):
            avg_gain[just] = np.mean(buffer_g[just], axis=1)
            avg_loss[just] = np.mean(buffer_l[just], axis=1)
        recur = finite & ready_before
        if np.any(recur):
            avg_gain[recur] = (
                avg_gain[recur] * (period - 1) + gain[recur]
            ) / period
            avg_loss[recur] = (
                avg_loss[recur] * (period - 1) + loss[recur]
            ) / period
        ready |= filled >= period
    both = ready & np.isfinite(avg_gain) & np.isfinite(avg_loss)
    quiet = both & (avg_gain < DENOM_EPS) & (avg_loss < DENOM_EPS)
    flat_loss = both & (avg_loss < DENOM_EPS) & (avg_gain >= DENOM_EPS)
    normal = both & (avg_loss >= DENOM_EPS) & ~quiet
    out[flat_loss] = 100.0
    rs = avg_gain[normal] / avg_loss[normal]
    out[normal] = 100.0 - (100.0 / (1.0 + rs))
    out[quiet] = np.nan
    return out


def _wavetrend(window: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, width = window.shape
    wt1 = _blank(n)
    wt2 = _blank(n)
    alpha_esa = 2.0 / (WT_ESA_SPAN + 1.0)
    alpha_d = 2.0 / (WT_D_SPAN + 1.0)
    alpha_t = 2.0 / (WT_T_SPAN + 1.0)
    esa = _blank(n)
    dev = _blank(n)
    trend = _blank(n)
    seen_esa = np.zeros(n, dtype=bool)
    seen_dev = np.zeros(n, dtype=bool)
    seen_t = np.zeros(n, dtype=bool)
    ring = np.full((n, WT_SIGNAL_STEPS), np.nan, dtype=np.float64)
    ring_n = np.zeros(n, dtype=np.int64)
    for index in range(width):
        value = window[:, index]
        finite = np.isfinite(value)
        init = finite & ~seen_esa
        esa[init] = value[init]
        update = finite & seen_esa
        esa[update] = (
            alpha_esa * value[update] + (1.0 - alpha_esa) * esa[update]
        )
        seen_esa |= finite
        residual = np.abs(value - esa)
        usable = finite & seen_esa & np.isfinite(esa)
        init_d = usable & ~seen_dev
        dev[init_d] = residual[init_d]
        update_d = usable & seen_dev
        dev[update_d] = (
            alpha_d * residual[update_d] + (1.0 - alpha_d) * dev[update_d]
        )
        seen_dev |= usable
        ci = _blank(n)
        scaled = 0.015 * dev
        good = usable & seen_dev & (np.abs(scaled) >= DENOM_EPS)
        ci[good] = (value[good] - esa[good]) / scaled[good]
        init_t = good & ~seen_t
        trend[init_t] = ci[init_t]
        update_t = good & seen_t
        trend[update_t] = (
            alpha_t * ci[update_t] + (1.0 - alpha_t) * trend[update_t]
        )
        seen_t |= good
        if np.any(good):
            ring[good, :-1] = ring[good, 1:]
            ring[good, -1] = trend[good]
            ring_n[good] += 1
    wt1[seen_t] = trend[seen_t]
    enough = ring_n >= WT_SIGNAL_STEPS
    smooth = _quiet(np.nanmean, ring, axis=1)
    wt2[enough] = smooth[enough]
    return wt1, wt2


def _macd_paths(
    window: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """MACD, signal, and histogram at the cutoff and one step earlier."""
    n, width = window.shape
    fast = _blank(n)
    slow = _blank(n)
    signal = _blank(n)
    seen_fast = np.zeros(n, dtype=bool)
    seen_slow = np.zeros(n, dtype=bool)
    seen_signal = np.zeros(n, dtype=bool)
    macd_now = _blank(n)
    macd_lag = _blank(n)
    hist_now = _blank(n)
    hist_prev = _blank(n)
    lag_steps = _steps(30)
    fast_tau = float(MACD_FAST_MIN)
    slow_tau = float(MACD_SLOW_MIN)
    signal_tau = float(MACD_SIGNAL_MIN)
    last_fast = np.full(n, -1, dtype=np.int64)
    last_slow = np.full(n, -1, dtype=np.int64)
    last_signal = np.full(n, -1, dtype=np.int64)
    history: list[np.ndarray] = []
    for index in range(width):
        value = window[:, index]
        finite = np.isfinite(value)
        _step_ewa(value, finite, fast, seen_fast, last_fast, index, fast_tau)
        _step_ewa(value, finite, slow, seen_slow, last_slow, index, slow_tau)
        current = _blank(n)
        both = seen_fast & seen_slow & np.isfinite(fast) & np.isfinite(slow)
        current[both] = fast[both] - slow[both]
        finite_macd = np.isfinite(current)
        _step_ewa(
            current,
            finite_macd,
            signal,
            seen_signal,
            last_signal,
            index,
            signal_tau,
        )
        hist = _blank(n)
        aligned = finite_macd & np.isfinite(signal)
        hist[aligned] = current[aligned] - signal[aligned]
        history.append(current)
        hist_prev = hist_now
        macd_now = current
        hist_now = hist
    if len(history) > lag_steps:
        macd_lag = history[-1 - lag_steps]
    return macd_now, signal, hist_now, hist_prev, macd_lag


def _step_ewa(
    value: np.ndarray,
    finite: np.ndarray,
    state: np.ndarray,
    seen: np.ndarray,
    last: np.ndarray,
    index: int,
    tau: float,
) -> None:
    init = finite & ~seen
    state[init] = value[init]
    cont = finite & seen
    if np.any(cont):
        dt = (index - last[cont]).astype(np.float64) * STEP_MINUTES
        alpha = 1.0 - np.exp(-dt / tau)
        state[cont] = alpha * value[cont] + (1.0 - alpha) * state[cont]
    last[finite] = index
    seen |= finite


def _ewa_volatility(window: np.ndarray, tau_min: float) -> np.ndarray:
    n = window.shape[0]
    mean = _blank(n)
    var = _blank(n)
    seen = np.zeros(n, dtype=bool)
    seen_var = np.zeros(n, dtype=bool)
    last = np.full(n, -1, dtype=np.int64)
    count = np.zeros(n, dtype=np.int64)
    for index in range(window.shape[1]):
        value = window[:, index]
        finite = np.isfinite(value)
        init = finite & ~seen
        mean[init] = value[init]
        cont = finite & seen
        if np.any(cont):
            dt = (index - last[cont]).astype(np.float64) * STEP_MINUTES
            alpha = 1.0 - np.exp(-dt / float(tau_min))
            mean[cont] = alpha * value[cont] + (1.0 - alpha) * mean[cont]
            residual = _blank(n)
            residual[cont] = (value[cont] - mean[cont]) ** 2
            alpha_row = _blank(n)
            alpha_row[cont] = alpha
            init_v = cont & ~seen_var
            update_v = cont & seen_var
            var[init_v] = residual[init_v]
            var[update_v] = (
                alpha_row[update_v] * residual[update_v]
                + (1.0 - alpha_row[update_v]) * var[update_v]
            )
            seen_var[cont] = True
        last[finite] = index
        seen |= finite
        count += finite.astype(np.int64)
    out = _blank(n)
    ok = seen_var & (count >= MIN_OBS_STD) & np.isfinite(var) & (var >= 0.0)
    out[ok] = np.sqrt(var[ok])
    return out


def compute_glucose_features(window: np.ndarray) -> dict[str, np.ndarray]:
    """All glucose families. ``window`` is (rows, time), oldest first."""
    values = np.asarray(window, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("Glucose windows must have shape (rows, time).")
    n = values.shape[0]
    out: dict[str, np.ndarray] = {}
    for minutes in CHANGE_MINUTES:
        steps = _steps(minutes)
        change = _change(values, steps)
        out[f"a_change_{minutes}m"] = change
        roc = _blank(n)
        ok = np.isfinite(change)
        roc[ok] = change[ok] / float(minutes)
        out[f"a_roc_{minutes}m"] = roc
    slopes = {}
    for minutes in OLS_MINUTES:
        slope, _intercept = _ols(values, _steps(minutes))
        slopes[minutes] = slope
        out[f"a_ols_{minutes}m"] = slope
    out["a_slope_diff_30_120"] = slopes[30] - slopes[120]
    roc5 = out["a_roc_5m"]
    roc15 = out["a_roc_15m"]
    roc30 = out["a_roc_30m"]
    signs = np.sign(np.vstack([roc5, roc15, roc30]))
    finite = np.isfinite(np.vstack([roc5, roc15, roc30])).all(axis=0)
    nonzero = np.all(signs != 0.0, axis=0)
    same = np.all(signs == signs[:1], axis=0)
    consistency = _blank(n)
    known = finite
    consistency[known] = 0.0
    consistency[known & nonzero & same] = 1.0
    out["a_momentum_consistency"] = consistency
    tail = values[:, -_steps(60) - 1 :]
    frac_up, frac_down, persist = _directional_fraction(tail)
    out["a_fraction_rising_60m"] = frac_up
    out["a_fraction_falling_60m"] = frac_down
    out["a_directional_persistence_60m"] = persist
    full_diff = values[:, 1:] - values[:, :-1]
    out["a_trend_duration_min"] = _run_length_any(full_diff)
    smas = {}
    emas = {}
    ewas = {}
    for minutes in SMOOTH_MINUTES:
        smas[minutes] = _sma(values, _steps(minutes))
        emas[minutes] = _ema_state(values, max(_steps(minutes), 1))
        ewas[minutes] = _ewa_state(values, float(minutes))
        out[f"b_sma_{minutes}m"] = smas[minutes]
        out[f"b_ema_{minutes}m"] = emas[minutes]
        out[f"b_ewa_{minutes}m"] = ewas[minutes]
    now = values[:, -1]
    out["b_minus_sma_60m"] = _subtract(now, smas[60])
    out["b_minus_ewa_60m"] = _subtract(now, ewas[60])
    out["b_minus_sma_180m"] = _subtract(now, smas[180])
    out["b_fast_slow_sma_15_60"] = _subtract(smas[15], smas[60])
    out["b_fast_slow_ewa_30_120"] = _subtract(ewas[30], ewas[120])
    prev_sma = _sma(values[:, : -_steps(15)], _steps(60))
    out["b_sma_slope_60m"] = _divide(
        _subtract(smas[60], prev_sma), np.full(n, 15.0)
    )
    gap = _subtract(now, smas[60])
    fast_gap = _subtract(smas[15], smas[60])
    diverge = _blank(n)
    known_gap = np.isfinite(gap) & np.isfinite(fast_gap)
    diverge[known_gap] = (
        np.sign(gap[known_gap]) != np.sign(fast_gap[known_gap])
    ).astype(np.float64)
    out["b_divergence_sma_60"] = diverge
    macd, signal, hist, hist_prev, macd_lag = _macd_paths(values)
    out["c_macd"] = macd
    out["c_macd_signal"] = signal
    out["c_macd_hist"] = hist
    out["c_macd_hist_change"] = _subtract(hist, hist_prev)
    macd_change = _subtract(macd, macd_lag)
    glucose_change = out["a_change_30m"]
    divergence = _blank(n)
    known_macd = np.isfinite(macd_change) & np.isfinite(glucose_change)
    divergence[known_macd] = (
        np.sign(macd_change[known_macd]) != np.sign(glucose_change[known_macd])
    ).astype(np.float64)
    out["c_macd_divergence"] = divergence
    stds = {}
    for minutes in VOL_MINUTES:
        stds[minutes] = _std(values, _steps(minutes))
        out[f"d_std_{minutes}m"] = stds[minutes]
    out["d_mad_60m"] = _mad(values, _steps(60))
    out["d_iqr_60m"] = _iqr(values, _steps(60))
    high_age, _high_dist = _extremum(values, _steps(60), high=True)
    del high_age
    width60 = min(_steps(60), values.shape[1])
    block60 = values[:, -width60:]
    finite60 = np.isfinite(block60)
    high = np.max(np.where(finite60, block60, -np.inf), axis=1)
    low = np.min(np.where(finite60, block60, np.inf), axis=1)
    span = _blank(n)
    enough = np.sum(finite60, axis=1) >= MIN_OBS_SMOOTH
    span[enough] = high[enough] - low[enough]
    out["d_range_60m"] = span
    out["d_ewa_vol_60m"] = _ewa_volatility(values, 60.0)
    out["d_vol_ratio_30_180"] = _divide(
        _ewa_volatility(values, 30.0), _ewa_volatility(values, 180.0)
    )
    out["d_zscore_60m"] = _divide(_subtract(now, smas[60]), stds[60])
    out["d_zscore_180m"] = _divide(_subtract(now, smas[180]), stds[180])
    out["d_range_pos_60m"] = _range_position(values, _steps(60))
    out["d_boll_dist_60m"] = _divide(
        _subtract(now, smas[60]), BOLLINGER_K * stds[60]
    )
    width_now = _divide(2.0 * BOLLINGER_K * stds[60], smas[60])
    prev_std = _std(values[:, : -_steps(30)], _steps(60))
    prev_mid = _sma(values[:, : -_steps(30)], _steps(60))
    width_prev = _divide(2.0 * BOLLINGER_K * prev_std, prev_mid)
    out["d_boll_width_60m"] = width_now
    out["d_boll_expansion_60m"] = _divide(width_now, width_prev)
    out["e_d1"] = _change(values, 1)
    second = _blank(n)
    if values.shape[1] >= 3:
        a = values[:, -1]
        b = values[:, -2]
        c = values[:, -3]
        ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
        second[ok] = a[ok] - 2.0 * b[ok] + c[ok]
    out["e_d2"] = second
    slope15, _ = _ols(values, _steps(15))
    slope15_prev, _ = _ols(values[:, : -_steps(15)], _steps(15))
    out["e_smoothed_slope_change"] = _subtract(slope15, slope15_prev)
    sma15 = smas[15]
    sma15_a = _sma(values[:, : -_steps(15)], _steps(15))
    sma15_b = _sma(values[:, : -_steps(30)], _steps(15))
    out["e_curvature"] = _subtract(
        _subtract(sma15, sma15_a), _subtract(sma15_a, sma15_b)
    )
    long_second = _blank(n)
    gap = _steps(30)
    if values.shape[1] > 2 * gap:
        a = values[:, -1]
        b = values[:, -1 - gap]
        c = values[:, -1 - 2 * gap]
        ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
        long_second[ok] = a[ok] - 2.0 * b[ok] + c[ok]
    out["e_accel_diff"] = _subtract(second, long_second)
    out["e_slope_sign_persistence"] = persist
    prev_tail = values[:, : -_steps(30)]
    if prev_tail.shape[1] >= _steps(60) + 1:
        _u, _d, prev_persist = _directional_fraction(
            prev_tail[:, -_steps(60) - 1 :]
        )
    else:
        prev_persist = _blank(n)
    out["e_consistency_change"] = _subtract(persist, prev_persist)
    age_max, dist_max = _extremum(values, _steps(120), high=True)
    age_min, dist_min = _extremum(values, _steps(120), high=False)
    out["e_min_since_trail_max"] = age_max
    out["e_min_since_trail_min"] = age_min
    out["e_dist_trail_max"] = dist_max
    out["e_dist_trail_min"] = dist_min
    out["e_rise_duration_min"] = _run_length(full_diff, 1.0)
    out["e_decline_duration_min"] = _run_length(full_diff, -1.0)
    out["e_elevation_duration_min"] = _elevation(values)
    slope60, intercept60 = _ols(values, _steps(60))
    fitted = _blank(n)
    width = min(_steps(60), values.shape[1])
    ok_fit = np.isfinite(slope60) & np.isfinite(intercept60) & np.isfinite(now)
    fitted[ok_fit] = intercept60[ok_fit] + (
        slope60[ok_fit] * STEP_MINUTES * (width - 1)
    )
    out["e_trend_deviation_60m"] = _subtract(now, fitted)
    out["f_rsi_14"] = _rsi(values)
    wt1, wt2 = _wavetrend(values)
    out["f_wt1"] = wt1
    out["f_wt2"] = wt2
    out["f_stoch_60m"] = out["d_range_pos_60m"].copy()
    out["g_acf_lag1"] = _acf(values, ACF_LAGS[0])
    out["g_acf_lag12"] = _acf(values, ACF_LAGS[1])
    out["g_regularity"] = _regularity(values)
    haar_1, haar_2 = _haar(values)
    out["g_haar_detail_1"] = haar_1
    out["g_haar_detail_2"] = haar_2
    out["g_diff_entropy"] = _entropy(values)
    missing = [name for name in glucose_names() if name not in out]
    if missing:
        raise RuntimeError(f"Glucose features missing {missing}")
    return out


def _subtract(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    out = _blank(left.shape[0])
    ok = np.isfinite(left) & np.isfinite(right)
    out[ok] = left[ok] - right[ok]
    return out


def _run_length_any(diff: np.ndarray) -> np.ndarray:
    finite = np.isfinite(diff)
    sign = np.sign(np.where(finite, diff, 0.0))
    latest = sign[:, -1]
    active = finite[:, -1] & (latest != 0.0)
    duration = np.zeros(diff.shape[0], dtype=np.float64)
    for index in range(diff.shape[1] - 1, -1, -1):
        step = active & finite[:, index] & (sign[:, index] == latest)
        duration += step.astype(np.float64)
        active = step
    out = _blank(diff.shape[0])
    known = finite[:, -1] & (latest != 0.0)
    out[known] = duration[known] * STEP_MINUTES
    return out


def _elevation(window: np.ndarray) -> np.ndarray:
    n, width = window.shape
    out = _blank(n)
    look = _steps(180)
    if width < look:
        return out
    level = np.full((n, width), np.nan, dtype=np.float64)
    vals = np.where(np.isfinite(window), window, 0.0)
    counts = np.isfinite(window).astype(np.float64)
    csum = np.cumsum(vals, axis=1)
    ccount = np.cumsum(counts, axis=1)
    for index in range(look - 1, width):
        end_sum = csum[:, index]
        end_count = ccount[:, index]
        if index == look - 1:
            start_sum = np.zeros(n, dtype=np.float64)
            start_count = np.zeros(n, dtype=np.float64)
        else:
            start_sum = csum[:, index - look]
            start_count = ccount[:, index - look]
        count = end_count - start_count
        mean = _blank(n)
        ok = count >= MIN_OBS_SMOOTH
        mean[ok] = (end_sum[ok] - start_sum[ok]) / count[ok]
        level[:, index] = mean
    above = np.isfinite(window) & np.isfinite(level) & (window > level)
    active = above[:, -1]
    duration = np.zeros(n, dtype=np.float64)
    for index in range(width - 1, -1, -1):
        step = active & above[:, index]
        duration += step.astype(np.float64)
        active = step
    known = above[:, -1]
    out[known] = duration[known] * STEP_MINUTES
    return out


def stack_glucose_features(
    window: np.ndarray,
) -> tuple[np.ndarray, tuple[str, ...]]:
    named = compute_glucose_features(window)
    names = glucose_names()
    matrix = np.column_stack([named[name] for name in names])
    return matrix, names


def profile_family_g(window: np.ndarray) -> dict[str, Any]:
    """Time histogram entropy against one sample-entropy window.

    Sample entropy is not written into the feature matrix. The trailing
    histogram uses prespecified bin edges.
    """
    values = np.asarray(window, dtype=np.float64)
    sample = values[:1, -min(96, values.shape[1]) :]
    started = time.perf_counter()
    _sample_entropy(sample[0])
    sample_sec = time.perf_counter() - started
    probe = values[: min(256, values.shape[0])]
    started = time.perf_counter()
    _entropy(probe)
    _haar(probe)
    hist_sec = time.perf_counter() - started
    return {
        "sample_entropy_seconds": round(sample_sec, 6),
        "histogram_haar_seconds": round(hist_sec, 6),
        "materialized_irregularity": "prespecified_histogram_entropy",
        "sample_entropy_materialized": False,
    }


def _sample_entropy(series: np.ndarray) -> float:
    """Profile-only irregularity. Not a feature column."""
    clean = series[np.isfinite(series)]
    if clean.size < 16:
        return float("nan")
    diff = np.abs(clean[:, None] - clean[None, :])
    radius = 0.2 * float(np.std(clean))
    if radius < DENOM_EPS:
        return float("nan")
    close = diff <= radius
    m = 2
    if clean.size <= m + 1:
        return float("nan")
    count_m = 0
    count_m1 = 0
    for index in range(clean.size - m):
        for other in range(index + 1, clean.size - m):
            if np.all(close[index : index + m, other : other + m].diagonal()):
                count_m += 1
                if index + m < clean.size and other + m < clean.size:
                    if close[index + m, other + m]:
                        count_m1 += 1
    if count_m == 0 or count_m1 == 0:
        return float("nan")
    return float(-math.log(count_m1 / count_m))


def features_from_visible_series(
    values: np.ndarray,
    visible: np.ndarray,
    cutoff_index: int,
    *,
    length: int = 288,
) -> dict[str, np.ndarray]:
    """Features at one cutoff. Samples after the cutoff are not read."""
    from ml_research.phase19.causality import values_through_cutoff

    series = values_through_cutoff(values, visible, cutoff_index)
    start = max(0, cutoff_index + 1 - length)
    window = series[start : cutoff_index + 1]
    if window.shape[0] < length:
        pad = np.full(length - window.shape[0], np.nan, dtype=np.float64)
        window = np.concatenate([pad, window])
    return compute_glucose_features(window.reshape(1, -1))
