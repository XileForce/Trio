"""Per-series reference for the causal glucose features.

This is the loop the vectorized implementation is checked against. It
reads the same trailing window and applies the same prespecified
parameters, one series at a time.
"""

from __future__ import annotations

import math

import numpy as np

from ml_research.phase19.glucose_math import glucose_names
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


def _finite(values: list[float]) -> list[float]:
    return [value for value in values if value == value]


def _steps(minutes: int) -> int:
    return int(minutes) // STEP_MINUTES


def _change(values: list[float], steps: int) -> float:
    if steps < 1 or len(values) <= steps:
        return math.nan
    now = values[-1]
    prev = values[-1 - steps]
    if now != now or prev != prev:
        return math.nan
    return now - prev


def _sma(values: list[float], steps: int) -> float:
    block = _finite(values[-steps:])
    if len(block) < MIN_OBS_SMOOTH:
        return math.nan
    return sum(block) / len(block)


def _std(values: list[float], steps: int) -> float:
    block = _finite(values[-steps:])
    if len(block) < MIN_OBS_STD:
        return math.nan
    mean = sum(block) / len(block)
    var = sum((item - mean) ** 2 for item in block) / (len(block) - 1)
    return math.sqrt(max(var, 0.0))


def _ols(values: list[float], steps: int) -> tuple[float, float]:
    block = values[-steps:]
    xs: list[float] = []
    ys: list[float] = []
    for index, value in enumerate(block):
        if value == value:
            xs.append(float(index))
            ys.append(value)
    count = len(xs)
    if count < MIN_OBS_OLS:
        return math.nan, math.nan
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(item * item for item in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))
    denom = count * sxx - sx * sx
    if abs(denom) < DENOM_EPS:
        return math.nan, math.nan
    raw = (count * sxy - sx * sy) / denom
    intercept = (sy - raw * sx) / count
    return raw / STEP_MINUTES, intercept


def _ema(values: list[float], span_steps: int) -> float:
    alpha = 2.0 / (span_steps + 1.0)
    state = math.nan
    count = 0
    for value in values:
        if value != value:
            continue
        count += 1
        if state != state:
            state = value
        else:
            state = alpha * value + (1.0 - alpha) * state
    if count < MIN_OBS_SMOOTH:
        return math.nan
    return state


def _ewa(values: list[float], tau: float) -> float:
    state = math.nan
    last = -1
    count = 0
    for index, value in enumerate(values):
        if value != value:
            continue
        if last < 0:
            state = value
        else:
            dt = (index - last) * STEP_MINUTES
            alpha = 1.0 - math.exp(-dt / tau)
            state = alpha * value + (1.0 - alpha) * state
        last = index
        count += 1
    if count < MIN_OBS_SMOOTH:
        return math.nan
    return state


def _sub(left: float, right: float) -> float:
    if left != left or right != right:
        return math.nan
    return left - right


def _div(num: float, den: float) -> float:
    if num != num or den != den or abs(den) < DENOM_EPS:
        return math.nan
    return num / den


def _fractions(block: list[float]) -> tuple[float, float, float]:
    diffs: list[float] = []
    for left, right in zip(block, block[1:]):
        if left == left and right == right:
            diffs.append(right - left)
        else:
            diffs.append(math.nan)
    finite = [item for item in diffs if item == item]
    if len(finite) < MIN_OBS_CHANGE:
        return math.nan, math.nan, math.nan
    rising = sum(1 for item in finite if item > 0.0) / len(finite)
    falling = sum(1 for item in finite if item < 0.0) / len(finite)
    latest = diffs[-1]
    if latest != latest or latest == 0.0:
        return rising, falling, math.nan
    sign = 1.0 if latest > 0.0 else -1.0
    match = 0
    used = 0
    for item in diffs:
        if item != item:
            continue
        used += 1
        item_sign = 0.0 if item == 0.0 else (1.0 if item > 0.0 else -1.0)
        if item_sign == sign:
            match += 1
    return rising, falling, match / used


def _run(values: list[float], wanted: float | None) -> float:
    diffs = []
    finite = []
    for left, right in zip(values, values[1:]):
        if left == left and right == right:
            diffs.append(right - left)
            finite.append(True)
        else:
            diffs.append(math.nan)
            finite.append(False)
    if (
        not diffs
        or not finite[-1]
        or diffs[-1] != diffs[-1]
        or diffs[-1] == 0.0
    ):
        return math.nan
    sign = 1.0 if diffs[-1] > 0.0 else -1.0
    if wanted is not None and sign != wanted:
        return math.nan
    count = 0
    for item, ok in zip(reversed(diffs), reversed(finite)):
        if not ok or item != item or item == 0.0:
            break
        item_sign = 1.0 if item > 0.0 else -1.0
        if item_sign != sign:
            break
        count += 1
    return count * STEP_MINUTES


def _extremum(
    values: list[float], steps: int, high: bool
) -> tuple[float, float]:
    block = values[-steps:]
    now = values[-1]
    if now != now:
        return math.nan, math.nan
    best_pos = None
    best = None
    for offset, value in enumerate(reversed(block)):
        if value != value:
            continue
        if best is None:
            best = value
            best_pos = offset
            continue
        if high and value > best:
            best = value
            best_pos = offset
        if not high and value < best:
            best = value
            best_pos = offset
    if best is None or best_pos is None:
        return math.nan, math.nan
    return best_pos * STEP_MINUTES, now - best


def _mad(values: list[float], steps: int) -> float:
    block = _finite(values[-steps:])
    if len(block) < MIN_OBS_STD:
        return math.nan
    med = float(np.median(block))
    return float(np.median([abs(item - med) for item in block]))


def _iqr(values: list[float], steps: int) -> float:
    block = _finite(values[-steps:])
    if len(block) < MIN_OBS_STD:
        return math.nan
    return float(np.percentile(block, 75) - np.percentile(block, 25))


def _range_pos(values: list[float], steps: int) -> float:
    block = _finite(values[-steps:])
    now = values[-1]
    if len(block) < MIN_OBS_SMOOTH or now != now:
        return math.nan
    span = max(block) - min(block)
    if span < DENOM_EPS:
        return math.nan
    return (now - min(block)) / span


def _ewa_vol(values: list[float], tau: float) -> float:
    mean = math.nan
    var = math.nan
    last = -1
    count = 0
    seen_var = False
    for index, value in enumerate(values):
        if value != value:
            continue
        if last < 0:
            mean = value
        else:
            dt = (index - last) * STEP_MINUTES
            alpha = 1.0 - math.exp(-dt / tau)
            mean = alpha * value + (1.0 - alpha) * mean
            residual = (value - mean) ** 2
            if not seen_var:
                var = residual
                seen_var = True
            else:
                var = alpha * residual + (1.0 - alpha) * var
        last = index
        count += 1
    if count < MIN_OBS_STD or var != var or var < 0.0:
        return math.nan
    return math.sqrt(var)


def _acf(values: list[float], lag: int) -> float:
    pairs = [
        (values[index], values[index + lag])
        for index in range(len(values) - lag)
        if values[index] == values[index]
        and values[index + lag] == values[index + lag]
    ]
    if len(pairs) < MIN_OBS_ACF:
        return math.nan
    xs = [item[0] for item in pairs]
    ys = [item[1] for item in pairs]
    count = float(len(xs))
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(item * item for item in xs)
    syy = sum(item * item for item in ys)
    sxy = sum(x * y for x, y in zip(xs, ys))
    num = count * sxy - sx * sy
    den = math.sqrt(
        max(count * sxx - sx * sx, 0.0) * max(count * syy - sy * sy, 0.0)
    )
    if den < DENOM_EPS:
        return math.nan
    return num / den


def _regularity(values: list[float]) -> float:
    last = -1
    gaps: list[float] = []
    for index, value in enumerate(values):
        if value != value:
            continue
        if last >= 0:
            gaps.append(float(index - last))
        last = index
    if len(gaps) < MIN_OBS_ACF:
        return math.nan
    mean = sum(gaps) / len(gaps)
    var = sum(item * item for item in gaps) / len(gaps) - mean * mean
    std = math.sqrt(max(var, 0.0))
    if abs(mean) < DENOM_EPS:
        return math.nan
    return 1.0 / (1.0 + std / mean)


def _haar(values: list[float]) -> tuple[float, float]:
    block = list(values[-HAAR_STEPS:])
    if len(block) < 8:
        return math.nan, math.nan
    if len(block) % 2:
        block = block[1:]
    details: list[float] = []
    approx: list[float] = []
    for index in range(0, len(block), 2):
        left = block[index]
        right = block[index + 1]
        if left != left or right != right:
            details.append(math.nan)
            approx.append(math.nan)
            continue
        details.append((left - right) / math.sqrt(2.0))
        approx.append((left + right) / math.sqrt(2.0))
    finite_details = [item for item in details if item == item]
    if len(finite_details) < 4:
        return math.nan, math.nan
    energy = sum(item * item for item in finite_details) / len(finite_details)
    level = approx if len(approx) % 2 == 0 else approx[1:]
    second: list[float] = []
    for index in range(0, len(level), 2):
        if index + 1 >= len(level):
            break
        left = level[index]
        right = level[index + 1]
        if left != left or right != right:
            continue
        second.append((left - right) / math.sqrt(2.0))
    if len(second) < 2:
        return energy, math.nan
    energy_2 = sum(item * item for item in second) / len(second)
    return energy, energy_2


def _entropy(values: list[float]) -> float:
    diffs = []
    for left, right in zip(values, values[1:]):
        if left == left and right == right:
            diffs.append(right - left)
    if len(diffs) < MIN_OBS_ACF:
        return math.nan
    edges = list(ENTROPY_EDGES)
    bins = [0] * (len(edges) - 1)
    for value in diffs:
        placed = False
        for index in range(len(edges) - 1):
            if edges[index] <= value < edges[index + 1]:
                bins[index] += 1
                placed = True
                break
        if not placed:
            if value < edges[0]:
                bins[0] += 1
            else:
                bins[-1] += 1
    total = sum(bins)
    entropy = 0.0
    for count in bins:
        if count:
            prob = count / total
            entropy -= prob * math.log(prob)
    return entropy


def _rsi(values: list[float]) -> float:
    period = RSI_STEPS
    gains: list[float] = []
    losses: list[float] = []
    avg_gain = math.nan
    avg_loss = math.nan
    ready = False
    for index in range(1, len(values)):
        left = values[index - 1]
        right = values[index]
        if left != left or right != right:
            continue
        delta = right - left
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        if not ready:
            gains.append(gain)
            losses.append(loss)
            if len(gains) >= period:
                avg_gain = sum(gains) / period
                avg_loss = sum(losses) / period
                ready = True
        else:
            avg_gain = (avg_gain * (period - 1) + gain) / period
            avg_loss = (avg_loss * (period - 1) + loss) / period
    if not ready:
        return math.nan
    if avg_gain < DENOM_EPS and avg_loss < DENOM_EPS:
        return math.nan
    if avg_loss < DENOM_EPS:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _wavetrend(values: list[float]) -> tuple[float, float]:
    alpha_esa = 2.0 / (WT_ESA_SPAN + 1.0)
    alpha_d = 2.0 / (WT_D_SPAN + 1.0)
    alpha_t = 2.0 / (WT_T_SPAN + 1.0)
    esa = math.nan
    dev = math.nan
    trend = math.nan
    seen_d = False
    seen_t = False
    ring: list[float] = []
    for value in values:
        if value != value:
            continue
        if esa != esa:
            esa = value
        else:
            esa = alpha_esa * value + (1.0 - alpha_esa) * esa
        residual = abs(value - esa)
        if not seen_d:
            dev = residual
            seen_d = True
        else:
            dev = alpha_d * residual + (1.0 - alpha_d) * dev
        scaled = 0.015 * dev
        if abs(scaled) < DENOM_EPS:
            continue
        ci = (value - esa) / scaled
        if not seen_t:
            trend = ci
            seen_t = True
        else:
            trend = alpha_t * ci + (1.0 - alpha_t) * trend
        ring.append(trend)
        if len(ring) > WT_SIGNAL_STEPS:
            ring = ring[-WT_SIGNAL_STEPS:]
    if trend != trend:
        return math.nan, math.nan
    if len(ring) < WT_SIGNAL_STEPS:
        return trend, math.nan
    return trend, sum(ring) / len(ring)


def _macd(values: list[float]) -> tuple[float, float, float, float, float]:
    fast = math.nan
    slow = math.nan
    signal = math.nan
    last_fast = -1
    last_slow = -1
    last_signal = -1
    hist_prev = math.nan
    macd_now = math.nan
    hist_now = math.nan
    series: list[float] = []

    def step(
        state: float, last: int, index: int, value: float, tau: float
    ) -> tuple[float, int]:
        if value != value:
            return state, last
        if last < 0:
            return value, index
        dt = (index - last) * STEP_MINUTES
        alpha = 1.0 - math.exp(-dt / tau)
        return alpha * value + (1.0 - alpha) * state, index

    for index, value in enumerate(values):
        fast, last_fast = step(
            fast, last_fast, index, value, float(MACD_FAST_MIN)
        )
        slow, last_slow = step(
            slow, last_slow, index, value, float(MACD_SLOW_MIN)
        )
        if fast == fast and slow == slow and last_fast >= 0 and last_slow >= 0:
            current = fast - slow
        else:
            current = math.nan
        signal, last_signal = step(
            signal, last_signal, index, current, float(MACD_SIGNAL_MIN)
        )
        hist = (
            current - signal
            if current == current and signal == signal
            else math.nan
        )
        hist_prev = hist_now
        macd_now = current
        hist_now = hist
        series.append(current)
    lag = _steps(30)
    macd_lag = series[-1 - lag] if len(series) > lag else math.nan
    return macd_now, signal, hist_now, hist_prev, macd_lag


def _elevation(values: list[float]) -> float:
    look = _steps(180)
    if len(values) < look:
        return math.nan
    flags: list[bool] = []
    for index in range(len(values)):
        if index < look - 1:
            flags.append(False)
            continue
        block = _finite(values[index - look + 1 : index + 1])
        current = values[index]
        if len(block) < MIN_OBS_SMOOTH or current != current:
            flags.append(False)
            continue
        flags.append(current > (sum(block) / len(block)))
    if not flags[-1]:
        return math.nan
    count = 0
    for flag in reversed(flags):
        if not flag:
            break
        count += 1
    return count * STEP_MINUTES


def reference_glucose(series: np.ndarray) -> dict[str, float]:
    """One window, oldest sample first, cutoff at the last sample."""
    values = [float(item) for item in np.asarray(series, dtype=np.float64)]
    out: dict[str, float] = {}
    for minutes in CHANGE_MINUTES:
        change = _change(values, _steps(minutes))
        out[f"a_change_{minutes}m"] = change
        out[f"a_roc_{minutes}m"] = (
            change / float(minutes) if change == change else math.nan
        )
    slopes = {}
    intercepts = {}
    for minutes in OLS_MINUTES:
        slope, intercept = _ols(values, _steps(minutes))
        slopes[minutes] = slope
        intercepts[minutes] = intercept
        out[f"a_ols_{minutes}m"] = slope
    out["a_slope_diff_30_120"] = _sub(slopes[30], slopes[120])
    signs = []
    finite = True
    for key in ("a_roc_5m", "a_roc_15m", "a_roc_30m"):
        value = out[key]
        if value != value:
            finite = False
            break
        signs.append(0.0 if value == 0.0 else (1.0 if value > 0.0 else -1.0))
    if not finite:
        out["a_momentum_consistency"] = math.nan
    elif any(item == 0.0 for item in signs):
        out["a_momentum_consistency"] = 0.0
    else:
        out["a_momentum_consistency"] = 1.0 if len(set(signs)) == 1 else 0.0
    rising, falling, persist = _fractions(values[-_steps(60) - 1 :])
    out["a_fraction_rising_60m"] = rising
    out["a_fraction_falling_60m"] = falling
    out["a_directional_persistence_60m"] = persist
    out["a_trend_duration_min"] = _run(values, None)
    smas = {
        minutes: _sma(values, _steps(minutes)) for minutes in SMOOTH_MINUTES
    }
    emas = {
        minutes: _ema(values, max(_steps(minutes), 1))
        for minutes in SMOOTH_MINUTES
    }
    ewas = {minutes: _ewa(values, float(minutes)) for minutes in SMOOTH_MINUTES}
    for minutes in SMOOTH_MINUTES:
        out[f"b_sma_{minutes}m"] = smas[minutes]
        out[f"b_ema_{minutes}m"] = emas[minutes]
        out[f"b_ewa_{minutes}m"] = ewas[minutes]
    now = values[-1]
    out["b_minus_sma_60m"] = _sub(now, smas[60])
    out["b_minus_ewa_60m"] = _sub(now, ewas[60])
    out["b_minus_sma_180m"] = _sub(now, smas[180])
    out["b_fast_slow_sma_15_60"] = _sub(smas[15], smas[60])
    out["b_fast_slow_ewa_30_120"] = _sub(ewas[30], ewas[120])
    prev_sma = _sma(values[: -_steps(15)], _steps(60))
    out["b_sma_slope_60m"] = _div(_sub(smas[60], prev_sma), 15.0)
    gap = _sub(now, smas[60])
    fast_gap = _sub(smas[15], smas[60])
    if gap != gap or fast_gap != fast_gap:
        out["b_divergence_sma_60"] = math.nan
    else:
        left = 0.0 if gap == 0.0 else (1.0 if gap > 0.0 else -1.0)
        right = 0.0 if fast_gap == 0.0 else (1.0 if fast_gap > 0.0 else -1.0)
        out["b_divergence_sma_60"] = 1.0 if left != right else 0.0
    macd, signal, hist, hist_prev, macd_lag = _macd(values)
    out["c_macd"] = macd
    out["c_macd_signal"] = signal
    out["c_macd_hist"] = hist
    out["c_macd_hist_change"] = _sub(hist, hist_prev)
    glucose_change = out["a_change_30m"]
    macd_change = _sub(macd, macd_lag)
    if macd_change != macd_change or glucose_change != glucose_change:
        out["c_macd_divergence"] = math.nan
    else:
        left = 0.0 if macd_change == 0.0 else (1.0 if macd_change > 0 else -1.0)
        right = (
            0.0
            if glucose_change == 0.0
            else (1.0 if glucose_change > 0 else -1.0)
        )
        out["c_macd_divergence"] = 1.0 if left != right else 0.0
    stds = {minutes: _std(values, _steps(minutes)) for minutes in VOL_MINUTES}
    for minutes in VOL_MINUTES:
        out[f"d_std_{minutes}m"] = stds[minutes]
    out["d_mad_60m"] = _mad(values, _steps(60))
    out["d_iqr_60m"] = _iqr(values, _steps(60))
    block = _finite(values[-_steps(60) :])
    out["d_range_60m"] = (
        max(block) - min(block) if len(block) >= MIN_OBS_SMOOTH else math.nan
    )
    out["d_ewa_vol_60m"] = _ewa_vol(values, 60.0)
    out["d_vol_ratio_30_180"] = _div(
        _ewa_vol(values, 30.0), _ewa_vol(values, 180.0)
    )
    out["d_zscore_60m"] = _div(_sub(now, smas[60]), stds[60])
    out["d_zscore_180m"] = _div(_sub(now, smas[180]), stds[180])
    out["d_range_pos_60m"] = _range_pos(values, _steps(60))
    out["d_boll_dist_60m"] = _div(_sub(now, smas[60]), BOLLINGER_K * stds[60])
    width_now = _div(2.0 * BOLLINGER_K * stds[60], smas[60])
    prev_std = _std(values[: -_steps(30)], _steps(60))
    prev_mid = _sma(values[: -_steps(30)], _steps(60))
    out["d_boll_width_60m"] = width_now
    out["d_boll_expansion_60m"] = _div(
        width_now, _div(2.0 * BOLLINGER_K * prev_std, prev_mid)
    )
    out["e_d1"] = _change(values, 1)
    if len(values) >= 3 and all(item == item for item in values[-3:]):
        out["e_d2"] = values[-1] - 2.0 * values[-2] + values[-3]
    else:
        out["e_d2"] = math.nan
    slope15, _ = _ols(values, _steps(15))
    slope15_prev, _ = _ols(values[: -_steps(15)], _steps(15))
    out["e_smoothed_slope_change"] = _sub(slope15, slope15_prev)
    sma15 = smas[15]
    sma15_a = _sma(values[: -_steps(15)], _steps(15))
    sma15_b = _sma(values[: -_steps(30)], _steps(15))
    out["e_curvature"] = _sub(_sub(sma15, sma15_a), _sub(sma15_a, sma15_b))
    gap = _steps(30)
    if len(values) > 2 * gap and all(
        values[-1] == values[-1]
        and values[-1 - gap] == values[-1 - gap]
        and values[-1 - 2 * gap] == values[-1 - 2 * gap]
        for _ in (0,)
    ):
        long_second = values[-1] - 2.0 * values[-1 - gap] + values[-1 - 2 * gap]
    else:
        long_second = math.nan
    out["e_accel_diff"] = _sub(out["e_d2"], long_second)
    out["e_slope_sign_persistence"] = persist
    prev = values[: -_steps(30)]
    if len(prev) >= _steps(60) + 1:
        _r, _f, prev_persist = _fractions(prev[-_steps(60) - 1 :])
    else:
        prev_persist = math.nan
    out["e_consistency_change"] = _sub(persist, prev_persist)
    age_max, dist_max = _extremum(values, _steps(120), True)
    age_min, dist_min = _extremum(values, _steps(120), False)
    out["e_min_since_trail_max"] = age_max
    out["e_min_since_trail_min"] = age_min
    out["e_dist_trail_max"] = dist_max
    out["e_dist_trail_min"] = dist_min
    out["e_rise_duration_min"] = _run(values, 1.0)
    out["e_decline_duration_min"] = _run(values, -1.0)
    out["e_elevation_duration_min"] = _elevation(values)
    slope60, intercept60 = _ols(values, _steps(60))
    width = min(_steps(60), len(values))
    fitted = intercept60 + slope60 * STEP_MINUTES * (width - 1)
    out["e_trend_deviation_60m"] = _sub(now, fitted)
    out["f_rsi_14"] = _rsi(values)
    wt1, wt2 = _wavetrend(values)
    out["f_wt1"] = wt1
    out["f_wt2"] = wt2
    out["f_stoch_60m"] = out["d_range_pos_60m"]
    out["g_acf_lag1"] = _acf(values, ACF_LAGS[0])
    out["g_acf_lag12"] = _acf(values, ACF_LAGS[1])
    out["g_regularity"] = _regularity(values)
    haar_1, haar_2 = _haar(values)
    out["g_haar_detail_1"] = haar_1
    out["g_haar_detail_2"] = haar_2
    out["g_diff_entropy"] = _entropy(values)
    missing = [name for name in glucose_names() if name not in out]
    if missing:
        raise RuntimeError(f"Reference features missing {missing}")
    return out
