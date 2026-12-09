"""Causal physiological features for the development screen.

Personal baselines are fit on the rows passed in. Those rows must not
include the holdout. Missing logs stay missing.
"""

from __future__ import annotations

import math

import numpy as np

from ml_research.phase19.causality import (
    assert_baseline_fit_excludes_holdout,
    assert_causal_transform,
)
from ml_research.phase19.parameters import (
    DENOM_EPS,
    MIN_OBS_HOUR,
    STEP_MINUTES,
)
from ml_research.phase19.sleep_fix import category_is_asleep, dedupe_intervals

assert_causal_transform()

CONTEXT_NAMES: tuple[str, ...] = (
    "circ_harmonic2_sin",
    "circ_harmonic2_cos",
    "circ_tod_deviation",
    "circ_tod_variability",
    "circ_prev_day_glucose",
    "circ_is_weekend",
    "ex_kcal_6h",
    "ex_kcal_12h",
    "ex_kcal_24h",
    "ex_steps_6h",
    "ex_steps_12h",
    "ex_steps_24h",
    "ex_duration_24h_min",
    "ex_rel_kcal_24h",
    "ex_roc30_x_kcal_2h",
    "hr_mean_60m",
    "hr_delta_30m",
    "hr_dev_baseline",
    "hrv_dev_baseline",
    "hr_age_min",
    "hr_coverage_6h",
    "hr_recovery_delta",
    "sl_mins_24h",
    "sl_last_completed_min",
    "sl_regularity_7d",
    "sl_dev_baseline",
    "sl_core_min_24h",
    "sl_deep_min_24h",
    "sl_rem_min_24h",
    "meal_elevation_min",
)

CIRCADIAN_NAMES = CONTEXT_NAMES[:6]
WEARABLE_SLEEP_NAMES = CONTEXT_NAMES[6:]


def _blank(n: int) -> np.ndarray:
    return np.full(n, np.nan, dtype=np.float64)


def _require_sorted(cutoffs: np.ndarray) -> np.ndarray:
    values = np.asarray(cutoffs, dtype=np.int64)
    if values.ndim != 1:
        raise ValueError("Cutoffs must be one chronological vector.")
    if values.size > 1 and np.any(values[1:] < values[:-1]):
        raise ValueError("Cutoffs must be sorted before a causal sweep.")
    return values


def fit_hour_baseline(
    hour: np.ndarray,
    values: np.ndarray,
    fit_rows: np.ndarray,
    holdout_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std of ``values`` by local hour, on the fit rows only."""
    assert_baseline_fit_excludes_holdout(fit_rows, holdout_rows)
    hour_i = np.asarray(hour, dtype=np.int64)
    series = np.asarray(values, dtype=np.float64)
    fit = np.zeros(series.shape[0], dtype=bool)
    chosen = np.asarray(fit_rows, dtype=np.int64)
    fit[chosen] = True
    means = _blank(24)
    stds = _blank(24)
    for bin_id in range(24):
        mask = fit & (hour_i == bin_id) & np.isfinite(series)
        if int(np.sum(mask)) < MIN_OBS_HOUR:
            continue
        block = series[mask]
        means[bin_id] = float(np.mean(block))
        stds[bin_id] = float(np.std(block, ddof=1))
    return means, stds


def fit_scalar_baseline(
    values: np.ndarray,
    fit_rows: np.ndarray,
    holdout_rows: np.ndarray,
) -> float:
    """One development mean. The holdout is not a fit row."""
    assert_baseline_fit_excludes_holdout(fit_rows, holdout_rows)
    series = np.asarray(values, dtype=np.float64)
    chosen = np.asarray(fit_rows, dtype=np.int64)
    block = series[chosen]
    block = block[np.isfinite(block)]
    if block.size < MIN_OBS_HOUR:
        return float("nan")
    return float(np.mean(block))


def fit_scalar_median(
    values: np.ndarray,
    fit_rows: np.ndarray,
    holdout_rows: np.ndarray,
) -> float:
    assert_baseline_fit_excludes_holdout(fit_rows, holdout_rows)
    series = np.asarray(values, dtype=np.float64)
    block = series[np.asarray(fit_rows, dtype=np.int64)]
    block = block[np.isfinite(block)]
    if block.size < MIN_OBS_HOUR:
        return float("nan")
    return float(np.median(block))


def circadian_features(
    local_hour: np.ndarray,
    day_of_week: np.ndarray,
    glucose_now: np.ndarray,
    glucose_prev_day: np.ndarray,
    hour_mean: np.ndarray,
    hour_std: np.ndarray,
) -> dict[str, np.ndarray]:
    """Clock harmonics and a frozen time-of-day baseline."""
    hour = np.asarray(local_hour, dtype=np.float64)
    dow = np.asarray(day_of_week, dtype=np.int64)
    known_hour = np.isfinite(hour)
    angle = np.full(hour.shape[0], np.nan, dtype=np.float64)
    angle[known_hour] = 4.0 * math.pi * hour[known_hour] / 24.0
    bins = np.zeros(hour.shape[0], dtype=np.int64)
    bins[known_hour] = np.clip(
        np.floor(hour[known_hour]).astype(np.int64), 0, 23
    )
    means = np.asarray(hour_mean, dtype=np.float64)[bins]
    stds = np.asarray(hour_std, dtype=np.float64)[bins]
    means = np.where(known_hour, means, np.nan)
    stds = np.where(known_hour, stds, np.nan)
    now = np.asarray(glucose_now, dtype=np.float64)
    deviation = _blank(now.shape[0])
    ok = np.isfinite(now) & np.isfinite(means)
    deviation[ok] = now[ok] - means[ok]
    weekend = np.zeros(now.shape[0], dtype=np.float64)
    known_day = (dow >= 0) & (dow <= 6)
    weekend[known_day] = (dow[known_day] >= 5).astype(np.float64)
    return {
        "circ_harmonic2_sin": np.sin(angle),
        "circ_harmonic2_cos": np.cos(angle),
        "circ_tod_deviation": deviation,
        "circ_tod_variability": stds,
        "circ_prev_day_glucose": np.asarray(glucose_prev_day, dtype=np.float64),
        "circ_is_weekend": weekend,
    }


def _asleep_mask(categories: list[str], stage: str | None) -> np.ndarray:
    keep = np.zeros(len(categories), dtype=bool)
    for index, label in enumerate(categories):
        if not category_is_asleep(label):
            continue
        if stage is None or stage in str(label):
            keep[index] = True
    return keep


def interval_minutes(
    starts: list[int],
    ends: list[int],
    avails: list[int],
    categories: list[str],
    cutoffs: np.ndarray,
    window_sec: int,
    *,
    stage: str | None = None,
    require_complete: bool = True,
) -> np.ndarray:
    """Asleep overlap minutes. Numeric quantities are not read."""
    times = _require_sorted(cutoffs)
    out = _blank(times.shape[0])
    if not starts:
        return out
    starts, ends, avails, categories = dedupe_intervals(
        starts, ends, avails, categories
    )
    order = np.argsort(np.asarray(starts), kind="mergesort")
    total = np.zeros(times.shape[0], dtype=np.float64)
    seen = np.zeros(times.shape[0], dtype=bool)
    keep = _asleep_mask(categories, stage)
    for index in order:
        if not keep[index]:
            continue
        start = int(starts[index])
        end = int(ends[index])
        avail = int(avails[index])
        if end < start:
            end = start
        visible_from = (
            max(end, avail) if require_complete else max(start, avail)
        )
        if start >= end:
            continue
        lo = int(np.searchsorted(times, visible_from, side="left"))
        hi = int(np.searchsorted(times, end + int(window_sec), side="left"))
        if lo >= hi:
            continue
        left = np.maximum(start, times[lo:hi] - int(window_sec))
        if require_complete:
            overlap = np.maximum(0.0, float(end) - left)
        else:
            overlap = np.maximum(
                0.0, np.minimum(float(end), times[lo:hi]) - left
            )
        minutes = overlap / 60.0
        hit = minutes > 0.0
        total[lo:hi][hit] += minutes[hit]
        seen[lo:hi] |= hit
    out[seen] = total[seen]
    return out


def prorated_totals_multi(
    starts: list[int],
    ends: list[int],
    avails: list[int],
    values: list[float],
    cutoffs: np.ndarray,
    windows_sec: list[int],
    *,
    require_complete: bool = True,
) -> list[np.ndarray]:
    """One causal sweep for several lookback windows. NaN values stay out."""
    times = _require_sorted(cutoffs)
    width = times.shape[0]
    if not windows_sec:
        return []
    totals = [np.zeros(width, dtype=np.float64) for _ in windows_sec]
    seen = [np.zeros(width, dtype=bool) for _ in windows_sec]
    windows = [int(item) for item in windows_sec]
    if starts:
        order = np.argsort(np.asarray(starts, dtype=np.int64), kind="mergesort")
        for index in order:
            value = float(values[index])
            if not math.isfinite(value):
                continue
            start = int(starts[index])
            end = int(ends[index]) if int(ends[index]) >= start else start
            avail = int(avails[index])
            if avail < 0:
                continue
            duration = max(end - start, 1)
            visible = max(end, avail) if require_complete else max(start, avail)
            for slot, window in enumerate(windows):
                lo = int(np.searchsorted(times, visible, side="left"))
                hi = int(np.searchsorted(times, end + window, side="left"))
                if lo >= hi:
                    continue
                left = np.maximum(start, times[lo:hi] - window)
                if require_complete:
                    overlap = np.maximum(0.0, float(end) - left)
                else:
                    overlap = np.maximum(
                        0.0, np.minimum(float(end), times[lo:hi]) - left
                    )
                share = value * (overlap / float(duration))
                hit = share > 0.0
                totals[slot][lo:hi][hit] += share[hit]
                seen[slot][lo:hi] |= hit
    outs: list[np.ndarray] = []
    for total, flag in zip(totals, seen):
        out = _blank(width)
        out[flag] = total[flag]
        outs.append(out)
    return outs


def prorated_totals(
    starts: list[int],
    ends: list[int],
    avails: list[int],
    values: list[float],
    cutoffs: np.ndarray,
    window_sec: int,
    *,
    require_complete: bool = True,
) -> np.ndarray:
    """Sum of numeric interval totals prorated by overlap. NaN stays out."""
    return prorated_totals_multi(
        starts,
        ends,
        avails,
        values,
        cutoffs,
        [int(window_sec)],
        require_complete=require_complete,
    )[0]


def last_completed_duration(
    starts: list[int],
    ends: list[int],
    avails: list[int],
    categories: list[str],
    cutoffs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Duration and hours since the last completed asleep interval."""
    times = _require_sorted(cutoffs)
    duration = _blank(times.shape[0])
    since = _blank(times.shape[0])
    records = []
    for start, end, avail, category in zip(starts, ends, avails, categories):
        if not category_is_asleep(category):
            continue
        start_i = int(start)
        end_i = int(end) if int(end) >= start_i else start_i
        avail_i = int(avail)
        if end_i <= start_i or avail_i < 0:
            continue
        records.append((max(end_i, avail_i), end_i, start_i))
    records.sort()
    cursor = 0
    last_end = None
    last_start = None
    for index, cutoff in enumerate(times):
        while cursor < len(records) and records[cursor][0] <= int(cutoff):
            _visible, end_i, start_i = records[cursor]
            if end_i <= int(cutoff) and start_i < int(cutoff):
                last_end = end_i
                last_start = start_i
            cursor += 1
        if last_end is None or last_start is None:
            continue
        duration[index] = (last_end - last_start) / 60.0
        since[index] = (int(cutoff) - last_end) / 3600.0
    return duration, since


def sleep_regularity(
    starts: list[int],
    ends: list[int],
    avails: list[int],
    categories: list[str],
    start_hour: list[float],
    cutoffs: np.ndarray,
    *,
    lookback_sec: int = 7 * 86400,
) -> np.ndarray:
    """Std of completed-episode start hours over the trailing week."""
    times = _require_sorted(cutoffs)
    out = _blank(times.shape[0])
    records = []
    for start, end, avail, category, hour in zip(
        starts, ends, avails, categories, start_hour
    ):
        if not category_is_asleep(category):
            continue
        start_i = int(start)
        end_i = int(end) if int(end) >= start_i else start_i
        avail_i = int(avail)
        if not math.isfinite(float(hour)) or avail_i < 0 or end_i <= start_i:
            continue
        records.append((max(end_i, avail_i), start_i, float(hour)))
    records.sort()
    cursor = 0
    active: list[tuple[int, float]] = []
    for index, cutoff in enumerate(times):
        cutoff_i = int(cutoff)
        while cursor < len(records) and records[cursor][0] <= cutoff_i:
            _visible, start_i, hour = records[cursor]
            if start_i < cutoff_i:
                active.append((start_i, hour))
            cursor += 1
        horizon = cutoff_i - int(lookback_sec)
        if active and active[0][0] < horizon:
            kept = [item for item in active if item[0] >= horizon]
            active = kept
        if len(active) < 3:
            continue
        hours = [item[1] for item in active]
        out[index] = float(np.std(hours, ddof=1))
    return out


class _Fenwick:
    """Prefix sums. Leaves are compressed event times."""

    def __init__(self, width: int) -> None:
        self.width = int(width)
        self.bit = np.zeros(self.width + 1, dtype=np.float64)

    def add(self, index: int, delta: float) -> None:
        cursor = int(index) + 1
        while cursor <= self.width:
            self.bit[cursor] += float(delta)
            cursor += cursor & -cursor

    def prefix(self, index: int) -> float:
        cursor = int(index)
        total = 0.0
        while cursor > 0:
            total += float(self.bit[cursor])
            cursor -= cursor & -cursor
        return total

    def range_sum(self, start: int, stop: int) -> float:
        if stop <= start:
            return 0.0
        return self.prefix(stop) - self.prefix(start)


class _LatestTree:
    """Latest finite sample on a half-open event-index range."""

    def __init__(self, width: int) -> None:
        size = 1
        while size < width:
            size *= 2
        self.size = size
        self.event = np.full(size * 2, -1, dtype=np.int64)
        self.value = np.full(size * 2, np.nan, dtype=np.float64)

    def write(self, index: int, event: int, value: float) -> None:
        cursor = self.size + int(index)
        self.event[cursor] = int(event)
        self.value[cursor] = float(value)
        cursor //= 2
        while cursor:
            left = cursor * 2
            right = left + 1
            if self.event[left] >= self.event[right]:
                self.event[cursor] = self.event[left]
                self.value[cursor] = self.value[left]
            else:
                self.event[cursor] = self.event[right]
                self.value[cursor] = self.value[right]
            cursor //= 2

    def query(self, start: int, stop: int) -> tuple[int, float]:
        if stop <= start:
            return -1, float("nan")
        left = self.size + int(start)
        right = self.size + int(stop) - 1
        best_event = -1
        best_value = float("nan")
        while left <= right:
            if left % 2 == 1:
                if self.event[left] >= best_event:
                    best_event = int(self.event[left])
                    best_value = float(self.value[left])
                left += 1
            if right % 2 == 0:
                if self.event[right] >= best_event:
                    best_event = int(self.event[right])
                    best_value = float(self.value[right])
                right -= 1
            left //= 2
            right //= 2
        return best_event, best_value


def point_window_stats(
    event_utc: np.ndarray,
    available_utc: np.ndarray,
    values: np.ndarray,
    cutoffs: np.ndarray,
    *,
    mean_sec: int,
    delta_sec: int,
    coverage_sec: int,
) -> dict[str, np.ndarray]:
    """Causal point-stream summaries. A late revision stays hidden."""
    times = _require_sorted(cutoffs)
    events = np.asarray(event_utc, dtype=np.int64)
    avail = np.asarray(available_utc, dtype=np.int64)
    series = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(series) & (avail >= 0)
    events = events[finite]
    avail = avail[finite]
    series = series[finite]
    mean = _blank(times.shape[0])
    delta = _blank(times.shape[0])
    age = _blank(times.shape[0])
    coverage = _blank(times.shape[0])
    latest = _blank(times.shape[0])
    if events.size == 0:
        return {
            "latest": latest,
            "mean": mean,
            "delta": delta,
            "age_min": age,
            "coverage": coverage,
        }
    unique_events = np.unique(events)
    buckets = np.searchsorted(unique_events, events)
    visible_at = np.maximum(events, avail)
    order = np.argsort(visible_at, kind="mergesort")
    sums = _Fenwick(unique_events.size)
    counts = _Fenwick(unique_events.size)
    tree = _LatestTree(unique_events.size)
    current = np.full(unique_events.size, np.nan, dtype=np.float64)
    cursor = 0
    expected = max(int(coverage_sec / (STEP_MINUTES * 60)), 1)
    for index, cutoff in enumerate(times):
        cutoff_i = int(cutoff)
        while (
            cursor < order.size and int(visible_at[order[cursor]]) <= cutoff_i
        ):
            point = int(order[cursor])
            cursor += 1
            if int(events[point]) > cutoff_i:
                continue
            bucket = int(buckets[point])
            previous = float(current[bucket])
            if math.isfinite(previous):
                sums.add(bucket, -previous)
                counts.add(bucket, -1.0)
            current[bucket] = float(series[point])
            sums.add(bucket, float(series[point]))
            counts.add(bucket, 1.0)
            tree.write(bucket, int(events[point]), float(series[point]))
        event_hi = int(np.searchsorted(unique_events, cutoff_i, side="right"))
        if event_hi <= 0:
            continue
        last_event, last_value = tree.query(0, event_hi)
        if last_event < 0 or not math.isfinite(last_value):
            continue
        latest[index] = last_value
        age[index] = (cutoff_i - last_event) / 60.0
        mean_lo = int(
            np.searchsorted(
                unique_events, cutoff_i - int(mean_sec), side="right"
            )
        )
        count_mean = counts.range_sum(mean_lo, event_hi)
        if count_mean > 0.0:
            mean[index] = sums.range_sum(mean_lo, event_hi) / count_mean
        delta_hi = int(
            np.searchsorted(
                unique_events, cutoff_i - int(delta_sec), side="right"
            )
        )
        _prior_event, prior_value = tree.query(0, delta_hi)
        if math.isfinite(prior_value):
            delta[index] = last_value - prior_value
        cover_lo = int(
            np.searchsorted(
                unique_events, cutoff_i - int(coverage_sec), side="right"
            )
        )
        coverage[index] = counts.range_sum(cover_lo, event_hi) / float(expected)
    return {
        "latest": latest,
        "mean": mean,
        "delta": delta,
        "age_min": age,
        "coverage": coverage,
    }


def heart_rate_recovery(
    hr_events: np.ndarray,
    hr_available: np.ndarray,
    hr_values: np.ndarray,
    workout_starts: list[int],
    workout_ends: list[int],
    workout_available: list[int],
    cutoffs: np.ndarray,
) -> np.ndarray:
    """Current heart rate minus the rate at the last completed workout.

    A workout that has not ended, or a rate that was not yet available,
    does not contribute.
    """
    times = _require_sorted(cutoffs)
    out = _blank(times.shape[0])
    events = np.asarray(hr_events, dtype=np.int64)
    avail = np.asarray(hr_available, dtype=np.int64)
    series = np.asarray(hr_values, dtype=np.float64)
    order = np.argsort(events, kind="mergesort")
    events = events[order]
    avail = avail[order]
    series = series[order]
    workouts = []
    for start, end, available in zip(
        workout_starts, workout_ends, workout_available
    ):
        start_i = int(start)
        end_i = int(end) if int(end) >= start_i else start_i
        avail_i = int(available)
        if avail_i < 0 or end_i <= start_i:
            continue
        workouts.append((max(end_i, avail_i), end_i))
    workouts.sort()
    cursor = 0
    last_end = None
    for index, cutoff in enumerate(times):
        cutoff_i = int(cutoff)
        while cursor < len(workouts) and workouts[cursor][0] <= cutoff_i:
            _visible, end_i = workouts[cursor]
            if end_i <= cutoff_i:
                last_end = end_i
            cursor += 1
        if last_end is None:
            continue
        now_at = int(np.searchsorted(events, cutoff_i, side="right")) - 1
        then_at = int(np.searchsorted(events, int(last_end), side="right")) - 1
        if now_at < 0 or then_at < 0:
            continue
        if int(avail[now_at]) > cutoff_i or int(avail[then_at]) > cutoff_i:
            continue
        if not math.isfinite(float(series[now_at])) or not math.isfinite(
            float(series[then_at])
        ):
            continue
        out[index] = float(series[now_at] - series[then_at])
    return out


def meal_elevation_minutes(
    window: np.ndarray,
    minutes_since_carb: np.ndarray,
    *,
    rise_mgdl: float = 15.0,
) -> np.ndarray:
    """Minutes of an ongoing post-meal rise. No meal stays missing."""
    values = np.asarray(window, dtype=np.float64)
    elapsed = np.asarray(minutes_since_carb, dtype=np.float64)
    out = _blank(values.shape[0])
    if values.shape[1] < 2:
        return out
    steps = np.zeros(elapsed.shape[0], dtype=np.int64)
    finite_elapsed = np.isfinite(elapsed)
    steps[finite_elapsed] = np.rint(
        elapsed[finite_elapsed] / STEP_MINUTES
    ).astype(np.int64)
    valid = finite_elapsed & (steps >= 1) & (steps < values.shape[1])
    rows = np.flatnonzero(valid)
    if rows.size == 0:
        return out
    now = values[rows, -1]
    pre = values[rows, -1 - steps[rows]]
    known = np.isfinite(now) & np.isfinite(pre)
    elevated = known & (now >= pre + rise_mgdl)
    ended = known & ~elevated
    out[rows[elevated]] = elapsed[rows[elevated]]
    out[rows[ended]] = 0.0
    return out


def apply_deviation(values: np.ndarray, baseline: float) -> np.ndarray:
    out = _blank(values.shape[0])
    series = np.asarray(values, dtype=np.float64)
    if not math.isfinite(baseline):
        return out
    ok = np.isfinite(series)
    out[ok] = series[ok] - float(baseline)
    return out


def apply_ratio(values: np.ndarray, baseline: float) -> np.ndarray:
    out = _blank(values.shape[0])
    series = np.asarray(values, dtype=np.float64)
    if not math.isfinite(baseline) or abs(baseline) < DENOM_EPS:
        return out
    ok = np.isfinite(series)
    out[ok] = series[ok] / float(baseline)
    return out
