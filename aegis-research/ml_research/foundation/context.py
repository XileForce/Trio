"""Causal 5-minute sequence and covariate builder for Chronos-3 Mini.

Every covariate mode below is passed into the model dict. A mode is not
declared implemented unless its columns are written into ``past_covariates``
or ``future_covariates``. Known-future columns are calendar features only,
and only when the future local zone is verified. Physiological series stay
in the past.
"""

from __future__ import annotations

import bisect
import math
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np

from ml_research.availability import resolve_point_in_time_cgm
from ml_research.config import Phase1Config

ALLOWED_FUTURE_COVARIATES: frozenset[str] = frozenset(
    {"tod_sin", "tod_cos", "dow_sin", "dow_cos"}
)
FORBIDDEN_FUTURE_COVARIATES: frozenset[str] = frozenset(
    {
        "future_glucose",
        "future_insulin",
        "future_hr",
        "future_workouts",
        "future_meals",
        "future_sleep",
        "future_activity",
        "hr",
        "steps",
        "active_kcal",
        "sleep_min",
        "workout_kcal",
        "workout_elapsed_min",
        "mins_since_workout_end",
        "iob_u_latest",
        "cgm_observed",
    }
)

_CALENDAR = ("tod_sin", "tod_cos", "dow_sin", "dow_cos")
_ACTIVITY = ("steps", "active_kcal")
_WORKOUT = ("workout_kcal", "workout_elapsed_min", "mins_since_workout_end")
_COMBINED = (
    *_CALENDAR,
    "cgm_observed",
    "hr",
    *_ACTIVITY,
    "sleep_min",
    *_WORKOUT,
)

# Columns actually written for each mode. Tests and reports use this map.
MODE_PASSED_COVARIATES: dict[str, tuple[str, ...]] = {
    "cgm_only": (),
    "circadian": _CALENDAR,
    "heart_rate": ("hr",),
    "activity_steps": _ACTIVITY,
    "sleep": ("sleep_min",),
    "workout": _WORKOUT,
    "wearables": _COMBINED,
    "full_context": _COMBINED,
    "insulin_context": (*_COMBINED, "iob_u_latest"),
}

CONTEXT_EXPERIMENT_MODES: tuple[str, ...] = (
    "cgm_only",
    "circadian",
    "heart_rate",
    "activity_steps",
    "sleep",
    "workout",
    "wearables",
)

# Bumped when window construction changes. Chunk files and the Chronos
# cache key both include it, so a sliding-window bug cannot be reloaded.
CONTEXT_PREPROCESSING_VERSION = "phase15_exact_v2"
# Right-edge rebuilds stay exact and cheap. Anything older is a full rebuild.
_MAX_INCREMENT_BINS = 8
_HR_TYPE = "HKQuantityTypeIdentifierHeartRate"
_KCAL_TYPE = "HKQuantityTypeIdentifierActiveEnergyBurned"
_STEPS_TYPE = "HKQuantityTypeIdentifierStepCount"
_SLEEP_TYPE = "HKCategoryTypeIdentifierSleepAnalysis"


def groups_passed_for_mode(covariate_mode: str) -> tuple[str, ...]:
    """Covariate names written into the model for ``covariate_mode``."""
    try:
        return MODE_PASSED_COVARIATES[covariate_mode]
    except KeyError as exc:
        raise ValueError(f"Unknown covariate mode: {covariate_mode}") from exc


def _finite(value: Any) -> bool:
    try:
        return not math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def _bin_points_exclusive(
    events: list[int],
    avails: list[int],
    vals: list[float],
    grid_t: np.ndarray,
    cutoff_t: int,
    tol_sec: int = 150,
    priorities: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Place each visible point in the one bin ``(t-300, t]`` that contains it.

    ``tol_sec`` is retained for callers. Points sit in exactly one bin, so a
    sample cannot be copied onto its neighbors. A filled bin keeps the better
    source priority, then the later event. Empty bins stay NaN.
    """
    del tol_sec
    out = np.full(len(grid_t), np.nan, dtype=np.float32)
    mask = np.zeros(len(grid_t), dtype=np.float32)
    if not events or len(grid_t) == 0:
        return out, mask
    chosen_pri = np.full(len(grid_t), 10**9, dtype=np.int64)
    chosen_t = np.full(len(grid_t), -1, dtype=np.int64)
    left_edge = int(grid_t[0]) - 300
    lo = bisect.bisect_right(events, left_edge)
    hi = bisect.bisect_right(events, min(cutoff_t, int(grid_t[-1])))
    for j in range(lo, hi):
        av = int(avails[j])
        if av < 0 or av > cutoff_t:
            continue
        ev = int(events[j])
        if ev > cutoff_t or ev > int(grid_t[-1]) or ev <= left_edge:
            continue
        pos = int(np.searchsorted(grid_t, ev, side="left"))
        if pos >= len(grid_t) or ev <= int(grid_t[pos]) - 300:
            continue
        pri = int(priorities[j]) if priorities is not None else 0
        better = (not mask[pos]) or pri < int(chosen_pri[pos]) or (
            pri == int(chosen_pri[pos]) and ev >= int(chosen_t[pos])
        )
        if better:
            out[pos] = float(vals[j])
            mask[pos] = 1.0
            chosen_pri[pos] = pri
            chosen_t[pos] = ev
    return out, mask


def _prorate_interval_totals(
    starts: list[int],
    ends: list[int],
    avails: list[int],
    vals: list[float],
    grid_t: np.ndarray,
    cutoff_t: int,
    require_complete: bool,
    max_lookback_sec: int | None = None,
) -> np.ndarray:
    """Put each interval's total into bins in proportion to overlap.

    Overlap with a bin is counted once. The sum of bin contributions is
    at most the original total. Incomplete intervals are omitted when
    ``require_complete`` is set. Uncovered bins stay NaN.

    ``starts`` must be sorted. ``max_lookback_sec`` is the longest
    interval duration, so the scan stays inside the grid instead of
    the whole history. The assigned shares are unchanged.
    """
    out = np.full(len(grid_t), np.nan, dtype=np.float32)
    if not starts or len(grid_t) == 0:
        return out
    acc = np.zeros(len(grid_t), dtype=np.float64)
    seen = np.zeros(len(grid_t), dtype=bool)
    left_edge = int(grid_t[0]) - 300
    lookback = 0 if max_lookback_sec is None else int(max_lookback_sec)
    lo = bisect.bisect_left(starts, left_edge - lookback)
    hi = bisect.bisect_right(starts, min(cutoff_t, int(grid_t[-1])))
    for start, end, avail, val in zip(
        starts[lo:hi], ends[lo:hi], avails[lo:hi], vals[lo:hi]
    ):
        if int(avail) < 0 or int(avail) > cutoff_t:
            continue
        s = int(start)
        e = int(end) if int(end) >= s else s
        if require_complete and e > cutoff_t:
            continue
        visible_end = e if e <= cutoff_t else cutoff_t
        if visible_end <= s:
            continue
        dur = max(e - s, 1)
        left = int(np.searchsorted(grid_t, s, side="right"))
        right = int(np.searchsorted(grid_t, visible_end, side="left"))
        for i in range(max(0, left), min(len(grid_t), right + 1)):
            right_edge = int(grid_t[i])
            left_edge = right_edge - 300
            overlap = min(visible_end, right_edge) - max(s, left_edge)
            if overlap > 0:
                acc[i] += float(val) * (overlap / dur)
                seen[i] = True
    out[seen] = acc[seen].astype(np.float32)
    return out


def _local_parts(epoch_sec: int, offset_min: int) -> tuple[float, int]:
    tz = timezone(timedelta(minutes=int(offset_min)))
    dt = datetime.fromtimestamp(int(epoch_sec), tz=tz)
    hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
    return float(hour), int(dt.weekday())


def _encode_clock(hour: float, dow: int) -> dict[str, float]:
    return {
        "tod_sin": float(math.sin(2.0 * math.pi * hour / 24.0)),
        "tod_cos": float(math.cos(2.0 * math.pi * hour / 24.0)),
        "dow_sin": float(math.sin(2.0 * math.pi * dow / 7.0)),
        "dow_cos": float(math.cos(2.0 * math.pi * dow / 7.0)),
    }


def _visible_offsets(
    cgm_tbl: dict[str, list[Any]], cutoff_t: int
) -> tuple[list[int], list[int]]:
    events = cgm_tbl.get("event_utc", [])
    avails = cgm_tbl.get("available_utc", [])
    offsets = cgm_tbl.get("utc_offset_min", [])
    times: list[int] = []
    offs: list[int] = []
    if not offsets:
        return times, offs
    for ev, av, off in zip(events, avails, offsets):
        if int(av) < 0 or int(av) > cutoff_t or int(ev) > cutoff_t:
            continue
        if not _finite(off):
            continue
        times.append(int(ev))
        offs.append(int(off))
    order = sorted(range(len(times)), key=lambda i: times[i])
    return [times[i] for i in order], [offs[i] for i in order]


def _offset_at(
    times: list[int],
    offsets: list[int],
    query_t: int,
    hi: int | None = None,
) -> float:
    if not times:
        return float("nan")
    end = len(times) if hi is None else hi
    pos = bisect.bisect_right(times, query_t, 0, end) - 1
    if pos < 0:
        return float("nan")
    return float(offsets[pos])


def _offset_rows(
    events: list[Any], avails: list[Any], offsets: list[Any]
) -> tuple[list[int], list[int], list[int]]:
    """Visible offset rows sorted by event, then available time.

    Numeric columns use one stable sort. A non-numeric offset falls
    back to the same row filter so a bad cell cannot change the order.
    """
    n = min(len(events), len(offsets))
    if n == 0:
        return [], [], []
    try:
        off_arr = np.asarray(offsets[:n], dtype=np.float64)
        ev_arr = np.asarray(events[:n], dtype=np.int64)
        if len(avails) >= n:
            av_arr = np.asarray(avails[:n], dtype=np.int64)
        else:
            av_arr = ev_arr.copy()
            if avails:
                av_arr[: len(avails)] = np.asarray(avails, dtype=np.int64)
        if off_arr.shape != ev_arr.shape or av_arr.shape != ev_arr.shape:
            raise ValueError("offset columns differ in length")
    except (TypeError, ValueError):
        return _offset_rows_python(events, avails, offsets)
    mask = np.isfinite(off_arr) & (av_arr >= 0)
    ev_arr = ev_arr[mask]
    av_arr = av_arr[mask]
    off_arr = off_arr[mask].astype(np.int64, copy=False)
    if ev_arr.size > 1:
        order = np.argsort(av_arr, kind="mergesort")
        order = order[np.argsort(ev_arr[order], kind="mergesort")]
        ev_arr = ev_arr[order]
        av_arr = av_arr[order]
        off_arr = off_arr[order]
    return ev_arr.tolist(), av_arr.tolist(), off_arr.tolist()


def _offset_rows_python(
    events: list[Any], avails: list[Any], offsets: list[Any]
) -> tuple[list[int], list[int], list[int]]:
    evs: list[int] = []
    avs: list[int] = []
    offs: list[int] = []
    for i, off in enumerate(offsets):
        if i >= len(events) or not _finite(off):
            continue
        ev = int(events[i])
        av = int(avails[i]) if i < len(avails) else ev
        if av < 0:
            continue
        evs.append(ev)
        avs.append(av)
        offs.append(int(off))
    order = sorted(range(len(evs)), key=lambda i: (evs[i], avs[i]))
    return (
        [evs[i] for i in order],
        [avs[i] for i in order],
        [offs[i] for i in order],
    )


class _CgmOffsetIndex:
    """Sorted CGM offsets, built once and queried per cutoff.

    A row is visible at ``cutoff`` when both its event and its available
    time are at or before that cutoff. Zone verification is decided once,
    at the first visible mismatch, instead of rescanning history.
    """

    def __init__(
        self, table: dict[str, list[Any]], iana_zone: str | None
    ) -> None:
        events_in = table.get("event_utc", [])
        avails_in = table.get("available_utc", [])
        offsets_in = table.get("utc_offset_min", [])
        evs, avs, offs = _offset_rows(events_in, avails_in, offsets_in)
        self.events = evs
        self.avails = avs
        self.offsets = offs
        self._avail_le_event = all(
            av <= ev for av, ev in zip(self.avails, self.events)
        )
        # A constant or growing delay keeps availability sorted with events,
        # so the visible rows are a prefix. A shrinking delay is not.
        self._avail_is_prefix = self._avail_le_event or (
            bool(self.avails)
            and all(av >= ev for av, ev in zip(self.avails, self.events))
            and all(
                self.avails[i] <= self.avails[i + 1]
                for i in range(len(self.avails) - 1)
            )
        )
        self._zone: ZoneInfo | None = None
        self._mismatch_at: int | None = None
        if iana_zone and self.events:
            self._prepare_zone(iana_zone)

    def _prepare_zone(self, iana_zone: str) -> None:
        try:
            zone = ZoneInfo(iana_zone)
        except ZoneInfoNotFoundError:
            self._mismatch_at = self.events[0]
            return
        self._zone = zone
        for ev, av, off in zip(self.events, self.avails, self.offsets):
            visible_at = ev if av <= ev else av
            dt = datetime.fromtimestamp(ev, tz=zone)
            delta = dt.utcoffset()
            expected = (
                None if delta is None else int(delta.total_seconds() // 60)
            )
            if expected != int(off):
                self._mismatch_at = visible_at
                return

    def prefix_end(self, cutoff_t: int) -> int | None:
        """Exclusive end of the visible prefix, or None if it is not a prefix.

        Visibility is ``available <= cutoff`` and ``event <= cutoff``. When
        availability never moves backward along the event order, those rows
        are a prefix and a bisect matches a full scan.
        """
        if not self.events:
            return 0
        if self._avail_le_event:
            return bisect.bisect_right(self.events, cutoff_t)
        if self._avail_is_prefix:
            return bisect.bisect_right(self.avails, cutoff_t)
        return None

    def future_zone(self, cutoff_t: int) -> ZoneInfo | None:
        if self._zone is None or not self.events:
            return None
        if self._mismatch_at is not None and cutoff_t >= self._mismatch_at:
            return None
        end = self.prefix_end(cutoff_t)
        if end is None or end == 0:
            return None
        return self._zone


def _resolve_future_zone(
    times: list[int],
    offsets: list[int],
    iana_zone: str | None,
) -> tuple[str, ZoneInfo | None]:
    """Return a zone only when every verified offset matches it.

    A mismatch is treated as travel (or an unverified zone). Future
    calendar covariates are then left missing.
    """
    if not iana_zone or not times:
        return "uncertain_no_verified_zone", None
    try:
        zone = ZoneInfo(iana_zone)
    except ZoneInfoNotFoundError:
        return "uncertain_unknown_zone", None
    for ev, off in zip(times, offsets):
        dt = datetime.fromtimestamp(ev, tz=zone)
        delta = dt.utcoffset()
        if delta is None:
            return "uncertain_travel", None
        expected = int(delta.total_seconds() // 60)
        if expected != int(off):
            return "uncertain_travel", None
    return "verified", zone


def _calendar_arrays(
    times_utc: np.ndarray,
    offset_times: list[int],
    offset_values: list[int],
    future_zone: ZoneInfo | None,
    future: bool,
    offset_hi: int | None = None,
) -> dict[str, np.ndarray]:
    n = len(times_utc)
    cols = {k: np.full(n, np.nan, dtype=np.float32) for k in _CALENDAR}
    for i, raw_t in enumerate(times_utc):
        ts = int(raw_t)
        if future and future_zone is not None:
            dt = datetime.fromtimestamp(ts, tz=future_zone)
            hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
            parts = _encode_clock(hour, int(dt.weekday()))
        elif future:
            continue
        else:
            off = _offset_at(offset_times, offset_values, ts, offset_hi)
            if math.isnan(off):
                continue
            hour, dow = _local_parts(ts, int(off))
            parts = _encode_clock(hour, dow)
        for key, value in parts.items():
            cols[key][i] = np.float32(value)
    return cols


def _ordered_stream(
    starts: list[int],
    ends: list[int],
    avails: list[int],
    vals: list[float],
) -> tuple[list[int], list[int], list[int], list[float], int]:
    """Sort by start time and record the longest duration."""
    if any(starts[i] > starts[i + 1] for i in range(len(starts) - 1)):
        order = sorted(range(len(starts)), key=lambda i: starts[i])
        starts = [starts[i] for i in order]
        ends = [ends[i] for i in order]
        avails = [avails[i] for i in order]
        vals = [vals[i] for i in order]
    lookback = 0
    for start, end in zip(starts, ends):
        lookback = max(lookback, int(end) - int(start))
    return starts, ends, avails, vals, lookback


def _preindex_wearables(
    wear: dict[str, list[Any]],
) -> dict[str, tuple[list[int], list[int], list[int], list[float], int]]:
    """Split wearable streams once: start, end, available, value, lookback."""
    raw: dict[str, tuple[list[int], list[int], list[int], list[float]]] = {
        "hr": ([], [], [], []),
        "ae": ([], [], [], []),
        "st": ([], [], [], []),
        "sl": ([], [], [], []),
    }
    key_map = {
        _HR_TYPE: "hr",
        _KCAL_TYPE: "ae",
        _STEPS_TYPE: "st",
        _SLEEP_TYPE: "sl",
    }
    records = wear.get("record_type", [])
    starts = wear.get("start_utc", [])
    ends = wear.get("end_utc", starts)
    avails = wear.get("available_utc", [])
    values = wear.get("value", [])
    categories = wear.get("category")
    sleep_starts: list[int] = []
    sleep_categories: list[str] = []
    for index, (rt, s, e, a, v) in enumerate(
        zip(records, starts, ends, avails, values)
    ):
        key = key_map.get(rt)
        if key is None or int(a) < 0:
            continue
        start_i = int(s)
        end_i = int(e) if int(e) >= start_i else start_i
        raw[key][0].append(start_i)
        raw[key][1].append(end_i)
        raw[key][2].append(int(a))
        raw[key][3].append(float(v))
        if key == "sl" and categories is not None:
            sleep_starts.append(start_i)
            label = ""
            if index < len(categories) and categories[index] is not None:
                label = str(categories[index])
            sleep_categories.append(label)
    indexed: dict[str, Any] = {
        key: _ordered_stream(*stream) for key, stream in raw.items()
    }
    if categories is not None:
        from ml_research.phase19.sleep_fix import (
            order_categories_with_starts,
        )

        indexed["sl_category"] = order_categories_with_starts(
            sleep_starts, sleep_categories
        )
    return indexed


def _preindex_workouts(
    work: dict[str, list[Any]],
) -> tuple[list[int], list[int], list[int], list[float], int]:
    starts = [int(x) for x in work.get("start_utc", [])]
    ends_raw = work.get("end_utc", [])
    ends = [
        int(ends_raw[i]) if i < len(ends_raw) else starts[i]
        for i in range(len(starts))
    ]
    avails = [int(x) for x in work.get("available_utc", [])]
    kcals = [float(x) for x in work.get("total_kcal", [])]
    n = min(len(starts), len(ends), len(avails), len(kcals) or len(starts))
    if not kcals:
        kcals = [float("nan")] * len(starts)
        n = min(len(starts), len(ends), len(avails))
    return _ordered_stream(starts[:n], ends[:n], avails[:n], kcals[:n])


def _cgm_visible_series(
    tables: dict[str, dict[str, list[Any]]],
    cutoff_t: int,
    window_sec: int,
    config: Phase1Config | None,
) -> tuple[list[int], list[int], list[float], list[int] | None]:
    """Point-in-time CGM series, using the tabular dedup when raw rows exist."""
    del config
    raw = tables.get("cgm_raw")
    pit_ready = bool(
        raw
        and raw.get("event_utc")
        and raw.get("source_priority")
        and raw.get("source_name")
        and raw.get("local_hour")
        and raw.get("day_of_week")
        and raw.get("is_tz_shift")
        and raw.get("glucose_mgdl")
    )
    if raw and pit_ready:
        avails = raw.get("available_utc", [])
        ev, vals, _src, _lh, _dow, _tz = resolve_point_in_time_cgm(
            raw, avails, cutoff_t, window_sec=window_sec
        )
        return ev, ev, [float(v) for v in vals], None
    tbl = tables.get("cgm_raw") or tables["cgm"]
    events = [int(x) for x in tbl.get("event_utc", [])]
    avails = [int(x) for x in tbl.get("available_utc", [])]
    vals = [float(x) for x in tbl.get("glucose_mgdl", [])]
    prios = tbl.get("source_priority")
    priorities = [int(x) for x in prios] if prios else None
    return events, avails, vals, priorities


def _workout_state(
    starts: list[int],
    ends: list[int],
    avails: list[int],
    grid_t: np.ndarray,
    cutoff_t: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Elapsed minutes and minutes since the last completed workout.

    Later workouts overwrite earlier ones on a bin, matching a single
    forward scan. Completed and active states can both be present.
    """
    elapsed = np.full(len(grid_t), np.nan, dtype=np.float32)
    since = np.full(len(grid_t), np.nan, dtype=np.float32)
    if not starts or len(grid_t) == 0:
        return elapsed, since
    eligible: list[tuple[int, int]] = []
    for start, end, avail in zip(starts, ends, avails):
        if int(avail) < 0 or int(avail) > cutoff_t:
            continue
        eligible.append((int(start), int(end)))
    completed = sorted(end for _start, end in eligible)
    pointer = 0
    last_end = -1
    for i, raw_t in enumerate(grid_t):
        t = int(raw_t)
        if t > cutoff_t:
            continue
        while pointer < len(completed) and completed[pointer] <= t:
            last_end = completed[pointer]
            pointer += 1
        if last_end >= 0:
            since[i] = np.float32((t - last_end) / 60.0)
    grid_list = [int(t) for t in grid_t]
    for start, end in eligible:
        if start > cutoff_t or end <= start:
            continue
        lo = bisect.bisect_left(grid_list, start)
        hi = bisect.bisect_left(grid_list, end)
        for i in range(lo, hi):
            t = grid_list[i]
            if t <= cutoff_t:
                elapsed[i] = np.float32((t - start) / 60.0)
    return elapsed, since


def build_chronos_input_window(
    tables: dict[str, dict[str, list[Any]]],
    cutoff_t: int,
    context_len: int = 288,
    prediction_steps: int = 12,
    covariate_mode: str = "cgm_only",
    x_tabular_row: np.ndarray | None = None,
    tab_names_idx: dict[str, int] | None = None,
    future_covariates_override: dict[str, np.ndarray] | None = None,
    preindexed_wear: (
        dict[
            str, tuple[list[int], list[int], list[int], list[float], int]
        ]
        | None
    ) = None,
    preindexed_workouts: (
        tuple[list[int], list[int], list[int], list[float], int] | None
    ) = None,
    config: Phase1Config | None = None,
    iana_zone: str | None = None,
    offset_index: _CgmOffsetIndex | None = None,
) -> dict[str, Any]:
    """Build one strictly causal Chronos-3 input aligned to ``cutoff_t``."""
    passed = groups_passed_for_mode(covariate_mode)
    if future_covariates_override:
        bad = set(future_covariates_override.keys()) - ALLOWED_FUTURE_COVARIATES
        bad |= (
            set(future_covariates_override.keys()) & FORBIDDEN_FUTURE_COVARIATES
        )
        if bad:
            raise ValueError(
                f"Forbidden non-calendar future covariates: {sorted(bad)}"
            )

    grid_past = np.arange(
        cutoff_t - (context_len - 1) * 300,
        cutoff_t + 1,
        300,
        dtype=np.int64,
    )
    grid_fut = np.arange(
        cutoff_t + 300,
        cutoff_t + prediction_steps * 300 + 1,
        300,
        dtype=np.int64,
    )
    window_sec = context_len * 300 + 600
    events, avails, vals, prios = _cgm_visible_series(
        tables, cutoff_t, window_sec, config
    )
    target, cgm_mask = _bin_points_exclusive(
        events, avails, vals, grid_past, cutoff_t, tol_sec=150, priorities=prios
    )
    if covariate_mode == "cgm_only":
        return {"target": target}

    cgm_tbl = tables.get("cgm_raw") or tables["cgm"]
    zone_name = iana_zone
    tz_ctx = tables.get("timezone_context") or {}
    if zone_name is None:
        raw_zone = tz_ctx.get("iana")
        zone_name = str(raw_zone) if raw_zone else None
    off_hi: int | None = None
    index = offset_index
    indexed = index.prefix_end(cutoff_t) if index is not None else None
    if index is not None and indexed is not None:
        off_t = index.events
        off_v = index.offsets
        off_hi = indexed
        future_zone = index.future_zone(cutoff_t) if zone_name else None
    else:
        off_t, off_v = _visible_offsets(cgm_tbl, cutoff_t)
        _status, future_zone = _resolve_future_zone(off_t, off_v, zone_name)
    past_cal = _calendar_arrays(
        grid_past, off_t, off_v, None, future=False, offset_hi=off_hi
    )
    fut_cal = _calendar_arrays(
        grid_fut,
        off_t,
        off_v,
        future_zone,
        future=True,
        offset_hi=off_hi,
    )

    past_cov: dict[str, np.ndarray] = {}
    fut_cov: dict[str, np.ndarray] = {}
    if any(name in passed for name in _CALENDAR):
        for key in _CALENDAR:
            past_cov[key] = past_cal[key]
            fut_cov[key] = fut_cal[key]

    if "cgm_observed" in passed:
        past_cov["cgm_observed"] = cgm_mask

    wear = preindexed_wear
    if wear is None and any(
        name in passed for name in ("hr", "steps", "active_kcal", "sleep_min")
    ):
        wear = _preindex_wearables(tables.get("wearables", {}))

    if "hr" in passed and wear is not None:
        ev, _en, av, vv, _look = wear["hr"]
        past_cov["hr"], _hr_mask = _bin_points_exclusive(
            ev, av, vv, grid_past, cutoff_t, tol_sec=150
        )

    if "steps" in passed and wear is not None:
        st, en, av, vv, look = wear["st"]
        past_cov["steps"] = _prorate_interval_totals(
            st,
            en,
            av,
            vv,
            grid_past,
            cutoff_t,
            require_complete=True,
            max_lookback_sec=look,
        )
    if "active_kcal" in passed and wear is not None:
        st, en, av, vv, look = wear["ae"]
        past_cov["active_kcal"] = _prorate_interval_totals(
            st,
            en,
            av,
            vv,
            grid_past,
            cutoff_t,
            require_complete=True,
            max_lookback_sec=look,
        )
    if "sleep_min" in passed and wear is not None:
        st, en, av, vv, look = wear["sl"]
        categories = wear.get("sl_category")
        if categories is not None:
            from ml_research.phase19.sleep_fix import prorate_asleep_minutes

            past_cov["sleep_min"] = prorate_asleep_minutes(
                st,
                en,
                av,
                categories,
                grid_past,
                cutoff_t,
                require_complete=True,
                max_lookback_sec=look,
            ).astype(np.float32)
        else:
            past_cov["sleep_min"] = _prorate_interval_totals(
                st,
                en,
                av,
                vv,
                grid_past,
                cutoff_t,
                require_complete=True,
                max_lookback_sec=look,
            )

    if any(name in passed for name in _WORKOUT):
        work = preindexed_workouts
        if work is None:
            work = _preindex_workouts(tables.get("workouts", {}))
        wk_s, wk_e, wk_a, wk_k, wk_look = work
        if "workout_kcal" in passed:
            past_cov["workout_kcal"] = _prorate_interval_totals(
                wk_s,
                wk_e,
                wk_a,
                wk_k,
                grid_past,
                cutoff_t,
                require_complete=True,
                max_lookback_sec=wk_look,
            )
        elapsed_needed = (
            "workout_elapsed_min" in passed
            or "mins_since_workout_end" in passed
        )
        if elapsed_needed:
            elapsed, since = _workout_state(
                wk_s, wk_e, wk_a, grid_past, cutoff_t
            )
            if "workout_elapsed_min" in passed:
                past_cov["workout_elapsed_min"] = elapsed
            if "mins_since_workout_end" in passed:
                past_cov["mins_since_workout_end"] = since

    if (
        covariate_mode == "insulin_context"
        and "iob_u_latest" in passed
        and x_tabular_row is not None
        and tab_names_idx is not None
    ):
        cov_code = float(
            x_tabular_row[tab_names_idx.get("insulin_coverage_code", 0)]
        )
        iob_val = (
            float(x_tabular_row[tab_names_idx["iob_u"]])
            if cov_code > 0.0 and "iob_u" in tab_names_idx
            else float("nan")
        )
        iob = np.full(context_len, np.nan, dtype=np.float32)
        iob[-1] = np.float32(iob_val)
        past_cov["iob_u_latest"] = iob

    missing = [name for name in passed if name not in past_cov]
    if missing:
        raise RuntimeError(
            f"Mode {covariate_mode} did not receive {missing}"
        )
    leaked = set(fut_cov) - ALLOWED_FUTURE_COVARIATES
    if leaked:
        raise RuntimeError(
            f"Future covariates leaked physiology: {sorted(leaked)}"
        )

    window: dict[str, Any] = {"target": target, "past_covariates": past_cov}
    if fut_cov:
        window["future_covariates"] = fut_cov
    return window


def build_chronos_batch(
    tables: dict[str, dict[str, list[Any]]],
    cutoffs_utc: np.ndarray,
    context_len: int = 288,
    prediction_steps: int = 12,
    covariate_mode: str = "cgm_only",
    x_tabular: np.ndarray | None = None,
    tab_names_idx: dict[str, int] | None = None,
    config: Phase1Config | None = None,
    iana_zone: str | None = None,
) -> list[dict[str, Any]]:
    """Build causal windows that match one-cutoff builds exactly."""
    builder = ReusableCausalSequenceBuilder(
        tables,
        context_len=context_len,
        prediction_steps=prediction_steps,
        covariate_mode=covariate_mode,
        config=config,
        iana_zone=iana_zone,
        tab_names_idx=tab_names_idx,
    )
    rows = None if x_tabular is None else x_tabular
    return builder.build_many(cutoffs_utc, rows)


class _PointIndex:
    """Event/availability arrays sorted by availability for one stream."""

    def __init__(
        self,
        events: list[int],
        avails: list[int],
        *,
        dedup: bool,
        affects_calendar: bool = False,
    ) -> None:
        n = min(len(events), len(avails))
        self.events = np.asarray(events[:n], dtype=np.int64)
        self.avails = np.asarray(avails[:n], dtype=np.int64)
        self.dedup = dedup
        self.affects_calendar = affects_calendar
        order = np.argsort(self.avails, kind="mergesort")
        self._order = order
        self._by_avail = self.avails[order]

    def new_positions(self, prev_t: int, cutoff_t: int) -> np.ndarray:
        lo = int(np.searchsorted(self._by_avail, prev_t, side="right"))
        hi = int(np.searchsorted(self._by_avail, cutoff_t, side="right"))
        if hi <= lo:
            return self._order[:0]
        return self._order[lo:hi]


class _IntervalIndex:
    """Start/end/availability arrays for one prorated stream."""

    def __init__(
        self,
        starts: list[int],
        ends: list[int],
        avails: list[int],
        *,
        tracks_state: bool,
    ) -> None:
        n = min(len(starts), len(ends), len(avails))
        self.starts = np.asarray(starts[:n], dtype=np.int64)
        self.ends = np.asarray(ends[:n], dtype=np.int64)
        self.avails = np.asarray(avails[:n], dtype=np.int64)
        self.tracks_state = tracks_state
        avail_order = np.argsort(self.avails, kind="mergesort")
        end_order = np.argsort(self.ends, kind="mergesort")
        self._avail_order = avail_order
        self._by_avail = self.avails[avail_order]
        self._end_order = end_order
        self._by_end = self.ends[end_order]

    def new_positions(self, prev_t: int, cutoff_t: int) -> np.ndarray:
        lo = int(np.searchsorted(self._by_avail, prev_t, side="right"))
        hi = int(np.searchsorted(self._by_avail, cutoff_t, side="right"))
        became_available = self._avail_order[lo:hi]
        # Already available, but require_complete flips when the end arrives.
        elo = int(np.searchsorted(self._by_end, prev_t, side="right"))
        ehi = int(np.searchsorted(self._by_end, cutoff_t, side="right"))
        ended = self._end_order[elo:ehi]
        if ended.size:
            keep = self.avails[ended] <= prev_t
            ended = ended[keep]
        if ended.size == 0:
            return became_available
        if became_available.size == 0:
            return ended
        return np.unique(np.concatenate([became_available, ended]))


class _CausalTouchIndex:
    """Which bins a record that became visible on this step can change."""

    def __init__(self, builder: ReusableCausalSequenceBuilder) -> None:
        events, avails, dedup = _cgm_detection_rows(builder.tables)
        self.points: list[_PointIndex] = [
            _PointIndex(
                events, avails, dedup=dedup, affects_calendar=True
            )
        ]
        self.intervals: list[_IntervalIndex] = []
        wear = builder._wear
        if wear is not None:
            hr = wear["hr"]
            self.points.append(
                _PointIndex(hr[0], hr[2], dedup=False)
            )
            for key in ("st", "ae", "sl"):
                start, end, avail, _val, _look = wear[key]
                self.intervals.append(
                    _IntervalIndex(start, end, avail, tracks_state=False)
                )
        work = builder._work
        if work is not None:
            self.intervals.append(
                _IntervalIndex(work[0], work[1], work[2], tracks_state=True)
            )


_CAUSAL_CACHE: dict[tuple[int, str], _CausalTouchIndex] = {}


def _cgm_detection_rows(
    tables: dict[str, dict[str, list[Any]]],
) -> tuple[list[int], list[int], bool]:
    """Same CGM rows ``_cgm_visible_series`` would consider, plus dedup."""
    raw = tables.get("cgm_raw")
    pit_ready = bool(
        raw
        and raw.get("event_utc")
        and raw.get("source_priority")
        and raw.get("source_name")
        and raw.get("local_hour")
        and raw.get("day_of_week")
        and raw.get("is_tz_shift")
        and raw.get("glucose_mgdl")
    )
    if raw and pit_ready:
        return (
            list(raw.get("event_utc", [])),
            list(raw.get("available_utc", [])),
            True,
        )
    tbl = tables.get("cgm_raw") or tables["cgm"]
    events = list(tbl.get("event_utc", []))
    avails = list(tbl.get("available_utc", events))
    return events, avails, False


class ReusableCausalSequenceBuilder:
    """Preindex once and reuse bins a later cutoff cannot change.

    A consecutive cutoff is 300 seconds later. Bins are copied only when
    every newly visible record touches the right edge and nothing earlier.
    A long sleep, workout, or backfilled point rebuilds that cutoff with
    the same function as a one-off build. The stitched arrays match,
    including NaNs.
    """

    def __init__(
        self,
        tables: dict[str, dict[str, list[Any]]],
        context_len: int = 288,
        prediction_steps: int = 12,
        covariate_mode: str = "cgm_only",
        config: Phase1Config | None = None,
        iana_zone: str | None = None,
        tab_names_idx: dict[str, int] | None = None,
        wear_index: (
            dict[
                str,
                tuple[list[int], list[int], list[int], list[float], int],
            ]
            | None
        ) = None,
        work_index: (
            tuple[list[int], list[int], list[int], list[float], int] | None
        ) = None,
        offset_index: _CgmOffsetIndex | None = None,
    ) -> None:
        self.tables = tables
        self.context_len = context_len
        self.prediction_steps = prediction_steps
        self.covariate_mode = covariate_mode
        self.config = config
        self.iana_zone = iana_zone
        self.tab_names_idx = tab_names_idx
        needs_wear = covariate_mode in {
            "heart_rate",
            "activity_steps",
            "sleep",
            "wearables",
            "full_context",
            "insulin_context",
        }
        needs_work = covariate_mode in {
            "workout",
            "wearables",
            "full_context",
            "insulin_context",
        }
        if wear_index is not None:
            self._wear = wear_index
        elif needs_wear:
            self._wear = _preindex_wearables(tables.get("wearables", {}))
        else:
            self._wear = None
        if work_index is not None:
            self._work = work_index
        elif needs_work:
            self._work = _preindex_workouts(tables.get("workouts", {}))
        else:
            self._work = None
        if offset_index is not None:
            self._offsets = offset_index
            return
        offset_table = tables.get("cgm") or {}
        if not offset_table.get("utc_offset_min"):
            offset_table = tables.get("cgm_raw") or offset_table
        self._offsets = _CgmOffsetIndex(offset_table, iana_zone)

    def _fresh(
        self, cutoff_t: int, row: np.ndarray | None, context_len: int
    ) -> dict[str, Any]:
        return build_chronos_input_window(
            self.tables,
            cutoff_t,
            context_len=context_len,
            prediction_steps=self.prediction_steps,
            covariate_mode=self.covariate_mode,
            x_tabular_row=row,
            tab_names_idx=self.tab_names_idx,
            preindexed_wear=self._wear,
            preindexed_workouts=self._work,
            config=self.config,
            iana_zone=self.iana_zone,
            offset_index=self._offsets,
        )

    def _touch_index(self) -> _CausalTouchIndex:
        key = (id(self.tables), self.covariate_mode)
        found = _CAUSAL_CACHE.get(key)
        if found is None:
            found = _CausalTouchIndex(self)
            _CAUSAL_CACHE[key] = found
        return found

    def _bin_of(self, event_t: int, cutoff_t: int) -> int:
        left = cutoff_t - self.context_len * 300
        if event_t <= left or event_t > cutoff_t:
            return -1
        return int((event_t - left - 1) // 300)

    def _point_effect_bin(
        self, event_t: int, cutoff_t: int, stream: _PointIndex
    ) -> int | None:
        """Earliest bin whose value or calendar entry this point can change."""
        left = cutoff_t - self.context_len * 300
        if event_t > cutoff_t:
            return None
        if event_t <= left:
            reaches_grid = stream.dedup and event_t + 150 > left
            if stream.affects_calendar or reaches_grid:
                return 0
            return None
        reach = event_t - 150 if stream.dedup else event_t
        if reach <= left:
            return 0
        return self._bin_of(reach, cutoff_t)

    def _interval_effect_bin(
        self,
        start: int,
        end: int,
        cutoff_t: int,
        tracks_state: bool,
    ) -> int | None:
        """Earliest bin a newly visible interval can change."""
        left = cutoff_t - self.context_len * 300
        start_i = int(start)
        end_i = int(end)
        adjusted = end_i if end_i >= start_i else start_i
        earliest: int | None = None
        visible_end = adjusted if adjusted <= cutoff_t else cutoff_t
        if visible_end > start_i and visible_end > left:
            if start_i <= left:
                earliest = 0
            else:
                # Prorate overlap starts after the bin edge. Elapsed minutes
                # are written on the grid timestamp equal to the start.
                prorate_bin = self._bin_of(start_i + 1, cutoff_t)
                if tracks_state:
                    elapsed_bin = self._bin_of(start_i, cutoff_t)
                    choices = [
                        bin_at
                        for bin_at in (prorate_bin, elapsed_bin)
                        if bin_at >= 0
                    ]
                    earliest = min(choices) if choices else None
                else:
                    earliest = prorate_bin if prorate_bin >= 0 else None
        if tracks_state and end_i <= cutoff_t:
            since_bin = 0 if end_i <= left else self._bin_of(end_i, cutoff_t)
            if since_bin >= 0:
                earliest = (
                    since_bin
                    if earliest is None
                    else min(earliest, since_bin)
                )
        if earliest is None or earliest < 0:
            return None
        return earliest

    def _earliest_changed_bin(self, prev_t: int, cutoff_t: int) -> int:
        index = self._touch_index()
        earliest = self.context_len - 1
        for stream in index.points:
            for pos in stream.new_positions(prev_t, cutoff_t):
                slot = int(pos)
                if int(stream.avails[slot]) < 0:
                    continue
                touched = self._point_effect_bin(
                    int(stream.events[slot]), cutoff_t, stream
                )
                if touched is None:
                    continue
                earliest = min(earliest, touched)
                if earliest == 0:
                    return 0
        for stream in index.intervals:
            for pos in stream.new_positions(prev_t, cutoff_t):
                slot = int(pos)
                touched = self._interval_effect_bin(
                    int(stream.starts[slot]),
                    int(stream.ends[slot]),
                    cutoff_t,
                    stream.tracks_state,
                )
                if touched is None:
                    continue
                earliest = min(earliest, touched)
                if earliest == 0:
                    return 0
        return earliest

    def _stitch(
        self,
        prev: dict[str, Any],
        tail: dict[str, Any],
        n_suf: int,
    ) -> dict[str, Any]:
        keep = self.context_len - n_suf
        target = np.concatenate(
            [prev["target"][1 : keep + 1], tail["target"]]
        )
        if target.shape != (self.context_len,):
            raise RuntimeError("Stitched Chronos target length drifted")
        window: dict[str, Any] = {
            "target": np.ascontiguousarray(target, dtype=np.float32)
        }
        prev_past = prev.get("past_covariates")
        if prev_past:
            tail_past = tail.get("past_covariates") or {}
            past: dict[str, np.ndarray] = {}
            for key, values in prev_past.items():
                piece = np.concatenate(
                    [values[1 : keep + 1], tail_past[key]]
                )
                if piece.shape != values.shape:
                    raise RuntimeError(
                        f"Stitched covariate {key} length drifted"
                    )
                past[key] = np.ascontiguousarray(piece, dtype=np.float32)
            window["past_covariates"] = past
        future = tail.get("future_covariates")
        if future:
            window["future_covariates"] = {
                key: np.ascontiguousarray(value, dtype=np.float32)
                for key, value in future.items()
            }
        return window

    def _increment(
        self,
        prev: dict[str, Any],
        prev_t: int,
        cutoff_t: int,
        row: np.ndarray | None,
    ) -> dict[str, Any] | None:
        """Reuse an unchanged prefix, or give up and let the caller rebuild."""
        earliest = self._earliest_changed_bin(prev_t, cutoff_t)
        n_suf = self.context_len - earliest
        if n_suf < 1 or n_suf > _MAX_INCREMENT_BINS:
            return None
        tail = self._fresh(cutoff_t, row, n_suf)
        return self._stitch(prev, tail, n_suf)

    def build_many(
        self,
        cutoffs_utc: np.ndarray,
        x_tabular: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        prev: dict[str, Any] | None = None
        prev_t: int | None = None
        for i, raw_t in enumerate(cutoffs_utc):
            cutoff_t = int(raw_t)
            row = x_tabular[i] if x_tabular is not None else None
            window: dict[str, Any] | None = None
            if (
                prev is not None
                and prev_t is not None
                and cutoff_t == prev_t + 300
                and self.context_len > 1
                and self.covariate_mode != "insulin_context"
            ):
                window = self._increment(prev, prev_t, cutoff_t, row)
            if window is None:
                window = self._fresh(cutoff_t, row, self.context_len)
            out.append(window)
            prev = window
            prev_t = cutoff_t
        return out

    def build_indexed(
        self,
        cutoffs_utc: np.ndarray,
        x_tabular: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Rebuild every origin from the shared indexes.

        Consecutive cutoffs are not stitched. A short suffix would rerun
        point-in-time deduplication on a smaller window, and a glucose
        chain can change a bin the suffix builder would not see.
        """
        out: list[dict[str, Any]] = []
        rows = None if x_tabular is None else x_tabular
        for index, raw_t in enumerate(cutoffs_utc):
            row = rows[index] if rows is not None else None
            out.append(self._fresh(int(raw_t), row, self.context_len))
        return out
