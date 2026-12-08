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

CONTEXT_PREPROCESSING_VERSION = "phase15c_v1"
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
) -> np.ndarray:
    """Put each interval's total into bins in proportion to overlap.

    Overlap with a bin is counted once. The sum of bin contributions is
    at most the original total. Incomplete intervals are omitted when
    ``require_complete`` is set. Uncovered bins stay NaN.
    """
    out = np.full(len(grid_t), np.nan, dtype=np.float32)
    if not starts or len(grid_t) == 0:
        return out
    acc = np.zeros(len(grid_t), dtype=np.float64)
    seen = np.zeros(len(grid_t), dtype=bool)
    for start, end, avail, val in zip(starts, ends, avails, vals):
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


def _offset_at(times: list[int], offsets: list[int], query_t: int) -> float:
    if not times:
        return float("nan")
    pos = bisect.bisect_right(times, query_t) - 1
    if pos < 0:
        return float("nan")
    return float(offsets[pos])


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
            off = _offset_at(offset_times, offset_values, ts)
            if math.isnan(off):
                continue
            hour, dow = _local_parts(ts, int(off))
            parts = _encode_clock(hour, dow)
        for key, value in parts.items():
            cols[key][i] = np.float32(value)
    return cols


def _preindex_wearables(
    wear: dict[str, list[Any]],
) -> dict[str, tuple[list[int], list[int], list[int], list[float]]]:
    """Split wearable streams once: start, end, available, value."""
    out: dict[str, tuple[list[int], list[int], list[int], list[float]]] = {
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
    for rt, s, e, a, v in zip(records, starts, ends, avails, values):
        key = key_map.get(rt)
        if key is None or int(a) < 0:
            continue
        out[key][0].append(int(s))
        out[key][1].append(int(e) if int(e) >= int(s) else int(s))
        out[key][2].append(int(a))
        out[key][3].append(float(v))
    return out


def _preindex_workouts(
    work: dict[str, list[Any]],
) -> tuple[list[int], list[int], list[int], list[float]]:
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
    return starts[:n], ends[:n], avails[:n], kcals[:n]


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
    """Elapsed minutes and minutes since the last completed workout."""
    elapsed = np.full(len(grid_t), np.nan, dtype=np.float32)
    since = np.full(len(grid_t), np.nan, dtype=np.float32)
    if not starts:
        return elapsed, since
    for i, tk in enumerate(grid_t):
        t = int(tk)
        if t > cutoff_t:
            continue
        best_end = -1
        active_elapsed = float("nan")
        for s, e, a in zip(starts, ends, avails):
            if a < 0 or a > cutoff_t or s > t:
                continue
            if e <= t:
                if e > best_end:
                    best_end = e
            elif s <= t:
                active_elapsed = (t - s) / 60.0
        if not math.isnan(active_elapsed):
            elapsed[i] = np.float32(active_elapsed)
        if best_end >= 0:
            since[i] = np.float32((t - best_end) / 60.0)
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
        dict[str, tuple[list[int], list[int], list[int], list[float]]] | None
    ) = None,
    preindexed_workouts: tuple[list[int], list[int], list[int], list[float]]
    | None = None,
    config: Phase1Config | None = None,
    iana_zone: str | None = None,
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
    off_t, off_v = _visible_offsets(cgm_tbl, cutoff_t)
    zone_name = iana_zone
    tz_ctx = tables.get("timezone_context") or {}
    if zone_name is None:
        raw_zone = tz_ctx.get("iana")
        zone_name = str(raw_zone) if raw_zone else None
    _status, future_zone = _resolve_future_zone(off_t, off_v, zone_name)
    past_cal = _calendar_arrays(grid_past, off_t, off_v, None, future=False)
    fut_cal = _calendar_arrays(
        grid_fut, off_t, off_v, future_zone, future=True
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
        ev, _en, av, vv = wear["hr"]
        past_cov["hr"], _hr_mask = _bin_points_exclusive(
            ev, av, vv, grid_past, cutoff_t, tol_sec=150
        )

    if "steps" in passed and wear is not None:
        st, en, av, vv = wear["st"]
        past_cov["steps"] = _prorate_interval_totals(
            st, en, av, vv, grid_past, cutoff_t, require_complete=True
        )
    if "active_kcal" in passed and wear is not None:
        st, en, av, vv = wear["ae"]
        past_cov["active_kcal"] = _prorate_interval_totals(
            st, en, av, vv, grid_past, cutoff_t, require_complete=True
        )
    if "sleep_min" in passed and wear is not None:
        st, en, av, vv = wear["sl"]
        past_cov["sleep_min"] = _prorate_interval_totals(
            st, en, av, vv, grid_past, cutoff_t, require_complete=True
        )

    if any(name in passed for name in _WORKOUT):
        work = preindexed_workouts
        if work is None:
            work = _preindex_workouts(tables.get("workouts", {}))
        wk_s, wk_e, wk_a, wk_k = work
        if "workout_kcal" in passed:
            past_cov["workout_kcal"] = _prorate_interval_totals(
                wk_s,
                wk_e,
                wk_a,
                wk_k,
                grid_past,
                cutoff_t,
                require_complete=True,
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
    """Build causal Chronos windows, reusing indexes across the schedule."""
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


class ReusableCausalSequenceBuilder:
    """Preindex once and slide a window when the next cutoff is +5 minutes."""

    def __init__(
        self,
        tables: dict[str, dict[str, list[Any]]],
        context_len: int = 288,
        prediction_steps: int = 12,
        covariate_mode: str = "cgm_only",
        config: Phase1Config | None = None,
        iana_zone: str | None = None,
        tab_names_idx: dict[str, int] | None = None,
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
        self._wear = (
            _preindex_wearables(tables.get("wearables", {}))
            if needs_wear
            else None
        )
        self._work = (
            _preindex_workouts(tables.get("workouts", {}))
            if covariate_mode
            in {"workout", "wearables", "full_context", "insulin_context"}
            else None
        )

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
        )

    def _slide(
        self, prev: dict[str, Any], cutoff_t: int, row: np.ndarray | None
    ) -> dict[str, Any]:
        tail = self._fresh(cutoff_t, row, context_len=1)
        target = np.concatenate([prev["target"][1:], tail["target"]])
        window: dict[str, Any] = {"target": target}
        if "past_covariates" in prev:
            past = {}
            for key, values in prev["past_covariates"].items():
                past[key] = np.concatenate(
                    [values[1:], tail["past_covariates"][key]]
                )
            window["past_covariates"] = past
        if "future_covariates" in tail:
            window["future_covariates"] = tail["future_covariates"]
        return window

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
            if (
                prev is not None
                and prev_t is not None
                and cutoff_t == prev_t + 300
                and self.context_len > 1
                and self.covariate_mode != "insulin_context"
            ):
                window = self._slide(prev, cutoff_t, row)
            else:
                window = self._fresh(cutoff_t, row, self.context_len)
            out.append(window)
            prev = window
            prev_t = cutoff_t
        return out
