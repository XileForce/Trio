"""Causal contextual features for the native LightGBM trajectory.

The formulas are the Phase 1 feature-matrix rules for the columns the
on-device contract keeps: visible CGM at or before the cutoff, the slow
wearable loops, and circadian angles taken from the last visible glucose
row. A row whose ``available_utc`` is after the cutoff is invisible.
Missing treatment streams are not filled with zero.
"""

from __future__ import annotations

import bisect
import math
from typing import Any

import numpy as np

FEATURE_NAMES: tuple[str, ...] = (
    "bg_now",
    "bg_delta_5m",
    "bg_roc_15m",
    "bg_mean_30m",
    "hr_latest",
    "steps_1h",
    "active_kcal_30m",
    "sleep_mins_last_24h",
    "workout_elapsed_min",
    "local_hour_sin",
    "local_hour_cos",
    "dow_sin",
    "dow_cos",
)
FEATURE_CONTRACT = "aegis.phase17_native_contextual.v1"
_ASLEEP = "Asleep"


def _as_samples(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    ordered = sorted(
        rows, key=lambda row: (int(row[key]), int(row["available_utc"]))
    )
    return ordered


def _latest_before(
    times: list[int], values: list[float], target_t: int, tol_sec: int
) -> float:
    pos = bisect.bisect_right(times, target_t)
    best_val = float("nan")
    best_dt = tol_sec + 1
    last = times[-1] if times else target_t
    for cand in (pos - 1, pos):
        if 0 <= cand < len(times) and times[cand] <= last:
            delta = abs(times[cand] - target_t)
            if delta < best_dt:
                best_dt = delta
                best_val = values[cand]
    return best_val


def _visible_cgm(
    samples: list[dict[str, Any]], cutoff: int
) -> list[dict[str, Any]]:
    events = [int(row["event_utc"]) for row in samples]
    lo = bisect.bisect_left(events, cutoff - 86400)
    hi = bisect.bisect_right(events, cutoff)
    visible: list[dict[str, Any]] = []
    for row in samples[lo:hi]:
        available = int(row["available_utc"])
        if 0 <= available <= cutoff:
            visible.append(row)
    return visible


def _interval_sum(
    rows: list[dict[str, Any]],
    cutoff: int,
    search_pad: int,
    windows: tuple[int, ...],
) -> tuple[bool, list[float]]:
    """Proportional overlap of intervals that start strictly before cutoff."""
    starts = [int(row["start_utc"]) for row in rows]
    hi = bisect.bisect_right(starts, cutoff)
    lo = bisect.bisect_left(starts, cutoff - search_pad)
    totals = [0.0 for _ in windows]
    seen = False
    for row in rows[lo:hi]:
        available = int(row["available_utc"])
        start = int(row["start_utc"])
        if available < 0 or available > cutoff or start >= cutoff:
            continue
        end = int(row["end_utc"])
        effective_end = min(end, cutoff)
        duration = max(1, end - start)
        value = float(row["value"])
        for index, window in enumerate(windows):
            overlap = max(0, effective_end - max(start, cutoff - window))
            if overlap > 0 and window == max(windows):
                seen = True
            if overlap > 0:
                totals[index] += value * (overlap / duration)
                if window == max(windows):
                    seen = True
    return seen, totals


def _hr_latest(rows: list[dict[str, Any]], cutoff: int) -> float:
    starts = [int(row["start_utc"]) for row in rows]
    hi = bisect.bisect_right(starts, cutoff)
    lo = bisect.bisect_left(starts, cutoff - 7200)
    last = float("nan")
    found = False
    for row in rows[lo:hi]:
        available = int(row["available_utc"])
        if 0 <= available <= cutoff:
            last = float(row["value"])
            found = True
    return last if found else float("nan")


def _sleep_minutes(rows: list[dict[str, Any]], cutoff: int) -> float:
    starts = [int(row["start_utc"]) for row in rows]
    hi = bisect.bisect_right(starts, cutoff)
    lo = bisect.bisect_left(starts, cutoff - 2 * 86400)
    minutes = 0.0
    found = False
    for row in rows[lo:hi]:
        available = int(row["available_utc"])
        start = int(row["start_utc"])
        if available < 0 or available > cutoff or start >= cutoff:
            continue
        if _ASLEEP not in str(row["category"]):
            continue
        effective_end = min(int(row["end_utc"]), cutoff)
        overlap = max(0, effective_end - max(start, cutoff - 86400))
        if overlap > 0:
            found = True
            minutes += overlap / 60.0
    return minutes if found else float("nan")


def _workout_elapsed(rows: list[dict[str, Any]], cutoff: int) -> float:
    starts = [int(row["start_utc"]) for row in rows]
    hi = bisect.bisect_right(starts, cutoff)
    lo = bisect.bisect_left(starts, cutoff - 7 * 86400)
    elapsed = 0.0
    for row in rows[lo:hi]:
        available = int(row["available_utc"])
        start = int(row["start_utc"])
        if available < 0 or available > cutoff or start >= cutoff:
            continue
        end = int(row["end_utc"])
        if end > cutoff:
            elapsed = (cutoff - start) / 60.0
    return elapsed


def features_at(
    archive: dict[str, list[dict[str, Any]]], cutoff: int
) -> np.ndarray:
    """One causal row. Length is ``len(FEATURE_NAMES)``."""
    cgm = _visible_cgm(_as_samples(archive["cgm"], "event_utc"), cutoff)
    row = np.full(len(FEATURE_NAMES), np.nan, dtype=np.float64)
    names = {name: index for index, name in enumerate(FEATURE_NAMES)}
    if cgm:
        last = cgm[-1]
        last_t = int(last["event_utc"])
        last_v = float(last["glucose_mgdl"])
        times = [int(item["event_utc"]) for item in cgm]
        values = [float(item["glucose_mgdl"]) for item in cgm]
        row[names["bg_now"]] = last_v
        value_5 = _latest_before(times, values, cutoff - 300, 180)
        if not math.isnan(value_5):
            row[names["bg_delta_5m"]] = last_v - value_5
        value_15 = _latest_before(times, values, cutoff - 900, 240)
        if not math.isnan(value_15):
            row[names["bg_roc_15m"]] = (last_v - value_15) / 15.0
        start_30 = bisect.bisect_left(times, cutoff - 1800)
        if len(values) - start_30 >= 1:
            row[names["bg_mean_30m"]] = round(
                float(np.mean(np.asarray(values[start_30:], dtype=np.float64))),
                9,
            )
        local = float(last["local_hour"]) + (cutoff - last_t) / 3600.0
        local_mod = local % 24.0
        dow = float(int(last["day_of_week"]))
        row[names["local_hour_sin"]] = math.sin(
            2.0 * math.pi * local_mod / 24.0
        )
        row[names["local_hour_cos"]] = math.cos(
            2.0 * math.pi * local_mod / 24.0
        )
        row[names["dow_sin"]] = math.sin(2.0 * math.pi * dow / 7.0)
        row[names["dow_cos"]] = math.cos(2.0 * math.pi * dow / 7.0)
    heart = _as_samples(archive.get("heart_rate", []), "start_utc")
    row[names["hr_latest"]] = _hr_latest(heart, cutoff)
    steps = _as_samples(archive.get("steps", []), "start_utc")
    seen_steps, step_totals = _interval_sum(
        steps, cutoff, 10800 + 1800, (3600, 10800)
    )
    if seen_steps:
        row[names["steps_1h"]] = step_totals[0]
    energy = _as_samples(archive.get("active_energy", []), "start_utc")
    seen_energy, energy_totals = _interval_sum(
        energy, cutoff, 7200 + 1800, (1800, 7200)
    )
    if seen_energy:
        row[names["active_kcal_30m"]] = energy_totals[0]
    row[names["sleep_mins_last_24h"]] = _sleep_minutes(
        _as_samples(archive.get("sleep", []), "start_utc"), cutoff
    )
    row[names["workout_elapsed_min"]] = _workout_elapsed(
        archive.get("workouts", []), cutoff
    )
    return row


def feature_matrix(
    archive: dict[str, list[dict[str, Any]]], origins: np.ndarray
) -> np.ndarray:
    """Stack ``features_at`` for every origin. Shape is ``(n, 13)``."""
    rows = [features_at(archive, int(origin)) for origin in origins]
    if not rows:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64)
    return np.vstack(rows)


def research_tables(
    archive: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, list[Any]]]:
    """Research ``build_feature_matrix`` tables for the same raw archive."""
    cgm = _as_samples(archive["cgm"], "event_utc")
    wear_types = (
        ("heart_rate", "HKQuantityTypeIdentifierHeartRate"),
        ("active_energy", "HKQuantityTypeIdentifierActiveEnergyBurned"),
        ("steps", "HKQuantityTypeIdentifierStepCount"),
        ("sleep", "HKCategoryTypeIdentifierSleepAnalysis"),
    )
    record_type: list[str] = []
    start_utc: list[int] = []
    end_utc: list[int] = []
    available_utc: list[int] = []
    value: list[float] = []
    category: list[str] = []
    for key, type_name in wear_types:
        for row in _as_samples(archive.get(key, []), "start_utc"):
            record_type.append(type_name)
            start_utc.append(int(row["start_utc"]))
            end_utc.append(int(row["end_utc"]))
            available_utc.append(int(row["available_utc"]))
            value.append(float(row.get("value", 0.0)))
            category.append(str(row.get("category", "")))
    workouts = sorted(
        archive.get("workouts", []),
        key=lambda row: (int(row["start_utc"]), int(row["available_utc"])),
    )
    return {
        "cgm": {
            "event_utc": [int(row["event_utc"]) for row in cgm],
            "available_utc": [int(row["available_utc"]) for row in cgm],
            "glucose_mgdl": [float(row["glucose_mgdl"]) for row in cgm],
            "local_hour": [float(row["local_hour"]) for row in cgm],
            "day_of_week": [int(row["day_of_week"]) for row in cgm],
            "is_tz_shift": [False for _ in cgm],
            "is_post_gap_warmup": [False for _ in cgm],
            "is_anomalous_jump": [False for _ in cgm],
        },
        "insulin": {
            "start_utc": [],
            "end_utc": [],
            "available_utc": [],
            "units": [],
            "delivery_reason": [],
        },
        "meals": {
            "event_utc": [],
            "available_utc": [],
            "nutrient_type": [],
            "grams": [],
        },
        "manual_context": {
            "event_utc": [],
            "available_utc": [],
            "tag": [],
            "value": [],
        },
        "wearables": {
            "record_type": record_type,
            "start_utc": start_utc,
            "end_utc": end_utc,
            "available_utc": available_utc,
            "value": value,
            "category": category,
        },
        "workouts": {
            "start_utc": [int(row["start_utc"]) for row in workouts],
            "end_utc": [int(row["end_utc"]) for row in workouts],
            "available_utc": [int(row["available_utc"]) for row in workouts],
            "total_kcal": [float(row["total_kcal"]) for row in workouts],
        },
    }


def max_abs_against_research(
    archive: dict[str, list[dict[str, Any]]], origins: np.ndarray
) -> float:
    """Max abs gap versus ``build_feature_matrix`` on these columns."""
    from ml_research.config import Phase1Config
    from ml_research.features import build_feature_matrix

    native = feature_matrix(archive, origins)
    matrix, names, _groups = build_feature_matrix(
        research_tables(archive),
        np.asarray(origins, dtype=np.int64),
        Phase1Config(),
    )
    gap = 0.0
    for index, name in enumerate(FEATURE_NAMES):
        research = matrix[:, names.index(name)]
        both = np.isfinite(native[:, index]) & np.isfinite(research)
        if int(np.sum(both)) != len(origins):
            missing = int(np.sum(~both))
            raise ValueError(f"{name} is missing on {missing} origins")
        gap = max(
            gap, float(np.max(np.abs(native[both, index] - research[both])))
        )
    return gap
