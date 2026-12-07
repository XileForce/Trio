"""Insulin-history completeness, provenance, and overlap/gap assessment."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np


class InsulinHistoryState(str, Enum):
    """Explicit insulin-history completeness states at prediction cutoff."""

    COMPLETE = "COMPLETE"
    PARTIAL = "PARTIAL"
    UNKNOWN = "UNKNOWN"
    NO_RECORDED_HISTORY = "NO_RECORDED_HISTORY"
    CONFIRMED_NO_DELIVERY = "CONFIRMED_NO_DELIVERY"


@dataclass(frozen=True)
class InsulinHistoryQuality:
    """Per-cutoff insulin completeness and provenance diagnostics."""

    state: InsulinHistoryState
    required_lookback_min: float
    earliest_usable_utc: int | None
    latest_usable_utc: int | None
    basal_coverage_frac: float
    longest_unexplained_gap_min: float
    missing_interval_min: float
    n_duplicates: int
    n_overlaps: int
    has_source_transition: bool
    has_confirmed_suspend: bool
    n_basal_records: int
    n_bolus_records: int


def _merge_intervals(intervals: list[tuple[int, int]]) -> tuple[int, int, int]:
    """Merge [start, end] intervals; return (covered, max_gap, overlaps)."""
    if not intervals:
        return 0, 0, 0
    intervals.sort()
    merged: list[list[int]] = [[intervals[0][0], intervals[0][1]]]
    overlaps = 0
    for st, en in intervals[1:]:
        if st < merged[-1][1]:
            overlaps += 1
            if en > merged[-1][1]:
                merged[-1][1] = en
        elif st == merged[-1][1]:
            merged[-1][1] = en
        else:
            merged.append([st, en])

    covered = sum(en - st for st, en in merged)
    max_gap = 0
    for i in range(1, len(merged)):
        gap = merged[i][0] - merged[i - 1][1]
        if gap > max_gap:
            max_gap = gap
    return covered, max_gap, overlaps


def assess_insulin_history_at_cutoff(
    cutoff_t: int,
    insulin_tbl: dict[str, list[Any]],
    required_lookback_min: float = 360.0,
) -> InsulinHistoryQuality:
    """Assess causal insulin-history completeness at cutoff_t."""
    starts = insulin_tbl.get("start_utc", [])
    ends = insulin_tbl.get("end_utc", [])
    avails = insulin_tbl.get("available_utc", [])
    units = insulin_tbl.get("units", [])
    reasons = insulin_tbl.get("delivery_reason", [])
    sources = insulin_tbl.get("source_name", [])
    suspends = insulin_tbl.get("is_suspend", [])

    if not starts:
        return InsulinHistoryQuality(
            state=InsulinHistoryState.NO_RECORDED_HISTORY,
            required_lookback_min=required_lookback_min,
            earliest_usable_utc=None,
            latest_usable_utc=None,
            basal_coverage_frac=0.0,
            longest_unexplained_gap_min=required_lookback_min,
            missing_interval_min=required_lookback_min,
            n_duplicates=0,
            n_overlaps=0,
            has_source_transition=False,
            has_confirmed_suspend=False,
            n_basal_records=0,
            n_bolus_records=0,
        )

    win_sec = int(required_lookback_min * 60)
    win_start = cutoff_t - win_sec
    hi = bisect.bisect_right(starts, cutoff_t)
    lo = bisect.bisect_left(starts, win_start - 3600)

    seen_keys: set[tuple[int, int, str, float]] = set()
    n_dups = 0
    basal_intervals: list[tuple[int, int]] = []
    suspend_intervals: list[tuple[int, int]] = []
    src_set: set[str] = set()
    n_basal = 0
    n_bolus = 0
    earliest: int | None = None
    latest: int | None = None

    for j in range(lo, hi):
        av = int(avails[j])
        if av < 0 or av > cutoff_t:
            continue
        st = int(starts[j])
        en = min(int(ends[j]), cutoff_t)
        if st >= cutoff_t and reasons[j] == "basal":
            continue
        if st > cutoff_t:
            continue

        key = (st, int(ends[j]), str(reasons[j]), round(float(units[j]), 4))
        if key in seen_keys:
            n_dups += 1
            continue
        seen_keys.add(key)

        if sources:
            src_set.add(str(sources[j]))
        if earliest is None or st < earliest:
            earliest = st
        eff_t = max(st, en)
        if latest is None or eff_t > latest:
            latest = eff_t

        is_susp = bool(suspends[j] == 1) if suspends else False
        if is_susp and en > st:
            ov_st = max(st, win_start)
            ov_en = min(en, cutoff_t)
            if ov_en > ov_st:
                suspend_intervals.append((ov_st, ov_en))
        elif reasons[j] == "basal" and en > st:
            ov_st = max(st, win_start)
            ov_en = min(en, cutoff_t)
            if ov_en > ov_st:
                basal_intervals.append((ov_st, ov_en))
                n_basal += 1
        elif reasons[j] == "bolus":
            n_bolus += 1

    if earliest is None:
        return InsulinHistoryQuality(
            state=InsulinHistoryState.NO_RECORDED_HISTORY,
            required_lookback_min=required_lookback_min,
            earliest_usable_utc=None,
            latest_usable_utc=None,
            basal_coverage_frac=0.0,
            longest_unexplained_gap_min=required_lookback_min,
            missing_interval_min=required_lookback_min,
            n_duplicates=n_dups,
            n_overlaps=0,
            has_source_transition=False,
            has_confirmed_suspend=False,
            n_basal_records=0,
            n_bolus_records=0,
        )

    # Combine basal + confirmed suspend intervals to separate unexplained gaps
    all_accounted = basal_intervals + suspend_intervals
    cov_sec, internal_gap_sec, n_overlaps = _merge_intervals(all_accounted)
    basal_cov_sec, _, _ = _merge_intervals(list(basal_intervals))

    # Include leading/trailing gaps inside [win_start, cutoff_t]
    lead_gap = (
        max(0, min(st for st, _ in all_accounted) - win_start)
        if all_accounted
        else win_sec
    )
    trail_gap = (
        max(0, cutoff_t - max(en for _, en in all_accounted))
        if all_accounted
        else win_sec
    )
    longest_gap_min = max(internal_gap_sec, lead_gap, trail_gap) / 60.0
    missing_min = max(0.0, (win_sec - cov_sec) / 60.0)
    cov_frac = min(1.0, cov_sec / max(win_sec, 1))
    has_susp = len(suspend_intervals) > 0

    if has_susp and basal_cov_sec == 0 and cov_frac >= 0.85:
        state = InsulinHistoryState.CONFIRMED_NO_DELIVERY
    elif (
        n_basal > 0
        and cov_frac >= 0.85
        and longest_gap_min <= 45.0
        and trail_gap <= 2700
    ):
        state = InsulinHistoryState.COMPLETE
    elif n_basal > 0 or n_bolus > 0 or has_susp:
        state = InsulinHistoryState.PARTIAL
    else:
        state = InsulinHistoryState.UNKNOWN

    return InsulinHistoryQuality(
        state=state,
        required_lookback_min=required_lookback_min,
        earliest_usable_utc=earliest,
        latest_usable_utc=latest,
        basal_coverage_frac=round(cov_frac, 4),
        longest_unexplained_gap_min=round(longest_gap_min, 2),
        missing_interval_min=round(missing_min, 2),
        n_duplicates=n_dups,
        n_overlaps=n_overlaps,
        has_source_transition=len(src_set) > 1,
        has_confirmed_suspend=has_susp,
        n_basal_records=n_basal,
        n_bolus_records=n_bolus,
    )


def assess_insulin_history_batch(
    cutoffs_utc: np.ndarray,
    insulin_tbl: dict[str, list[Any]],
    required_lookback_min: float = 360.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (is_complete_bool, coverage_frac, longest_gap_min) arrays."""
    n = len(cutoffs_utc)
    is_comp = np.zeros(n, dtype=bool)
    cov_arr = np.zeros(n, dtype=np.float64)
    gap_arr = np.full(n, required_lookback_min, dtype=np.float64)
    for i in range(n):
        q = assess_insulin_history_at_cutoff(
            int(cutoffs_utc[i]), insulin_tbl, required_lookback_min
        )
        is_comp[i] = q.state in {
            InsulinHistoryState.COMPLETE,
            InsulinHistoryState.CONFIRMED_NO_DELIVERY,
        }
        cov_arr[i] = q.basal_coverage_frac
        gap_arr[i] = q.longest_unexplained_gap_min
    return is_comp, cov_arr, gap_arr
