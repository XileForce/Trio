"""Insulin-history completeness, provenance, and overlap/gap assessment."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np


class InsulinHistoryState(str, Enum):
    """Explicit 5-state insulin-history completeness at prediction cutoff."""

    VERIFIED_COMPLETE = "VERIFIED_COMPLETE"
    HIGH_ESTIMATED_COVERAGE = "HIGH_ESTIMATED_COVERAGE"
    PARTIAL = "PARTIAL"
    UNKNOWN = "UNKNOWN"
    CONFIRMED_SUSPENSION = "CONFIRMED_SUSPENSION"

    # Aliases for backward compatibility
    COMPLETE = "VERIFIED_COMPLETE"
    NO_RECORDED_HISTORY = "UNKNOWN"
    CONFIRMED_NO_DELIVERY = "CONFIRMED_SUSPENSION"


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
    bolus_stream_known: bool = True
    confirmed_zero_total_insulin: bool = False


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
    bolus_stream_known: bool = True,
    min_verified_cov: float = 0.95,
    max_verified_gap_min: float = 15.0,
    min_high_cov: float = 0.85,
    max_high_gap_min: float = 45.0,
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
            state=InsulinHistoryState.UNKNOWN,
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
            bolus_stream_known=bolus_stream_known,
            confirmed_zero_total_insulin=False,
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
            state=InsulinHistoryState.UNKNOWN,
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
            bolus_stream_known=bolus_stream_known,
            confirmed_zero_total_insulin=False,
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
    has_src_trans = len(src_set) > 1
    trail_gap_min = trail_gap / 60.0

    if has_susp and basal_cov_sec == 0 and cov_frac >= min_high_cov:
        state = InsulinHistoryState.CONFIRMED_SUSPENSION
    elif (
        n_basal > 0
        and bolus_stream_known
        and cov_frac >= min_verified_cov
        and longest_gap_min <= max_verified_gap_min
        and trail_gap_min <= max_verified_gap_min
        and n_overlaps == 0
        and not has_src_trans
    ):
        state = InsulinHistoryState.VERIFIED_COMPLETE
    elif (
        n_basal > 0
        and cov_frac >= min_high_cov
        and longest_gap_min <= max_high_gap_min
        and trail_gap_min <= max_high_gap_min
    ):
        state = InsulinHistoryState.HIGH_ESTIMATED_COVERAGE
    elif n_basal > 0 or n_bolus > 0 or has_susp:
        state = InsulinHistoryState.PARTIAL
    else:
        state = InsulinHistoryState.UNKNOWN

    # Confirmed suspension NEVER proves zero total insulin if boluses exist
    # or bolus stream is unknown.
    zero_total = (
        state == InsulinHistoryState.CONFIRMED_SUSPENSION
        and n_bolus == 0
        and bolus_stream_known
    )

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
        has_source_transition=has_src_trans,
        has_confirmed_suspend=has_susp,
        n_basal_records=n_basal,
        n_bolus_records=n_bolus,
        bolus_stream_known=bolus_stream_known,
        confirmed_zero_total_insulin=zero_total,
    )


def assess_insulin_history_batch(
    cutoffs_utc: np.ndarray,
    insulin_tbl: dict[str, list[Any]],
    required_lookback_min: float = 360.0,
    bolus_stream_known: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (is_complete_bool, coverage_frac, longest_gap_min) arrays."""
    n = len(cutoffs_utc)
    is_comp = np.zeros(n, dtype=bool)
    cov_arr = np.zeros(n, dtype=np.float64)
    gap_arr = np.full(n, required_lookback_min, dtype=np.float64)
    for i in range(n):
        q = assess_insulin_history_at_cutoff(
            int(cutoffs_utc[i]),
            insulin_tbl,
            required_lookback_min,
            bolus_stream_known=bolus_stream_known,
        )
        is_comp[i] = q.state in {
            InsulinHistoryState.VERIFIED_COMPLETE,
            InsulinHistoryState.HIGH_ESTIMATED_COVERAGE,
            InsulinHistoryState.CONFIRMED_SUSPENSION,
        }
        cov_arr[i] = q.basal_coverage_frac
        gap_arr[i] = q.longest_unexplained_gap_min
    return is_comp, cov_arr, gap_arr


def insulin_tolerance_sensitivity(
    cutoffs_utc: np.ndarray,
    insulin_tbl: dict[str, list[Any]],
    coverages: tuple[float, ...] = (0.80, 0.85, 0.90, 0.95),
    max_gaps_min: tuple[float, ...] = (15.0, 30.0, 45.0, 60.0),
    required_lookback_min: float = 360.0,
) -> list[dict[str, Any]]:
    """Quantify eligible cohort size under coverage/gap tolerance grid."""
    n = len(cutoffs_utc)
    if n == 0:
        return []
    qualities = [
        assess_insulin_history_at_cutoff(
            int(t), insulin_tbl, required_lookback_min
        )
        for t in cutoffs_utc
    ]
    rows: list[dict[str, Any]] = []
    for cov_thr in coverages:
        for gap_thr in max_gaps_min:
            n_elig = sum(
                1
                for q in qualities
                if q.n_basal_records > 0
                and q.basal_coverage_frac >= cov_thr
                and q.longest_unexplained_gap_min <= gap_thr
            )
            rows.append(
                {
                    "min_coverage": cov_thr,
                    "max_gap_min": gap_thr,
                    "n_eligible": n_elig,
                    "pct_eligible": round(100.0 * n_elig / n, 2),
                }
            )
    return rows
