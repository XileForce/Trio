"""Why the Phase 1.8 sleep channel is unobserved.

Apple Health sleep is a category interval. Ingest stores that category
string and leaves the numeric value missing. The sequence builder then
prorates the numeric value and drops the category, so the channel stays
NaN even when asleep intervals exist. The tabular sleep features use
the category and the interval, so the two contracts disagree.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.foundation.context import _prorate_interval_totals

ASLEEP_TOKEN = "Asleep"
AWAKE_TOKEN = "Awake"
IN_BED_TOKEN = "InBed"
ROOT_CAUSE = "category_not_converted_to_minutes"
FIX_IN_WAVE2 = (
    "When a sleep row's category contains 'Asleep', set the prorated "
    "value to the overlap in minutes between the visible interval and "
    "each 5-minute bin. Do not prorate the stored NaN quantity. Keep "
    "available_utc filtering and require_complete. Leave Awake and "
    "InBed out of the asleep-minutes channel. That change is local to "
    "the sequence value, and it does not require a new data source."
)


def category_is_asleep(category: str) -> bool:
    """HealthKit asleep labels contain this token. InBed and Awake do not."""
    return ASLEEP_TOKEN in str(category)


def tabular_asleep_minutes(
    starts: list[int],
    ends: list[int],
    available: list[int],
    categories: list[str],
    cutoff: int,
) -> float:
    """Minutes of asleep overlap in the 24 hours ending at ``cutoff``.

    This is the rule in ``features.py``: availability at or before the
    cutoff, category contains ``Asleep``, overlap clipped at the cutoff.
    """
    total = 0.0
    window = cutoff - 86400
    for start, end, avail, category in zip(
        starts, ends, available, categories
    ):
        if int(avail) < 0 or int(avail) > cutoff or int(start) >= cutoff:
            continue
        if not category_is_asleep(category):
            continue
        visible_end = min(int(end), cutoff)
        overlap = max(0, visible_end - max(int(start), window))
        total += overlap / 60.0
    return total


def sequence_sleep_from_numeric_value(
    starts: list[int],
    ends: list[int],
    available: list[int],
    values: list[float],
    grid: np.ndarray,
    cutoff: int,
) -> np.ndarray:
    """What the sequence builder writes: prorate ``value``, ignore category."""
    return _prorate_interval_totals(
        [int(item) for item in starts],
        [int(item) for item in ends],
        [int(item) for item in available],
        [float(item) for item in values],
        np.asarray(grid, dtype=np.int64),
        int(cutoff),
        require_complete=True,
        max_lookback_sec=max(
            (int(end) - int(start) for start, end in zip(starts, ends)),
            default=0,
        ),
    )


def diagnose_sleep_stream(
    *,
    n_records: int,
    n_asleep_category: int,
    n_awake_category: int,
    n_in_bed_category: int,
    n_numeric_value_missing: int,
    sequence_observed_fraction: float,
    tabular_finite_fraction: float,
) -> dict[str, Any]:
    """Separate a missing export from a category that never becomes minutes."""
    source_absent = int(n_records) == 0
    values_missing = (
        int(n_records) > 0
        and int(n_numeric_value_missing) == int(n_records)
    )
    sequence_dark = float(sequence_observed_fraction) == 0.0
    if source_absent:
        cause = "source_absent"
        fixable = False
    elif values_missing and int(n_asleep_category) > 0 and sequence_dark:
        cause = ROOT_CAUSE
        fixable = True
    elif sequence_dark and int(n_asleep_category) == 0 and int(n_records) > 0:
        cause = "categories_are_not_asleep"
        fixable = False
    else:
        cause = "not_a_zero_coverage_failure"
        fixable = False
    return {
        "root_cause": cause,
        "source_absent": source_absent,
        "numeric_value_missing_on_every_row": values_missing,
        "n_records": int(n_records),
        "n_asleep_category": int(n_asleep_category),
        "n_awake_category": int(n_awake_category),
        "n_in_bed_category": int(n_in_bed_category),
        "sequence_observed_fraction": float(sequence_observed_fraction),
        "tabular_finite_fraction": float(tabular_finite_fraction),
        "observed_absence_of_activity": cause == "categories_are_not_asleep",
        "unobserved_stream": source_absent or cause == ROOT_CAUSE,
        "clean_fix_in_wave2": fixable,
        "wave2_fix": FIX_IN_WAVE2 if fixable else "",
    }
