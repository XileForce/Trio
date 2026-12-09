"""Causal asleep-minutes from HealthKit categories.

The numeric export value is missing on every sleep row. Asleep overlap
is the interval itself, in minutes. Awake and InBed stay out of this
channel. A missing category does not become zero sleep.
"""

from __future__ import annotations

import bisect

import numpy as np

ASLEEP_TOKEN = "Asleep"
AWAKE_TOKEN = "Awake"
IN_BED_TOKEN = "InBed"
STEP_SEC = 300


def category_is_asleep(category: str) -> bool:
    """HealthKit asleep labels contain this token. InBed and Awake do not."""
    return ASLEEP_TOKEN in str(category)


def dedupe_intervals(
    starts: list[int],
    ends: list[int],
    avails: list[int],
    categories: list[str],
) -> tuple[list[int], list[int], list[int], list[str]]:
    """Drop exact duplicate intervals. Distinct stages are kept."""
    seen: set[tuple[int, int, int, str]] = set()
    out_s: list[int] = []
    out_e: list[int] = []
    out_a: list[int] = []
    out_c: list[str] = []
    for start, end, avail, category in zip(
        starts, ends, avails, categories
    ):
        key = (int(start), int(end), int(avail), str(category))
        if key in seen:
            continue
        seen.add(key)
        out_s.append(int(start))
        out_e.append(int(end))
        out_a.append(int(avail))
        out_c.append(str(category))
    return out_s, out_e, out_a, out_c


def prorate_asleep_minutes(
    starts: list[int],
    ends: list[int],
    avails: list[int],
    categories: list[str],
    grid_t: np.ndarray,
    cutoff_t: int,
    *,
    require_complete: bool = True,
    max_lookback_sec: int | None = None,
) -> np.ndarray:
    """Overlap minutes of visible Asleep intervals on each past bin.

    Stored numeric quantities are ignored. Bins with no visible asleep
    overlap stay NaN. An interval that has not ended is omitted when
    ``require_complete`` is set, so a future end cannot leak in.
    ``starts`` must be sorted.
    """
    grid = np.asarray(grid_t, dtype=np.int64)
    out = np.full(len(grid), np.nan, dtype=np.float64)
    if not starts or len(grid) == 0:
        return out
    starts, ends, avails, categories = dedupe_intervals(
        starts, ends, avails, categories
    )
    acc = np.zeros(len(grid), dtype=np.float64)
    seen = np.zeros(len(grid), dtype=bool)
    left_edge = int(grid[0]) - STEP_SEC
    lookback = 0 if max_lookback_sec is None else int(max_lookback_sec)
    lo = bisect.bisect_left(starts, left_edge - lookback)
    hi = bisect.bisect_right(starts, min(int(cutoff_t), int(grid[-1])))
    for start, end, avail, category in zip(
        starts[lo:hi], ends[lo:hi], avails[lo:hi], categories[lo:hi]
    ):
        if int(avail) < 0 or int(avail) > int(cutoff_t):
            continue
        if not category_is_asleep(category):
            continue
        s = int(start)
        e = int(end) if int(end) >= s else s
        if s >= int(cutoff_t):
            continue
        if require_complete and e > int(cutoff_t):
            continue
        visible_end = e if e <= int(cutoff_t) else int(cutoff_t)
        if visible_end <= s:
            continue
        left = int(np.searchsorted(grid, s, side="right"))
        right = int(np.searchsorted(grid, visible_end, side="left"))
        for i in range(max(0, left), min(len(grid), right + 1)):
            right_edge = int(grid[i])
            bin_left = right_edge - STEP_SEC
            overlap = min(visible_end, right_edge) - max(s, bin_left)
            if overlap > 0:
                acc[i] += overlap / 60.0
                seen[i] = True
    out[seen] = acc[seen]
    return out


def order_categories_with_starts(
    starts: list[int], categories: list[str]
) -> list[str]:
    """Apply the same start-time sort ``_ordered_stream`` uses."""
    if len(categories) != len(starts):
        raise ValueError("Sleep categories must align with starts.")
    if any(starts[i] > starts[i + 1] for i in range(len(starts) - 1)):
        order = sorted(range(len(starts)), key=lambda i: starts[i])
        return [categories[i] for i in order]
    return list(categories)


def categories_for_packed_starts(
    starts: np.ndarray, categories: np.ndarray
) -> list[str]:
    """Match ``_pack_stream``: mergesort by start only when order breaks."""
    if starts.shape[0] != categories.shape[0]:
        raise ValueError("Sleep categories must align with starts.")
    if starts.size > 1 and bool(np.any(starts[1:] < starts[:-1])):
        order = np.argsort(starts, kind="mergesort")
        categories = categories[order]
    return [str(item) for item in categories.tolist()]
