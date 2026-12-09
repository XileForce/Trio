"""Training histories that share one later evaluation period.

The calibration slice and the stride-1 holdout are fixed before any
history, stride, or adaptation choice. Trailing regime files from the
Wave 1 materialization run through the end of the series, so they
overlap that holdout and are not training masks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ml_research.evaluation import make_chronological_splits

HISTORY_DAYS: dict[str, float | None] = {
    "recent_60d": 60.0,
    "recent_3m": 91.0,
    "recent_6m": 182.0,
    "recent_12m": 365.0,
    "full": None,
    "pretrain_older_60d": None,
}
PURGE_SECONDS = 30 * 3600
EPISODE_GAP_SECONDS = 6 * 3600


@dataclass(frozen=True)
class Cohort:
    """Parent-row splits. Row indexes point into the stride-1 tensor."""

    origins: np.ndarray
    split: np.ndarray
    age_days: np.ndarray

    @property
    def holdout_rows(self) -> np.ndarray:
        return np.flatnonzero(self.split == 2).astype(np.int64)

    @property
    def calibration_rows(self) -> np.ndarray:
        return np.flatnonzero(self.split == 1).astype(np.int64)

    @property
    def train_rows(self) -> np.ndarray:
        return np.flatnonzero(self.split == 0).astype(np.int64)


def cohort_from_origins(origins: np.ndarray) -> Cohort:
    """Build the fixed split. Holdout rows never enter a training mask."""
    vector = np.asarray(origins, dtype=np.int64)
    if vector.ndim != 1 or len(vector) < 10:
        raise ValueError("Origin vector is too short to split.")
    splits = make_chronological_splits(vector)
    split = np.full(len(vector), 3, dtype=np.int8)
    split[splits.train_mask] = 0
    split[splits.cal_mask] = 1
    split[splits.holdout_mask] = 2
    cal_rows = np.flatnonzero(splits.cal_mask)
    if cal_rows.size == 0:
        raise ValueError("Calibration split is empty.")
    dev_start = int(vector[int(cal_rows[0])])
    age = (dev_start - vector.astype(np.float64)) / 86400.0
    return Cohort(origins=vector, split=split, age_days=age)


def history_mask(cohort: Cohort, strategy: str) -> np.ndarray:
    """Train-split mask for one prespecified history. Dev rows stay out."""
    if strategy not in HISTORY_DAYS and strategy != "pretrain_older_60d":
        raise ValueError(f"Unknown training history: {strategy}")
    train = cohort.split == 0
    age = cohort.age_days
    if strategy == "full":
        return train
    if strategy == "pretrain_older_60d":
        return train & (age > 60.0)
    limit = HISTORY_DAYS[strategy]
    if limit is None:
        raise ValueError(f"History {strategy} has no day limit.")
    return train & (age <= float(limit))


def apply_stride(
    rows: np.ndarray, origins: np.ndarray, stride: int
) -> np.ndarray:
    """Every ``stride``-th row in time order. The row set stays a subset."""
    if stride < 1:
        raise ValueError("Stride must be positive.")
    chosen = np.asarray(rows, dtype=np.int64)
    if chosen.size == 0 or stride == 1:
        return chosen
    times = np.asarray(origins, dtype=np.int64)[chosen]
    order = np.argsort(times, kind="mergesort")
    return np.ascontiguousarray(chosen[order][::stride])


def history_rows(
    cohort: Cohort, strategy: str, stride: int
) -> np.ndarray:
    rows = np.flatnonzero(history_mask(cohort, strategy))
    return apply_stride(rows, cohort.origins, stride)


def inner_fit_validation(
    rows: np.ndarray,
    origins: np.ndarray,
    *,
    val_fraction: float = 0.12,
    purge_seconds: int = PURGE_SECONDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Latest slice for early stopping, with a purge ahead of it.

    The returned fit rows exclude that slice. Callers keep the
    calibration period and the holdout out of both pieces.
    """
    chosen = np.asarray(rows, dtype=np.int64)
    if chosen.size < 80:
        raise ValueError("Training history is too small to purge.")
    times = np.asarray(origins, dtype=np.int64)[chosen]
    order = np.argsort(times, kind="mergesort")
    chosen = chosen[order]
    times = times[order]
    n_val = max(32, int(round(len(chosen) * val_fraction)))
    n_val = min(n_val, len(chosen) // 4)
    boundary = int(times[-n_val])
    fit_rows = chosen[:-n_val]
    fit_times = times[:-n_val]
    keep = fit_times <= boundary - int(purge_seconds)
    if int(np.sum(keep)) < 64:
        keep = fit_times <= boundary - 3600
    if int(np.sum(keep)) < 64:
        raise ValueError("Purge removed the fit set.")
    return fit_rows[keep], chosen[-n_val:]


def diversity(origins: np.ndarray, rows: np.ndarray) -> dict[str, int | float]:
    """Window count, distinct days, and gap-separated episodes."""
    chosen = np.asarray(rows, dtype=np.int64)
    n = int(chosen.size)
    if n == 0:
        return {
            "n_windows": 0,
            "independent_days": 0,
            "episodes_gap_6h": 0,
            "span_days": 0.0,
        }
    times = np.sort(np.asarray(origins, dtype=np.int64)[chosen])
    days = np.unique(times // 86400)
    gaps = np.diff(times)
    episodes = 1 + int(np.sum(gaps > EPISODE_GAP_SECONDS))
    span = float(times[-1] - times[0]) / 86400.0
    return {
        "n_windows": n,
        "independent_days": int(days.size),
        "episodes_gap_6h": episodes,
        "span_days": round(span, 2),
    }


def fixed_subsample(rows: np.ndarray, cap: int) -> np.ndarray:
    """Evenly spaced rows. The same indexes are reused for every context."""
    chosen = np.asarray(rows, dtype=np.int64)
    if cap < 1:
        raise ValueError("Subsample cap must be positive.")
    if chosen.size <= cap:
        return chosen
    pick = np.linspace(0, chosen.size - 1, cap).astype(np.int64)
    return chosen[np.unique(pick)]


def rows_overlap(left: np.ndarray, right: np.ndarray) -> int:
    if left.size == 0 or right.size == 0:
        return 0
    return int(np.intersect1d(left, right).size)
