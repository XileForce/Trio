"""Point-in-time rules for Phase 1.9 features.

Centered smoothers, forward fills, full-series normalization, future
peak confirmation, future-informed wavelets, and baselines fit on the
holdout are rejected before a feature is computed.
"""

from __future__ import annotations

import numpy as np

PROHIBITED = (
    "centered_transform",
    "forward_interpolation",
    "full_series_normalization",
    "future_peak",
    "future_wavelet",
    "holdout_baseline",
)


class CausalFeatureError(ValueError):
    """A feature definition would use information from after the cutoff."""


def assert_causal_transform(
    *,
    centered: bool = False,
    interpolation: str = "none",
    normalization: str = "trailing",
    peak: str = "trailing_observed",
    wavelet: str = "trailing_haar",
) -> None:
    """Reject transforms that need future samples or the full series."""
    if centered:
        raise CausalFeatureError("centered_transform")
    if interpolation in {"forward", "center"}:
        raise CausalFeatureError("forward_interpolation")
    if normalization in {"full_series", "holdout"}:
        raise CausalFeatureError("full_series_normalization")
    if peak in {"future_confirmed", "centered"}:
        raise CausalFeatureError("future_peak")
    if wavelet in {"future", "centered_full_series"}:
        raise CausalFeatureError("future_wavelet")


def assert_baseline_fit_excludes_holdout(
    fit_rows: np.ndarray, holdout_rows: np.ndarray
) -> int:
    """Return the overlap, which must be zero."""
    left = np.asarray(fit_rows, dtype=np.int64)
    right = np.asarray(holdout_rows, dtype=np.int64)
    if left.size == 0 or right.size == 0:
        return 0
    overlap = int(np.intersect1d(left, right).size)
    if overlap:
        raise CausalFeatureError("holdout_baseline")
    return overlap


def values_through_cutoff(
    values: np.ndarray, visible: np.ndarray, cutoff_index: int
) -> np.ndarray:
    """Copy the series and hide every sample after ``cutoff_index``.

    A sample marked invisible at this cutoff is also hidden, including
    a revision that arrives later or a duplicate that is not yet the
    selected point.
    """
    series = np.asarray(values, dtype=np.float64).copy()
    mask = np.asarray(visible, dtype=bool)
    if series.shape != mask.shape:
        raise CausalFeatureError("visibility mask does not match values")
    if cutoff_index < 0 or cutoff_index >= series.shape[0]:
        raise CausalFeatureError("cutoff is outside the series")
    series[cutoff_index + 1 :] = np.nan
    series[~mask] = np.nan
    return series
