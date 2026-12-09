"""Trajectory labels aligned to the existing glucose matcher.

Targets are observed glucose. A missing reading stays missing. Nothing
in this module writes a zero for a missing insulin or carbohydrate.
"""

from __future__ import annotations

import numpy as np

from ml_research.targets import _match_cgm_value

HORIZON_STEPS = 48
STEP_SECONDS = 300
MATCH_TOLERANCE_SECONDS = 150


def trajectory_targets(
    events: np.ndarray,
    values: np.ndarray,
    origins: np.ndarray,
    *,
    horizon: int = HORIZON_STEPS,
    step_seconds: int = STEP_SECONDS,
    tolerance_seconds: int = MATCH_TOLERANCE_SECONDS,
) -> np.ndarray:
    """Glucose at each future step. Ties keep the earlier candidate.

    ``events`` must be sorted. The tie rule matches ``_match_cgm_value``:
    a candidate replaces the current best only when it is strictly closer.
    """
    clock = np.asarray(events, dtype=np.int64)
    readings = np.asarray(values, dtype=np.float64)
    cuts = np.asarray(origins, dtype=np.int64)
    if clock.ndim != 1 or readings.shape != clock.shape:
        raise ValueError("Glucose events and values must be the same length.")
    if clock.size and np.any(np.diff(clock) < 0):
        raise ValueError("Glucose events must be sorted.")
    steps = np.arange(1, horizon + 1, dtype=np.int64)
    query = cuts[:, None] + steps[None, :] * int(step_seconds)
    flat = query.reshape(-1)
    pos = np.searchsorted(clock, flat, side="left")
    best_dt = np.full(flat.shape, int(tolerance_seconds) + 1, dtype=np.int64)
    best = np.full(flat.shape, np.nan, dtype=np.float64)
    n_events = int(clock.size)
    for delta in (-1, 0):
        cand = pos + delta
        valid = (cand >= 0) & (cand < n_events)
        distance = np.full(flat.shape, int(tolerance_seconds) + 1)
        distance[valid] = np.abs(clock[cand[valid]] - flat[valid])
        better = valid & (distance < best_dt)
        best_dt[better] = distance[better]
        best[better] = readings[cand[better]]
    return best.reshape(query.shape)


def assert_matches_reference(
    events: np.ndarray,
    values: np.ndarray,
    origins: np.ndarray,
    *,
    horizon: int = 4,
) -> None:
    """Raise when the vector path disagrees with the scalar matcher."""
    got = trajectory_targets(
        events, values, origins, horizon=horizon
    )
    clock = [int(item) for item in np.asarray(events)]
    readings = [float(item) for item in np.asarray(values)]
    for row, origin in enumerate(np.asarray(origins, dtype=np.int64)):
        for step in range(horizon):
            expected = _match_cgm_value(
                clock, readings, int(origin) + (step + 1) * STEP_SECONDS
            )
            left = got[row, step]
            if np.isnan(expected) and np.isnan(left):
                continue
            if not np.isfinite(expected) or abs(left - expected) > 1e-9:
                raise AssertionError("Trajectory matcher diverged.")
