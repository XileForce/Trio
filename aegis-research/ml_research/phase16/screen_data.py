"""Chronological dev windows for Wave 2. The holdout slice is not built.

Origins are chosen with the Phase 1 purge. Windows come from the same
causal binning as Chronos-3. Personal timestamps stay in memory and in
gitignored caches; summaries keep counts only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.evaluation import make_chronological_splits
from ml_research.foundation.context import build_chronos_input_window
from ml_research.privacy import assert_private_output_path

STEP_SEC = 300
HOLDOUT_BUILT = False


def candidate_origins(
    event_utc: np.ndarray,
    *,
    context_length: int,
    horizon: int,
    stride: int,
) -> np.ndarray:
    """Grid origins that have a full context and a full label horizon."""
    events = np.asarray(event_utc, dtype=np.int64)
    if events.size < 2:
        return np.empty(0, dtype=np.int64)
    grid = np.unique((events // STEP_SEC) * STEP_SEC)
    earliest = int(events[0]) + (context_length - 1) * STEP_SEC
    latest = int(events[-1]) - horizon * STEP_SEC
    keep = (grid >= earliest) & (grid <= latest)
    selected = grid[keep]
    if stride > 1:
        selected = selected[::stride]
    return selected.astype(np.int64, copy=False)


def split_origins(
    origins: np.ndarray,
    *,
    lookback_hours: float,
    horizon_hours: float,
    purge_gap_hours: float = 30.0,
) -> dict[str, Any]:
    """Train and dev masks. Holdout origins are dropped, not returned."""
    splits = make_chronological_splits(
        origins,
        purge_gap_hours=purge_gap_hours,
        max_lookback_hours=lookback_hours,
        max_horizon_hours=horizon_hours,
    )
    if HOLDOUT_BUILT:
        raise RuntimeError("Wave 2 must not build the frozen holdout.")
    return {
        "train": origins[splits.train_mask],
        "dev": origins[splits.cal_mask],
        "n_holdout_excluded": int(np.sum(splits.holdout_mask)),
        "n_purged": int(
            np.sum(~(splits.train_mask | splits.cal_mask | splits.holdout_mask))
        ),
    }


def subsample(origins: np.ndarray, cap: int | None) -> np.ndarray:
    if cap is None or origins.size <= cap:
        return origins
    index = np.linspace(0, origins.size - 1, cap).astype(np.int64)
    return origins[np.unique(index)]


def build_cgm_windows(
    tables: dict[str, Any],
    origins: np.ndarray,
    *,
    context_length: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal history, observation mask, and matured label horizon."""
    n = int(origins.shape[0])
    history = np.empty((n, context_length), dtype=np.float32)
    observed = np.empty((n, context_length), dtype=np.float32)
    labels = np.empty((n, horizon), dtype=np.float32)
    for i, origin in enumerate(origins):
        cutoff = int(origin)
        window = build_chronos_input_window(
            tables,
            cutoff,
            context_len=context_length,
            prediction_steps=horizon,
            covariate_mode="cgm_only",
        )
        target = np.asarray(window["target"], dtype=np.float32)
        history[i] = target
        observed[i] = np.isfinite(target).astype(np.float32)
        label_cutoff = cutoff + horizon * STEP_SEC
        future = build_chronos_input_window(
            tables,
            label_cutoff,
            context_len=horizon,
            prediction_steps=1,
            covariate_mode="cgm_only",
        )
        labels[i] = np.asarray(future["target"], dtype=np.float32)
    return history, observed, labels


def relative_age_days(origins: np.ndarray, dev_start: int) -> np.ndarray:
    """Days before the first dev origin. Not a clock time."""
    return (int(dev_start) - origins.astype(np.float64)) / 86400.0


def history_mask(
    age_days: np.ndarray,
    split: np.ndarray,
    strategy: str,
    regime: np.ndarray | None = None,
    regime_name: str | None = None,
) -> np.ndarray:
    """Boolean row mask for a prespecified training-history strategy.

    ``split`` is 0 for train and 1 for dev. Dev rows are never selected.
    """
    train = np.asarray(split) == 0
    age = np.asarray(age_days, dtype=np.float64)
    if strategy == "full":
        return train
    if strategy == "recent_12m":
        return train & (age <= 365.0)
    if strategy == "recent_6m":
        return train & (age <= 182.0)
    if strategy == "recent_3m":
        return train & (age <= 91.0)
    if strategy == "pretrain_older":
        return train & (age > 91.0)
    if strategy == "adapt_recent_3m":
        return train & (age <= 91.0)
    if strategy == "recency_weighted":
        return train
    if strategy == "regime":
        if regime is None or not regime_name:
            return np.zeros(train.shape, dtype=bool)
        return train & (np.asarray(regime) == regime_name)
    raise ValueError(f"Unknown training-history strategy: {strategy}")


def recency_weights(
    age_days: np.ndarray, half_life_days: float = 90.0
) -> np.ndarray:
    age = np.asarray(age_days, dtype=np.float64)
    return np.exp(-np.maximum(age, 0.0) / half_life_days).astype(np.float32)


def sufficiency(
    observed: np.ndarray,
    age_days: np.ndarray,
    regime: np.ndarray,
    selected: np.ndarray,
) -> dict[str, Any]:
    """Counts only. No timestamps."""
    mask = np.asarray(selected, dtype=bool)
    n = int(np.sum(mask))
    if n == 0:
        return {"n_windows": 0, "status": "INSUFFICIENT"}
    age = np.asarray(age_days, dtype=np.float64)[mask]
    order = np.argsort(age)
    age_sorted = age[order]
    gaps = np.diff(age_sorted)
    episodes = 1 + int(np.sum(gaps > 0.25))
    day_ids = np.floor(age).astype(np.int64)
    names, counts = np.unique(np.asarray(regime)[mask], return_counts=True)
    coverage = {str(name): int(count) for name, count in zip(names, counts)}
    obs = np.asarray(observed, dtype=np.float32)[mask]
    return {
        "n_windows": n,
        "unique_duration_days": round(float(np.max(age) - np.min(age)), 2),
        "independent_days": int(len(np.unique(day_ids))),
        "contextual_episodes": episodes,
        "regime_coverage": coverage,
        "missingness": round(float(1.0 - np.mean(obs)), 4),
        "status": "OK" if n >= 32 else "THIN",
    }


def endpoint_scores(labels: np.ndarray, point: np.ndarray) -> dict[str, Any]:
    """MAE, RMSE, and bias at 30/60/120/180/240 minutes."""
    minutes = (30, 60, 120, 180, 240)
    out: dict[str, Any] = {}
    y = np.asarray(labels, dtype=np.float64)
    pred = np.asarray(point, dtype=np.float64)
    for minute in minutes:
        step = minute // 5 - 1
        key = f"min_{minute}"
        if step >= y.shape[1] or step >= pred.shape[1]:
            out[key] = {"status": "NOT_PROVIDED"}
            continue
        truth = y[:, step]
        hat = pred[:, step]
        ok = np.isfinite(truth) & np.isfinite(hat)
        if not np.any(ok):
            out[key] = {"status": "INSUFFICIENT_DATA", "n": 0}
            continue
        err = hat[ok] - truth[ok]
        out[key] = {
            "status": "SCORED",
            "n": int(np.sum(ok)),
            "mae": round(float(np.mean(np.abs(err))), 4),
            "rmse": round(float(np.sqrt(np.mean(err**2))), 4),
            "bias": round(float(np.mean(err)), 4),
        }
    return out


def last_observed(history: np.ndarray, observed: np.ndarray) -> np.ndarray:
    values = np.asarray(history, dtype=np.float64)
    mask = np.asarray(observed, dtype=np.float64) > 0.0
    out = np.full(values.shape[0], np.nan, dtype=np.float64)
    for i in range(values.shape[0]):
        idx = np.flatnonzero(mask[i])
        if idx.size:
            out[i] = values[i, idx[-1]]
    return out


def persistence_path(
    history: np.ndarray, observed: np.ndarray, horizon: int
) -> np.ndarray:
    last = last_observed(history, observed)
    return np.repeat(last[:, None], horizon, axis=1)


def damped_path(
    history: np.ndarray,
    observed: np.ndarray,
    horizon: int,
    damp: float = 0.85,
) -> np.ndarray:
    """Extrapolate the last 15 minutes, damped every 15 minutes."""
    values = np.asarray(history, dtype=np.float64)
    mask = np.asarray(observed, dtype=np.float64) > 0.0
    path = np.full((values.shape[0], horizon), np.nan, dtype=np.float64)
    steps = np.arange(1, horizon + 1, dtype=np.float64)
    decay = np.power(damp, steps / 3.0)
    for i in range(values.shape[0]):
        idx = np.flatnonzero(mask[i])
        if idx.size == 0:
            continue
        last = values[i, idx[-1]]
        if idx.size >= 4:
            roc = (values[i, idx[-1]] - values[i, idx[-4]]) / 3.0
        else:
            roc = 0.0
        path[i] = last + roc * steps * decay
    return path


def write_private_json(path: Path, payload: dict[str, Any]) -> None:
    dest = assert_private_output_path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(payload, indent=2, default=_json), encoding="utf-8"
    )


def _json(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value)}")


def assert_no_personal_markers(payload: dict[str, Any]) -> None:
    """Summaries must not carry clock times or a user profile path."""
    blob = json.dumps(payload, default=_json)
    lowered = blob.lower()
    if "c:\\users\\" in lowered or "/users/" in lowered:
        raise ValueError("Summary contains a user profile path.")
    if "event_utc" in lowered or "origin_utc" in lowered:
        raise ValueError("Summary contains raw origin timestamps.")
