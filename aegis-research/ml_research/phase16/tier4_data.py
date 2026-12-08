"""Holdout windows and read-only Phase 1.5 incumbent alignment.

This module builds the Wave 2 holdout that the dev screen counted and
discarded. It reads Phase 1.5 caches. It does not rewrite them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.evaluation import make_chronological_splits
from ml_research.foundation.schedule import (
    evaluation_index_sets,
    split_selection_and_calibration,
)
from ml_research.phase16.screen_data import (
    build_cgm_windows,
    candidate_origins,
)

CONTEXT = 288
HORIZON = 48
STEP_SEC = 300
PROTECTED_RELATIVE: tuple[str, ...] = (
    "data_local/freeze/phase15_epoch",
    "data_local/cache/chronos3",
    "data_local/cache/phase15_holdout",
    "data_local/cache/phase15_dev",
    "models_local/frozen_phase1_3",
    "models_local/chronos-3-mini",
    "models_local/epochs/phase1_4_selected_research_candidates",
)


def count_files(root: Path, relative: str) -> int:
    path = root / relative
    if not path.exists():
        return -1
    return sum(1 for item in path.rglob("*") if item.is_file())


def protected_counts(root: Path) -> dict[str, int]:
    return {rel: count_files(root, rel) for rel in PROTECTED_RELATIVE}


def holdout_origins(event_utc: np.ndarray) -> np.ndarray:
    """Stride-6 origins in the Wave 2 holdout. Train and dev are dropped."""
    origins = candidate_origins(
        event_utc,
        context_length=CONTEXT,
        horizon=HORIZON,
        stride=6,
    )
    splits = make_chronological_splits(
        origins,
        purge_gap_hours=30.0,
        max_lookback_hours=CONTEXT * 5 / 60.0,
        max_horizon_hours=HORIZON * 5 / 60.0,
    )
    return np.asarray(origins[splits.holdout_mask], dtype=np.int64)


def rows_ok(observed: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Same eligibility rule as the Wave 2 dev screen."""
    recent = observed[:, -12:].sum(axis=1) >= 6
    primary = np.isfinite(labels[:, 5]) & np.isfinite(labels[:, 11])
    return recent & primary


def build_holdout_windows(
    tables: dict[str, Any], origins: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return build_cgm_windows(
        tables,
        origins,
        context_length=CONTEXT,
        horizon=HORIZON,
    )


def phase15_finalist_join(
    cutoffs: np.ndarray,
    *,
    purge_gap_hours: float = 30.0,
    train_frac: float = 0.60,
    cal_frac: float = 0.20,
) -> dict[str, Any]:
    """Index order used by the Phase 1.5 finalist Chronos cache.

    The cached quantile row ``i`` belongs to ``joined_index[i]``. Rows at
    or after ``holdout_row_start`` are the historical holdout.
    """
    splits = make_chronological_splits(
        cutoffs,
        purge_gap_hours=purge_gap_hours,
        train_frac=train_frac,
        cal_frac=cal_frac,
    )
    selection_mask, interval_mask = split_selection_and_calibration(
        cutoffs, splits.cal_mask
    )
    _context_mask, weight_mask = split_selection_and_calibration(
        cutoffs, selection_mask
    )
    sets = evaluation_index_sets(
        np.flatnonzero(splits.holdout_mask),
        np.flatnonzero(weight_mask),
        np.flatnonzero(interval_mask),
        "finalist",
        max_eval_windows=10**9,
        screening_windows=10**9,
    )
    pieces = [
        np.asarray(sets[name], dtype=np.int64)
        for name in ("selection", "calibration", "holdout")
        if len(sets[name])
    ]
    joined = (
        np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int64)
    )
    holdout_start = int(len(sets["selection"]) + len(sets["calibration"]))
    return {
        "joined_index": joined,
        "holdout_row_start": holdout_start,
        "holdout_index": np.asarray(sets["holdout"], dtype=np.int64),
        "train_mask": np.asarray(splits.train_mask, dtype=bool),
        "spans": {
            "selection": int(len(sets["selection"])),
            "calibration": int(len(sets["calibration"])),
            "holdout": int(len(sets["holdout"])),
        },
    }


def align_holdout_quantiles(
    query_cutoffs: np.ndarray,
    joined_cutoffs: np.ndarray,
    quantiles: np.ndarray,
    holdout_row_start: int,
) -> np.ndarray:
    """Copy cached quantiles only when the cutoff is a holdout row.

    Selection and calibration rows are left as NaN so a development
    prediction cannot be reused as a holdout score.
    """
    query = np.asarray(query_cutoffs, dtype=np.int64)
    joined = np.asarray(joined_cutoffs, dtype=np.int64)
    quant = np.asarray(quantiles)
    if quant.shape[0] != joined.shape[0]:
        raise ValueError(
            f"Quantile rows {quant.shape[0]} do not match {joined.shape[0]}"
        )
    out = np.full((query.shape[0],) + quant.shape[1:], np.nan, dtype=np.float64)
    if joined.size == 0 or query.size == 0:
        return out
    order = np.argsort(joined)
    sorted_times = joined[order]
    pos = np.searchsorted(sorted_times, query)
    valid = pos < sorted_times.shape[0]
    matched = np.zeros(query.shape[0], dtype=bool)
    matched[valid] = sorted_times[pos[valid]] == query[valid]
    source = np.full(query.shape[0], -1, dtype=np.int64)
    source[matched] = order[pos[matched]]
    keep = matched & (source >= int(holdout_row_start))
    out[keep] = quant[source[keep]]
    return out


def slice_named_columns(
    matrix: np.ndarray,
    all_names: list[str],
    wanted: list[str],
) -> np.ndarray:
    index = {name: i for i, name in enumerate(all_names)}
    missing = [name for name in wanted if name not in index]
    if missing:
        raise KeyError(f"Feature cache is missing {missing}")
    cols = [index[name] for name in wanted]
    return np.asarray(matrix)[:, cols]


def cohort_masks(
    regime: np.ndarray, wearable_hit: np.ndarray
) -> dict[str, np.ndarray]:
    """CGM-only, contextual, insulin-observed, and Trio-era masks."""
    labels = np.asarray(regime)
    wear = np.asarray(wearable_hit, dtype=bool)
    insulin = np.isin(
        labels,
        ("TRIO_ERA", "LOOP_ERA", "MIXED_CONTROLLER_INSULIN"),
    )
    trio = labels == "TRIO_ERA"
    full = np.ones(labels.shape[0], dtype=bool)
    return {
        "full_matched": full,
        "trio_era": trio,
        "contextual": wear,
        "insulin_observed": insulin,
        "cgm_only": ~wear & ~insulin,
    }


def wearable_hits(
    origins: np.ndarray, wearable_starts: np.ndarray, lookback_sec: int = 21600
) -> np.ndarray:
    """True when a wearable interval starts in the trailing lookback."""
    starts = np.asarray(wearable_starts, dtype=np.int64)
    query = np.asarray(origins, dtype=np.int64)
    if starts.size == 0:
        return np.zeros(query.shape[0], dtype=bool)
    order = np.sort(starts)
    out = np.zeros(query.shape[0], dtype=bool)
    for i, origin in enumerate(query):
        hi = int(np.searchsorted(order, int(origin), side="right"))
        lo = int(
            np.searchsorted(
                order, int(origin) - int(lookback_sec), side="left"
            )
        )
        out[i] = hi > lo
    return out


def cache_key_for_freeze(
    data_fingerprint: str,
    tables_fingerprint: str,
    config: Any,
    scenario: Any,
    cutoffs: np.ndarray,
    code_version: str,
) -> str:
    """Read-only key. Matches ``build_or_load_cached_features`` on a hit."""
    from ml_research.cache import compute_feature_cache_key

    return compute_feature_cache_key(
        f"{data_fingerprint}:{tables_fingerprint}",
        config,
        scenario,
        None,
        cutoffs,
        code_version=code_version,
    )


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def locate_feature_matrix(research_root: Path) -> dict[str, Any]:
    """Find the Phase 1.5 feature cache. Does not build a new one."""
    from ml_research.availability import (
        SCENARIO_C1_NEAR_RT,
        apply_availability_scenario,
    )
    from ml_research.config import load_config
    from ml_research.foundation.schedule import (
        build_prespecified_prediction_schedule,
    )
    from ml_research.ingest import load_processed_tables
    from ml_research.provenance import compute_dataset_fingerprint

    root = Path(research_root)
    freeze_path = (
        root
        / "data_local"
        / "freeze"
        / "phase15_epoch"
        / "freeze_manifest.json"
    )
    freeze = read_json(freeze_path)
    tables = load_processed_tables(root / "data_local" / "processed")
    events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    schedule = build_prespecified_prediction_schedule(
        int(events[0]), int(events[-1])
    )
    raw_fp = compute_dataset_fingerprint(tables)
    projected = apply_availability_scenario(tables, SCENARIO_C1_NEAR_RT)
    projected_fp = compute_dataset_fingerprint(projected)
    key = cache_key_for_freeze(
        raw_fp,
        projected_fp,
        load_config(),
        SCENARIO_C1_NEAR_RT,
        schedule,
        str(freeze["feature_code_version"]),
    )
    path = root / "data_local" / "cache" / f"features_{key}.npz"
    meta = path.with_name(f"{path.stem}.meta.json")
    if not path.is_file() or not meta.is_file():
        return {
            "status": "miss",
            "key": key,
            "n_schedule": int(schedule.shape[0]),
        }
    payload = read_json(meta)
    return {
        "status": "hit",
        "key": key,
        "n_schedule": int(schedule.shape[0]),
        "n_names": len(payload.get("feature_names") or []),
        "code_version": payload.get("code_version"),
        "path_name": path.name,
    }
