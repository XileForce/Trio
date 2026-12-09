"""Tier budgets. Only tier D may run acceptance.

A is a smoke of the cache and the stage graph. B is a larger synthetic
development pass. C scores a warm prediction bundle and does not train.
D is the only acceptance path.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.phase110.prediction_cache import (
    PredictionCache,
    make_identity,
)
from ml_research.phase110.stages import StageGraph
from ml_research.phase110.stats_fast import ScoreWorkspace

_LIMITS = {"A": 30.0, "B": 60.0, "C": 60.0, "D": None}


def run_tier(tier: str, root: Path) -> dict[str, Any]:
    name = tier.upper()
    if name not in _LIMITS:
        raise ValueError(f"Unknown tier {tier}.")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if name == "A":
        detail = _smoke(root, rows=32)
    elif name == "B":
        detail = _smoke(root, rows=128)
    elif name == "C":
        detail = _warm_score(root)
    else:
        detail = _accept(root)
    elapsed = time.perf_counter() - started
    limit = _LIMITS[name]
    status = "HIT" if limit is None or elapsed < limit else "MISSED"
    return {
        "tier": name,
        "seconds": round(elapsed, 4),
        "budget_sec": limit,
        "status": status,
        **detail,
    }


def _smoke(root: Path, rows: int) -> dict[str, Any]:
    _publish_example(root / "predictions", rows)
    graph = StageGraph(root / "stages", _config(rows), allow_acceptance=False)
    result = graph.execute()
    return {
        "acceptance": result["acceptance"],
        "trained": "training" in result["executed"],
        "stages_executed": result["executed"],
    }


def _warm_score(root: Path) -> dict[str, Any]:
    cache = PredictionCache(root / "predictions")
    identity = _example_identity(32)
    loaded = cache.load(identity)
    if loaded is None:
        raise RuntimeError(
            "Tier C scores a warm cache. Prepare the bundle before scoring."
        )
    truth = np.load(root / "predictions" / "truth.npy")
    origins = np.arange(truth.shape[0], dtype=np.int64) * 300
    workspace = ScoreWorkspace(truth, origins, n_boot=40, seed=42)
    summary = workspace.summary("warm", loaded.median)
    return {
        "acceptance": "refused",
        "trained": False,
        "mae": summary["mae"],
        "cache_hits": cache.hits,
    }


def _accept(root: Path) -> dict[str, Any]:
    graph = StageGraph(root / "stages", _config(32), allow_acceptance=True)
    result = graph.execute()
    return {
        "acceptance": result["acceptance"],
        "trained": "training" in result["executed"],
        "stages_executed": result["executed"],
    }


def _publish_example(root: Path, rows: int) -> None:
    cache = PredictionCache(root)
    identity = _example_identity(rows)
    rng = np.random.default_rng(0)
    median = rng.normal(size=(rows, 4)).astype(np.float32)
    quantiles = np.stack(
        [median - 1.0, median, median + 1.0], axis=-1
    ).astype(np.float32)
    cache.store(identity, median, quantiles)
    truth = median + rng.normal(scale=0.1, size=median.shape).astype(np.float32)
    np.save(root / "truth.npy", truth)


def _example_identity(rows: int):
    return make_identity(
        model_identity="tier-synthetic",
        architecture="lstm_typed_step_v1",
        ordered_contract=["glucose", "glucose_observed"],
        data_fingerprint=f"rows-{rows}",
        preprocessing_id="phase110_tier_v1",
        normalization="zscore",
        ordered_origins=np.arange(rows, dtype=np.int64) * 300,
        partition="synthetic",
        missing_context_scenario="full",
        precision="float32",
        dependency_versions={"numpy": "test"},
        horizon=4,
        quantiles=(0.05, 0.5, 0.95),
    )


def _config(rows: int) -> dict[str, Any]:
    return {
        "snapshot": f"synthetic-{rows}",
        "causal": "trailing",
        "features": "retained",
        "partitions": "chronological",
        "incumbent": "phase19_baseline",
        "challenger": "not_promoted",
        "predictions": "stored",
        "ensemble": "equal",
        "calibration": "development",
        "metrics": "path",
        "report": "public",
        "acceptance": "tier-d-only",
    }
