"""Recompute the short-horizon pair from checksum-verified arrays.

Legacy Wave 3 files are not phase110 content-addressed hits. A missing
checksum is unverified and is not scored. The incumbent is not retrained.
Personal series stay on the local disk; the printed object is counts and
rounded errors only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.manifest import sha256_file
from ml_research.phase17.provenance_cache import hash_ordered_origins
from ml_research.phase18.cohorts import cohort_from_origins
from ml_research.phase18.paired import row_path_mae
from ml_research.phase19.graph import predict_blend
from ml_research.phase19.wave3_metrics import score_path
from ml_research.phase110.paired_match import matched_paired_comparison

PUBLISHED_SHORT_MAE = 18.4492
PUBLISHED_ENSEMBLE_MAE = 27.4101
PUBLISHED_MISLEADING = 8.9155
_TOLERANCE = 0.00015


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def _require_sha(path: Path) -> str:
    stamp = path.with_suffix(".sha256")
    if not stamp.is_file():
        raise RuntimeError(f"Missing checksum for {path.name}.")
    digest = sha256_file(path)
    claimed = stamp.read_text(encoding="utf-8").strip()
    if claimed != digest:
        raise RuntimeError(f"Checksum failed for {path.name}.")
    return digest


def _require_manifest(path: Path) -> dict[str, Any]:
    sidecar = path.with_suffix(".manifest.json")
    if not sidecar.is_file():
        raise RuntimeError(f"Missing provenance manifest for {path.name}.")
    manifest = json.loads(sidecar.read_text(encoding="utf-8"))
    digest = sha256_file(path)
    if manifest.get("content_sha256") != digest:
        raise RuntimeError(f"Provenance checksum failed for {path.name}.")
    return manifest


def _load_origins(root: Path) -> np.ndarray:
    import pyarrow.parquet as pq

    from ml_research.phase16.screen_data import candidate_origins

    events = pq.read_table(
        root / "data_local" / "processed" / "cgm.parquet",
        columns=["event_utc"],
    ).column("event_utc").to_numpy()
    return candidate_origins(
        events, context_length=288, horizon=48, stride=1
    )


def _public_pair(block: dict[str, Any]) -> dict[str, Any]:
    interval = block.get("time_aware_ci") or {}
    return {
        "status": block.get("status"),
        "shared_steps": block.get("shared_steps"),
        "unequal_paths_not_compared": block.get(
            "unequal_paths_not_compared"
        ),
        "full_path_compared": False,
        "n_cells": (block.get("cell_weighted") or {}).get("n_cells"),
        "cell_weighted_improvement_mgdl": (
            block.get("cell_weighted") or {}
        ).get("improvement_mgdl"),
        "cell_weighted_model_mae": (block.get("cell_weighted") or {}).get(
            "model_mae"
        ),
        "cell_weighted_baseline_mae": (block.get("cell_weighted") or {}).get(
            "baseline_mae"
        ),
        "n_origins": (block.get("origin_weighted") or {}).get("n_origins"),
        "origin_weighted_improvement_mgdl": (
            block.get("origin_weighted") or {}
        ).get("improvement_mgdl"),
        "origin_weighted_model_mae": (block.get("origin_weighted") or {}).get(
            "model_mae"
        ),
        "origin_weighted_baseline_mae": (
            block.get("origin_weighted") or {}
        ).get("baseline_mae"),
        "elapsed_6h_low": interval.get("ci95_lo"),
        "elapsed_6h_high": interval.get("ci95_hi"),
        "elapsed_6h_status": interval.get("status"),
        "per_horizon": {
            key: {
                "n": value.get("n"),
                "model_mae": value.get("model_mae"),
                "baseline_mae": value.get("baseline_mae"),
                "improvement_mgdl": value.get("improvement_mgdl"),
                "elapsed_6h_low": (value.get("time_aware_ci") or {}).get(
                    "ci95_lo"
                ),
                "elapsed_6h_high": (value.get("time_aware_ci") or {}).get(
                    "ci95_hi"
                ),
            }
            for key, value in (block.get("per_horizon") or {}).items()
        },
    }


def correct(root: Path | None = None) -> dict[str, Any]:
    """Return the matched pair, or an unverified status. Does not train."""
    base = _root() if root is None else Path(root)
    cache = base / "data_local" / "cache"
    wave3 = cache / "phase19_wave3" / "predictions"
    broad_path = wave3 / "broad_lgbm_holdout.npy"
    recent_path = wave3 / "recent_lgbm_holdout.npy"
    incumbent_path = cache / "phase18_wave3" / "incumbent_holdout.npy"
    lstm_path = (
        cache
        / "phase18_wave2"
        / "predictions"
        / "961ecc9508824c7d1a6944097614a49626d824af5b0bd7c5ef90ece8a3da92de.npy"
    )
    weights_path = (
        base / "models_local" / "phase19_wave3" / "baseline_blend_weights.npy"
    )
    targets_path = cache / "phase18_wave2" / "targets.npy"
    required = (
        broad_path,
        recent_path,
        incumbent_path,
        lstm_path,
        weights_path,
        targets_path,
    )
    if any(not path.is_file() for path in required):
        return {
            "status": "UNVERIFIED",
            "reason": "A stored prediction file is not on this machine.",
            "content_addressed_hit": False,
            "retrained": False,
        }
    broad_sha = _require_sha(broad_path)
    recent_sha = _require_sha(recent_path)
    incumbent_sha = _require_sha(incumbent_path)
    lstm_manifest = _require_manifest(lstm_path)
    target_meta_path = targets_path.with_suffix(".json")
    target_meta = json.loads(target_meta_path.read_text(encoding="utf-8"))
    if target_meta.get("sha256") != sha256_file(targets_path):
        raise RuntimeError("Target cache checksum failed.")
    origins = _load_origins(base)
    if hash_ordered_origins(origins) != target_meta.get("origin_hash"):
        raise RuntimeError("Target cache is not this origin vector.")
    holdout = cohort_from_origins(origins).holdout_rows
    if lstm_manifest.get("ordered_origins_sha256") != hash_ordered_origins(
        origins[holdout]
    ):
        raise RuntimeError("LSTM cache is not the holdout origin vector.")
    truth = np.asarray(np.load(targets_path)[holdout], dtype=np.float64)
    broad = np.asarray(np.load(broad_path), dtype=np.float64)
    recent = np.asarray(np.load(recent_path), dtype=np.float64)
    weights = np.asarray(np.load(weights_path), dtype=np.float64)
    parent = predict_blend(broad, recent, weights)
    lstm = np.asarray(np.load(lstm_path), dtype=np.float64)
    if parent.shape != lstm.shape or parent.shape[0] != truth.shape[0]:
        raise RuntimeError("Stored forecast shapes do not match the holdout.")
    ensemble = 0.5 * (parent + lstm)
    short = np.asarray(np.load(incumbent_path), dtype=np.float64)
    if short.shape[0] != truth.shape[0]:
        raise RuntimeError("Short-horizon cache is not the holdout.")
    short_mae = score_path(truth, short)["path"]["mae"]
    ensemble_mae = score_path(truth, ensemble)["path"]["mae"]
    if short_mae is None or ensemble_mae is None:
        raise RuntimeError("Stored forecasts did not score.")
    if abs(float(short_mae) - PUBLISHED_SHORT_MAE) > _TOLERANCE:
        return _unverified("short-horizon MAE did not reproduce", short_mae)
    if abs(float(ensemble_mae) - PUBLISHED_ENSEMBLE_MAE) > _TOLERANCE:
        return _unverified("ensemble MAE did not reproduce", ensemble_mae)
    hold_origins = origins[holdout]
    misleading = _misleading(truth, ensemble, short, hold_origins)
    matched = matched_paired_comparison(
        truth,
        short,
        ensemble,
        hold_origins,
        n_boot=400,
        seed=42,
    )
    return {
        "status": "VERIFIED_FILE_CHECKSUM",
        "content_addressed_hit": False,
        "phase110_cache_hit": False,
        "retrained": False,
        "calibration_refit": False,
        "gate_1c": "PROSPECTIVE_VALIDATION_PENDING",
        "published_short_path_mae": PUBLISHED_SHORT_MAE,
        "reproduced_short_path_mae": short_mae,
        "published_ensemble_path_mae": PUBLISHED_ENSEMBLE_MAE,
        "reproduced_ensemble_path_mae": ensemble_mae,
        "misleading_unequal_path_reproduced": misleading,
        "published_misleading_improvement": PUBLISHED_MISLEADING,
        "matched": _public_pair(matched),
        "checksums": {
            "broad_lgbm_holdout": broad_sha,
            "recent_lgbm_holdout": recent_sha,
            "incumbent_holdout": incumbent_sha,
            "baseline_lstm_content": lstm_manifest.get("content_sha256"),
        },
    }


def _misleading(
    truth: np.ndarray,
    ensemble: np.ndarray,
    short: np.ndarray,
    origins: np.ndarray,
) -> dict[str, Any]:
    """The published subtraction. It is recorded only to show it reproduced."""
    from ml_research.phase18.paired import time_block_ci

    left = row_path_mae(truth, ensemble)
    right = row_path_mae(truth, short)
    shared = np.isfinite(left) & np.isfinite(right)
    delta = np.full(left.shape[0], np.nan, dtype=np.float64)
    delta[shared] = left[shared] - right[shared]
    interval = time_block_ci(
        delta, origins, 6 * 3600, n_boot=400, seed=42
    )
    improvement = round(float(np.mean(delta[shared])), 4)
    return {
        "label": "UNEQUAL_PATH_NOT_A_SKILL_CLAIM",
        "improvement_mgdl": improvement,
        "matches_published": abs(improvement - PUBLISHED_MISLEADING)
        <= _TOLERANCE,
        "elapsed_6h_low": interval.get("ci95_lo"),
        "elapsed_6h_high": interval.get("ci95_hi"),
        "n_origins": int(np.sum(shared)),
    }


def _unverified(reason: str, value: float | None) -> dict[str, Any]:
    return {
        "status": "UNVERIFIED",
        "reason": reason,
        "observed_mae": value,
        "content_addressed_hit": False,
        "retrained": False,
    }


def main() -> int:
    payload = correct()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload.get("status") != "UNVERIFIED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
