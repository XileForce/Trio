"""Immutable Phase 1.6 freeze epoch and synthetic future readiness.

Phase 1.3 and Phase 1.5 epochs are not opened for writing. Personalized
weights stay under the private epoch directory. The future check uses a
synthetic series after the embargo and does not read the holdout.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.foundation.restoration import assert_epoch_writable
from ml_research.manifest import sha256_file
from ml_research.privacy import assert_private_output_path

EPOCH_ID = "phase16_epoch"
MANIFEST_NAME = "freeze_manifest.json"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.floating):
        number = float(value)
        return None if not np.isfinite(number) else number
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def hash_files(paths: dict[str, Path]) -> dict[str, str]:
    return {name: sha256_file(path) for name, path in paths.items()}


def write_phase16_epoch(
    epoch_dir: str | Path,
    manifest: dict[str, Any],
    *,
    allow_public_synthetic: bool = False,
) -> Path:
    """Create the epoch once. A second call raises ``FileExistsError``."""
    root = assert_private_output_path(
        epoch_dir, allow_public_synthetic=allow_public_synthetic
    )
    assert_epoch_writable(root, str(manifest.get("epoch_id") or EPOCH_ID))
    root.mkdir(parents=True, exist_ok=True)
    payload = _jsonable(dict(manifest))
    payload["epoch_id"] = EPOCH_ID
    payload["prohibited_for_treatment"] = True
    payload["historical_holdout_is_not_prospective"] = True
    path = root / MANIFEST_NAME
    if path.exists():
        raise FileExistsError(f"Freeze epoch already exists: {path}")
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def verify_manifest_hashes(
    epoch_dir: str | Path, research_root: str | Path | None = None
) -> dict[str, Any]:
    """Recompute every listed file hash. A mismatch blocks the epoch."""
    root = Path(epoch_dir)
    path = root / MANIFEST_NAME
    if not path.exists():
        return {
            "status": "BLOCKED",
            "passed": False,
            "detail": "missing manifest",
        }
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("prohibited_for_treatment") is not True:
        return {
            "status": "BLOCKED",
            "passed": False,
            "detail": "prohibited_for_treatment is not true",
        }
    mismatches: list[str] = []
    checked = 0
    for name, digest in (manifest.get("files") or {}).items():
        target = root / str(name)
        checked += 1
        if not target.is_file() or sha256_file(target) != digest:
            mismatches.append(str(name))
    base = None if research_root is None else Path(research_root)
    for rel, digest in (manifest.get("external_hashes") or {}).items():
        checked += 1
        target = Path(rel)
        if not target.is_file() and base is not None:
            target = base / rel
        if not target.is_file() or sha256_file(target) != digest:
            mismatches.append(str(rel))
    passed = not mismatches and checked > 0
    return {
        "status": "PASS" if passed else "BLOCKED",
        "passed": passed,
        "checked": checked,
        "mismatches": mismatches,
    }


def probe_max_abs(
    stored: dict[str, Any], recomputed: dict[str, Any]
) -> float:
    worst = 0.0
    for key in ("point", "lo", "hi"):
        left = np.asarray(stored[key], dtype=np.float64)
        right = np.asarray(recomputed[key], dtype=np.float64)
        if left.shape != right.shape:
            return float("inf")
        both_nan = np.isnan(left) & np.isnan(right)
        if np.any(np.isnan(left) ^ np.isnan(right)):
            return float("inf")
        if np.all(both_nan):
            continue
        gap = float(np.max(np.abs(left[~both_nan] - right[~both_nan])))
        worst = max(worst, gap)
    return worst


def restoration_result(max_abs: float, atol: float = 1e-5) -> dict[str, Any]:
    passed = bool(np.isfinite(max_abs) and max_abs < atol)
    return {
        "status": "PASS" if passed else "BLOCKED",
        "passed": passed,
        "max_abs_diff": None if not np.isfinite(max_abs) else float(max_abs),
    }


def synthetic_future_cutoffs(embargo_epoch: int, n: int = 64) -> np.ndarray:
    """Grid strictly after the embargo. Values are not health measurements."""
    start = (int(embargo_epoch) // 300 + 1) * 300
    return start + np.arange(int(n), dtype=np.int64) * 300


def synthetic_future_series(n: int = 64) -> np.ndarray:
    """Deterministic curve. It is not a glucose export."""
    step = np.arange(n, dtype=np.float64)
    return 110.0 + 8.0 * np.sin(step / 6.0)


def evaluate_synthetic_future(
    embargo_epoch: int,
    *,
    n: int = 64,
) -> dict[str, Any]:
    """Score a future-only synthetic series.

    The function takes an embargo integer and builds its own series. It
    has no holdout argument. Passing this check is not prospective
    evidence from a later export.
    """
    cutoffs = synthetic_future_cutoffs(embargo_epoch, n=n)
    if np.any(cutoffs < int(embargo_epoch)):
        raise RuntimeError("Synthetic future cutoff fell before the embargo")
    values = synthetic_future_series(n + 12)
    # Persistence uses only the value at the cutoff index, never a later one
    # beyond the series that exists at that cutoff. The series is synthetic.
    origin = np.arange(n, dtype=np.int64)
    pred = values[origin]
    truth = values[origin + 6]
    err = np.abs(pred - truth)
    return {
        "status": "READY_SYNTHETIC_FUTURE_ONLY",
        "prospective_evidence": "NO_POST_FREEZE_DATA_AVAILABLE",
        "n_scored": int(n),
        "n_before_embargo": 0,
        "holdout_was_read": False,
        "synthetic_persistence_mae": round(float(np.mean(err)), 4),
        "historical_holdout_is_not_prospective": True,
    }


def copy_private_file(src: Path, dest: Path) -> str:
    """Copy one research weight into the epoch and return its SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(src.read_bytes())
    return sha256_file(dest)


def restore_sequence_probe(
    epoch_dir: str | Path, atol: float = 1e-4
) -> dict[str, Any]:
    """Reload the frozen compact model and recompute the stored probe."""
    from ml_research.phase16.sequence_challengers import (
        load_sequence_forecaster,
    )

    root = Path(epoch_dir)
    manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    probe = manifest.get("probe") or {}
    model_file = probe.get("model_file")
    if not model_file or not probe.get("point"):
        return {
            "status": "BLOCKED",
            "passed": False,
            "detail": "epoch has no sequence probe",
        }
    model = load_sequence_forecaster(root / str(model_file))
    features = np.load(root / "probe_features.npy")
    point, low, high, _quantiles = model.predict_quantiles(features)
    recomputed = {
        "point": point.reshape(-1),
        "lo": low.reshape(-1),
        "hi": high.reshape(-1),
    }
    worst = probe_max_abs(probe, recomputed)
    result = restoration_result(worst, atol=atol)
    del model
    return result
