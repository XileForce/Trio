"""Serialize and restore Phase 1.5 research ensembles without refitting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.foundation.ensembles import (
    apply_conformalized_residual_interval,
    apply_empirical_residual_interval,
    combine_points,
)
from ml_research.privacy import assert_private_output_path

RESEARCH_MANIFEST_NAME = "phase15_research_manifest.json"
IMMUTABLE_EPOCH_PREFIXES: tuple[str, ...] = (
    "phase1_3",
    "phase1_4",
    "phase1.3",
    "phase1.4",
)


def assert_epoch_writable(epoch_dir: Path, epoch_id: str | None) -> None:
    """Refuse to overwrite an existing freeze, including Phase 1.3 and 1.4."""
    manifest = epoch_dir / "freeze_manifest.json"
    research = epoch_dir / RESEARCH_MANIFEST_NAME
    if manifest.exists() or research.exists():
        raise FileExistsError(
            f"Freeze epoch already exists and is immutable: {epoch_dir}"
        )
    label = (epoch_id or "").lower()
    if any(label.startswith(prefix) for prefix in IMMUTABLE_EPOCH_PREFIXES):
        if epoch_dir.exists() and any(epoch_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to write into existing epoch {epoch_id}"
            )


def prediction_parity(
    original: np.ndarray, restored: np.ndarray, atol: float = 1e-5
) -> float:
    """Maximum absolute difference, treating paired NaNs as equal."""
    a = np.asarray(original, dtype=np.float64)
    b = np.asarray(restored, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    both_nan = np.isnan(a) & np.isnan(b)
    if np.any(np.isnan(a) ^ np.isnan(b)):
        raise ValueError("Restored predictions changed missingness")
    if np.all(both_nan):
        return 0.0
    return float(np.max(np.abs(a[~both_nan] - b[~both_nan])))


def restore_point_forecast(
    weight_state: dict[str, Any], columns: dict[str, np.ndarray]
) -> np.ndarray:
    """Replay saved convex weights. Does not refit them."""
    return combine_points(weight_state, columns)


def restore_interval(
    method: str,
    point: np.ndarray,
    params: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Replay a saved interval calibrator."""
    if method == "empirical_residual":
        return apply_empirical_residual_interval(point, params)
    if method == "conformalized_residual":
        return apply_conformalized_residual_interval(point, params)
    raise ValueError(f"Unsupported stored interval method: {method}")


def save_research_manifest(
    epoch_dir: str | Path,
    payload: dict[str, Any],
    allow_public_synthetic: bool = False,
) -> Path:
    """Write the research manifest. Caller must have checked immutability."""
    root = assert_private_output_path(
        epoch_dir, allow_public_synthetic=allow_public_synthetic
    )
    root.mkdir(parents=True, exist_ok=True)
    path = root / RESEARCH_MANIFEST_NAME
    if path.exists():
        raise FileExistsError(f"Research manifest already exists: {path}")
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_research_manifest(epoch_dir: str | Path) -> dict[str, Any] | None:
    path = Path(epoch_dir) / RESEARCH_MANIFEST_NAME
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("prohibited_for_treatment") is not True:
        raise ValueError("Research manifest prohibited_for_treatment != True")
    return data


def synthetic_probe_columns(n: int = 8, seed: int = 0) -> dict[str, np.ndarray]:
    """Fixed non-health probe used to check restored arithmetic."""
    rng = np.random.default_rng(seed)
    return {
        "LightGBM_Direct": rng.normal(120.0, 5.0, n),
        "LightGBM_Hybrid": rng.normal(125.0, 5.0, n),
        "Chronos3_Contextual": rng.normal(118.0, 5.0, n),
    }


def probe_record(
    weight_state: dict[str, Any],
    interval_method: str,
    interval_params: dict[str, Any],
) -> dict[str, Any]:
    """Predictions of the public probe under the saved parameters."""
    columns = synthetic_probe_columns()
    used = {
        key: columns[key]
        for key in weight_state["keys"]
        if key in columns
    }
    if len(used) != len(weight_state["keys"]):
        missing = [k for k in weight_state["keys"] if k not in columns]
        raise ValueError(f"Probe has no column for {missing}")
    point = restore_point_forecast(weight_state, used)
    lo, hi = restore_interval(interval_method, point, interval_params)
    return {
        "point": [round(float(v), 8) for v in point],
        "lo": [round(float(v), 8) for v in lo],
        "hi": [round(float(v), 8) for v in hi],
    }


def validate_restored_probe(manifest: dict[str, Any]) -> dict[str, Any]:
    """Recompute the stored probe and compare it to the manifest."""
    stored = manifest.get("probe")
    state = manifest.get("weights")
    method = manifest.get("interval_method")
    params = manifest.get("interval_params")
    if not stored or not state or not method or params is None:
        return {
            "status": "UNVERIFIED",
            "passed": False,
            "detail": "Research manifest has no restoration probe.",
        }
    recomputed = probe_record(state, method, params)
    diffs = [
        prediction_parity(
            np.asarray(stored[key], dtype=np.float64),
            np.asarray(recomputed[key], dtype=np.float64),
        )
        for key in ("point", "lo", "hi")
    ]
    worst = max(diffs)
    passed = worst < 1e-5
    return {
        "status": "PASS" if passed else "BLOCKED",
        "passed": passed,
        "max_abs_diff": worst,
        "detail": f"Restored probe max abs diff {worst:.3e}",
    }
