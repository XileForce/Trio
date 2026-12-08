"""Progressive evaluation tiers and content-addressed reuse.

Tier 5 stays pending until a frozen future export exists. Incumbent
forecast files are read and hash-checked. They are never rewritten, and a
sidecar mismatch is not deleted.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from ml_research.foundation.performance import PeakResourceTracker
from ml_research.manifest import sha256_file
from ml_research.privacy import assert_private_output_path

TIER_NAMES: dict[int, str] = {
    0: "smoke",
    1: "regression",
    2: "architecture_screening",
    3: "controlled_hpo",
    4: "full_historical_finalist",
    5: "frozen_future",
}


@dataclass(frozen=True)
class TierBudget:
    tier: int
    name: str
    max_windows: int | None
    max_trials: int
    max_seconds: float | None

    def estimate_seconds(
        self,
        n_models: int,
        n_windows: int,
        seconds_per_window: float,
    ) -> float:
        trials = max(self.max_trials, 1)
        return float(n_models * n_windows * seconds_per_window * trials)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def load_tier_budgets(path: str | Path) -> dict[int, TierBudget]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    budgets: dict[int, TierBudget] = {}
    for row in raw.get("tiers", []):
        budgets[int(row["tier"])] = TierBudget(
            tier=int(row["tier"]),
            name=str(row["name"]),
            max_windows=_optional_int(row.get("max_windows")),
            max_trials=int(row["max_trials"]),
            max_seconds=_optional_float(row.get("max_seconds")),
        )
    missing = [tier for tier in TIER_NAMES if tier not in budgets]
    if missing:
        raise ValueError(f"Tier config missing {missing}")
    return budgets


def content_address(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_npy(path: Path, values: np.ndarray) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as handle:
        np.save(handle, np.asarray(values), allow_pickle=False)
    os.replace(tmp, path)


def _meta_matches(path: Path, meta: dict[str, Any], payload_key: str) -> bool:
    """A file on disk is reusable only when its bytes match the manifest."""
    digest = meta.get("content_sha256")
    if meta.get("sha256") != payload_key:
        return False
    if not isinstance(digest, str) or len(digest) != 64:
        return False
    return sha256_file(path) == digest


class SharedReuseStore:
    """Content-addressed sequences and forecasts under a private directory.

    A path that merely exists is not a hit. The payload key and the
    SHA-256 of the array file both have to match the manifest.
    """

    def __init__(
        self, root: str | Path, *, allow_public_synthetic: bool = False
    ) -> None:
        self.root = assert_private_output_path(
            root, allow_public_synthetic=allow_public_synthetic
        )
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self.rejected = 0
        self.seconds_saved = 0.0

    def put_array(
        self,
        payload: bytes,
        values: np.ndarray,
        unit_seconds: float,
        provenance: dict[str, Any] | None = None,
    ) -> str:
        key = content_address(payload)
        path = self.root / f"{key}.npy"
        meta_path = self.root / f"{key}.meta.json"
        if path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                meta = None
            if isinstance(meta, dict) and _meta_matches(path, meta, key):
                self.hits += 1
                self.seconds_saved += unit_seconds
                return key
        self.misses += 1
        _atomic_write_npy(path, values)
        body: dict[str, Any] = {
            "sha256": key,
            "content_sha256": sha256_file(path),
            "unit_seconds": unit_seconds,
        }
        if provenance is not None:
            body["provenance"] = provenance
        _atomic_write_text(
            meta_path, json.dumps(body, sort_keys=True, default=str)
        )
        return key

    def get_array(
        self, payload: bytes, unit_seconds: float
    ) -> np.ndarray | None:
        key = content_address(payload)
        path = self.root / f"{key}.npy"
        meta_path = self.root / f"{key}.meta.json"
        if not path.exists() or not meta_path.exists():
            self.misses += 1
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self.rejected += 1
            return None
        if not isinstance(meta, dict) or not _meta_matches(path, meta, key):
            self.rejected += 1
            return None
        self.hits += 1
        self.seconds_saved += unit_seconds
        return np.load(path)


def verify_sidecar_npz(path: str | Path) -> dict[str, Any]:
    """Check a forecast cache without deleting or rewriting it."""
    artifact = Path(path)
    side = artifact.with_suffix(artifact.suffix + ".sha256")
    if not artifact.exists():
        return {"status": "UNVERIFIED", "detail": "missing artifact"}
    if not side.exists():
        return {
            "status": "UNVERIFIED",
            "detail": "no sidecar; byte identity was not claimed",
            "path": str(artifact),
        }
    expected = side.read_text(encoding="utf-8").strip()
    actual = sha256_file(artifact)
    if actual != expected:
        return {
            "status": "BLOCKED",
            "detail": "sidecar mismatch; file left in place",
            "path": str(artifact),
        }
    return {"status": "PASS", "sha256": actual, "path": str(artifact)}


def inventory_phase15_forecasts(cache_root: str | Path) -> dict[str, Any]:
    """Count Phase 1.5 forecast files. Hashing is on read, not in bulk."""
    root = Path(cache_root)
    if not root.exists():
        return {
            "status": "UNVERIFIED",
            "detail": "phase 1.5 cache root is absent",
            "chronos_sidecar_files": 0,
            "exact_v2_files": 0,
        }
    chronos = root / "chronos3"
    sidecar = 0
    if chronos.exists():
        sidecar = sum(1 for _ in chronos.glob("*.npz.sha256"))
    exact = [
        path
        for path in root.rglob("*phase15_exact_v2*")
        if path.is_file() and path.suffix == ".npz"
    ]
    lightgbm = [
        path.name
        for path in exact
        if "lightgbm" in path.name.lower() or "lgb" in path.name.lower()
    ]
    return {
        "status": "ELIGIBLE_ON_READ",
        "chronos_sidecar_files": sidecar,
        "exact_v2_files": len(exact),
        "lightgbm_forecast_files": lightgbm,
        "lightgbm_forecast_reuse": (
            "UNVERIFIED" if not lightgbm else "ELIGIBLE_ON_READ"
        ),
        "detail": (
            "Chronos phase15_exact_v2 artifacts are reusable after a "
            "per-file sidecar check. LightGBM forecast matrices were not "
            "found as content-addressed caches; frozen bundles are weights, "
            "not reusable forecast arrays."
        ),
    }


def run_tier(
    budget: TierBudget,
    *,
    n_models: int,
    n_windows: int,
    seconds_per_window: float,
    work: Callable[[], dict[str, Any]],
    future_export_present: bool = False,
) -> dict[str, Any]:
    """Run one tier inside its budget and record time and memory."""
    estimate = budget.estimate_seconds(n_models, n_windows, seconds_per_window)
    report: dict[str, Any] = {
        "tier": budget.tier,
        "name": budget.name,
        "budget_estimate_sec": estimate,
        "max_seconds": budget.max_seconds,
        "max_windows": budget.max_windows,
        "n_windows": n_windows,
    }
    if budget.tier == 5 and not future_export_present:
        report["status"] = "UNVERIFIED"
        report["detail"] = "Frozen future export is not available."
        return report
    if budget.max_windows is not None and n_windows > budget.max_windows:
        report["status"] = "BLOCKED"
        report["detail"] = "Window count exceeds the tier budget."
        return report
    if budget.max_seconds is not None and estimate > budget.max_seconds:
        report["status"] = "BLOCKED"
        report["detail"] = "Pre-run estimate exceeds the tier time budget."
        return report
    started = time.perf_counter()
    with PeakResourceTracker(poll_sec=0.05) as tracker:
        outcome = work()
    elapsed = time.perf_counter() - started
    report.update(tracker.snapshot())
    report["elapsed_sec"] = elapsed
    report["work"] = outcome
    report["status"] = str(outcome.get("status", "PASS"))
    return report
