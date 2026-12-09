"""Immutable Phase 1.7 freeze. Phase 1.6 and earlier epochs stay sealed.

Hashes cover configuration files and weight files. The prospective label
stays pending when no observation was recorded after the freeze.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.foundation.restoration import assert_epoch_writable
from ml_research.manifest import sha256_file
from ml_research.phase16.tier4_freeze import EPOCH_ID as PHASE16_EPOCH_ID
from ml_research.privacy import assert_private_output_path

EPOCH_ID = "phase17_epoch"
MANIFEST_NAME = "freeze_manifest.json"
PROTECTED_EPOCH_IDS = frozenset(
    {
        PHASE16_EPOCH_ID,
        "phase15_epoch",
        "phase1_3",
        "phase1_4",
        "phase1.3",
        "phase1.4",
        "frozen_phase1_3",
    }
)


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
    if isinstance(value, Path):
        return str(value)
    return value


def canonical_config_hash(payload: dict[str, Any]) -> str:
    """Hash the configuration document, not only a weight file."""
    text = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_tree(root: Path) -> dict[str, str]:
    """SHA-256 of every file under ``root``, with posix relative keys."""
    if not root.exists():
        return {}
    hashes: dict[str, str] = {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        rel = path.relative_to(root).as_posix()
        hashes[rel] = sha256_file(path)
    return hashes


def assert_new_epoch(epoch_dir: Path, epoch_id: str) -> None:
    """Refuse prior freeze names and an epoch that already has a manifest."""
    label = epoch_id.strip().lower()
    if label in PROTECTED_EPOCH_IDS or epoch_dir.name in PROTECTED_EPOCH_IDS:
        raise FileExistsError(
            f"Refusing to write a new freeze over {epoch_id}."
        )
    if label != EPOCH_ID:
        raise ValueError(f"Phase 1.7 epoch id must be {EPOCH_ID}.")
    assert_epoch_writable(epoch_dir, epoch_id)


def prospective_status(
    *,
    engineering_ready: bool,
    synthetic_e2e_ready: bool,
    historical_replay_available: bool,
    n_post_freeze_cutoffs: int,
) -> dict[str, Any]:
    """Four separate statuses. An existing epoch is not Gate 1C PASS."""
    pending = int(n_post_freeze_cutoffs) <= 0
    prospective = (
        "PROSPECTIVE_VALIDATION_PENDING"
        if pending
        else "PENDING_REVIEW"
    )
    return {
        "engineering_freeze_readiness": (
            "READY" if engineering_ready else "BLOCKED"
        ),
        "synthetic_e2e_readiness": (
            "READY" if synthetic_e2e_ready else "BLOCKED"
        ),
        "historical_replay": (
            "AVAILABLE" if historical_replay_available else "NOT_AVAILABLE"
        ),
        "prospective_evidence": prospective,
        "n_post_freeze_cutoffs": int(n_post_freeze_cutoffs),
        "gate_1c": prospective,
        "gate_1c_pass": False,
        "epoch_exists_is_not_gate_1c_pass": True,
        "historical_holdout_is_not_prospective": True,
    }


def write_phase17_epoch(
    epoch_dir: str | Path,
    manifest: dict[str, Any],
    *,
    allow_public_synthetic: bool = False,
) -> Path:
    """Create ``phase17_epoch`` once. A second call raises."""
    root = assert_private_output_path(
        epoch_dir, allow_public_synthetic=allow_public_synthetic
    )
    epoch_id = str(manifest.get("epoch_id") or EPOCH_ID)
    assert_new_epoch(root, epoch_id)
    root.mkdir(parents=True, exist_ok=True)
    payload = _jsonable(dict(manifest))
    payload["epoch_id"] = EPOCH_ID
    payload["prohibited_for_treatment"] = True
    payload["historical_holdout_is_not_prospective"] = True
    payload.setdefault(
        "freeze_created_utc",
        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    path = root / MANIFEST_NAME
    if path.exists():
        raise FileExistsError(f"Freeze epoch already exists: {path}")
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def verify_phase17_manifest(
    epoch_dir: str | Path,
    research_root: str | Path | None = None,
) -> dict[str, Any]:
    """Recompute listed hashes, including configuration files."""
    root = Path(epoch_dir)
    path = root / MANIFEST_NAME
    if not path.exists():
        return {"status": "BLOCKED", "passed": False, "detail": "missing"}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("epoch_id") != EPOCH_ID:
        return {
            "status": "BLOCKED",
            "passed": False,
            "detail": "epoch_id is not phase17_epoch",
        }
    if manifest.get("prohibited_for_treatment") is not True:
        return {
            "status": "BLOCKED",
            "passed": False,
            "detail": "prohibited_for_treatment is not true",
        }
    mismatches: list[str] = []
    checked = 0
    for name, digest in (manifest.get("files") or {}).items():
        checked += 1
        target = root / str(name)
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
    config_hashes = manifest.get("config_hashes") or {}
    if not config_hashes:
        mismatches.append("config_hashes")
    passed = not mismatches and checked > 0
    return {
        "status": "PASS" if passed else "BLOCKED",
        "passed": passed,
        "checked": checked,
        "mismatches": mismatches,
        "config_hashes": config_hashes,
    }
