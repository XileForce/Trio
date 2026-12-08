"""Read-only audit of Phase 1.6 caches.

Existing forecast files are classified and left byte-for-byte unchanged.
A cache that can be reused only because a path exists is rejected by the
Phase 1.7 policy even when this audit does not delete it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ml_research.manifest import sha256_file
from ml_research.phase17.provenance_cache import PROVENANCE_FIELDS

PHASE16_RELATIVE_DIRS: tuple[str, ...] = (
    "data_local/cache/phase16_tier4",
    "data_local/cache/phase16_wave2",
)
PRESERVED_RELATIVE_DIRS: tuple[str, ...] = (
    "data_local/cache/chronos3",
    "data_local/cache/phase15_dev",
    "data_local/cache/phase15_holdout",
    "data_local/freeze",
)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(parsed, dict):
        return parsed
    return None


def _classify_file(path: Path) -> dict[str, Any]:
    """Classify one artifact. Does not open array values."""
    manifest = path.with_suffix(path.suffix + ".manifest.json")
    if not manifest.exists() and path.name.endswith(".npz"):
        sibling = path.with_name(path.name + ".manifest.json")
        if sibling.exists():
            manifest = sibling
    feature_meta = path.with_name(path.stem + ".meta.json")
    sidecar = path.with_suffix(path.suffix + ".sha256")
    record: dict[str, Any] = {
        "name": path.name,
        "bytes": path.stat().st_size,
        "reuse_allowed": False,
    }
    if manifest.exists():
        body = _read_json(manifest) or {}
        missing = [name for name in PROVENANCE_FIELDS if name not in body]
        digest = body.get("content_sha256")
        matches = (
            isinstance(digest, str)
            and len(digest) == 64
            and sha256_file(path) == digest
        )
        record["status"] = (
            "VALID_PROVENANCE" if matches and not missing else "MISMATCHED"
        )
        record["missing_fields"] = missing
        record["reuse_allowed"] = bool(matches and not missing)
        return record
    if feature_meta.exists():
        body = _read_json(feature_meta) or {}
        digest = body.get("npz_sha256") or body.get("content_sha256")
        matches = (
            isinstance(digest, str)
            and len(digest) == 64
            and sha256_file(path) == digest
        )
        missing = [name for name in PROVENANCE_FIELDS if name not in body]
        record["status"] = (
            "LEGACY_PARTIAL_PROVENANCE"
            if matches
            else "CHECKSUM_MISMATCH_LEFT_IN_PLACE"
        )
        record["missing_fields"] = missing
        return record
    if sidecar.exists():
        expected = sidecar.read_text(encoding="utf-8").strip()
        matches = len(expected) == 64 and sha256_file(path) == expected
        record["status"] = (
            "CHECKSUM_ONLY_INCOMPLETE_PROVENANCE"
            if matches
            else "CHECKSUM_MISMATCH_LEFT_IN_PLACE"
        )
        record["missing_fields"] = list(PROVENANCE_FIELDS)
        return record
    record["status"] = "FILE_EXISTENCE_ONLY"
    record["missing_fields"] = list(PROVENANCE_FIELDS)
    return record


def _dir_census(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"present": False, "files": 0, "bytes": 0}
    files = [item for item in path.rglob("*") if item.is_file()]
    return {
        "present": True,
        "files": len(files),
        "bytes": int(sum(item.stat().st_size for item in files)),
    }


def audit_phase16_caches(research_root: str | Path) -> dict[str, Any]:
    """Classify Phase 1.6 caches and census preserved Phase 1.5 trees."""
    root = Path(research_root)
    artifacts: list[dict[str, Any]] = []
    for relative in PHASE16_RELATIVE_DIRS:
        folder = root / relative
        if not folder.exists():
            continue
        files = [item for item in folder.rglob("*") if item.is_file()]
        for path in sorted(files):
            if path.suffix.lower() not in {".npz", ".npy", ".json"}:
                continue
            if path.suffix.lower() == ".json":
                body = _read_json(path)
                artifacts.append(
                    {
                        "name": path.name,
                        "directory": relative,
                        "status": "METADATA_JSON_NOT_A_FORECAST",
                        "reuse_allowed": False,
                        "json_keys": sorted(body) if body else [],
                        "bytes": path.stat().st_size,
                    }
                )
                continue
            classified = _classify_file(path)
            classified["directory"] = relative
            artifacts.append(classified)
    feature_root = root / "data_local" / "cache"
    if feature_root.exists():
        for path in sorted(feature_root.glob("features_*.npz")):
            classified = _classify_file(path)
            classified["directory"] = "data_local/cache"
            artifacts.append(classified)
    counts: dict[str, int] = {}
    for row in artifacts:
        status = str(row["status"])
        counts[status] = counts.get(status, 0) + 1
    preserved = {
        relative: _dir_census(root / relative)
        for relative in PRESERVED_RELATIVE_DIRS
    }
    reusable = [row["name"] for row in artifacts if row.get("reuse_allowed")]
    return {
        "policy": (
            "Reuse requires content checksum plus full provenance. "
            "File existence is not a hit. This audit does not rewrite "
            "or delete incumbent files."
        ),
        "n_artifacts": len(artifacts),
        "status_counts": counts,
        "n_reuse_allowed": len(reusable),
        "artifacts": artifacts,
        "preserved_incumbents": preserved,
        "phase15_chronos_rewritten": False,
    }
