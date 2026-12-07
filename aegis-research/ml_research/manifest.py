"""Versioned model manifest writer and SHA-256 validator."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def feature_schema_hash(feature_names: list[str]) -> str:
    """Deterministic SHA-256 prefix of ordered feature names."""
    return hashlib.sha256("|".join(feature_names).encode("utf-8")).hexdigest()[
        :16
    ]


def current_git_commit() -> str:
    """Return short git commit SHA or 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def write_model_manifest(
    manifest_path: str | Path,
    model_id: str,
    cohort: str,
    track: str,
    horizon_min: int,
    data_cutoff_date: str,
    feature_names: list[str],
    artifact_path: str | Path,
    calibration_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Write and return a versioned model manifest with safety flag."""
    art_path = Path(artifact_path)
    manifest = {
        "model_id": model_id,
        "git_commit": current_git_commit(),
        "cohort": cohort,
        "track": track,
        "horizon_min": horizon_min,
        "data_cutoff_date": data_cutoff_date,
        "feature_schema_hash": feature_schema_hash(feature_names),
        "n_features": len(feature_names),
        "artifact_name": art_path.name,
        "artifact_sha256": sha256_file(art_path),
        "calibration_metadata": calibration_metadata,
        "prohibited_for_treatment": True,
    }
    mpath = Path(manifest_path)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def validate_model_manifest(
    manifest_path: str | Path, artifact_path: str | Path
) -> bool:
    """Verify manifest schema fields, treatment prohibition, and SHA-256."""
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    required = {
        "model_id",
        "git_commit",
        "data_cutoff_date",
        "feature_schema_hash",
        "artifact_sha256",
        "calibration_metadata",
        "prohibited_for_treatment",
    }
    if not required.issubset(data.keys()):
        return False
    if data["prohibited_for_treatment"] is not True:
        return False
    return data["artifact_sha256"] == sha256_file(artifact_path)
