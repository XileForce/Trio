"""Content-addressed prediction and feature caches.

Reuse requires a provenance manifest and a matching content checksum.
File existence is never enough. Writes are atomic. Large payloads can
resume from completed chunks. Immutable incumbents are not rewritten.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.manifest import sha256_file
from ml_research.privacy import assert_private_output_path

PROTECTED_CACHE_PARTS: tuple[str, ...] = (
    "cache/chronos3",
    "cache/phase15_dev",
    "cache/phase15_holdout",
    "cache/phase16_tier4",
    "cache/phase16_wave2",
    "freeze",
    "frozen_phase1_3",
    "chronos-3-mini",
    "epochs",
)

PROVENANCE_FIELDS: tuple[str, ...] = (
    "source_data_fingerprint",
    "ordered_origins_sha256",
    "ordered_origins_count",
    "preprocessing_version",
    "availability_scenario",
    "input_feature_contract",
    "model_artifact_hash",
    "checkpoint_revision",
    "context_length",
    "forecast_horizon_steps",
    "forecast_horizon_minutes",
    "numerical_precision",
    "dependency_versions",
    "config_hashes",
)


class ImmutableArtifactError(RuntimeError):
    """Raised when a write would replace a sealed incumbent."""


class IncompleteChunksError(RuntimeError):
    """Raised when a resumable payload is still missing chunks."""


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    )


def hash_ordered_origins(origins: np.ndarray) -> str:
    """Hash the exact ordered origin vector. The times themselves stay out."""
    arr = np.ascontiguousarray(np.asarray(origins, dtype=np.int64))
    return _sha256_bytes(arr.tobytes())


def current_dependency_versions() -> dict[str, str]:
    """Versions that participate in a cache key. Missing packages are marked."""
    found = {"python": sys.version.split()[0]}
    for name in ("numpy", "lightgbm", "scikit-learn", "torch"):
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = "missing"
    return found


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def _npy_bytes(values: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(values), allow_pickle=False)
    return buffer.getvalue()


def _path_is_protected(path: Path) -> bool:
    text = str(path).replace("\\", "/").lower()
    return any(part.lower() in text for part in PROTECTED_CACHE_PARTS)


@dataclass(frozen=True)
class ProvenanceRecord:
    """Every field that must change the cache key when it changes."""

    source_data_fingerprint: str
    ordered_origins_sha256: str
    ordered_origins_count: int
    preprocessing_version: str
    availability_scenario: str
    input_feature_contract: str
    model_artifact_hash: str
    checkpoint_revision: str
    context_length: int
    forecast_horizon_steps: int
    forecast_horizon_minutes: int
    numerical_precision: str
    dependency_versions: dict[str, str]
    config_hashes: dict[str, str]
    artifact_role: str = "predictions"

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "source_data_fingerprint": self.source_data_fingerprint,
            "ordered_origins_sha256": self.ordered_origins_sha256,
            "ordered_origins_count": int(self.ordered_origins_count),
            "preprocessing_version": self.preprocessing_version,
            "availability_scenario": self.availability_scenario,
            "input_feature_contract": self.input_feature_contract,
            "model_artifact_hash": self.model_artifact_hash,
            "checkpoint_revision": self.checkpoint_revision,
            "context_length": int(self.context_length),
            "forecast_horizon_steps": int(self.forecast_horizon_steps),
            "forecast_horizon_minutes": int(self.forecast_horizon_minutes),
            "numerical_precision": self.numerical_precision,
            "dependency_versions": dict(self.dependency_versions),
            "config_hashes": dict(self.config_hashes),
            "artifact_role": self.artifact_role,
        }
        missing = [name for name in PROVENANCE_FIELDS if name not in payload]
        if missing:
            raise ValueError(f"Provenance record missing {missing}")
        return payload

    def cache_key(self) -> str:
        return _sha256_bytes(_canonical(self.as_dict()).encode("utf-8"))

    def replace(self, **changes: Any) -> ProvenanceRecord:
        data = self.as_dict()
        data.update(changes)
        return ProvenanceRecord(**data)


class ProvenanceCache:
    """Private cache keyed by provenance, validated by content checksum."""

    def __init__(
        self, root: str | Path, *, allow_public_synthetic: bool = False
    ) -> None:
        resolved = Path(root)
        if _path_is_protected(resolved):
            raise PermissionError(
                f"Refusing to use a protected incumbent directory: {resolved}"
            )
        self.root = assert_private_output_path(
            resolved, allow_public_synthetic=allow_public_synthetic
        )
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self.rejected = 0

    def _paths(self, key: str) -> tuple[Path, Path, Path]:
        return (
            self.root / f"{key}.npy",
            self.root / f"{key}.manifest.json",
            self.root / "staging" / key,
        )

    def get_array(self, record: ProvenanceRecord) -> np.ndarray | None:
        key = record.cache_key()
        array_path, manifest_path, _staging = self._paths(key)
        if not array_path.exists() or not manifest_path.exists():
            self.misses += 1
            return None
        manifest = self._read_manifest(manifest_path)
        if manifest is None or not self._manifest_ok(manifest, key, array_path):
            self.rejected += 1
            return None
        self.hits += 1
        return np.load(array_path)

    def put_array(
        self,
        record: ProvenanceRecord,
        values: np.ndarray,
        *,
        immutable: bool = False,
        chunk_bytes: int = 65536,
        stop_after_chunks: int | None = None,
        channel_names: tuple[str, ...] | None = None,
    ) -> str:
        """Store ``values``. A valid immutable file is never replaced."""
        key = record.cache_key()
        array_path, manifest_path, staging = self._paths(key)
        payload = _npy_bytes(np.asarray(values))
        digest = _sha256_bytes(payload)
        existing = self._read_manifest(manifest_path)
        if existing is not None and array_path.exists():
            if self._manifest_ok(existing, key, array_path):
                if existing.get("immutable") and existing.get(
                    "content_sha256"
                ) != digest:
                    raise ImmutableArtifactError(
                        "Refusing to replace a sealed incumbent artifact."
                    )
                if existing.get("content_sha256") == digest:
                    self.hits += 1
                    return key
            elif existing.get("immutable"):
                raise ImmutableArtifactError(
                    "Sealed artifact failed checksum validation and was "
                    "left in place."
                )
        self.misses += 1
        chunks = [
            payload[start : start + chunk_bytes]
            for start in range(0, max(len(payload), 1), chunk_bytes)
        ]
        if not payload:
            chunks = [b""]
        staging.mkdir(parents=True, exist_ok=True)
        limit = len(chunks) if stop_after_chunks is None else stop_after_chunks
        for index, blob in enumerate(chunks[: max(limit, 0)]):
            self._write_chunk(staging, index, blob)
        written = self._chunk_status(staging, chunks)
        if not all(written):
            self._write_chunk_manifest(staging, chunks, written)
            raise IncompleteChunksError(
                f"Resumable cache {key[:12]} is missing chunks."
            )
        if sha256_file_chunks(staging, len(chunks)) != digest:
            raise RuntimeError("Assembled chunks do not match the payload.")
        _atomic_bytes(array_path, payload)
        manifest = record.as_dict()
        manifest.update(
            {
                "cache_key": key,
                "content_sha256": sha256_file(array_path),
                "immutable": bool(immutable),
                "nbytes": len(payload),
                "n_chunks": len(chunks),
                "shape": list(np.asarray(values).shape),
                "dtype": str(np.asarray(values).dtype),
            }
        )
        if channel_names is not None:
            manifest["channel_names"] = list(channel_names)
        _atomic_bytes(
            manifest_path,
            json.dumps(manifest, sort_keys=True).encode("utf-8"),
        )
        return key

    def manifest(self, record: ProvenanceRecord) -> dict[str, Any] | None:
        key = record.cache_key()
        array_path, manifest_path, _staging = self._paths(key)
        parsed = self._read_manifest(manifest_path)
        if parsed is None or not self._manifest_ok(parsed, key, array_path):
            return None
        return parsed

    def _write_chunk(self, staging: Path, index: int, blob: bytes) -> None:
        path = staging / f"{index}.chunk"
        digest = _sha256_bytes(blob)
        side = staging / f"{index}.sha256"
        if path.exists() and side.exists() and side.read_text(
            encoding="utf-8"
        ).strip() == digest and sha256_file(path) == digest:
            return
        _atomic_bytes(path, blob)
        _atomic_bytes(side, (digest + "\n").encode("utf-8"))

    def _chunk_status(self, staging: Path, chunks: list[bytes]) -> list[bool]:
        ok: list[bool] = []
        for index, blob in enumerate(chunks):
            path = staging / f"{index}.chunk"
            side = staging / f"{index}.sha256"
            digest = _sha256_bytes(blob)
            ok.append(
                path.exists()
                and side.exists()
                and side.read_text(encoding="utf-8").strip() == digest
                and sha256_file(path) == digest
            )
        return ok

    def _write_chunk_manifest(
        self, staging: Path, chunks: list[bytes], written: list[bool]
    ) -> None:
        body = {
            "n_chunks": len(chunks),
            "present": [index for index, flag in enumerate(written) if flag],
        }
        _atomic_bytes(
            staging / "chunks.json",
            json.dumps(body, sort_keys=True).encode("utf-8"),
        )

    def _read_manifest(self, path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(parsed, dict):
            return None
        return parsed

    def _manifest_ok(
        self, manifest: dict[str, Any], key: str, array_path: Path
    ) -> bool:
        if manifest.get("cache_key") != key:
            return False
        digest = manifest.get("content_sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            return False
        if not array_path.exists():
            return False
        if sha256_file(array_path) != digest:
            return False
        missing = [name for name in PROVENANCE_FIELDS if name not in manifest]
        return not missing


def sha256_file_chunks(staging: Path, n_chunks: int) -> str:
    hasher = hashlib.sha256()
    for index in range(n_chunks):
        hasher.update((staging / f"{index}.chunk").read_bytes())
    return hasher.hexdigest()
