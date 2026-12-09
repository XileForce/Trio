"""Immutable feature and sequence artifacts.

A logical name publishes one checksum. The same bytes are not written
twice. A different array under that name is refused rather than aliased.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


class FeatureConflict(RuntimeError):
    """The logical name already points at a different array."""


class FeatureStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def publish(
        self,
        logical_name: str,
        values: np.ndarray,
        columns: list[str] | tuple[str, ...],
    ) -> str:
        if not str(logical_name).isidentifier():
            raise ValueError("Feature artifact names are identifiers.")
        array = np.ascontiguousarray(values)
        digest = _digest(array, columns)
        pointer = self.root / f"{logical_name}.json"
        if pointer.is_file():
            current = json.loads(pointer.read_text(encoding="utf-8"))
            if current.get("sha256") != digest:
                raise FeatureConflict(logical_name)
            return digest
        path = self.root / f"{digest}.npy"
        if not path.is_file():
            np.save(path, array)
        manifest = {
            "logical_name": logical_name,
            "sha256": digest,
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "columns": list(columns),
        }
        pointer.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return digest

    def open(self, logical_name: str) -> np.ndarray:
        pointer = self.root / f"{logical_name}.json"
        manifest = json.loads(pointer.read_text(encoding="utf-8"))
        path = self.root / f"{manifest['sha256']}.npy"
        array = np.load(path, mmap_mode="r")
        if list(array.shape) != list(manifest["shape"]):
            raise FeatureConflict(logical_name)
        return array

    def row_view(self, logical_name: str, rows: np.ndarray) -> np.ndarray:
        """Index the published memmap. The store does not copy the parent."""
        array = self.open(logical_name)
        return array[np.asarray(rows, dtype=np.int64)]


def _digest(values: np.ndarray, columns: list[str] | tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(values).tobytes())
    digest.update("\n".join(columns).encode("utf-8"))
    digest.update(str(values.dtype).encode("utf-8"))
    return digest.hexdigest()


def artifact_record(store: FeatureStore, logical_name: str) -> dict[str, Any]:
    pointer = store.root / f"{logical_name}.json"
    return json.loads(pointer.read_text(encoding="utf-8"))
