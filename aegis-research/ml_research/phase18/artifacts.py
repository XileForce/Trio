"""Provenance files for Wave 2 checkpoints and predictions.

Personal arrays stay under ``models_local`` and ``data_local``. A reader
opens one cache key. A bad checksum is corruption, not a cache miss.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ml_research.manifest import sha256_file
from ml_research.phase17.provenance_cache import ProvenanceRecord
from ml_research.phase18.cache_contract import load_exact_array
from ml_research.privacy import assert_private_output_path


def atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def state_dict_sha256(net: nn.Module) -> str:
    digest = hashlib.sha256()
    state = net.state_dict()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def write_prediction(
    directory: str | Path, record: ProvenanceRecord, values: np.ndarray
) -> str:
    """Write one float32 array and its full provenance manifest."""
    dest = assert_private_output_path(Path(directory))
    dest.mkdir(parents=True, exist_ok=True)
    if np.issubdtype(values.dtype, np.integer):
        array = np.ascontiguousarray(values)
    else:
        array = np.ascontiguousarray(values, dtype=np.float32)
    key = record.cache_key()
    array_path = dest / f"{key}.npy"
    manifest_path = dest / f"{key}.manifest.json"
    atomic_bytes(array_path, _npy_bytes(array))
    manifest = record.as_dict()
    manifest.update(
        {
            "cache_key": key,
            "content_sha256": sha256_file(array_path),
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "complete": True,
        }
    )
    atomic_bytes(
        manifest_path,
        json.dumps(manifest, sort_keys=True).encode("utf-8"),
    )
    loaded = load_exact_array(dest, record, required=True)
    if loaded is None or loaded.shape != array.shape:
        raise RuntimeError("Prediction cache failed its own read-back.")
    return key


def read_prediction(
    directory: str | Path, record: ProvenanceRecord
) -> np.ndarray:
    loaded = load_exact_array(directory, record, required=True)
    if loaded is None:
        raise RuntimeError("Required prediction was not readable.")
    return loaded


def save_checkpoint(
    path: str | Path,
    net: nn.Module,
    sidecar: dict[str, Any],
) -> str:
    """Atomic torch save plus a JSON sidecar. Returns the weight hash."""
    dest = assert_private_output_path(Path(path))
    dest.parent.mkdir(parents=True, exist_ok=True)
    weight_hash = state_dict_sha256(net)
    payload = {
        "state_dict": {
            key: value.detach().cpu()
            for key, value in net.state_dict().items()
        },
        "weight_sha256": weight_hash,
    }
    temporary = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, dest)
    sidecar_path = dest.with_suffix(".sidecar.json")
    body = dict(sidecar)
    body["weight_sha256"] = weight_hash
    atomic_bytes(
        sidecar_path,
        json.dumps(body, sort_keys=True, default=_json).encode("utf-8"),
    )
    return weight_hash


def load_checkpoint(path: str | Path, net: nn.Module) -> dict[str, Any]:
    """Load weights and refuse a sidecar hash that does not match."""
    dest = Path(path)
    payload = torch.load(dest, map_location="cpu", weights_only=False)
    net.load_state_dict(payload["state_dict"])
    actual = state_dict_sha256(net)
    expected = str(payload.get("weight_sha256", ""))
    if actual != expected:
        raise RuntimeError("Checkpoint weight hash does not match the file.")
    sidecar_path = dest.with_suffix(".sidecar.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if sidecar.get("weight_sha256") != actual:
        raise RuntimeError(
            "Checkpoint sidecar hash does not match the weights."
        )
    return sidecar


def _npy_bytes(values: np.ndarray) -> bytes:
    import io

    buffer = io.BytesIO()
    np.save(buffer, values, allow_pickle=False)
    return buffer.getvalue()


def _json(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        raise TypeError("Refusing to embed an array in a sidecar.")
    raise TypeError(f"Cannot serialize {type(value)}")
