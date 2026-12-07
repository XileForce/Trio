"""Authoritative typed content-based dataset provenance & fingerprinting."""

from __future__ import annotations

import hashlib
import math
import struct
from typing import Any

import numpy as np

RELEVANT_PROVENANCE_TABLES: tuple[str, ...] = (
    "cgm",
    "cgm_raw",
    "insulin",
    "meals",
    "wearables",
    "workouts",
    "manual_context",
)


def _update_typed_column(h: Any, col_name: str, col: list[Any]) -> None:
    """Hash column name, length, and unambiguous typed values."""
    name_b = col_name.encode("utf-8")
    h.update(struct.pack("<I", len(name_b)))
    h.update(name_b)
    n = len(col)
    h.update(struct.pack("<Q", n))
    if n == 0:
        h.update(b"EMPTY")
        return

    first = col[0]
    if isinstance(first, bool):
        h.update(b"BOOL")
        arr = np.asarray(col, dtype=np.uint8)
        h.update(arr.tobytes())
    elif isinstance(first, int):
        h.update(b"INT64")
        arr = np.asarray(col, dtype=np.int64)
        h.update(arr.tobytes())
    elif isinstance(first, float):
        h.update(b"FLOAT64")
        arr = np.asarray(
            [0.0 if math.isnan(float(v)) else float(v) for v in col],
            dtype=np.float64,
        )
        nan_mask = np.asarray(
            [math.isnan(float(v)) for v in col], dtype=np.uint8
        )
        h.update(arr.tobytes())
        h.update(nan_mask.tobytes())
    else:
        h.update(b"STR")
        chunk = 10000
        for start in range(0, n, chunk):
            parts = []
            for v in col[start : start + chunk]:
                vb = str(v).encode("utf-8", errors="replace")
                parts.append(struct.pack("<I", len(vb)) + vb)
            h.update(b"".join(parts))


def compute_dataset_fingerprint(
    tables: dict[str, dict[str, list[Any]]],
) -> str:
    """Compute unambiguous SHA-256 across all tables and schemas."""
    h = hashlib.sha256()
    tbl_names = sorted(tables.keys())
    h.update(struct.pack("<I", len(tbl_names)))
    for tbl_name in tbl_names:
        tb = tbl_name.encode("utf-8")
        h.update(struct.pack("<I", len(tb)))
        h.update(tb)
        tbl = tables[tbl_name]
        col_names = sorted(tbl.keys())
        h.update(struct.pack("<I", len(col_names)))
        for col_name in col_names:
            _update_typed_column(h, col_name, tbl[col_name])
    return h.hexdigest()
