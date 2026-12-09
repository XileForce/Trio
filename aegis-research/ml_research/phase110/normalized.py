"""Pack each requested window once, then index it.

``pack_rows`` stays the definition of the packed values. A later epoch
reads the materialized array instead of gathering the same frames again.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ml_research.phase18.train_loop import pack_rows

RAM_BUDGET_BYTES = 2 * 1024**3


class PackedRows:
    """Packed windows aligned to a sorted row-id vector."""

    def __init__(self, row_ids: np.ndarray, packed: np.ndarray) -> None:
        self.row_ids = np.asarray(row_ids, dtype=np.int64)
        self.packed = packed
        self._is_dense = bool(
            self.row_ids.size > 0
            and self.row_ids[0] == 0
            and self.row_ids[-1] == self.row_ids.size - 1
            and np.array_equal(
                self.row_ids,
                np.arange(self.row_ids.size, dtype=np.int64),
            )
        )

    def take(self, rows: np.ndarray) -> np.ndarray:
        query = np.asarray(rows, dtype=np.int64).reshape(-1)
        if query.size == 0:
            return np.empty((0,) + self.packed.shape[1:], dtype=np.float32)
        if self._is_dense:
            if np.any(query < 0) or np.any(query >= self.row_ids.size):
                raise KeyError("A training row was not materialized.")
            return np.asarray(self.packed[query], dtype=np.float32)
        pos = np.searchsorted(self.row_ids, query)
        if np.any(pos >= self.row_ids.size) or not np.array_equal(
            self.row_ids[pos], query
        ):
            raise KeyError("A training row was not materialized.")
        return np.asarray(self.packed[pos], dtype=np.float32)


def materialize_packs(
    source: np.ndarray,
    rows: np.ndarray,
    names: tuple[str, ...] | list[str],
    roles: tuple[object, ...],
    stats: list[dict[str, object]],
    context_len: int,
    *,
    budget_bytes: int = RAM_BUDGET_BYTES,
    directory: Path | None = None,
    chunk: int = 512,
) -> PackedRows | None:
    """Pack unique rows when the result fits in RAM or in ``directory``."""
    unique = np.unique(np.asarray(rows, dtype=np.int64))
    if unique.size == 0:
        empty = pack_rows(
            source, unique, names, roles, stats, context_len
        )
        return PackedRows(unique, empty)
    probe = pack_rows(source, unique[:1], names, roles, stats, context_len)
    nbytes = int(unique.size) * int(probe[0].nbytes)
    packed: np.ndarray
    if nbytes <= int(budget_bytes):
        packed = np.empty((unique.size,) + probe.shape[1:], dtype=np.float32)
    elif directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "packed.mmap"
        packed = np.lib.format.open_memmap(
            path,
            mode="w+",
            dtype=np.float32,
            shape=(unique.size,) + probe.shape[1:],
        )
    else:
        return None
    start = 0
    while start < unique.size:
        batch = unique[start : start + chunk]
        block = pack_rows(source, batch, names, roles, stats, context_len)
        packed[start : start + batch.size] = block
        start += int(batch.size)
    return PackedRows(unique, packed)
