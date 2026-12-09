"""Contemporaneous channels for the feature-enhanced LSTM.

Each sequence position reads the feature that was knowable at that
position. The origin-time vector is not copied backward through the
window. Glucose families B, C, and D use the same trailing-window
definitions as the Phase 1.9 tabular features. Circadian columns use
the frozen train-only hour baseline.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.phase17.sequence_contract import (
    CGM_CHANNELS,
    CONTEXTUAL_CHANNELS,
)
from ml_research.phase17.typed_channels import ChannelRole, roles_for
from ml_research.phase19.context_math import CIRCADIAN_NAMES
from ml_research.phase19.glucose_math import family_of, glucose_names

CONTEXT_STEPS = 288
STEP_SECONDS = 300
FEATURE_SERIES_VERSION = "phase19_wave3_contemporaneous_v1"


def engineered_names() -> tuple[str, ...]:
    """Retained time-varying families, in registry order."""
    glucose = tuple(
        name
        for name in glucose_names()
        if family_of(name) in {"B", "C", "D"}
    )
    return glucose + tuple(CIRCADIAN_NAMES)


def _value_role(name: str) -> ChannelRole:
    return ChannelRole(name, "value", None)


def engineered_roles() -> tuple[ChannelRole, ...]:
    """Every engineered column is a value. A missing step stays missing."""
    return tuple(_value_role(name) for name in engineered_names())


def sequence_names(contract: str) -> tuple[str, ...]:
    """Base contract channels followed by the engineered channels."""
    if contract == "contextual":
        base = CONTEXTUAL_CHANNELS
    elif contract == "cgm_only":
        base = CGM_CHANNELS
    else:
        raise ValueError(f"Unknown sequence contract {contract}.")
    return base + engineered_names()


def sequence_roles(contract: str) -> tuple[ChannelRole, ...]:
    names = sequence_names(contract)
    base_width = len(names) - len(engineered_names())
    return roles_for(names[:base_width]) + engineered_roles()


def gather_contemporaneous(
    series: np.ndarray,
    origins: np.ndarray,
    rows: np.ndarray,
    *,
    context: int = CONTEXT_STEPS,
    step_seconds: int = STEP_SECONDS,
) -> np.ndarray:
    """Feature paths whose time t uses only the series at time t.

    ``series[j]`` is the feature vector of origin ``j``. Position ``t``
    of a requested row reads ``series`` at that row minus the lag of
    ``t``. A timestamp gap, or a lag that would leave the grid, stays
    missing. The last position is the row's own vector.
    """
    grid = np.asarray(origins, dtype=np.int64)
    values = np.asarray(series)
    if values.shape[0] != grid.shape[0]:
        raise ValueError("Feature series and origins differ in length.")
    if context < 1:
        raise ValueError("Context length must be positive.")
    chosen = np.asarray(rows, dtype=np.int64).reshape(-1)
    if chosen.size and (
        int(chosen.min()) < 0 or int(chosen.max()) >= grid.shape[0]
    ):
        raise ValueError("Sequence rows are outside the origin grid.")
    lag = (context - 1) - np.arange(context, dtype=np.int64)
    index = chosen[:, None] - lag[None, :]
    valid = index >= 0
    safe = np.clip(index, 0, grid.shape[0] - 1)
    delta = grid[chosen][:, None] - grid[safe]
    valid = valid & (delta == (lag * int(step_seconds))[None, :])
    gathered = np.array(values[safe], dtype=np.float32, copy=True)
    gathered[~valid] = np.nan
    return gathered


class ContemporaneousWindows:
    """Base sequence memmap plus point-in-time engineered channels.

    Indexing returns ``(batch, context, base + engineered)``. The
    engineered block is not a broadcast of the origin row.
    """

    def __init__(
        self,
        base: np.ndarray,
        series: np.ndarray,
        origins: np.ndarray,
    ) -> None:
        if base.ndim != 3:
            raise ValueError("Base sequences must be (rows, time, channels).")
        if int(base.shape[1]) != CONTEXT_STEPS:
            raise ValueError("Refusing to slice a context other than 288.")
        if int(base.shape[0]) != int(np.asarray(origins).shape[0]):
            raise ValueError("Base sequences are not aligned to origins.")
        if int(series.shape[0]) != int(base.shape[0]):
            raise ValueError("Feature series is not aligned to origins.")
        width = int(base.shape[2]) + int(series.shape[1])
        self.base = base
        self.series = series
        self.origins = np.asarray(origins, dtype=np.int64)
        self.shape = (int(base.shape[0]), CONTEXT_STEPS, width)

    def __getitem__(self, key: Any) -> np.ndarray:
        rows = _row_index(key, self.shape[0])
        base = np.array(self.base[rows], dtype=np.float32, copy=True)
        extra = gather_contemporaneous(self.series, self.origins, rows)
        if extra.shape[1] != base.shape[1]:
            raise RuntimeError("Engineered path length left the window.")
        return np.concatenate([base, extra], axis=-1)


def _row_index(key: Any, n_rows: int) -> np.ndarray:
    if isinstance(key, slice):
        return np.arange(*key.indices(n_rows), dtype=np.int64)
    rows = np.asarray(key, dtype=np.int64).reshape(-1)
    return rows


def assert_tabular_rank(values: np.ndarray) -> np.ndarray:
    """Origin features are a matrix. A time axis would broadcast them."""
    array = np.asarray(values)
    if array.ndim != 2:
        raise ValueError(
            "Tabular features must be (rows, features), not a sequence."
        )
    return array
