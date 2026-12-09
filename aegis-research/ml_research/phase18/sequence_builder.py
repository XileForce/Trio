"""Indexed causal sequences with the Phase 1.7 bitemporal contract.

Each forecast origin is rebuilt from preindexed streams. A bin is not
copied out of a single global series: the same clock bin can differ
across origins when a point arrives late or a revision becomes visible.
Shorter context lengths are rebuilt too. Point-in-time deduplication
looks back by the requested context, so a tail slice of a longer window
is not the shorter window.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.foundation import context as foundation_context
from ml_research.foundation.context import (
    _HR_TYPE,
    _KCAL_TYPE,
    _SLEEP_TYPE,
    _STEPS_TYPE,
    ReusableCausalSequenceBuilder,
    _preindex_workouts,
)
from ml_research.phase17.sequence_contract import (
    SEQUENCE_PREPROCESSING_VERSION,
    CausalSequenceBatch,
    _window_channels,
    _with_cohorts,
    assert_no_reconstructed_native,
    channel_names_for,
)

BUILDER_ID = "phase18_indexed_full_window_v1"
SHARED_INPUTS_ARE_HORIZON_INDEPENDENT = True


def _empty_stream() -> tuple[list[int], list[int], list[int], list[float], int]:
    return [], [], [], [], 0


def _pack_stream(
    starts: np.ndarray,
    ends: np.ndarray,
    avails: np.ndarray,
    values: np.ndarray,
) -> tuple[list[int], list[int], list[int], list[float], int]:
    """Match ``_ordered_stream``: sort by start only when order is broken."""
    if starts.size == 0:
        return _empty_stream()
    ends = np.maximum(ends, starts)
    if starts.size > 1 and bool(np.any(starts[1:] < starts[:-1])):
        order = np.argsort(starts, kind="mergesort")
        starts = starts[order]
        ends = ends[order]
        avails = avails[order]
        values = values[order]
    lookback = int(np.max(ends - starts))
    return (
        starts.astype(np.int64, copy=False).tolist(),
        ends.astype(np.int64, copy=False).tolist(),
        avails.astype(np.int64, copy=False).tolist(),
        values.astype(np.float64, copy=False).tolist(),
        lookback,
    )


def fast_preindex_wearables(
    wear: dict[str, list[Any]],
) -> dict[str, tuple[list[int], list[int], list[int], list[float], int]]:
    """Split wearable streams once, with the same rows as the reference."""
    key_map = {
        _HR_TYPE: "hr",
        _KCAL_TYPE: "ae",
        _STEPS_TYPE: "st",
        _SLEEP_TYPE: "sl",
    }
    records = wear.get("record_type", [])
    starts_raw = wear.get("start_utc", [])
    ends_raw = wear.get("end_utc", starts_raw)
    avails_raw = wear.get("available_utc", [])
    values_raw = wear.get("value", [])
    count = min(
        len(records),
        len(starts_raw),
        len(ends_raw),
        len(avails_raw),
        len(values_raw),
    )
    grouped = {key: _empty_stream() for key in ("hr", "ae", "st", "sl")}
    if count == 0:
        return grouped
    labels = np.asarray(records[:count])
    starts = np.asarray(starts_raw[:count], dtype=np.int64)
    ends = np.asarray(ends_raw[:count], dtype=np.int64)
    avails = np.asarray(avails_raw[:count], dtype=np.int64)
    values = np.asarray(values_raw[:count], dtype=np.float64)
    categories_raw = wear.get("category")
    for label, key in key_map.items():
        mask = (labels == label) & (avails >= 0)
        grouped[key] = _pack_stream(
            starts[mask], ends[mask], avails[mask], values[mask]
        )
    if categories_raw is not None:
        from ml_research.phase19.sleep_fix import (
            categories_for_packed_starts,
        )

        mask = (labels == _SLEEP_TYPE) & (avails >= 0)
        cat_count = min(count, len(categories_raw))
        padded = [""] * count
        for index in range(cat_count):
            item = categories_raw[index]
            padded[index] = "" if item is None else str(item)
        grouped["sl_category"] = categories_for_packed_starts(
            starts[mask], np.asarray(padded, dtype=object)[mask]
        )
    return grouped


def _zone_name(
    tables: dict[str, dict[str, list[Any]]], iana_zone: str | None
) -> str | None:
    if iana_zone is not None:
        return iana_zone
    tz_ctx = tables.get("timezone_context") or {}
    raw = tz_ctx.get("iana")
    if raw:
        return str(raw)
    return None


class IndexedSequenceBuilder:
    """One wearable and offset index, reused across origins and contracts."""

    def __init__(
        self,
        tables: dict[str, dict[str, list[Any]]],
        *,
        iana_zone: str | None = None,
    ) -> None:
        self.tables = tables
        self.iana_zone = _zone_name(tables, iana_zone)
        wearables = tables.get("wearables") or {}
        workouts = tables.get("workouts") or {}
        self.wear = fast_preindex_wearables(wearables)
        self.work = _preindex_workouts(workouts)
        offset_table = tables.get("cgm") or {}
        if not offset_table.get("utc_offset_min"):
            offset_table = tables.get("cgm_raw") or offset_table
        self.offsets = foundation_context._CgmOffsetIndex(
            offset_table, self.iana_zone
        )
        self._contextual = self._make("wearables")
        self._cgm = self._make("cgm_only")

    def _make(self, mode: str) -> ReusableCausalSequenceBuilder:
        wear = None if mode == "cgm_only" else self.wear
        work = None if mode == "cgm_only" else self.work
        return ReusableCausalSequenceBuilder(
            self.tables,
            context_len=32,
            prediction_steps=1,
            covariate_mode=mode,
            iana_zone=self.iana_zone,
            wear_index=wear,
            work_index=work,
            offset_index=self.offsets,
        )

    def _windows(
        self, origins: np.ndarray, context_len: int, mode: str
    ) -> list[dict[str, Any]]:
        builder = self._cgm if mode == "cgm_only" else self._contextual
        builder.context_len = int(context_len)
        return builder.build_indexed(origins)

    def build(
        self,
        cutoffs_utc: np.ndarray,
        *,
        contract: str = "contextual",
        context_len: int = 32,
    ) -> CausalSequenceBatch:
        """Build one contract. Channel 0 remains glucose."""
        names = channel_names_for(contract)
        assert_no_reconstructed_native(names)
        origins = np.asarray(cutoffs_utc, dtype=np.int64)
        if origins.size == 0:
            blank = np.zeros(0, dtype=bool)
            return CausalSequenceBatch(
                contract=contract,
                channel_names=names,
                values=np.zeros((0, context_len, len(names)), dtype=np.float32),
                origins=origins,
                cgm_only_mask=blank,
                contextual_mask=blank,
                treatment_eligible_mask=blank,
            )
        mode = "cgm_only" if contract == "cgm_only" else "wearables"
        windows = self._windows(origins, context_len, mode)
        values = np.empty(
            (len(origins), context_len, len(names)), dtype=np.float32
        )
        eligible = np.zeros(len(origins), dtype=bool)
        for index, cutoff in enumerate(origins):
            row, is_eligible = _window_channels(
                windows[index],
                self.tables,
                int(cutoff),
                context_len,
                contract,
            )
            values[index] = row
            eligible[index] = is_eligible
        batch = CausalSequenceBatch(
            contract=contract,
            channel_names=names,
            values=values,
            origins=origins,
            cgm_only_mask=np.zeros(len(origins), dtype=bool),
            contextual_mask=np.zeros(len(origins), dtype=bool),
            treatment_eligible_mask=eligible,
        )
        return _with_cohorts(batch)

    def build_shared(
        self,
        cutoffs_utc: np.ndarray,
        *,
        contracts: tuple[str, ...] = ("cgm_only", "contextual"),
        context_len: int = 32,
    ) -> dict[str, CausalSequenceBatch]:
        """Build every contract from the shared indexes.

        Glucose targets match across contracts. Observation masks and
        minutes-since are derived inside each contract, so a narrower
        contract is not a channel slice of a wider one. A different
        context length is a separate build. Horizon is not an input.
        """
        if not contracts:
            raise ValueError("At least one sequence contract is required.")
        return {
            name: self.build(
                cutoffs_utc, contract=name, context_len=context_len
            )
            for name in contracts
        }


def build_optimized_sequences(
    tables: dict[str, dict[str, list[Any]]],
    cutoffs_utc: np.ndarray,
    *,
    contract: str = "contextual",
    context_len: int = 32,
    iana_zone: str | None = None,
) -> CausalSequenceBatch:
    """Reference-equivalent sequences from shared chronological indexes."""
    builder = IndexedSequenceBuilder(tables, iana_zone=iana_zone)
    return builder.build(
        cutoffs_utc, contract=contract, context_len=context_len
    )


def sequence_cache_note() -> dict[str, Any]:
    """How shared tensors should be keyed. Horizons do not change inputs."""
    return {
        "builder_id": BUILDER_ID,
        "reference_preprocessing": SEQUENCE_PREPROCESSING_VERSION,
        "horizon_independent_inputs": SHARED_INPUTS_ARE_HORIZON_INDEPENDENT,
        "context_lengths_are_not_slices": True,
        "global_series_slice_rejected": True,
        "cgm_only_masks_are_not_a_contextual_slice": True,
    }
