"""Stage timings for the reference and indexed sequence builders.

Warm timings load a cache that was just written. They do not rebuild
windows. Stage seconds on that path are zero except cache deserialization.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ml_research.foundation import context as context_mod
from ml_research.phase17 import sequence_contract as contract_mod
from ml_research.phase17.provenance_cache import (
    ProvenanceCache,
    ProvenanceRecord,
    current_dependency_versions,
    hash_ordered_origins,
)
from ml_research.phase17.sequence_contract import build_causal_sequences
from ml_research.phase18 import sequence_builder as builder_mod
from ml_research.phase18.sequence_builder import (
    BUILDER_ID,
    build_optimized_sequences,
)
from ml_research.provenance import compute_dataset_fingerprint

STAGE_NAMES: tuple[str, ...] = (
    "cgm_indexing",
    "duplicate_revision_resolution",
    "wearable_indexing",
    "workout_indexing",
    "treatment_history",
    "calendar_features",
    "timezone_handling",
    "availability_filtering",
    "sequence_slicing",
    "python_object_creation",
    "tensor_assembly",
    "cache_serialization",
)


def _blank() -> dict[str, float]:
    return {name: 0.0 for name in STAGE_NAMES}


class _Accumulator:
    def __init__(self) -> None:
        self.raw: dict[str, float] = {}
        self._saved: list[tuple[Any, str, Any]] = []

    def add(self, bucket: str, seconds: float) -> None:
        self.raw[bucket] = self.raw.get(bucket, 0.0) + seconds

    def patch(self, module: Any, name: str, bucket: str) -> None:
        original = getattr(module, name)
        accumulator = self

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                accumulator.add(bucket, time.perf_counter() - started)

        setattr(module, name, wrapped)
        self._saved.append((module, name, original))

    def restore(self) -> None:
        for module, name, original in reversed(self._saved):
            setattr(module, name, original)
        self._saved.clear()


def _reference_patches(timer: _Accumulator) -> None:
    timer.patch(
        context_mod,
        "resolve_point_in_time_cgm",
        "duplicate_revision_resolution",
    )
    timer.patch(context_mod, "_cgm_visible_series", "cgm_series")
    timer.patch(context_mod, "_bin_points_exclusive", "bin_points")
    timer.patch(contract_mod, "_preindex_wearables", "wearable_indexing")
    timer.patch(contract_mod, "_preindex_workouts", "workout_indexing")
    timer.patch(contract_mod, "_treatment_block", "treatment_history")
    timer.patch(context_mod, "_calendar_arrays", "calendar_inclusive")
    timer.patch(context_mod, "_visible_offsets", "visible_offsets")
    timer.patch(context_mod, "_local_parts", "local_parts")
    timer.patch(context_mod, "_offset_at", "offset_at")
    timer.patch(context_mod, "_prorate_interval_totals", "prorate")
    timer.patch(context_mod, "_workout_state", "workout_state")
    timer.patch(contract_mod, "_window_channels", "window_inclusive")
    timer.patch(contract_mod, "_trend", "trend")
    timer.patch(contract_mod, "_minutes_since", "minutes_since")


def _optimized_patches(timer: _Accumulator) -> None:
    _reference_patches(timer)
    timer.patch(builder_mod, "fast_preindex_wearables", "fast_wear")
    timer.patch(builder_mod, "_preindex_workouts", "workout_indexing")
    timer.patch(context_mod, "_CgmOffsetIndex", "offset_index")


def _stages_from_raw(
    raw: dict[str, float], wall: float, cache_seconds: float
) -> dict[str, float]:
    """Fold inclusive timers into the twelve exclusive stage names."""
    duplicate = raw.get("duplicate_revision_resolution", 0.0)
    cgm = max(0.0, raw.get("cgm_series", 0.0) - duplicate)
    cgm += raw.get("bin_points", 0.0)
    calendar = raw.get("calendar_inclusive", 0.0)
    local_parts = raw.get("local_parts", 0.0)
    offset_at = raw.get("offset_at", 0.0)
    # Clock encoding and offset lookup sit inside calendar arrays.
    calendar = max(0.0, calendar - local_parts - offset_at)
    timezone = (
        raw.get("visible_offsets", 0.0)
        + local_parts
        + offset_at
        + raw.get("offset_index", 0.0)
    )
    treatment = raw.get("treatment_history", 0.0)
    tensor = raw.get("trend", 0.0) + raw.get("minutes_since", 0.0)
    slicing = raw.get("window_inclusive", 0.0) - treatment - tensor
    wearable = raw.get("wearable_indexing", 0.0) + raw.get("fast_wear", 0.0)
    times = {
        "cgm_indexing": cgm,
        "duplicate_revision_resolution": duplicate,
        "wearable_indexing": wearable,
        "workout_indexing": raw.get("workout_indexing", 0.0),
        "treatment_history": treatment,
        "calendar_features": calendar,
        "timezone_handling": timezone,
        "availability_filtering": raw.get("prorate", 0.0)
        + raw.get("workout_state", 0.0),
        "sequence_slicing": max(0.0, slicing),
        "python_object_creation": 0.0,
        "tensor_assembly": tensor,
        "cache_serialization": cache_seconds,
    }
    accounted = sum(
        value
        for name, value in times.items()
        if name != "python_object_creation"
    )
    times["python_object_creation"] = max(0.0, wall - accounted)
    return {name: times[name] for name in STAGE_NAMES}


def _max_abs_diff(left: np.ndarray, right: np.ndarray) -> float:
    """Largest absolute gap. NaN matches NaN and does not inflate the gap."""
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    left_nan = np.isnan(a)
    right_nan = np.isnan(b)
    if np.any(left_nan != right_nan):
        return float("inf")
    if np.array_equal(a, b, equal_nan=True):
        return 0.0
    gap = np.abs(a - b)
    gap = gap[~left_nan]
    if gap.size == 0:
        return 0.0
    return float(np.max(gap))


def _round(times: dict[str, float]) -> dict[str, float]:
    return {name: round(float(times[name]), 6) for name in STAGE_NAMES}


def _store_and_reload(
    cache: ProvenanceCache,
    tables: dict[str, dict[str, list[Any]]],
    origins: np.ndarray,
    values: np.ndarray,
    *,
    contract: str,
    context_len: int,
    builder_name: str,
    versions: dict[str, str],
    fingerprint: str,
) -> tuple[float, float]:
    record = ProvenanceRecord(
        source_data_fingerprint=fingerprint,
        ordered_origins_sha256=hash_ordered_origins(origins),
        ordered_origins_count=int(len(origins)),
        preprocessing_version=f"phase18_profile_{builder_name}",
        availability_scenario="causal_cutoff",
        input_feature_contract=contract,
        model_artifact_hash="feature_cache_independent_of_weights",
        checkpoint_revision="none",
        context_length=int(context_len),
        forecast_horizon_steps=48,
        forecast_horizon_minutes=240,
        numerical_precision="float32",
        dependency_versions=versions,
        config_hashes={"builder": builder_name, "role": "sequence_features"},
        artifact_role="sequence_features",
    )
    started = time.perf_counter()
    cache.put_array(record, np.asarray(values, dtype=np.float32))
    put_seconds = time.perf_counter() - started
    started = time.perf_counter()
    loaded = cache.get_array(record)
    warm_seconds = time.perf_counter() - started
    if loaded is None:
        raise RuntimeError("Warm sequence cache did not hit.")
    return put_seconds, warm_seconds


def profile_sequence_construction(
    tables: dict[str, dict[str, list[Any]]],
    cutoffs_utc: np.ndarray,
    cache: ProvenanceCache,
    *,
    contract: str = "contextual",
    context_len: int = 32,
) -> dict[str, Any]:
    """Cold and warm timings for the reference builder and the indexed one."""
    origins = np.asarray(cutoffs_utc, dtype=np.int64)
    versions = current_dependency_versions()
    fingerprint = compute_dataset_fingerprint(tables)

    reference_timer = _Accumulator()
    _reference_patches(reference_timer)
    started = time.perf_counter()
    try:
        reference = build_causal_sequences(
            tables, origins, contract=contract, context_len=context_len
        )
    finally:
        reference_timer.restore()
    reference_build = time.perf_counter() - started
    reference_put, reference_warm = _store_and_reload(
        cache,
        tables,
        origins,
        reference.values,
        contract=contract,
        context_len=context_len,
        builder_name="reference",
        versions=versions,
        fingerprint=fingerprint,
    )
    reference_wall = reference_build + reference_put
    reference_stages = _stages_from_raw(
        reference_timer.raw, reference_wall, reference_put
    )

    optimized_timer = _Accumulator()
    _optimized_patches(optimized_timer)
    started = time.perf_counter()
    try:
        optimized = build_optimized_sequences(
            tables, origins, contract=contract, context_len=context_len
        )
    finally:
        optimized_timer.restore()
    optimized_build = time.perf_counter() - started
    optimized_put, optimized_warm = _store_and_reload(
        cache,
        tables,
        origins,
        optimized.values,
        contract=contract,
        context_len=context_len,
        builder_name=BUILDER_ID,
        versions=versions,
        fingerprint=fingerprint,
    )
    optimized_wall = optimized_build + optimized_put
    optimized_stages = _stages_from_raw(
        optimized_timer.raw, optimized_wall, optimized_put
    )
    cold_speedup = (
        None
        if optimized_wall <= 0
        else reference_wall / optimized_wall
    )
    warm_speedup = (
        None if optimized_warm <= 0 else reference_warm / optimized_warm
    )
    warm_reference = _blank()
    warm_reference["cache_serialization"] = reference_warm
    warm_optimized = _blank()
    warm_optimized["cache_serialization"] = optimized_warm
    diff = _max_abs_diff(reference.values, optimized.values)
    return {
        "n_origins": int(origins.size),
        "context_len": int(context_len),
        "contract": contract,
        "parity_max_abs_diff": diff,
        "cold": {
            "reference_seconds": round(reference_wall, 6),
            "optimized_seconds": round(optimized_wall, 6),
            "speedup": None
            if cold_speedup is None
            else round(float(cold_speedup), 4),
            "reference_stages": _round(reference_stages),
            "optimized_stages": _round(optimized_stages),
        },
        "warm": {
            "reference_seconds": round(reference_warm, 6),
            "optimized_seconds": round(optimized_warm, 6),
            "speedup": None
            if warm_speedup is None
            else round(float(warm_speedup), 4),
            "reference_stages": _round(warm_reference),
            "optimized_stages": _round(warm_optimized),
        },
    }
