"""Chunked, resumable sequence tensors for the broader historical regimes.

The memmap is a stack of per-origin windows. It is not one global series
that later code slices across forecast origins. A finished file is opened
again only when its provenance and checksum still match.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.evaluation import make_chronological_splits
from ml_research.ingest import load_processed_tables
from ml_research.manifest import sha256_file
from ml_research.phase16.screen_data import (
    assert_no_personal_markers,
    candidate_origins,
)
from ml_research.phase17.lightgbm_trajectories import select_bounded_origins
from ml_research.phase17.provenance_cache import (
    ProvenanceRecord,
    _atomic_bytes,
    current_dependency_versions,
    hash_ordered_origins,
)
from ml_research.phase17.sequence_contract import channel_names_for
from ml_research.phase18.sequence_builder import (
    BUILDER_ID,
    IndexedSequenceBuilder,
    sequence_cache_note,
)
from ml_research.privacy import assert_private_output_path
from ml_research.provenance import compute_dataset_fingerprint

PREPROCESSING_VERSION = "phase18_sequence_v1"
CONTEXT_LEN = 288
HORIZON_STEPS = 48
REGIME_DAYS: dict[str, int] = {
    "d60": 60,
    "m3": 92,
    "m6": 183,
    "m12": 365,
}


def _record(
    *,
    fingerprint: str,
    origins: np.ndarray,
    contract: str,
    context_len: int,
    versions: dict[str, str],
    regime: str,
) -> ProvenanceRecord:
    return ProvenanceRecord(
        source_data_fingerprint=fingerprint,
        ordered_origins_sha256=hash_ordered_origins(origins),
        ordered_origins_count=int(len(origins)),
        preprocessing_version=PREPROCESSING_VERSION,
        availability_scenario="causal_cutoff",
        input_feature_contract=contract,
        model_artifact_hash="feature_cache_independent_of_weights",
        checkpoint_revision=BUILDER_ID,
        context_length=int(context_len),
        forecast_horizon_steps=HORIZON_STEPS,
        forecast_horizon_minutes=HORIZON_STEPS * 5,
        numerical_precision="float32",
        dependency_versions=versions,
        config_hashes={
            "builder": BUILDER_ID,
            "regime": regime,
            "horizon_independent_inputs": "true",
            "context_lengths_are_not_slices": "true",
        },
        artifact_role="sequence_features",
    )


def _paths(dest: Path, key: str) -> tuple[Path, Path, Path]:
    return (
        dest / f"{key}.mmap",
        dest / f"{key}.manifest.json",
        dest / f"{key}.chunks.json",
    )


def write_chunked_sequences(
    tables: dict[str, dict[str, list[Any]]],
    origins: np.ndarray,
    dest_dir: str | Path,
    *,
    contract: str = "contextual",
    context_len: int = CONTEXT_LEN,
    regime: str = "custom",
    chunk_rows: int = 2048,
    builder: IndexedSequenceBuilder | None = None,
) -> dict[str, Any]:
    """Fill a memmap in origin chunks. Completed chunks are not rebuilt."""
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive.")
    vector = np.ascontiguousarray(np.asarray(origins, dtype=np.int64))
    dest = assert_private_output_path(Path(dest_dir))
    dest.mkdir(parents=True, exist_ok=True)
    versions = current_dependency_versions()
    fingerprint = compute_dataset_fingerprint(tables)
    record = _record(
        fingerprint=fingerprint,
        origins=vector,
        contract=contract,
        context_len=context_len,
        versions=versions,
        regime=regime,
    )
    key = record.cache_key()
    array_path, manifest_path, chunk_path = _paths(dest, key)
    names = channel_names_for(contract)
    shape = (int(len(vector)), int(context_len), len(names))
    if manifest_path.exists() and array_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sealed = manifest.get("complete") is True
        checksum_ok = manifest.get("content_sha256") == sha256_file(array_path)
        if sealed and manifest.get("cache_key") == key and checksum_ok:
            return {
                "cache_key": key,
                "resumed_complete": True,
                "n_origins": int(len(vector)),
                "shape": list(shape),
                "relative_array": array_path.name,
            }
        if sealed:
            from ml_research.phase18.cache_contract import CorruptArtifactError

            raise CorruptArtifactError(
                "Completed sequence memmap failed checksum validation."
            )
    fresh = not array_path.exists()
    memmap = np.lib.format.open_memmap(
        array_path,
        mode="w+" if fresh else "r+",
        dtype=np.float32,
        shape=shape,
    )
    done: set[int] = set()
    if chunk_path.exists():
        stored = json.loads(chunk_path.read_text(encoding="utf-8"))
        if stored.get("cache_key") == key:
            done = {int(item) for item in stored.get("completed_starts", [])}
    owner = builder if builder is not None else IndexedSequenceBuilder(tables)
    try:
        for start in range(0, len(vector), chunk_rows):
            if start in done:
                continue
            stop = min(len(vector), start + chunk_rows)
            batch = owner.build(
                vector[start:stop], contract=contract, context_len=context_len
            )
            if batch.values.shape != (stop - start, context_len, len(names)):
                raise RuntimeError("Sequence chunk changed shape.")
            memmap[start:stop] = batch.values
            memmap.flush()
            done.add(start)
            _atomic_bytes(
                chunk_path,
                json.dumps(
                    {
                        "cache_key": key,
                        "completed_starts": sorted(done),
                        "n_origins": int(len(vector)),
                    },
                    sort_keys=True,
                ).encode("utf-8"),
            )
    finally:
        memmap.flush()
        del memmap
    digest = sha256_file(array_path)
    manifest = record.as_dict()
    manifest.update(
        {
            "cache_key": key,
            "content_sha256": digest,
            "shape": list(shape),
            "dtype": "float32",
            "channel_names": list(names),
            "chunk_rows": int(chunk_rows),
            "complete": True,
            "builder": sequence_cache_note(),
            "immutable": True,
        }
    )
    _atomic_bytes(
        manifest_path, json.dumps(manifest, sort_keys=True).encode("utf-8")
    )
    return {
        "cache_key": key,
        "resumed_complete": False,
        "n_origins": int(len(vector)),
        "shape": list(shape),
        "content_sha256": digest,
        "relative_array": array_path.name,
    }


def _trailing_mask(origins: np.ndarray, days: int) -> np.ndarray:
    if origins.size == 0:
        return np.zeros(0, dtype=bool)
    start = int(origins[-1]) - int(days) * 86400
    return origins >= start


def _indexes(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.asarray(mask, dtype=bool)).astype(np.int32)


def materialize_broader_tensors(
    root: str | Path,
    *,
    context_len: int = CONTEXT_LEN,
    chunk_rows: int = 2048,
) -> dict[str, Any]:
    """Write the stride-1 contextual tensor and a separate CGM-only tensor.

    Observation masks are contract-specific, so CGM-only is not a slice
    of the contextual channels. Both files are stacks of per-origin windows.
    """
    research = Path(root)
    tables = load_processed_tables(research / "data_local" / "processed")
    events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    origins = candidate_origins(
        events, context_length=context_len, horizon=HORIZON_STEPS, stride=1
    )
    dest = assert_private_output_path(
        research / "data_local" / "cache" / "phase18_sequences"
    )
    builder = IndexedSequenceBuilder(tables)
    written = write_chunked_sequences(
        tables,
        origins,
        dest,
        contract="contextual",
        context_len=context_len,
        regime="eligible_stride1",
        chunk_rows=chunk_rows,
        builder=builder,
    )
    splits = make_chronological_splits(origins)
    regime_indexes: dict[str, np.ndarray] = {}
    for name, days in REGIME_DAYS.items():
        regime_indexes[name] = _indexes(_trailing_mask(origins, days))
    regime_indexes["dev"] = _indexes(splits.train_mask | splits.cal_mask)
    regime_indexes["holdout_5min"] = _indexes(splits.holdout_mask)
    bounded = select_bounded_origins(tables["cgm"]["event_utc"])
    bounded_in_parent = np.isin(bounded, origins)
    if bool(np.all(bounded_in_parent)):
        regime_indexes["bounded_60d_stride6"] = _indexes(
            np.isin(origins, bounded)
        )
        bounded_separate = None
    else:
        bounded_separate = write_chunked_sequences(
            tables,
            bounded,
            dest,
            contract="contextual",
            context_len=context_len,
            regime="bounded_60d_stride6",
            chunk_rows=chunk_rows,
            builder=builder,
        )
    probe_n = min(8, len(origins))
    if probe_n == 0:
        channel_share_ok = False
        share_gap = None
    else:
        probe = origins[:probe_n]
        shared = builder.build_shared(
            probe,
            contracts=("cgm_only", "contextual"),
            context_len=context_len,
        )
        cgm = np.asarray(shared["cgm_only"].values, dtype=np.float64)
        width = cgm.shape[-1]
        prefix = np.asarray(
            shared["contextual"].values[:, :, :width], dtype=np.float64
        )
        same = np.array_equal(cgm, prefix, equal_nan=True)
        channel_share_ok = bool(same)
        if same:
            share_gap = 0.0
        else:
            gap = np.abs(cgm - prefix)
            gap[np.isnan(cgm) & np.isnan(prefix)] = 0.0
            share_gap = float(np.nanmax(gap)) if gap.size else None
    cgm_written = write_chunked_sequences(
        tables,
        origins,
        dest,
        contract="cgm_only",
        context_len=context_len,
        regime="eligible_stride1_cgm_only",
        chunk_rows=chunk_rows,
        builder=builder,
    )
    index_dir = dest / "regimes"
    index_dir.mkdir(parents=True, exist_ok=True)
    public_regimes: dict[str, Any] = {}
    for name, index in regime_indexes.items():
        path = index_dir / f"{name}.npy"
        np.save(path, index)
        public_regimes[name] = {
            "n_origins": int(index.size),
            "index_sha256": sha256_file(path),
            "parent": "eligible_stride1",
        }
    summary = {
        "preprocessing_version": PREPROCESSING_VERSION,
        "builder": BUILDER_ID,
        "context_len": int(context_len),
        "horizon_steps": HORIZON_STEPS,
        "horizon_independent_inputs": True,
        "cgm_only_is_channel_prefix": channel_share_ok,
        "cgm_only_prefix_max_abs_diff": share_gap,
        "parent": written,
        "cgm_only": cgm_written,
        "n_eligible_stride1": int(len(origins)),
        "regimes": public_regimes,
        "bounded_60d_stride6_separate": bounded_separate,
        "channel_names": list(channel_names_for("contextual")),
        "cgm_channel_names": list(channel_names_for("cgm_only")),
    }
    assert_no_personal_markers(summary)
    _atomic_bytes(
        dest / "coverage.json",
        json.dumps(summary, indent=2, sort_keys=True).encode("utf-8"),
    )
    return summary
