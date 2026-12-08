"""Model, data, and preprocessing changes invalidate affected caches."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml_research.phase16.tiers import SharedReuseStore, content_address
from ml_research.phase17.cache_audit import audit_phase16_caches
from ml_research.phase17.provenance_cache import (
    IncompleteChunksError,
    ProvenanceCache,
    ProvenanceRecord,
)


def _record(**changes: object) -> ProvenanceRecord:
    base = ProvenanceRecord(
        source_data_fingerprint="data-a",
        ordered_origins_sha256="a" * 64,
        ordered_origins_count=4,
        preprocessing_version="v1",
        availability_scenario="A_ORACLE",
        input_feature_contract="cgm_only",
        model_artifact_hash="model-a",
        checkpoint_revision="rev-1",
        context_length=32,
        forecast_horizon_steps=48,
        forecast_horizon_minutes=240,
        numerical_precision="float32",
        dependency_versions={"numpy": "test"},
        config_hashes={"train": "cfg-a"},
        artifact_role="predictions",
    )
    if not changes:
        return base
    return base.replace(**changes)


def test_model_data_and_preprocessing_changes_invalidate_cache(
    tmp_path: Path,
) -> None:
    cache = ProvenanceCache(tmp_path / "cache")
    values = np.arange(6, dtype=np.float32)
    record = _record()
    cache.put_array(record, values)
    loaded = cache.get_array(record)
    assert loaded is not None
    assert np.array_equal(loaded, values)
    assert cache.get_array(record) is not None
    assert cache.hits >= 1

    for changed in (
        _record(model_artifact_hash="model-b"),
        _record(source_data_fingerprint="data-b"),
        _record(preprocessing_version="v2"),
        _record(ordered_origins_sha256="b" * 64),
        _record(availability_scenario="C1_NEAR_RT"),
        _record(input_feature_contract="contextual"),
        _record(checkpoint_revision="rev-2"),
        _record(context_length=48),
        _record(forecast_horizon_steps=12),
        _record(numerical_precision="float64"),
        _record(dependency_versions={"numpy": "other"}),
        _record(config_hashes={"train": "cfg-b"}),
    ):
        assert cache.get_array(changed) is None


def test_existence_and_checksum_mismatch_are_not_hits(tmp_path: Path) -> None:
    cache = ProvenanceCache(tmp_path / "cache")
    record = _record()
    values = np.ones(4, dtype=np.float32)
    cache.put_array(record, values)
    array_path = next((tmp_path / "cache").glob("*.npy"))
    array_path.write_bytes(b"stale-bytes")
    assert cache.get_array(record) is None
    assert cache.rejected == 1
    assert array_path.exists()

    bare = ProvenanceCache(tmp_path / "bare")
    bare.put_array(record, values)
    manifest = next(bare.root.glob("*.manifest.json"))
    array_only = next(bare.root.glob("*.npy"))
    manifest.unlink()
    assert bare.get_array(record) is None
    assert bare.hits == 0
    assert array_only.exists()


def test_resumable_chunks_and_immutable_incumbent(tmp_path: Path) -> None:
    cache = ProvenanceCache(tmp_path / "chunks")
    values = np.arange(80, dtype=np.float64)
    record = _record(artifact_role="chunked")
    with pytest.raises(IncompleteChunksError):
        cache.put_array(
            record,
            values,
            chunk_bytes=128,
            stop_after_chunks=1,
        )
    assert not list((tmp_path / "chunks").glob("*.npy"))
    cache.put_array(record, values, chunk_bytes=128)
    loaded = cache.get_array(record)
    assert loaded is not None
    assert np.array_equal(loaded, values)

    sealed = ProvenanceCache(tmp_path / "sealed")
    sealed_record = _record(artifact_role="incumbent")
    sealed.put_array(sealed_record, values, immutable=True)
    path = next((tmp_path / "sealed").glob("*.npy"))
    digest = path.read_bytes()
    sealed.put_array(sealed_record, values, immutable=True)
    assert path.read_bytes() == digest
    from ml_research.phase17.provenance_cache import ImmutableArtifactError

    with pytest.raises(ImmutableArtifactError):
        sealed.put_array(sealed_record, values + 1.0, immutable=True)
    assert path.read_bytes() == digest


def test_reuse_store_rejects_a_checksum_mismatch(tmp_path: Path) -> None:
    store = SharedReuseStore(tmp_path / "reuse")
    payload = b"phase16-sequence"
    values = np.arange(3, dtype=np.float32)
    store.put_array(payload, values, unit_seconds=0.2)
    assert content_address(payload) == store.put_array(payload, values, 0.0)
    path = next((tmp_path / "reuse").glob("*.npy"))
    path.write_bytes(b"corrupt")
    assert store.get_array(payload, unit_seconds=0.2) is None
    assert store.rejected == 1
    assert path.exists()


def test_phase16_audit_rejects_existence_only_and_writes_nothing(
    tmp_path: Path,
) -> None:
    root = tmp_path / "research"
    tier4 = root / "data_local" / "cache" / "phase16_tier4"
    tier4.mkdir(parents=True)
    forecast = tier4 / "predictions.npz"
    np.savez(forecast, values=np.arange(2))
    before = forecast.read_bytes()
    feature = root / "data_local" / "cache" / "features_abc.npz"
    feature.parent.mkdir(parents=True, exist_ok=True)
    np.savez(feature, x_mat=np.ones(2))
    meta = feature.with_name(feature.stem + ".meta.json")
    meta.write_text('{"npz_sha256": "0"}', encoding="utf-8")
    report = audit_phase16_caches(root)
    assert report["n_reuse_allowed"] == 0
    assert report["status_counts"]["FILE_EXISTENCE_ONLY"] == 1
    assert "LEGACY_PARTIAL_PROVENANCE" in report["status_counts"] or (
        "CHECKSUM_MISMATCH_LEFT_IN_PLACE" in report["status_counts"]
    )
    assert forecast.read_bytes() == before
    assert report["phase15_chronos_rewritten"] is False


def test_protected_incumbent_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        ProvenanceCache(tmp_path / "cache" / "chronos3")
