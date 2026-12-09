"""Strict prediction-cache contract. Personal records are not loaded."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from ml_research.phase110.prediction_cache import (
    IMPLEMENTATION_VERSION,
    CacheConflict,
    CorruptPredictionCache,
    FrozenEpochError,
    IncompletePredictionCache,
    PredictionCache,
    legacy_status,
    make_identity,
    validate_legacy,
)


def _identity(**overrides: object):
    payload = {
        "model_identity": "weights-a",
        "architecture": "lstm_typed_step_v1",
        "ordered_contract": ("glucose", "glucose_observed"),
        "data_fingerprint": "synthetic-a",
        "preprocessing_id": "prep-a",
        "normalization": "zscore",
        "ordered_origins": np.arange(4, dtype=np.int64),
        "partition": "holdout",
        "missing_context_scenario": "full",
        "precision": "float32",
        "dependency_versions": {"numpy": "2", "torch": "2"},
        "horizon": 4,
        "quantiles": (0.05, 0.5, 0.95),
        "implementation_version": IMPLEMENTATION_VERSION,
    }
    payload.update(overrides)
    return make_identity(**payload)  # type: ignore[arg-type]


def _arrays(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    median = rng.normal(size=(4, 4)).astype(np.float32)
    quantiles = np.stack(
        [median - 1.0, median, median + 1.0], axis=-1
    ).astype(np.float32)
    return median, quantiles


def test_cold_warm_parity_and_missing_key(tmp_path: Path) -> None:
    cache = PredictionCache(tmp_path / "cache")
    identity = _identity()
    assert cache.load(identity) is None
    median, quantiles = _arrays()
    stored = cache.store(identity, median, quantiles)
    warm = cache.load(identity)
    assert warm is not None
    np.testing.assert_array_equal(warm.median, stored.median)
    np.testing.assert_array_equal(warm.quantiles, stored.quantiles)
    np.testing.assert_array_equal(warm.median, np.ascontiguousarray(median))
    assert cache.hits >= 1
    assert cache.misses == 1


def test_different_weights_same_shape_do_not_hit(tmp_path: Path) -> None:
    cache = PredictionCache(tmp_path / "cache")
    left = _identity(model_identity="weights-a")
    right = _identity(model_identity="weights-b")
    median, quantiles = _arrays()
    cache.store(left, median, quantiles)
    assert cache.load(right) is None
    other, other_q = _arrays(1)
    cache.store(right, other, other_q)
    loaded = cache.load(left)
    assert loaded is not None
    np.testing.assert_array_equal(loaded.median, np.ascontiguousarray(median))


def test_origin_order_feature_order_preprocessing_and_normalization(
    tmp_path: Path,
) -> None:
    cache = PredictionCache(tmp_path / "cache")
    base = _identity()
    median, quantiles = _arrays()
    cache.store(base, median, quantiles)
    variants = [
        _identity(ordered_origins=np.arange(4, dtype=np.int64)[::-1]),
        _identity(ordered_contract=("glucose_observed", "glucose")),
        _identity(preprocessing_id="prep-b"),
        _identity(normalization={"method": "robust", "center": 0.0}),
        _identity(data_fingerprint="synthetic-b"),
        _identity(precision="float64"),
        _identity(dependency_versions={"numpy": "9", "torch": "2"}),
        _identity(missing_context_scenario="missing_all_wearables"),
        _identity(partition="development"),
        _identity(architecture="other"),
    ]
    for identity in variants:
        assert cache.load(identity) is None


def test_same_row_count_different_data_misses(tmp_path: Path) -> None:
    cache = PredictionCache(tmp_path / "cache")
    median, quantiles = _arrays()
    cache.store(_identity(data_fingerprint="one"), median, quantiles)
    assert cache.load(_identity(data_fingerprint="two")) is None


def test_missing_and_corrupt_checksums(tmp_path: Path) -> None:
    cache = PredictionCache(tmp_path / "cache")
    identity = _identity()
    median, quantiles = _arrays()
    cache.store(identity, median, quantiles)
    dest = tmp_path / "cache" / identity.cache_key()
    manifest_path = dest / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("median_sha256")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CorruptPredictionCache):
        cache.load(identity)

    cache.store(identity, median, quantiles)
    median_path = dest / "median.npy"
    blob = bytearray(median_path.read_bytes())
    blob[-1] ^= 0xFF
    median_path.write_bytes(blob)
    with pytest.raises(CorruptPredictionCache):
        cache.load(identity)


def test_interrupted_write_is_not_a_hit(tmp_path: Path) -> None:
    cache = PredictionCache(tmp_path / "cache")
    identity = _identity()
    dest = tmp_path / "cache" / identity.cache_key()
    dest.mkdir()
    np.save(dest / "median.npy", _arrays()[0])
    with pytest.raises(IncompletePredictionCache):
        cache.load(identity)
    assert cache.inspect()[0]["status"] == "interrupted"
    median, quantiles = _arrays()
    stored = cache.store(identity, median, quantiles)
    np.testing.assert_array_equal(stored.median, np.ascontiguousarray(median))


def test_median_quantile_mismatch_is_rejected(tmp_path: Path) -> None:
    cache = PredictionCache(tmp_path / "cache")
    median, quantiles = _arrays()
    with pytest.raises(ValueError):
        cache.store(_identity(), median[:3], quantiles)


def test_concurrent_writers(tmp_path: Path) -> None:
    cache = PredictionCache(tmp_path / "cache")
    identity = _identity()
    other = _identity(model_identity="weights-b")
    median, quantiles = _arrays(2)
    alt, alt_q = _arrays(3)

    def _write(item: tuple[object, np.ndarray, np.ndarray]) -> None:
        ident, med, quant = item
        cache.store(ident, med, quant)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(
                _write,
                [
                    (identity, median, quantiles),
                    (identity, median, quantiles),
                    (other, alt, alt_q),
                    (other, alt, alt_q),
                ],
            )
        )
    left = cache.load(identity)
    right = cache.load(other)
    assert left is not None and right is not None
    np.testing.assert_array_equal(left.median, np.ascontiguousarray(median))
    np.testing.assert_array_equal(right.median, np.ascontiguousarray(alt))
    with pytest.raises(CacheConflict):
        cache.store(identity, alt, alt_q)


def test_legacy_arrays_stay_unverified_until_checksum(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy.npy"
    median, quantiles = _arrays()
    np.save(legacy, median)
    assert legacy_status(legacy) == "unverified"
    cache = PredictionCache(tmp_path / "strict")
    with pytest.raises(IncompletePredictionCache):
        validate_legacy(legacy, _identity(), cache, quantiles=quantiles)
    digest_path = legacy.with_suffix(".sha256")
    digest_path.write_text(
        hashlib.sha256(legacy.read_bytes()).hexdigest() + "\n",
        encoding="utf-8",
    )
    before = legacy.read_bytes()
    loaded = validate_legacy(legacy, _identity(), cache, quantiles=quantiles)
    assert legacy.read_bytes() == before
    np.testing.assert_array_equal(loaded.median, median)
    assert legacy_status(legacy) == "checksum_only"


def test_wave3_loader_still_accepts_a_missing_sidecar(tmp_path: Path) -> None:
    """Legacy load accepts a missing sidecar. The new cache does not."""
    from ml_research.phase19.wave3 import _load_checked
    from ml_research.phase110.audit import gaps

    path = tmp_path / "legacy.npy"
    np.save(path, np.ones((2, 2), dtype=np.float32))
    loaded = _load_checked(path, (2, 2))
    assert loaded is not None
    record = gaps("phase19.wave3._load_checked")
    assert record["missing_checksum_invalid"] is False


def test_frozen_epoch_is_not_a_cache_root(tmp_path: Path) -> None:
    with pytest.raises(FrozenEpochError):
        PredictionCache(tmp_path / "phase19_baseline_epoch")


def test_canonical_dtype_and_byte_order(tmp_path: Path) -> None:
    cache = PredictionCache(tmp_path / "cache")
    median, quantiles = _arrays()
    stored = cache.store(
        _identity(precision="float64"),
        median.astype(np.float64),
        quantiles.astype(np.float64),
    )
    assert stored.median.dtype == np.float64
    assert stored.median.flags.c_contiguous
    assert stored.manifest["byte_order"] == "little"
    assert stored.manifest["median_sha256"]
    assert stored.manifest["quantiles_sha256"]
    assert stored.manifest["metadata_sha256"]
