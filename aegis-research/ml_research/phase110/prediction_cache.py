"""Strict content-addressed prediction bundles.

A hit is a manifest plus the median, the quantiles, and the metadata,
all checksummed. A missing checksum is invalid. A median without its
quantiles is not a hit. Legacy arrays stay unverified until a caller
supplies the full identity and a matching checksum. Frozen epoch
directories are never written.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

IMPLEMENTATION_VERSION = "phase110_prediction_cache_v1"
_DTYPES = {"float32": np.float32, "float64": np.float64}
_BUNDLE_FILES = ("median.npy", "quantiles.npy", "manifest.json")
_FROZEN_PARTS = (
    "baseline_epoch",
    "frozen_phase",
    "phase13",
    "phase14",
    "phase15",
    "phase16_tier4",
    "chronos3",
)


class IncompletePredictionCache(RuntimeError):
    """Bytes were left behind without a finished manifest."""


class CorruptPredictionCache(RuntimeError):
    """The manifest or a checksum does not describe the files."""


class CacheConflict(RuntimeError):
    """The same identity already stores different bytes."""


class FrozenEpochError(RuntimeError):
    """Refusing to write inside a preserved freeze epoch."""


@dataclass(frozen=True)
class PredictionIdentity:
    """Every field that is allowed to change a stored forecast."""

    model_identity: str
    architecture: str
    ordered_contract: tuple[str, ...]
    data_fingerprint: str
    preprocessing_id: str
    normalization: str
    ordered_origins_sha256: str
    ordered_origins_count: int
    partition: str
    missing_context_scenario: str
    precision: str
    implementation_version: str
    dependency_versions: tuple[tuple[str, str], ...]
    horizon: int
    quantiles: tuple[float, ...]
    allow_missing: bool = False
    median_is_calibrated_point: bool = False
    uncertainty_kind: str = "native_quantiles"

    def cache_key(self) -> str:
        raw = _canonical(self.as_dict()).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_identity": self.model_identity,
            "architecture": self.architecture,
            "ordered_contract": list(self.ordered_contract),
            "data_fingerprint": self.data_fingerprint,
            "preprocessing_id": self.preprocessing_id,
            "normalization": self.normalization,
            "ordered_origins_sha256": self.ordered_origins_sha256,
            "ordered_origins_count": int(self.ordered_origins_count),
            "partition": self.partition,
            "missing_context_scenario": self.missing_context_scenario,
            "precision": self.precision,
            "implementation_version": self.implementation_version,
            "dependency_versions": {
                key: value for key, value in self.dependency_versions
            },
            "horizon_quantile_contract": {
                "horizon": int(self.horizon),
                "quantiles": [float(item) for item in self.quantiles],
            },
            "allow_missing": bool(self.allow_missing),
            "median_is_calibrated_point": bool(
                self.median_is_calibrated_point
            ),
            "uncertainty_kind": str(self.uncertainty_kind),
        }


def make_identity(
    *,
    model_identity: str,
    architecture: str,
    ordered_contract: list[str] | tuple[str, ...],
    data_fingerprint: str,
    preprocessing_id: str,
    normalization: str | dict[str, Any],
    ordered_origins: np.ndarray,
    partition: str,
    missing_context_scenario: str,
    precision: str,
    dependency_versions: dict[str, str],
    horizon: int,
    quantiles: list[float] | tuple[float, ...],
    implementation_version: str = IMPLEMENTATION_VERSION,
    allow_missing: bool = False,
    median_is_calibrated_point: bool = False,
    uncertainty_kind: str = "native_quantiles",
) -> PredictionIdentity:
    """Hash origins here so the stored identity does not keep the times."""
    if precision not in _DTYPES:
        raise ValueError("Prediction precision must be float32 or float64.")
    if not ordered_contract:
        raise ValueError("The ordered contract is empty.")
    if int(horizon) < 1 or not quantiles:
        raise ValueError("The horizon/quantile contract is empty.")
    origins = np.ascontiguousarray(np.asarray(ordered_origins), dtype=np.int64)
    if origins.ndim != 1:
        raise ValueError("Origins must be a vector, in forecast order.")
    norm = normalization
    if not isinstance(norm, str):
        norm = _canonical(norm)
    pairs = (
        (str(key), str(value)) for key, value in dependency_versions.items()
    )
    versions = tuple(sorted(pairs))
    return PredictionIdentity(
        model_identity=str(model_identity),
        architecture=str(architecture),
        ordered_contract=tuple(str(name) for name in ordered_contract),
        data_fingerprint=str(data_fingerprint),
        preprocessing_id=str(preprocessing_id),
        normalization=str(norm),
        ordered_origins_sha256=_sha256(origins.tobytes()),
        ordered_origins_count=int(origins.size),
        partition=str(partition),
        missing_context_scenario=str(missing_context_scenario),
        precision=precision,
        implementation_version=str(implementation_version),
        dependency_versions=versions,
        horizon=int(horizon),
        quantiles=tuple(float(item) for item in quantiles),
        allow_missing=bool(allow_missing),
        median_is_calibrated_point=bool(median_is_calibrated_point),
        uncertainty_kind=str(uncertainty_kind),
    )


@dataclass(frozen=True)
class LoadedPrediction:
    median: np.ndarray
    quantiles: np.ndarray
    manifest: dict[str, Any]


class PredictionCache:
    """One directory of published bundles. Publication is atomic."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        _assert_writable(self.root)
        self.hits = 0
        self.misses = 0
        self.invalidations = 0

    def store(
        self,
        identity: PredictionIdentity,
        median: np.ndarray,
        quantiles: np.ndarray,
    ) -> LoadedPrediction:
        _assert_writable(self.root)
        median_c = _canonicalize(median, identity.precision)
        quantile_c = _canonicalize(quantiles, identity.precision)
        _check_shapes(identity, median_c, quantile_c)
        key = identity.cache_key()
        dest = self.root / key
        median_bytes = _npy_bytes(median_c)
        quantile_bytes = _npy_bytes(quantile_c)
        manifest = _manifest(
            identity, median_c, quantile_c, median_bytes, quantile_bytes
        )
        text = json.dumps(manifest, indent=2).encode("utf-8")
        with _file_lock(self.root):
            try:
                existing = self._read_published(dest, identity)
            except IncompletePredictionCache:
                existing = None
                self.invalidations += 1
                _remove_tree(dest)
            except CorruptPredictionCache:
                existing = None
                self.invalidations += 1
                _remove_tree(dest)
            if existing is not None:
                _require_same_bytes(existing, median_bytes, quantile_bytes)
                self.hits += 1
                return existing
            if dest.exists():
                self.invalidations += 1
                _remove_tree(dest)
            token = f"{os.getpid()}.{time.monotonic_ns()}"
            partial = self.root / f".{key}.partial.{token}"
            partial.mkdir(parents=True)
            try:
                _write_bytes(partial / "median.npy", median_bytes)
                _write_bytes(partial / "quantiles.npy", quantile_bytes)
                _write_bytes(partial / "manifest.json", text)
                os.replace(partial, dest)
            except Exception:
                _remove_tree(partial)
                raise
        loaded = self._read_published(dest, identity)
        if loaded is None:
            raise IncompletePredictionCache(key)
        return loaded

    def load(self, identity: PredictionIdentity) -> LoadedPrediction | None:
        dest = self.root / identity.cache_key()
        if not dest.exists():
            self.misses += 1
            return None
        try:
            loaded = self._read_published(dest, identity)
        except (IncompletePredictionCache, CorruptPredictionCache):
            self.invalidations += 1
            raise
        if loaded is None:
            self.misses += 1
            return None
        self.hits += 1
        return loaded

    def quarantine(self, key: str) -> Path | None:
        """Move an incomplete or corrupt bundle out of active cache."""
        dest = self.root / key
        if not dest.exists():
            return None
        q_dir = self.root / ".quarantine"
        q_dir.mkdir(parents=True, exist_ok=True)
        target = q_dir / f"{key}.{time.monotonic_ns()}"
        os.replace(dest, target)
        return target

    def inspect(self) -> list[dict[str, Any]]:
        """Status of each published or abandoned directory. No array bytes."""
        if not self.root.exists():
            return []
        rows: list[dict[str, Any]] = []
        for child in sorted(self.root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                if child.is_dir():
                    rows.append(
                        {
                            "name": child.name,
                            "status": "interrupted",
                            "verified": False,
                        }
                    )
                continue
            manifest_path = child / "manifest.json"
            if not manifest_path.is_file():
                rows.append(
                    {
                        "name": child.name,
                        "status": "interrupted",
                        "verified": False,
                    }
                )
                continue
            try:
                manifest = json.loads(
                    manifest_path.read_text(encoding="utf-8")
                )
                _require_checksum_fields(manifest)
                _verify_files(child, manifest)
                rows.append(
                    {
                        "name": child.name,
                        "status": "valid",
                        "verified": True,
                        "precision": manifest.get("dtype"),
                    }
                )
            except (OSError, json.JSONDecodeError, CorruptPredictionCache):
                rows.append(
                    {
                        "name": child.name,
                        "status": "corrupt",
                        "verified": False,
                    }
                )
        return rows

    def _read_published(
        self, dest: Path, identity: PredictionIdentity
    ) -> LoadedPrediction | None:
        if not dest.exists():
            return None
        manifest_path = dest / "manifest.json"
        median_path = dest / "median.npy"
        quantile_path = dest / "quantiles.npy"
        if not manifest_path.is_file():
            if median_path.exists() or quantile_path.exists():
                raise IncompletePredictionCache(dest.name)
            return None
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CorruptPredictionCache(dest.name) from exc
        _require_checksum_fields(manifest)
        if manifest.get("identity") != identity.as_dict():
            raise CacheConflict(dest.name)
        if dest.name != identity.cache_key():
            raise CorruptPredictionCache(dest.name)
        _verify_files(dest, manifest)
        median = _load_canonical(median_path, manifest, "median")
        quantiles = _load_canonical(quantile_path, manifest, "quantiles")
        try:
            _check_shapes(identity, median, quantiles)
        except ValueError as exc:
            raise CorruptPredictionCache(str(exc)) from exc
        return LoadedPrediction(median, quantiles, manifest)


def legacy_status(path: Path) -> str:
    """A bare array, or one with no checksum, is unverified."""
    if not path.is_file():
        return "missing"
    stamp = path.with_suffix(".sha256")
    manifest = path.with_suffix(".manifest.json")
    if not stamp.is_file() and not manifest.is_file():
        return "unverified"
    if stamp.is_file():
        expected = stamp.read_text(encoding="utf-8").strip()
        if not expected:
            return "unverified"
        if expected != _sha256(path.read_bytes()):
            return "corrupt"
    if manifest.is_file():
        try:
            parsed = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return "corrupt"
        if "median_sha256" not in parsed and "content_sha256" not in parsed:
            return "unverified"
    return "checksum_only"


def validate_legacy(
    path: Path,
    identity: PredictionIdentity,
    cache: PredictionCache,
    *,
    quantiles: np.ndarray,
) -> LoadedPrediction:
    """Copy a checksummed legacy median into the strict cache.

    The legacy file is not modified. A missing checksum is not adopted.
    """
    status = legacy_status(path)
    if status != "checksum_only":
        raise IncompletePredictionCache(
            "Legacy predictions stay unverified until the checksum matches."
        )
    _assert_not_frozen(path)
    median = np.load(path, allow_pickle=False)
    return cache.store(identity, median, quantiles)


def _manifest(
    identity: PredictionIdentity,
    median: np.ndarray,
    quantiles: np.ndarray,
    median_bytes: bytes,
    quantile_bytes: bytes,
) -> dict[str, Any]:
    identity_bytes = _canonical(identity.as_dict()).encode("utf-8")
    return {
        "implementation_version": identity.implementation_version,
        "identity": identity.as_dict(),
        "median_sha256": _sha256(median_bytes),
        "quantiles_sha256": _sha256(quantile_bytes),
        "metadata_sha256": _sha256(identity_bytes),
        "median_shape": list(median.shape),
        "quantiles_shape": list(quantiles.shape),
        "dtype": identity.precision,
        "byte_order": "little",
        "layout": "C",
    }


def _require_checksum_fields(manifest: dict[str, Any]) -> None:
    required = ("median_sha256", "quantiles_sha256", "metadata_sha256")
    if any(not manifest.get(name) for name in required):
        raise CorruptPredictionCache("Manifest is missing a checksum.")


def _verify_files(dest: Path, manifest: dict[str, Any]) -> None:
    median_bytes = (dest / "median.npy").read_bytes()
    quantile_bytes = (dest / "quantiles.npy").read_bytes()
    identity = manifest.get("identity")
    if not isinstance(identity, dict):
        raise CorruptPredictionCache("Prediction metadata is missing.")
    identity_bytes = _canonical(identity).encode("utf-8")
    pairs = (
        ("median_sha256", median_bytes),
        ("quantiles_sha256", quantile_bytes),
        ("metadata_sha256", identity_bytes),
    )
    for field, payload in pairs:
        if _sha256(payload) != manifest.get(field):
            raise CorruptPredictionCache(f"{field} does not match the file.")


def _load_canonical(
    path: Path, manifest: dict[str, Any], role: str
) -> np.ndarray:
    values = np.load(path, allow_pickle=False)
    if values.dtype.byteorder == ">":
        raise CorruptPredictionCache(f"{role} is not little-endian.")
    if not values.flags.c_contiguous:
        raise CorruptPredictionCache(f"{role} is not C-contiguous.")
    if role == "median":
        expected = manifest["median_shape"]
    else:
        expected = manifest["quantiles_shape"]
    if list(values.shape) != list(expected):
        raise CorruptPredictionCache(f"{role} shape disagrees.")
    dtype = _DTYPES[str(manifest["dtype"])]
    if values.dtype != dtype:
        raise CorruptPredictionCache(f"{role} dtype disagrees.")
    return values


def _check_shapes(
    identity: PredictionIdentity, median: np.ndarray, quantiles: np.ndarray
) -> None:
    if median.ndim != 2 or quantiles.ndim != 3:
        raise ValueError("Median is (rows, horizon); quantiles add levels.")
    if median.shape[0] != int(identity.ordered_origins_count):
        raise ValueError(
            "Row count disagrees with declared ordered_origins_count."
        )
    rows_match = median.shape[0] == quantiles.shape[0]
    horizons_match = median.shape[1] == quantiles.shape[1]
    if not rows_match or not horizons_match:
        raise ValueError("Median and quantiles disagree on rows or horizon.")
    if median.shape[1] != identity.horizon:
        raise ValueError("Horizon does not match the prediction contract.")
    if quantiles.shape[2] != len(identity.quantiles):
        raise ValueError("Quantile axis disagrees with the contract.")
    if np.isinf(median).any() or np.isinf(quantiles).any():
        raise ValueError("Predictions must not contain +/-inf values.")
    med_nan = np.isnan(median)
    q_nan = np.isnan(quantiles)
    if not identity.allow_missing:
        if identity.uncertainty_kind in ("point_only", "unavailable"):
            if med_nan.any():
                raise ValueError(
                    "Missing/NaN median predictions require allow_missing=True."
                )
        elif med_nan.any() or q_nan.any():
            raise ValueError(
                "Missing/NaN predictions require allow_missing=True."
            )
    elif identity.uncertainty_kind not in ("point_only", "unavailable"):
        for q_idx in range(quantiles.shape[2]):
            if not np.array_equal(med_nan, q_nan[..., q_idx]):
                raise ValueError(
                    "Median and quantile missingness masks must match."
                )
    if quantiles.shape[2] > 1:
        for q_idx in range(quantiles.shape[2] - 1):
            left = quantiles[..., q_idx]
            right = quantiles[..., q_idx + 1]
            both_finite = np.isfinite(left) & np.isfinite(right)
            if np.any(left[both_finite] > right[both_finite] + 1e-5):
                raise ValueError("Quantiles violate monotonic ordering.")
    if not identity.median_is_calibrated_point:
        for q_idx, level in enumerate(identity.quantiles):
            if abs(float(level) - 0.5) <= 1e-6:
                q_med = quantiles[..., q_idx]
                both_finite = np.isfinite(median) & np.isfinite(q_med)
                if not np.allclose(
                    median[both_finite],
                    q_med[both_finite],
                    rtol=1e-4,
                    atol=1e-4,
                ):
                    raise ValueError(
                        "Median disagrees with 0.5 quantile without "
                        "calibrated-point flag."
                    )
                break


def _require_same_bytes(
    existing: LoadedPrediction, median_bytes: bytes, quantile_bytes: bytes
) -> None:
    if existing.manifest.get("median_sha256") != _sha256(median_bytes):
        raise CacheConflict("Median bytes differ for one prediction identity.")
    if existing.manifest.get("quantiles_sha256") != _sha256(quantile_bytes):
        raise CacheConflict("Quantile bytes differ for one identity.")


def _canonicalize(values: np.ndarray, precision: str) -> np.ndarray:
    dtype = _DTYPES[precision]
    array = np.array(values, dtype=dtype, copy=True, order="C")
    if array.dtype.byteorder == ">":
        array = array.astype(array.dtype.newbyteorder("="))
        array = np.ascontiguousarray(array)
    return array


def _npy_bytes(values: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, values, allow_pickle=False)
    return buffer.getvalue()


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_bytes(path: Path, payload: bytes) -> None:
    path.write_bytes(payload)
    fd = os.open(path, os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _assert_writable(path: Path) -> None:
    _assert_not_frozen(path)
    path.mkdir(parents=True, exist_ok=True)


def _assert_not_frozen(path: Path) -> None:
    text = str(path.resolve()).replace("\\", "/").lower()
    if any(part in text for part in _FROZEN_PARTS):
        raise FrozenEpochError(path.name)


def _remove_tree(path: Path) -> None:
    if not path.exists():
        return
    if path.is_symlink():
        raise FrozenEpochError(path.name)
    for name in _BUNDLE_FILES:
        child = path / name
        if child.is_symlink():
            raise FrozenEpochError(child.name)
        if child.is_file():
            child.unlink()
    if path.exists():
        path.rmdir()


class _file_lock:
    def __init__(self, root: Path, timeout: float = 30.0) -> None:
        self.root = root
        self.timeout = timeout
        self.path = root / ".writer.lock"
        self.fd: int | None = None
        self.token = ""

    def __enter__(self) -> _file_lock:
        self.root.mkdir(parents=True, exist_ok=True)
        self.token = (
            f"{os.getpid()}.{threading.get_ident()}.{time.monotonic_ns()}"
        )
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                self.fd = os.open(
                    self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR
                )
                os.write(self.fd, self.token.encode("ascii"))
                return self
            except FileExistsError:
                self._wait(deadline)
            except PermissionError:
                if not self.path.exists():
                    raise
                self._wait(deadline)

    def _wait(self, deadline: float) -> None:
        if time.monotonic() >= deadline:
            raise TimeoutError("Prediction cache lock timed out.")
        time.sleep(0.01)

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        try:
            current = self.path.read_text(encoding="ascii")
        except OSError:
            return
        if current != self.token:
            return
        try:
            self.path.unlink()
        except OSError:
            pass
