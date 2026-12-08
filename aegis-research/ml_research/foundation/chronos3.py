"""Local-only Chronos-3 Mini wrapper with batch isolation & caching."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml_research.foundation.chronos_limits import describe_context_consumption
from ml_research.foundation.context import CONTEXT_PREPROCESSING_VERSION
from ml_research.foundation.performance import PeakResourceTracker
from ml_research.manifest import sha256_file
from ml_research.privacy import assert_private_output_path

CHRONOS3_MINI_REPO_ID = "amazon/chronos-3-mini"
CHRONOS3_MINI_REVISION = "5cb6b99d5bc3d8c2817dd54045e683835aba4746"
CHRONOS3_MINI_WEIGHTS_SHA256 = (
    "dc42c2b3f18cfac3838af76fc325a54a88ddf44b170268a80f719b133504ca4c"
)
DEFAULT_QUANTILE_LEVELS: list[float] = [0.05, 0.10, 0.50, 0.90, 0.95]


def preprocessing_code_version() -> str:
    """Hash the sequence builder and this wrapper plus the context version."""
    pkg = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    digest.update(CONTEXT_PREPROCESSING_VERSION.encode("utf-8"))
    for name in ("context.py", "chronos3.py", "chronos_limits.py"):
        path = pkg / name
        if path.exists():
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def package_versions() -> dict[str, str]:
    """Versions that change Chronos numerical results."""
    found: dict[str, str] = {}
    for pkg in ("chronos-forecasting", "torch", "numpy", "safetensors"):
        try:
            found[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            found[pkg] = "missing"
    return found


def checkpoint_file_hashes(model_dir: str | Path) -> dict[str, str]:
    """SHA-256 of the weights and the config actually on disk."""
    root = Path(model_dir)
    weights = root / "model.safetensors"
    config = root / "config.json"
    return {
        "checkpoint_sha256": sha256_file(weights) if weights.exists() else "",
        "config_sha256": sha256_file(config) if config.exists() else "",
    }


def _canonical_array(value: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(value, dtype=np.float32))


def compute_chronos_cache_key(
    inputs: list[dict[str, Any]],
    *,
    checkpoint_sha256: str,
    config_sha256: str,
    prediction_length: int,
    quantile_levels: list[float],
    aggregation: str | None,
    aggregation_indices: list[int] | None,
    context_length: int,
    dtype_name: str,
    cross_learning: bool,
    batch_size: int,
    versions: dict[str, str] | None = None,
    preprocess_version: str | None = None,
) -> str:
    """Identity covering every input the Chronos call can depend on."""
    payload: dict[str, Any] = {
        "checkpoint_sha256": checkpoint_sha256,
        "config_sha256": config_sha256,
        "prediction_length": int(prediction_length),
        "quantile_levels": [float(q) for q in quantile_levels],
        "aggregation": aggregation,
        "aggregation_indices": aggregation_indices,
        "context_length": int(context_length),
        "dtype": dtype_name,
        "cross_learning": bool(cross_learning),
        "batch_size": int(batch_size),
        "package_versions": versions or package_versions(),
        "preprocessing_version": preprocess_version
        or preprocessing_code_version(),
        "windows": [],
    }
    digest = hashlib.sha256()
    digest.update(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    )
    for item in inputs:
        target = _canonical_array(item["target"])
        digest.update(str(tuple(target.shape)).encode("utf-8"))
        digest.update(target.tobytes())
        past = item.get("past_covariates") or {}
        for key in sorted(past):
            arr = _canonical_array(past[key])
            digest.update(key.encode("utf-8"))
            digest.update(str(tuple(arr.shape)).encode("utf-8"))
            digest.update(arr.tobytes())
        future = item.get("future_covariates") or {}
        for key in sorted(future):
            arr = _canonical_array(future[key])
            digest.update(b"future:")
            digest.update(key.encode("utf-8"))
            digest.update(str(tuple(arr.shape)).encode("utf-8"))
            digest.update(arr.tobytes())
    return digest.hexdigest()


def _write_verified_cache(path: Path, quantiles: np.ndarray) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    with open(tmp, "wb") as handle:
        np.savez(handle, quantiles=quantiles)
    os.replace(tmp, path)
    digest = sha256_file(path)
    side = path.with_suffix(path.suffix + ".sha256")
    side.write_text(digest + "\n", encoding="utf-8")


def _read_verified_cache(path: Path) -> np.ndarray | None:
    """Return cached quantiles, or None if the artifact is corrupt."""
    side = path.with_suffix(path.suffix + ".sha256")
    if not path.exists() or not side.exists():
        return None
    try:
        expected = side.read_text(encoding="utf-8").strip()
        if sha256_file(path) != expected:
            path.unlink(missing_ok=True)
            side.unlink(missing_ok=True)
            return None
        with np.load(path) as data:
            return np.array(data["quantiles"], copy=True)
    except (OSError, ValueError, KeyError):
        path.unlink(missing_ok=True)
        side.unlink(missing_ok=True)
        return None


class ChronosUnavailableError(RuntimeError):
    """Raised when pinned local Chronos-3 Mini weights/pkg are unavailable."""


class Chronos3MiniForecaster:
    """Strictly offline Chronos-3 Mini forecaster (cross_learning=False)."""

    name = "Chronos3_Mini"

    def __init__(
        self,
        model_dir: str | Path = "models_local/chronos-3-mini",
        device: str | None = None,
        dtype_name: str = "float32",
        verify_weights_hash: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype_name = dtype_name
        self.dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[dtype_name]
        self.verify_weights_hash = verify_weights_hash
        self._pipeline: Any = None

    def _load(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"

        weights_p = self.model_dir / "model.safetensors"
        if not weights_p.exists():
            raise ChronosUnavailableError(
                f"Missing local Chronos-3 Mini weights at {weights_p}."
            )
        if self.verify_weights_hash:
            actual_sha = sha256_file(weights_p)
            if actual_sha != CHRONOS3_MINI_WEIGHTS_SHA256:
                raise ChronosUnavailableError(
                    f"Weights SHA-256 mismatch: {actual_sha}"
                )
        try:
            from chronos import BaseChronosPipeline
        except ImportError as exc:
            raise ChronosUnavailableError(
                "chronos-forecasting package not installed."
            ) from exc

        self._pipeline = BaseChronosPipeline.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            device_map=self.device,
            dtype=self.dtype,
        )
        return self._pipeline

    def predict_quantiles_batched(
        self,
        inputs: list[dict[str, Any]],
        prediction_length: int = 12,
        quantile_levels: list[float] | None = None,
        batch_size: int = 128,
        aggregation: str | None = None,
        aggregation_indices: list[int] | None = None,
        cache_dir: str | Path | None = None,
        cache_meta: dict[str, Any] | None = None,
        cross_learning: bool = False,
        context_length: int | None = None,
        profile_single_window: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Predict quantiles ``(N, Q, H)`` with batch isolation by default.

        ``aggregation="min"`` forecasts the interval minimum. Chronos-3 then
        returns a horizon of length 1. ``cache_meta`` is not part of the
        cache identity.
        """
        del cache_meta
        q_levels = list(quantile_levels or DEFAULT_QUANTILE_LEVELS)
        out_h = 1 if aggregation else prediction_length
        if not inputs:
            return np.empty((0, len(q_levels), out_h), dtype=np.float32), {
                "latency_sec": 0.0,
                "cache_hit": False,
                "single_window_latency_sec": None,
                "batched_throughput_per_sec": 0.0,
            }

        requested = max(
            int(np.asarray(item["target"]).shape[-1]) for item in inputs
        )
        model_limit = requested
        if self.model_dir.joinpath("config.json").exists():
            from ml_research.foundation.chronos_limits import checkpoint_limits

            model_limit = int(
                checkpoint_limits(self.model_dir)["context_length"]
            )
        limit_for_call = (
            int(context_length) if context_length is not None else requested
        )
        consumption = describe_context_consumption(
            max(requested, limit_for_call), model_limit
        )
        consumed = min(limit_for_call, model_limit, requested)
        hashes = checkpoint_file_hashes(self.model_dir)
        if self.verify_weights_hash and hashes["checkpoint_sha256"]:
            if hashes["checkpoint_sha256"] != CHRONOS3_MINI_WEIGHTS_SHA256:
                raise ChronosUnavailableError(
                    f"Weights SHA-256 mismatch: {hashes['checkpoint_sha256']}"
                )
        versions = package_versions()
        prep_version = preprocessing_code_version()
        cache_key = compute_chronos_cache_key(
            inputs,
            checkpoint_sha256=hashes["checkpoint_sha256"]
            or CHRONOS3_MINI_WEIGHTS_SHA256,
            config_sha256=hashes["config_sha256"],
            prediction_length=prediction_length,
            quantile_levels=q_levels,
            aggregation=aggregation,
            aggregation_indices=aggregation_indices,
            context_length=consumed,
            dtype_name=self.dtype_name,
            cross_learning=cross_learning,
            batch_size=batch_size,
            versions=versions,
            preprocess_version=prep_version,
        )
        cache_path: Path | None = None
        if cache_dir is not None:
            cdir = assert_private_output_path(cache_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            cache_path = cdir / f"chronos3_{cache_key[:32]}.npz"
            cached = _read_verified_cache(cache_path)
            if cached is not None:
                return cached, {
                    "latency_sec": 0.0,
                    "cache_hit": True,
                    "cache_key": cache_key,
                    "context_consumption": consumption,
                    "cross_learning": cross_learning,
                    "single_window_latency_sec": None,
                    "batched_throughput_per_sec": None,
                    "peak_rss_mb": None,
                    "peak_vram_mb": None,
                }

        pipe = self._load()
        live_limit = int(pipe.model_context_length)
        consumption = describe_context_consumption(
            max(requested, limit_for_call), live_limit
        )
        live_consumed = min(limit_for_call, live_limit)
        if live_consumed != consumed:
            consumed = live_consumed
            cache_key = compute_chronos_cache_key(
                inputs,
                checkpoint_sha256=hashes["checkpoint_sha256"]
                or CHRONOS3_MINI_WEIGHTS_SHA256,
                config_sha256=hashes["config_sha256"],
                prediction_length=prediction_length,
                quantile_levels=q_levels,
                aggregation=aggregation,
                aggregation_indices=aggregation_indices,
                context_length=consumed,
                dtype_name=self.dtype_name,
                cross_learning=cross_learning,
                batch_size=batch_size,
                versions=versions,
                preprocess_version=prep_version,
            )
            if cache_dir is not None:
                cache_path = cdir / f"chronos3_{cache_key[:32]}.npz"
        single_sec: float | None = None
        if profile_single_window and len(inputs) > 1:
            t_one = time.perf_counter()
            self._forward_chunk(
                pipe,
                inputs[:1],
                prediction_length,
                q_levels,
                batch_size=1,
                aggregation=aggregation,
                aggregation_indices=aggregation_indices,
                cross_learning=False,
                context_length=consumed,
            )
            single_sec = time.perf_counter() - t_one

        tracker = PeakResourceTracker()
        t0 = time.perf_counter()
        with tracker:
            all_q: list[np.ndarray] = []
            for start in range(0, len(inputs), batch_size):
                chunk = inputs[start : start + batch_size]
                batch_arr = self._forward_chunk(
                    pipe,
                    chunk,
                    prediction_length,
                    q_levels,
                    batch_size=batch_size,
                    aggregation=aggregation,
                    aggregation_indices=aggregation_indices,
                    cross_learning=cross_learning,
                    context_length=consumed,
                )
                all_q.append(batch_arr)
            out = np.concatenate(all_q, axis=0)
        elapsed = time.perf_counter() - t0
        if len(inputs) == 1:
            single_sec = elapsed
        resources = tracker.snapshot()
        meta: dict[str, Any] = {
            "latency_sec": round(elapsed, 4),
            "cache_hit": False,
            "cache_key": cache_key,
            "context_consumption": consumption,
            "consumed_context_length": consumed,
            "cross_learning": cross_learning,
            "batch_size": batch_size,
            "dtype": self.dtype_name,
            "aggregation": aggregation,
            "single_window_latency_sec": None
            if single_sec is None
            else round(single_sec, 4),
            "batched_throughput_per_sec": round(
                len(inputs) / max(elapsed, 1e-9), 3
            ),
            **resources,
            "package_versions": versions,
            "preprocessing_version": prep_version,
            "checkpoint_sha256": hashes["checkpoint_sha256"],
            "config_sha256": hashes["config_sha256"],
        }
        if cache_path is not None:
            _write_verified_cache(cache_path, out)
        return out, meta

    @staticmethod
    def _forward_chunk(
        pipe: Any,
        chunk: list[dict[str, Any]],
        prediction_length: int,
        q_levels: list[float],
        batch_size: int,
        aggregation: str | None,
        aggregation_indices: list[int] | None,
        cross_learning: bool,
        context_length: int,
    ) -> np.ndarray:
        """Run one isolated batch. All-NaN targets stay missing."""
        finite_chunk: list[dict[str, Any]] = []
        finite_pos: list[int] = []
        for j, item in enumerate(chunk):
            tgt = np.asarray(item["target"], dtype=np.float32)
            if not np.all(np.isnan(tgt)):
                finite_chunk.append(item)
                finite_pos.append(j)
        n_q = len(q_levels)
        horizon = 1 if aggregation else prediction_length
        batch_arr = np.full(
            (len(chunk), n_q, horizon), np.nan, dtype=np.float32
        )
        if not finite_chunk:
            return batch_arr
        kwargs: dict[str, Any] = {
            "prediction_length": prediction_length,
            "quantile_levels": q_levels,
            "batch_size": batch_size,
            "cross_learning": cross_learning,
            "context_length": context_length,
            "limit_prediction_length": False,
        }
        if aggregation is not None:
            kwargs["aggregation"] = aggregation
            if aggregation_indices is not None:
                kwargs["aggregation_indices"] = aggregation_indices
        q_list, _ = pipe.predict_quantiles(finite_chunk, **kwargs)
        stacked = np.stack(
            [q.detach().cpu().float().numpy()[0].T for q in q_list], axis=0
        )
        stacked = np.sort(stacked, axis=1)
        for row, pos in enumerate(finite_pos):
            batch_arr[pos] = stacked[row]
        return batch_arr


def verify_cache_identity_contract(cache_dir: str | Path) -> dict[str, Any]:
    """Prove future-covariate changes and corrupt files cannot hit the cache."""
    from ml_research.manifest import current_git_commit

    base = {
        "target": np.linspace(100.0, 130.0, 16, dtype=np.float32),
        "past_covariates": {
            "tod_sin": np.linspace(0.0, 1.0, 16, dtype=np.float32)
        },
        "future_covariates": {
            "tod_sin": np.zeros(4, dtype=np.float32)
        },
    }
    changed = {
        "target": base["target"].copy(),
        "past_covariates": {
            "tod_sin": base["past_covariates"]["tod_sin"].copy()
        },
        "future_covariates": {
            "tod_sin": np.ones(4, dtype=np.float32)
        },
    }
    common = dict(
        checkpoint_sha256="a" * 64,
        config_sha256="b" * 64,
        prediction_length=4,
        quantile_levels=DEFAULT_QUANTILE_LEVELS,
        aggregation=None,
        aggregation_indices=None,
        context_length=16,
        dtype_name="float32",
        cross_learning=False,
        batch_size=8,
        versions={"chronos-forecasting": "test", "torch": "test"},
        preprocess_version="test",
    )
    key_a = compute_chronos_cache_key([base], **common)
    key_b = compute_chronos_cache_key([changed], **common)
    isolated = compute_chronos_cache_key(
        [base], **{**common, "cross_learning": True}
    )
    cdir = assert_private_output_path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    path = cdir / f"chronos3_{key_a[:32]}.npz"
    payload = np.ones((1, 5, 4), dtype=np.float32)
    _write_verified_cache(path, payload)
    loaded = _read_verified_cache(path)
    intact = loaded is not None and np.array_equal(loaded, payload)
    path.write_bytes(b"not-a-npz")
    rejected = _read_verified_cache(path) is None
    passed = key_a != key_b and key_a != isolated and intact and rejected
    commit = current_git_commit()
    return {
        "status": "PASS" if passed else "BLOCKED",
        "passed": passed,
        "detail": (
            f"Future-covariate, batch-isolation, and corruption checks "
            f"at preprocessing {preprocessing_code_version()} commit {commit}."
        ),
        "code_commit": commit,
        "preprocessing_version": preprocessing_code_version(),
    }
