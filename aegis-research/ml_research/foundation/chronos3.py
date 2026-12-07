"""Local-only Chronos-3 Mini wrapper with batch isolation & caching."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml_research.manifest import sha256_file
from ml_research.privacy import assert_private_output_path

CHRONOS3_MINI_REPO_ID = "amazon/chronos-3-mini"
CHRONOS3_MINI_REVISION = "5cb6b99d5bc3d8c2817dd54045e683835aba4746"
CHRONOS3_MINI_WEIGHTS_SHA256 = (
    "dc42c2b3f18cfac3838af76fc325a54a88ddf44b170268a80f719b133504ca4c"
)
DEFAULT_QUANTILE_LEVELS: list[float] = [0.05, 0.10, 0.50, 0.90, 0.95]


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
        cache_dir: str | Path | None = None,
        cache_meta: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Predict quantiles (N, Q, H_or_1) with cross_learning=False."""
        q_levels = quantile_levels or DEFAULT_QUANTILE_LEVELS
        if not inputs:
            return np.empty((0, len(q_levels), prediction_length)), {
                "latency_sec": 0.0,
                "cache_hit": False,
            }

        cache_path: Path | None = None
        if cache_dir is not None:
            cdir = assert_private_output_path(cache_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            h.update(
                json.dumps(
                    {
                        "weights_sha": CHRONOS3_MINI_WEIGHTS_SHA256,
                        "rev": CHRONOS3_MINI_REVISION,
                        "pred_len": prediction_length,
                        "q": q_levels,
                        "agg": aggregation,
                        "dtype": self.dtype_name,
                        "meta": cache_meta or {},
                    },
                    sort_keys=True,
                ).encode("utf-8")
            )
            for item in inputs:
                h.update(np.asarray(item["target"], dtype=np.float32).tobytes())
                for ck in sorted(item.get("past_covariates", {}).keys()):
                    h.update(ck.encode("utf-8"))
                    h.update(
                        np.asarray(
                            item["past_covariates"][ck], dtype=np.float32
                        ).tobytes()
                    )
            key = h.hexdigest()[:24]
            cache_path = cdir / f"chronos3_{key}.npz"
            if cache_path.exists():
                t0 = time.perf_counter()
                with np.load(cache_path) as d:
                    arr = d["quantiles"]
                return arr, {
                    "latency_sec": round(time.perf_counter() - t0, 4),
                    "cache_hit": True,
                }

        pipe = self._load()
        t0 = time.perf_counter()
        all_q: list[np.ndarray] = []
        for start in range(0, len(inputs), batch_size):
            chunk = inputs[start : start + batch_size]
            # Normalize all-NaN targets to single fallback for pipeline safety
            safe_chunk: list[dict[str, Any]] = []
            all_nan_idx: list[int] = []
            for j, item in enumerate(chunk):
                tgt = np.asarray(item["target"], dtype=np.float32)
                if np.all(np.isnan(tgt)):
                    all_nan_idx.append(j)
                    item_copy = dict(item)
                    item_copy["target"] = np.full_like(tgt, 120.0)
                    safe_chunk.append(item_copy)
                else:
                    safe_chunk.append(item)

            q_list, _ = pipe.predict_quantiles(
                safe_chunk,
                prediction_length=prediction_length,
                quantile_levels=q_levels,
                batch_size=batch_size,
                cross_learning=False,
                aggregation=aggregation,
            )
            # q_list[j] shape: (1, H_or_1, Q)
            batch_arr = np.stack(
                [q.detach().cpu().float().numpy()[0].T for q in q_list], axis=0
            )
            for j in all_nan_idx:
                batch_arr[j, :, :] = np.nan
            all_q.append(batch_arr)

        out = np.concatenate(all_q, axis=0)
        # Enforce non-crossing across quantile axis (axis=1)
        out = np.sort(out, axis=1)
        elapsed = round(time.perf_counter() - t0, 4)

        if cache_path is not None:
            tmp = cache_path.with_name(
                f".{cache_path.name}.{os.getpid()}.tmp.npz"
            )
            with open(tmp, "wb") as fh:
                np.savez(fh, quantiles=out)
            os.replace(tmp, cache_path)

        return out, {"latency_sec": elapsed, "cache_hit": False}
