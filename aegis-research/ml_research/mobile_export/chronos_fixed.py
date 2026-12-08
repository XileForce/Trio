"""Fixed-shape Chronos-3 Mini forecasting module.

The research engine calls ``Chronos3Pipeline.predict_quantiles`` with
``cross_learning=False`` and the pipeline defaults: context upsampling by
4 for histories of at most 1024 steps, symmetric averaging, non-negative
clipping, integer snapping, and a zero fallback for an all-missing
context. Trend differencing stays off (it is not the ``predict`` default).

One module instance freezes context length, prediction length, row count,
and that adjustment set. Batch size stays in the tensor shape for eager
runs. A traced graph bakes the example batch.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn

from ml_research.foundation.chronos3 import DEFAULT_QUANTILE_LEVELS

OUTPUT_PATCH_SIZE = 16
UPSAMPLE_FACTOR = 4
# Pipeline skips upsampling when factor * horizon exceeds one forward pass.
MAX_OUTPUT_PATCHES = 64


def quantile_indices(
    model_levels: list[float] | torch.Tensor,
    requested: list[float] | None = None,
) -> list[int]:
    """Index ``requested`` levels in the model's trained quantile grid.

    Args:
        model_levels: Quantile levels the checkpoint was trained on.
        requested: Levels to keep. Defaults to the research engine's
            ``DEFAULT_QUANTILE_LEVELS``.

    Returns:
        Integer indices into the model quantile axis.

    Raises:
        KeyError: A requested level is not on the trained grid.
    """
    levels = [float(v) for v in model_levels]
    want = list(requested or DEFAULT_QUANTILE_LEVELS)
    found: list[int] = []
    for level in want:
        matches = [
            i for i, value in enumerate(levels) if abs(value - level) < 1e-6
        ]
        if not matches:
            raise KeyError(f"{level} is not in the Chronos-3 quantile grid")
        found.append(matches[0])
    return found


def build_row_tensors(
    target: np.ndarray,
    past_covariates: dict[str, np.ndarray] | None,
    future_covariates: dict[str, np.ndarray] | None,
    prediction_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack target and covariates in Chronos-3 row order.

    Past-only covariates come first, then known-future covariates, each
    group sorted by name. That is the order ``prepare_inputs`` uses.
    The target's future row is NaN. Known-future rows carry the future
    values. Past-only future rows are NaN.

    Args:
        target: Glucose context, shape ``(context,)`` or ``(batch, context)``.
        past_covariates: Name to context array, broadcastable to the batch.
        future_covariates: Name to horizon array. Keys must be a subset of
            ``past_covariates``.
        prediction_length: Forecast steps.

    Returns:
        ``context_rows`` of shape ``(batch, n_rows, context)`` and
        ``future_rows`` of shape ``(batch, n_rows, prediction_length)``,
        both float32 tensors.
    """
    values = np.asarray(target, dtype=np.float32)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2:
        raise ValueError(f"target must be 1-d or 2-d, found {values.shape}")
    batch, context = values.shape
    past = past_covariates or {}
    future = future_covariates or {}
    extra = set(future) - set(past)
    if extra:
        raise ValueError(
            "future covariate keys must be a subset of past keys, "
            f"found {sorted(extra)}"
        )
    past_only = sorted(key for key in past if key not in future)
    known = sorted(future)
    contexts = [values]
    futures = [np.full((batch, prediction_length), np.nan, dtype=np.float32)]
    for key in past_only + known:
        column = _as_batch(past[key], batch, context, key)
        contexts.append(column)
        if key in future:
            ahead = _as_batch(future[key], batch, prediction_length, key)
        else:
            ahead = np.full(
                (batch, prediction_length), np.nan, dtype=np.float32
            )
        futures.append(ahead)
    context_rows = torch.from_numpy(np.stack(contexts, axis=1))
    future_rows = torch.from_numpy(np.stack(futures, axis=1))
    return context_rows, future_rows


def _as_batch(
    values: np.ndarray, batch: int, length: int, name: str
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 1:
        if array.shape[0] != length:
            raise ValueError(f"{name} length {array.shape[0]} != {length}")
        array = np.broadcast_to(array, (batch, length)).copy()
    if array.shape != (batch, length):
        raise ValueError(f"{name} shape {array.shape} != {(batch, length)}")
    return array


def error_stats(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    """Max-abs, RMSE, and per-quantile max-abs of a forecast difference.

    Args:
        reference: Eager forecast, shape ``(batch, quantiles, horizon)``.
        candidate: Compared forecast of the same shape.

    Returns:
        Finite-element error statistics. Empty when every element is NaN.
    """
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    if ref.shape != cand.shape:
        raise ValueError(f"shape {cand.shape} != reference {ref.shape}")
    finite = np.isfinite(ref) & np.isfinite(cand)
    if not np.any(finite):
        return {
            "max_abs": None,
            "rmse": None,
            "per_quantile_max_abs": None,
            "n_finite": 0,
        }
    diff = np.abs(ref - cand)
    per_q = None
    if diff.ndim == 3:
        per_q = []
        for index in range(diff.shape[1]):
            slab = finite[:, index]
            if np.any(slab):
                per_q.append(float(np.max(diff[:, index][slab])))
            else:
                per_q.append(None)
    return {
        "max_abs": float(np.max(diff[finite])),
        "rmse": float(np.sqrt(np.mean((ref[finite] - cand[finite]) ** 2))),
        "per_quantile_max_abs": per_q,
        "n_finite": int(np.sum(finite)),
    }


def apply_research_all_nan(
    forecast: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """Match ``Chronos3MiniForecaster`` all-NaN targets with NaN forecasts.

    The pipeline itself forecasts 0 for an all-missing context. The research
    wrapper then overwrites those rows with NaN.

    Args:
        forecast: Quantiles, shape ``(batch, quantiles, horizon)``.
        target: Context that was forecast, shape ``(batch, context)``.

    Returns:
        A copy of ``forecast`` with all-NaN contexts set to NaN.
    """
    out = np.array(forecast, dtype=np.float32, copy=True)
    missing = np.isnan(np.asarray(target, dtype=np.float32)).all(axis=-1)
    out[missing] = np.nan
    return out


class FixedShapeChronos3(nn.Module):
    """Fixed-shape wrapper around ``Chronos3Model.forward``.

    Args:
        model: Eval-mode Chronos-3 module.
        context_length: Steps in each context row. Mobile export is aimed
            at multiples of the input patch size (16). Other lengths are
            left-padded with NaN inside the patch embedder.
        prediction_length: Forecast steps returned to the caller.
        n_rows: Target plus covariate rows. 1 is CGM-only.
        quantile_indices: Indices into the 103 trained quantiles.
        mode: ``core`` is one forward with pipeline adjustments off.
            ``research_default`` is the research engine's predict path.
            ``aggregation`` forecasts one aggregate over the horizon.
        aggregation: ``sum``, ``max``, or ``min``. Used when
            ``mode="aggregation"``.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        context_length: int,
        prediction_length: int,
        n_rows: int,
        quantile_index: list[int],
        mode: str = "research_default",
        aggregation: str = "min",
    ) -> None:
        super().__init__()
        if mode not in {"core", "research_default", "aggregation"}:
            raise ValueError(f"unknown mode {mode}")
        if aggregation not in {"sum", "max", "min"}:
            raise ValueError(f"unknown aggregation {aggregation}")
        if context_length < 1 or prediction_length < 1 or n_rows < 1:
            raise ValueError("context, horizon, and row count must be positive")
        self.model = model
        self.context_length = int(context_length)
        self.prediction_length = int(prediction_length)
        self.n_rows = int(n_rows)
        self.mode = mode
        self.aggregation = aggregation
        self.agg_index = {"sum": 0, "max": 1, "min": 2}[aggregation]
        self.n_quantiles = int(model.num_quantiles)
        self.upsample = mode == "research_default" and self._upsampling_fits()
        self.symmetric = mode == "research_default"
        self.adjust = mode != "core"
        factor = UPSAMPLE_FACTOR if self.upsample else 1
        produced = prediction_length * factor
        self.forward_patches = int(math.ceil(produced / OUTPUT_PATCH_SIZE))
        self.register_buffer(
            "quantile_index",
            torch.tensor(quantile_index, dtype=torch.long),
            persistent=False,
        )

    def _upsampling_fits(self) -> bool:
        produced = UPSAMPLE_FACTOR * self.prediction_length
        limit = MAX_OUTPUT_PATCHES * OUTPUT_PATCH_SIZE
        return produced <= limit and self.context_length <= 1024

    def forward(
        self, context_rows: torch.Tensor, future_rows: torch.Tensor
    ) -> torch.Tensor:
        """Forecast selected quantiles.

        Args:
            context_rows: ``(batch, n_rows, context_length)`` float context.
                NaN marks a missing step.
            future_rows: ``(batch, n_rows, prediction_length)`` known future
                values. NaN marks an unknown step.

        Returns:
            ``(batch, n_selected_quantiles, prediction_length)``. Aggregation
            mode uses horizon 1.
        """
        if self.symmetric:
            positive = self._signed(context_rows, future_rows, 1)
            negative = self._signed(context_rows, future_rows, -1).flip(1)
            average = (positive + negative) / 2
            floored = (
                torch.nan_to_num(context_rows[:, 0], nan=float("inf")).amin(
                    dim=-1
                )
                == 0
            )
            forecast = torch.where(floored[:, None, None], positive, average)
        else:
            forecast = self._signed(context_rows, future_rows, 1)
        if self.adjust:
            forecast = self._postprocess(context_rows[:, 0], forecast)
        return forecast.index_select(1, self.quantile_index)

    def _signed(
        self, context_rows: torch.Tensor, future_rows: torch.Tensor, sign: int
    ) -> torch.Tensor:
        forecast = self._run(sign * context_rows, sign * future_rows)
        return sign * forecast

    def _run(
        self, context_rows: torch.Tensor, future_rows: torch.Tensor
    ) -> torch.Tensor:
        factor = UPSAMPLE_FACTOR if self.upsample else 1
        context = context_rows.repeat_interleave(factor, dim=-1)
        future = future_rows.repeat_interleave(factor, dim=-1)
        horizon = self.forward_patches * OUTPUT_PATCH_SIZE
        # Pad from Python constants. Reading ``future.shape`` here becomes
        # ``aten::Int`` during tracing, which coremltools 9 cannot fold.
        extra = horizon - self.prediction_length * factor
        if extra > 0:
            future = nn.functional.pad(future, (0, extra), value=float("nan"))
        flat_context = context.flatten(0, 1)
        flat_future = future.flatten(0, 1)
        group_ids = None
        if self.n_rows > 1:
            batch = context_rows.shape[0]
            group_ids = torch.arange(
                batch, device=context_rows.device
            ).repeat_interleave(self.n_rows)
        kwargs: dict[str, Any] = {
            "context": flat_context,
            "group_ids": group_ids,
            "future_covariates": flat_future,
            "num_output_patches": self.forward_patches,
        }
        if self.mode == "aggregation":
            kwargs["aggregation_mask"] = flat_context.new_ones(
                (flat_context.shape[0], 1, self.prediction_length)
            )
        output = self.model(**kwargs)
        if self.mode == "aggregation":
            chosen = output.aggregate_preds[:, 0, self.agg_index]
            chosen = chosen.reshape(-1, self.n_rows, self.n_quantiles)[:, 0]
            return chosen.unsqueeze(-1)
        quantiles = output.quantile_preds[
            ..., : self.prediction_length * factor
        ]
        quantiles = quantiles.reshape(
            -1,
            self.n_rows,
            self.n_quantiles,
            self.prediction_length,
            factor,
        )
        return quantiles[:, 0].mean(dim=-1)

    def _postprocess(
        self, target_context: torch.Tensor, forecast: torch.Tensor
    ) -> torch.Tensor:
        """Clip, snap, and all-missing fallback, matching the pipeline order."""
        observed = torch.nan_to_num(target_context, nan=0.0)
        nonnegative = (observed >= 0).all(dim=-1)
        forecast = torch.where(
            nonnegative[:, None, None], forecast.clamp(min=0), forecast
        )
        integral = (observed == observed.round()).all(dim=-1)
        forecast = torch.where(
            integral[:, None, None], forecast.round(), forecast
        )
        missing = ~torch.isfinite(target_context).any(dim=-1)
        zeros = torch.zeros_like(forecast)
        return torch.where(missing[:, None, None], zeros, forecast)
