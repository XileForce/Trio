"""Causal lock for Chronos-2 fine-tuning on chronos-forecasting 3.0.0.

``Chronos2Dataset`` in train mode draws a random origin inside whatever
series it is given, and it reads the forecast target from the rows after
that origin. Instance norm then runs on that slice only. Handing the
dataset a full history lets a delayed point, a later partition, or a
future covariate sit inside the context of an earlier origin.

Each Aegis task is one forecast origin. The series is exactly
``context_length + prediction_length`` and ``min_past`` is the context
length, so the only legal train index is that origin. The context is the
history that was available there. The label horizon is the supervised
target, not an input.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ml_research.foundation.context import ALLOWED_FUTURE_COVARIATES

REQUIRED_CHRONOS_VERSION = "3.0.0"
OUTPUT_PATCH_SIZE = 16


class Chronos2CausalityError(ValueError):
    """The training example would show Chronos a non-causal slice."""


def installed_chronos_version() -> str:
    return importlib.metadata.version("chronos-forecasting")


def assert_chronos_version() -> str:
    found = installed_chronos_version()
    if found != REQUIRED_CHRONOS_VERSION:
        raise Chronos2CausalityError(
            "Chronos-2 causal lock was audited against "
            f"chronos-forecasting {REQUIRED_CHRONOS_VERSION}, found {found}."
        )
    return found


def chronos2_fit_audit() -> dict[str, Any]:
    """What tag 3.0.0 actually does inside ``Chronos2Pipeline.fit``."""
    version = assert_chronos_version()
    return {
        "package": "chronos-forecasting",
        "version": version,
        "train_slice": (
            "np.random.randint(min_past, full_length - prediction_length + 1) "
            "in Chronos2Dataset._construct_slice"
        ),
        "validation_slice": "full_length - prediction_length",
        "test_slice": "full series, no target inside the context tensor",
        "normalization": (
            "Chronos2Model._prepare_patched_context instance-normalizes the "
            "already sliced context. It does not see rows after the origin "
            "when the slice is locked."
        ),
        "future_covariates_during_train": (
            "Train and validation ignore PreparedInput.future_covariates and "
            "copy the horizon from the tail of the known-future rows in the "
            "context tensor. Known-future rows must already contain only "
            "calendar values."
        ),
        "group_attention": (
            "Each input dict gets its own group id. Covariate channels share "
            "that id with the target. predict(cross_learning=True) collapses "
            "group ids to zero. fit() has no cross_learning switch, so "
            "isolation is one dict per origin and predict stays False."
        ),
        "lock": (
            "series length = context_length + prediction_length and "
            "min_past = context_length, so the only legal train index is "
            "the forecast origin."
        ),
    }


@dataclass(frozen=True)
class CausalChronos2Task:
    """One origin. History and labels are already causality-filtered."""

    origin_id: int
    partition: str
    context_length: int
    prediction_length: int
    history: np.ndarray
    labels: np.ndarray
    past_only: Mapping[str, np.ndarray]
    known_future_history: Mapping[str, np.ndarray]
    known_future_horizon: Mapping[str, np.ndarray]

    def __post_init__(self) -> None:
        _check_task(self)


def _as_f32(values: np.ndarray, length: int, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.shape[0] != length:
        raise Chronos2CausalityError(
            f"{name} length {arr.shape[0]} != {length}."
        )
    return arr


def _check_task(task: CausalChronos2Task) -> None:
    if task.partition not in {"train", "val", "probe", "dev"}:
        raise Chronos2CausalityError(f"Unknown partition {task.partition}.")
    if task.context_length < 1 or task.prediction_length < 1:
        raise Chronos2CausalityError("Context and horizon must be positive.")
    object.__setattr__(
        task,
        "history",
        _as_f32(task.history, task.context_length, "history"),
    )
    object.__setattr__(
        task,
        "labels",
        _as_f32(task.labels, task.prediction_length, "labels"),
    )
    past: dict[str, np.ndarray] = {}
    for key, values in task.past_only.items():
        if key in ALLOWED_FUTURE_COVARIATES:
            raise Chronos2CausalityError(
                f"{key} is calendar-only and cannot be a past-only channel."
            )
        past[key] = _as_f32(values, task.context_length, key)
    known_h: dict[str, np.ndarray] = {}
    known_f: dict[str, np.ndarray] = {}
    if set(task.known_future_history) != set(task.known_future_horizon):
        raise Chronos2CausalityError(
            "Known-future history and horizon keys differ."
        )
    for key in task.known_future_history:
        if key not in ALLOWED_FUTURE_COVARIATES:
            raise Chronos2CausalityError(
                f"Refusing non-calendar future covariate {key}."
            )
        known_h[key] = _as_f32(
            task.known_future_history[key], task.context_length, key
        )
        known_f[key] = _as_f32(
            task.known_future_horizon[key], task.prediction_length, key
        )
    object.__setattr__(task, "past_only", past)
    object.__setattr__(task, "known_future_history", known_h)
    object.__setattr__(task, "known_future_horizon", known_f)


def task_inside_partition(
    origin_index: int,
    prediction_length: int,
    partition_end: int,
) -> bool:
    """Labels occupy the next ``prediction_length`` steps, inclusive end."""
    if origin_index < 0 or partition_end < 0:
        raise Chronos2CausalityError("Partition indexes must be non-negative.")
    return origin_index + prediction_length <= partition_end


def build_task_from_grid(
    grid: np.ndarray,
    *,
    origin_index: int,
    partition: str,
    partition_end: int,
    context_length: int,
    prediction_length: int,
    available: np.ndarray | None = None,
    past_only: Mapping[str, np.ndarray] | None = None,
    known_future: Mapping[str, np.ndarray] | None = None,
) -> CausalChronos2Task:
    """Slice one origin. Points with availability after the origin are NaN.

    ``available`` is the last index (inclusive) at which each grid point may
    be used as an input. Labels keep the matured outcome and do not consult
    ``available``.
    """
    if not task_inside_partition(
        origin_index, prediction_length, partition_end
    ):
        raise Chronos2CausalityError(
            "Label horizon crosses the partition boundary."
        )
    series = np.asarray(grid, dtype=np.float32).reshape(-1)
    start = origin_index - context_length + 1
    label_end = origin_index + prediction_length
    if start < 0 or label_end > series.shape[0]:
        raise Chronos2CausalityError("Origin window does not fit the grid.")
    history = series[start : origin_index + 1].copy()
    labels = series[origin_index + 1 : label_end + 1].copy()
    if history.shape[0] != context_length:
        raise Chronos2CausalityError("History slice length drifted.")
    if available is not None:
        avail = np.asarray(available)
        hist_idx = np.arange(start, origin_index + 1)
        history[avail[hist_idx] > origin_index] = np.nan
    past_sliced: dict[str, np.ndarray] = {}
    for key, values in (past_only or {}).items():
        column = np.asarray(values, dtype=np.float32).reshape(-1)
        past_sliced[key] = column[start : origin_index + 1].copy()
        if available is not None:
            past_sliced[key][avail[hist_idx] > origin_index] = np.nan
    known_h: dict[str, np.ndarray] = {}
    known_f: dict[str, np.ndarray] = {}
    for key, values in (known_future or {}).items():
        if key not in ALLOWED_FUTURE_COVARIATES:
            raise Chronos2CausalityError(
                f"Refusing non-calendar future covariate {key}."
            )
        column = np.asarray(values, dtype=np.float32).reshape(-1)
        known_h[key] = column[start : origin_index + 1].copy()
        known_f[key] = column[origin_index + 1 : label_end + 1].copy()
    return CausalChronos2Task(
        origin_id=int(origin_index),
        partition=partition,
        context_length=context_length,
        prediction_length=prediction_length,
        history=history,
        labels=labels,
        past_only=past_sliced,
        known_future_history=known_h,
        known_future_horizon=known_f,
    )


def _nan_tail(length: int) -> np.ndarray:
    return np.full(length, np.nan, dtype=np.float32)


def tasks_to_prepared(
    tasks: Sequence[CausalChronos2Task],
) -> list[Any]:
    """Prepared inputs whose only legal train slice is the origin."""
    if not tasks:
        raise Chronos2CausalityError("No Chronos-2 tasks to prepare.")
    assert_chronos_version()
    context = tasks[0].context_length
    horizon = tasks[0].prediction_length
    past_keys = tuple(tasks[0].past_only)
    known_keys = tuple(tasks[0].known_future_history)
    raw: list[dict[str, Any]] = []
    for task in tasks:
        if task.context_length != context or task.prediction_length != horizon:
            raise Chronos2CausalityError(
                "All tasks in one fit must share context and horizon."
            )
        if tuple(task.past_only) != past_keys:
            raise Chronos2CausalityError("Past-only keys differ across tasks.")
        if tuple(task.known_future_history) != known_keys:
            raise Chronos2CausalityError(
                "Known-future keys differ across tasks."
            )
        target = np.concatenate([task.history, task.labels])
        if target.shape[0] != context + horizon:
            raise Chronos2CausalityError(
                "Refusing a series that is not context plus one horizon."
            )
        covariates: dict[str, np.ndarray] = {}
        for key in past_keys:
            covariates[key] = np.concatenate(
                [task.past_only[key], _nan_tail(horizon)]
            )
        for key in known_keys:
            covariates[key] = np.concatenate(
                [
                    task.known_future_history[key],
                    task.known_future_horizon[key],
                ]
            )
        item: dict[str, Any] = {"target": target}
        if covariates:
            item["past_covariates"] = covariates
        raw.append(item)
    from chronos.chronos2.preprocess import from_list_of_dicts

    prepared = from_list_of_dicts(
        raw,
        prediction_length=horizon,
        known_covariates_names=list(known_keys) or None,
        validate_inputs=True,
    )
    for item in prepared:
        length = int(item["context"].shape[-1])
        if length != context + horizon:
            raise Chronos2CausalityError(
                f"Prepared context length {length} is not locked."
            )
    return list(prepared)


def legal_train_indices(
    full_length: int, context: int, horizon: int
) -> list[int]:
    """Indexes ``Chronos2Dataset`` may draw when ``min_past`` is the context."""
    if full_length != context + horizon:
        raise Chronos2CausalityError(
            "Refusing to enumerate slices of an unlocked series."
        )
    start = context
    stop = full_length - horizon + 1
    return list(range(start, stop))


def visible_training_slices(
    tasks: Sequence[CausalChronos2Task],
) -> list[dict[str, np.ndarray]]:
    """Materialize the context and target Chronos-2 would train on."""
    prepared = tasks_to_prepared(tasks)
    context = tasks[0].context_length
    horizon = tasks[0].prediction_length
    from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode

    dataset = Chronos2Dataset(
        inputs=prepared,
        context_length=context,
        prediction_length=horizon,
        batch_size=1,
        output_patch_size=OUTPUT_PATCH_SIZE,
        min_past=context,
        mode=DatasetMode.TRAIN,
    )
    views: list[dict[str, np.ndarray]] = []
    for index in range(len(prepared)):
        allowed = legal_train_indices(
            int(prepared[index]["context"].shape[-1]), context, horizon
        )
        if allowed != [context]:
            raise Chronos2CausalityError(
                f"Train slice is not locked: {allowed}."
            )
        ctx, future, fut_cov, n_targets = dataset._construct_slice(index)
        target_ctx = ctx[:n_targets].detach().cpu().numpy()
        target_fut = future[:n_targets].detach().cpu().numpy()
        views.append(
            {
                "context": target_ctx,
                "future_target": target_fut,
                "future_covariates": fut_cov.detach().cpu().numpy(),
                "n_targets": np.asarray([n_targets]),
            }
        )
    return views


def training_group_ids(
    tasks: Sequence[CausalChronos2Task],
) -> np.ndarray:
    """Group ids of one batch. Distinct tasks must not share an id."""
    if len(tasks) < 2:
        raise Chronos2CausalityError("Group isolation needs two tasks.")
    prepared = tasks_to_prepared(tasks)
    context = tasks[0].context_length
    horizon = tasks[0].prediction_length
    from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode

    dataset = Chronos2Dataset(
        inputs=prepared,
        context_length=context,
        prediction_length=horizon,
        batch_size=max(len(tasks), 1),
        output_patch_size=OUTPUT_PATCH_SIZE,
        min_past=context,
        mode=DatasetMode.VALIDATION,
    )
    batch = dataset._build_batch(list(range(len(tasks))))
    ids = batch["group_ids"].detach().cpu().numpy().astype(np.int64)
    if len(np.unique(ids)) < 2:
        raise Chronos2CausalityError(
            "Cross-window attention is not isolated: group ids collapsed."
        )
    if np.all(ids == 0):
        raise Chronos2CausalityError(
            "Group ids are all zero, which is the cross_learning path."
        )
    return ids


def predict_call_kwargs(
    *,
    prediction_length: int,
    batch_size: int,
    context_length: int,
    quantile_levels: Sequence[float] = (0.05, 0.5, 0.95),
) -> dict[str, Any]:
    """Inference kwargs. ``cross_learning`` stays off."""
    return {
        "prediction_length": int(prediction_length),
        "quantile_levels": [float(q) for q in quantile_levels],
        "batch_size": int(batch_size),
        "cross_learning": False,
        "context_length": int(context_length),
        "limit_prediction_length": False,
    }
