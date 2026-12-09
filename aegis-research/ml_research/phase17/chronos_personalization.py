"""Chronos-2 personalization screens for Phase 1.7 Wave 2A.

Dataset stages are stratified across the whole training span. The
earliest contiguous block is not a stage. Chronos-3 fine-tuning stays
unsupported. Personal weights and per-window forecasts stay under
data_local and models_local.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import inspect
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from transformers.trainer_callback import TrainerCallback

from ml_research.foundation.chronos_limits import describe_context_consumption
from ml_research.phase16.chronos2_fit import LoRAGuardError, assert_lora_model
from ml_research.phase17.protocol import (
    PREVIOUSLY_INSPECTED_DEVELOPMENT,
    ProtocolIdentity,
)
from ml_research.phase17.provenance_cache import hash_ordered_origins
from ml_research.privacy import assert_private_output_path

PREPROCESSING_VERSION = "phase17_chronos_cgm_v1"
STEP_SECONDS = 300
HORIZON_STEPS = 48
HORIZON_MINUTES = 240
PURGE_GAP_SECONDS = 30 * 3600
VAL_FRACTION = 0.15
VAL_IMPROVEMENT_MGDL = 0.25
CONTEXT_PROMOTION_MGDL = 1.0
RECENT_DAYS = 90
SAMPLER = "linspace_stratified_temporal_v1"

# Five-minute steps. 14 days is 4,032, inside the Chronos-2 8,192 cap
# when the loaded checkpoint still reports that cap.
CONTEXT_LADDER: tuple[tuple[str, int], ...] = (
    ("12h", 144),
    ("24h", 288),
    ("48h", 576),
    ("3d", 864),
    ("7d", 2016),
    ("14d", 4032),
)
SIZE_LADDER: tuple[int, ...] = (256, 1024, 4096, 16384)
STEP_LADDER: tuple[int, ...] = (100, 300, 1000, 3000)
CONTROL_CONTEXT = 288
CONTROL_STEPS = 100
FULL_LR = 1e-6
LORA_LR = 1e-5
WEIGHT_MODES: tuple[str, ...] = ("full", "lora")
POSTHOC_MODES: tuple[str, ...] = (
    "personal_calibration",
    "personal_residual",
)
ADAPTATION_MODE = "recent_history_lora"

DEFAULT_LORA_MODULES: tuple[str, ...] = (
    "self_attention.q",
    "self_attention.v",
    "self_attention.k",
    "self_attention.o",
    "output_patch_embedding.output_layer",
)
LORA_RANK_SCREEN: tuple[int, ...] = (4, 8, 16)


class PersonalizationError(ValueError):
    """A Wave 2A stage was asked to do something the protocol forbids."""


def cleanup_cuda() -> None:
    """Drop unreferenced tensors before the next sequential GPU job."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except ImportError:
        return


def wave2a_protocol(split_id: str, window_id: str) -> ProtocolIdentity:
    """Development contract for this wave. It does not match Phase 1.6."""
    return PREVIOUSLY_INSPECTED_DEVELOPMENT.derive(
        split_id=split_id,
        window_id=window_id,
        eligibility_id="phase17_wave2a_cgm_rows_ok",
        input_contract="cgm_only_chronos_locked_slice",
        cohort_rule=("stride6_at_least_6_of_last_12_observed_finite_30_and_60"),
    )


def stratified_temporal_sample(ordered: np.ndarray, n: int) -> np.ndarray:
    """Spread ``n`` points across a sorted series, including both ends.

    A contiguous prefix is refused. Colliding rounded indexes walk to the
    nearest free position so the result length stays ``n``.
    """
    values = np.asarray(ordered)
    if values.ndim != 1:
        raise PersonalizationError("Origins must be a flat vector.")
    if values.size == 0:
        raise PersonalizationError("Empty origin list.")
    if int(n) < 1:
        raise PersonalizationError("Stage size must be positive.")
    if int(n) >= int(values.size):
        return np.array(values, copy=True)
    if np.any(np.diff(values.astype(np.int64)) < 0):
        raise PersonalizationError(
            "Stratified sampling expects sorted origins."
        )
    anchors = np.rint(np.linspace(0, values.size - 1, int(n))).astype(np.int64)
    used = np.zeros(values.size, dtype=bool)
    chosen: list[int] = []
    for raw in anchors:
        pos = int(raw)
        if not used[pos]:
            used[pos] = True
            chosen.append(pos)
            continue
        found: int | None = None
        for radius in range(1, int(values.size)):
            left = pos - radius
            right = pos + radius
            if left >= 0 and not used[left]:
                found = left
                break
            if right < values.size and not used[right]:
                found = right
                break
        if found is None:
            break
        used[found] = True
        chosen.append(found)
    if len(chosen) != int(n):
        raise PersonalizationError(
            f"Stratified sample returned {len(chosen)} of {n}."
        )
    index = np.array(sorted(chosen), dtype=np.int64)
    picked = np.array(values[index], copy=True)
    if np.array_equal(picked, values[: picked.size]):
        raise PersonalizationError(
            "Stratified sample collapsed to the earliest contiguous segment."
        )
    return picked


def nested_stage_samples(
    origins: np.ndarray, sizes: Sequence[int]
) -> dict[int, np.ndarray]:
    """Each smaller stage is a stratified subset of the next larger one."""
    ordered = np.asarray(origins, dtype=np.int64).reshape(-1)
    if ordered.size < 2:
        raise PersonalizationError("Need at least two origins to stage data.")
    if np.any(np.diff(ordered) < 0):
        raise PersonalizationError("Stage origins must be sorted.")
    requested = tuple(sorted({int(size) for size in sizes if int(size) > 0}))
    if not requested:
        raise PersonalizationError("No stage sizes.")
    selected: dict[int, np.ndarray] = {}
    parent = ordered
    for size in reversed(requested):
        chosen = stratified_temporal_sample(parent, min(size, int(parent.size)))
        selected[size] = chosen
        parent = chosen
    return selected


def split_fit_validation(
    origins: np.ndarray,
    *,
    val_fraction: float = VAL_FRACTION,
    gap_seconds: int = PURGE_GAP_SECONDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Last fraction of the train span is validation, after a purge."""
    ordered = np.sort(np.asarray(origins, dtype=np.int64).reshape(-1))
    if ordered.size < 4:
        raise PersonalizationError(
            "Not enough origins to separate fit and val."
        )
    if not 0.05 <= float(val_fraction) <= 0.4:
        raise PersonalizationError(
            "Validation fraction is outside 0.05 to 0.4."
        )
    span = int(ordered[-1]) - int(ordered[0])
    if span <= int(gap_seconds) * 2:
        raise PersonalizationError("Train span is shorter than the purge gap.")
    val_start = int(ordered[-1]) - int(span * float(val_fraction))
    fit_end = val_start - int(gap_seconds)
    fit = ordered[ordered <= fit_end]
    val = ordered[ordered >= val_start]
    if fit.size < 2 or val.size < 2:
        raise PersonalizationError("Fit or validation slice is empty.")
    if int(val[0]) - int(fit[-1]) < int(gap_seconds):
        raise PersonalizationError("Fit/validation gap collapsed.")
    return fit, val


def recent_history(
    origins: np.ndarray, *, days: int = RECENT_DAYS
) -> np.ndarray:
    """Latest ``days`` of a purged fit pool. Not a dataset-size stage."""
    ordered = np.sort(np.asarray(origins, dtype=np.int64).reshape(-1))
    if ordered.size == 0:
        return ordered
    cutoff = int(ordered[-1]) - int(days) * 86400
    return ordered[ordered >= cutoff]


def _merge_coverage_seconds(starts: np.ndarray, ends: np.ndarray) -> int:
    order = np.argsort(starts, kind="mergesort")
    total = 0
    cursor = int(starts[order[0]])
    close = int(ends[order[0]])
    for pos in order[1:]:
        begin = int(starts[pos])
        end = int(ends[pos])
        if begin <= close:
            close = max(close, end)
            continue
        total += close - cursor
        cursor = begin
        close = end
    total += close - cursor
    return int(total)


def coverage_report(
    origins: np.ndarray,
    *,
    context_steps: int,
    observed: np.ndarray | None = None,
    step_seconds: int = STEP_SECONDS,
) -> dict[str, Any]:
    """Aggregate coverage. No clock times leave this function."""
    ordered = np.sort(np.asarray(origins, dtype=np.int64).reshape(-1))
    n = int(ordered.size)
    if n == 0:
        return {"n_windows": 0, "status": "EMPTY"}
    if int(context_steps) < 1:
        raise PersonalizationError("Context length must be positive.")
    span_seconds = int(ordered[-1] - ordered[0])
    day_index = np.floor((ordered - int(ordered[0])) / 86400.0).astype(np.int64)
    gaps = np.diff(ordered) if n > 1 else np.empty(0, dtype=np.int64)
    context_seconds = (int(context_steps) - 1) * int(step_seconds)
    overlap = np.zeros(n, dtype=bool)
    if n > 1:
        adjacent = gaps < context_seconds
        overlap[:-1] |= adjacent
        overlap[1:] |= adjacent
    starts = ordered - context_seconds
    covered = _merge_coverage_seconds(starts, ordered)
    observed_fraction = None
    if observed is not None:
        mask = np.asarray(observed, dtype=np.float64)
        if mask.shape[0] != n:
            raise PersonalizationError(
                "Observation mask does not match origins."
            )
        observed_fraction = round(float(np.mean(mask)), 4)
    return {
        "n_windows": n,
        "unique_span_days": round(span_seconds / 86400.0, 2),
        "unique_covered_days": round(covered / 86400.0, 2),
        "independent_days": int(np.unique(day_index).size),
        "n_overlapping_windows": int(np.sum(overlap)),
        "overlap_fraction": round(float(np.mean(overlap)), 4),
        "median_gap_minutes": (
            round(float(np.median(gaps) / 60.0), 2) if gaps.size else 0.0
        ),
        "context_steps": int(context_steps),
        "mean_context_observed": observed_fraction,
        "sampler": SAMPLER,
        "status": "OK",
    }


def context_consumption(
    requested: int, model_context_length: int
) -> dict[str, Any]:
    """Tail steps a Chronos-2 checkpoint can actually read."""
    info = describe_context_consumption(requested, model_context_length)
    info["label_steps"] = int(requested)
    info["truncation_sites"] = [
        "chronos.chronos2.pipeline.Chronos2Pipeline.predict",
        "chronos.chronos2.model.Chronos2Model._prepare_patched_context",
    ]
    return info


def horizon_scores(labels: np.ndarray, point: np.ndarray) -> dict[str, Any]:
    """Point MAE at 15/30/60/120/180/240 minutes plus the 48-step path."""
    minutes = (15, 30, 60, 120, 180, 240)
    y = np.asarray(labels, dtype=np.float64)
    pred = np.asarray(point, dtype=np.float64)
    out: dict[str, Any] = {}
    for minute in minutes:
        step = minute // 5 - 1
        key = f"min_{minute}"
        if step >= y.shape[1] or step >= pred.shape[1]:
            out[key] = {"status": "NOT_PROVIDED"}
            continue
        truth = y[:, step]
        hat = pred[:, step]
        ok = np.isfinite(truth) & np.isfinite(hat)
        if not np.any(ok):
            out[key] = {"status": "INSUFFICIENT_DATA", "n": 0}
            continue
        err = hat[ok] - truth[ok]
        out[key] = {
            "status": "SCORED",
            "n": int(np.sum(ok)),
            "mae": round(float(np.mean(np.abs(err))), 4),
            "rmse": round(float(np.sqrt(np.mean(err**2))), 4),
            "bias": round(float(np.mean(err)), 4),
        }
    width = min(y.shape[1], pred.shape[1])
    truth_path = y[:, :width]
    pred_path = pred[:, :width]
    flat_ok = np.isfinite(truth_path) & np.isfinite(pred_path)
    err = pred_path[flat_ok] - truth_path[flat_ok]
    if err.size:
        out["path"] = {
            "status": "SCORED",
            "n": int(err.size),
            "mae": round(float(np.mean(np.abs(err))), 4),
        }
    else:
        out["path"] = {"status": "INSUFFICIENT_DATA", "n": 0}
    return out


def mae60(scores: Mapping[str, Any]) -> float | None:
    row = scores.get("min_60") or {}
    if row.get("status") != "SCORED":
        return None
    return float(row["mae"])


def improved(
    previous: float | None, current: float | None, margin: float
) -> bool:
    """True when current is lower than previous by at least margin."""
    if previous is None or current is None:
        return False
    return float(current) <= float(previous) - float(margin)


def fit_horizon_residual(labels: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Per-step median residual. One shared bias is not this correction."""
    y = np.asarray(labels, dtype=np.float64)
    pred = np.asarray(point, dtype=np.float64)
    width = int(min(y.shape[1], pred.shape[1]))
    residual = np.zeros(width, dtype=np.float64)
    for step in range(width):
        err = y[:, step] - pred[:, step]
        ok = np.isfinite(err)
        if np.any(ok):
            residual[step] = float(np.median(err[ok]))
    return residual


def apply_horizon_residual(
    point: np.ndarray, residual: np.ndarray
) -> np.ndarray:
    corrected = np.array(point, dtype=np.float64, copy=True)
    width = min(corrected.shape[1], residual.shape[0])
    corrected[:, :width] += residual[:width]
    return corrected


def rows_ok(observed: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Same eligibility rule as the Phase 1.6 development screen."""
    recent = np.asarray(observed)[:, -12:].sum(axis=1) >= 6
    primary = np.isfinite(labels[:, 5]) & np.isfinite(labels[:, 11])
    return recent & primary


def chronos3_training_support() -> dict[str, Any]:
    """Official training surface of the pinned Chronos-3 pipeline.

    ``Chronos3Pipeline.fit`` raises. This does not load Base or Large.
    """
    from chronos.chronos3.pipeline import Chronos3Pipeline

    source = inspect.getsource(Chronos3Pipeline.fit)
    message = ""
    try:
        Chronos3Pipeline.fit(object())
    except NotImplementedError as exc:
        message = str(exc)
    supported = "not supported" not in message.lower()
    return {
        "package": "chronos-forecasting",
        "version": importlib.metadata.version("chronos-forecasting"),
        "class_name": "Chronos3Pipeline",
        "fit_supported": supported,
        "fit_message": message,
        "fit_source_declares_not_implemented": "NotImplementedError" in source,
        "base_loaded": False,
        "large_loaded": False,
        "decision": (
            "UNSUPPORTED_NO_TRAINING"
            if not supported
            else "SUPPORTED_UNEXPECTED"
        ),
        "scaling_hypothesis": (
            "Phase 1.6 Chronos-3 Small did not beat Tiny by 1 mg/dL. "
            "Base and Large stay unloaded."
        ),
    }


def chronos2_library_support() -> dict[str, Any]:
    """Defaults the installed Chronos-2 ``fit`` actually declares."""
    from chronos.chronos2.pipeline import Chronos2Pipeline

    signature = inspect.signature(Chronos2Pipeline.fit)
    source = inspect.getsource(Chronos2Pipeline.fit)
    defaults = {
        name: parameter.default
        for name, parameter in signature.parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }
    return {
        "package": "chronos-forecasting",
        "version": importlib.metadata.version("chronos-forecasting"),
        "finetune_modes": ["full", "lora"],
        "learning_rate_default": float(defaults["learning_rate"]),
        "lora_learning_rate_recommended": LORA_LR,
        "num_steps_default": int(defaults["num_steps"]),
        "batch_size_default": int(defaults["batch_size"]),
        "batch_size_counts": "series_including_covariates",
        "context_length_default": None,
        "lora_default": {
            "r": 8,
            "lora_alpha": 16,
            "target_modules": list(DEFAULT_LORA_MODULES),
        },
        "lora_ranks_counted": list(LORA_RANK_SCREEN),
        "silent_lora_fallback_is_failure": "Falling back" in source,
        "validation_enables_eval_and_best_checkpoint": (
            'training_kwargs["load_best_model_at_end"] = True' in source
        ),
        "resume_argument_on_fit": "resume_from_checkpoint"
        in signature.parameters,
    }


def lora_spec(rank: int) -> dict[str, Any]:
    if int(rank) < 1:
        raise PersonalizationError("LoRA rank must be positive.")
    return {
        "r": int(rank),
        "lora_alpha": int(rank) * 2,
        "target_modules": list(DEFAULT_LORA_MODULES),
    }


def count_lora_ranks(
    model: Any, ranks: Sequence[int] = LORA_RANK_SCREEN
) -> list[dict[str, Any]]:
    """Attach each rank on a throwaway copy and read the trainable count."""
    import copy

    from peft import LoraConfig, get_peft_model

    rows: list[dict[str, Any]] = []
    for rank in ranks:
        spec = lora_spec(int(rank))
        cloned = copy.deepcopy(model)
        try:
            adapted = get_peft_model(cloned, LoraConfig(**spec))
            counts = assert_lora_model(adapted)
            rows.append({"status": "counted", **spec, **counts})
            del adapted
        except LoRAGuardError as exc:
            rows.append(
                {
                    "status": "rejected",
                    "r": spec["r"],
                    "error": str(exc)[:300],
                }
            )
        finally:
            del cloned
            cleanup_cuda()
    return rows


def consumed_context_report(
    requested: int, model_context_length: int, warning_text: str = ""
) -> dict[str, Any]:
    """Combine the checkpoint cap with a predict-time truncation warning."""
    info = context_consumption(requested, model_context_length)
    warned = "Resetting context_length" in warning_text
    info["predict_warned_truncation"] = warned
    info["verified_consumed_length"] = int(info["consumed_length"])
    if warned and not info["truncated"]:
        info["truncated"] = True
        info["reportable_as_requested_context"] = False
    return info


class LearningCurveCallback(TrainerCallback):
    """Record eval loss and the step training actually reached."""

    def __init__(self) -> None:
        super().__init__()
        self.eval_curve: list[dict[str, float]] = []
        self.global_step = 0
        self.early_stopped = False

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del args, control, kwargs
        payload = logs or {}
        self.global_step = int(getattr(state, "global_step", 0))
        if "eval_loss" in payload:
            self.eval_curve.append(
                {
                    "step": float(self.global_step),
                    "eval_loss": float(payload["eval_loss"]),
                }
            )

    def on_step_end(
        self, args: Any, state: Any, control: Any, **kwargs: Any
    ) -> None:
        del kwargs
        self.global_step = int(getattr(state, "global_step", 0))
        max_steps = int(getattr(args, "max_steps", 0) or 0)
        # Reaching max_steps also sets should_training_stop.
        if (
            bool(getattr(control, "should_training_stop", False))
            and self.global_step < max_steps
        ):
            self.early_stopped = True

    def on_train_end(
        self, args: Any, state: Any, control: Any, **kwargs: Any
    ) -> None:
        del args, control, kwargs
        self.global_step = int(getattr(state, "global_step", self.global_step))

    def export_public(self) -> dict[str, Any]:
        return {
            "kind": "learning_curve",
            "steps_completed": int(self.global_step),
            "early_stopped": bool(self.early_stopped),
            "eval_curve": self.eval_curve,
        }


def trainer_controls(
    *,
    num_steps: int,
    eval_steps: int | None = None,
) -> dict[str, Any]:
    """Validation cadence. Eval and save stay on the same step."""
    cadence = int(eval_steps or min(100, max(num_steps, 1)))
    cadence = max(1, min(cadence, int(num_steps)))
    return {
        "logging_steps": cadence,
        "eval_steps": cadence,
        "save_steps": cadence,
        "greater_is_better": False,
        "disable_tqdm": True,
        "save_total_limit": 1,
    }


def config_hash(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    dest = assert_private_output_path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(payload, sort_keys=True, indent=2), encoding="utf-8"
    )
    os.replace(tmp, dest)


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed


def stage_is_complete(path: Path, expected_hash: str) -> bool:
    body = read_json(path)
    if body is None:
        return False
    return (
        body.get("status") == "complete"
        and body.get("config_hash") == expected_hash
    )


def dependency_versions() -> dict[str, str]:
    found = {"python": sys.version.split()[0]}
    for name in (
        "numpy",
        "torch",
        "chronos-forecasting",
        "peft",
        "transformers",
        "safetensors",
    ):
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = "missing"
    return found


def forecast_provenance_fields(
    *,
    source_fingerprint: str,
    origins: np.ndarray,
    model_hash: str,
    revision: str,
    context_length: int,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Fields for a ProvenanceRecord. Origins are hashed, not stored."""
    return {
        "source_data_fingerprint": source_fingerprint,
        "ordered_origins_sha256": hash_ordered_origins(origins),
        "ordered_origins_count": int(np.asarray(origins).shape[0]),
        "preprocessing_version": PREPROCESSING_VERSION,
        "availability_scenario": "cgm_visible_at_origin",
        "input_feature_contract": "cgm_only_chronos_locked_slice",
        "model_artifact_hash": model_hash,
        "checkpoint_revision": revision,
        "context_length": int(context_length),
        "forecast_horizon_steps": HORIZON_STEPS,
        "forecast_horizon_minutes": HORIZON_MINUTES,
        "numerical_precision": "float32",
        "dependency_versions": dependency_versions(),
        "config_hashes": {"run": config_hash(dict(config))},
    }


def choose_weight_winner(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Lowest validation 60-minute MAE among completed weight updates.

    Holdout scores are not an input. Post-hoc corrections are not weights.
    """
    best: dict[str, Any] | None = None
    best_mae: float | None = None
    for row in rows:
        if row.get("status") != "complete" or not row.get("weight_update"):
            continue
        score = row.get("val_mae_60")
        if score is None:
            continue
        value = float(score)
        if best_mae is None or value < best_mae:
            best_mae = value
            best = dict(row)
    return best


def promotion_size(completed: Sequence[Mapping[str, Any]]) -> int | None:
    """Largest size whose validation MAE still beat the previous size."""
    ordered = sorted(
        (
            row
            for row in completed
            if row.get("status") == "complete"
            and row.get("val_mae_60") is not None
        ),
        key=lambda row: int(row["n_train"]),
    )
    if not ordered:
        return None
    chosen = int(ordered[0]["n_train"])
    previous = float(ordered[0]["val_mae_60"])
    for row in ordered[1:]:
        current = float(row["val_mae_60"])
        if improved(previous, current, VAL_IMPROVEMENT_MGDL):
            chosen = int(row["n_train"])
            previous = current
            continue
        break
    return chosen
