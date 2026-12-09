"""Fine-tune Chronos-2 on locked causal tasks, with a loud LoRA guard."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ml_research.phase16.chronos2_causal import (
    CausalChronos2Task,
    assert_chronos_version,
    tasks_to_prepared,
    visible_training_slices,
)
from ml_research.privacy import assert_private_output_path

LORA_TRAINABLE_CAP = 0.05


def _public_warning(text: str) -> str:
    lowered = text.lower()
    if "c:\\users" in lowered or "/users/" in lowered or "\\" in text:
        return "warning omitted because it contained a local path"
    return text[:400]


class LoRAGuardError(RuntimeError):
    """LoRA did not stay a small adapter on a copied pretrained model."""


def _parameter_counts(model: Any) -> dict[str, float]:
    trainable = 0
    total = 0
    for param in model.parameters():
        count = int(param.numel())
        total += count
        if param.requires_grad:
            trainable += count
    ratio = float(trainable) / float(total) if total else 1.0
    logged = getattr(model, "get_nb_trainable_parameters", None)
    if logged is not None:
        logged_train, logged_total = logged()
        trainable = int(logged_train)
        total = int(logged_total)
        ratio = float(trainable) / float(total) if total else 1.0
    return {
        "trainable": trainable,
        "total": total,
        "trainable_ratio": ratio,
    }


def assert_lora_model(model: Any) -> dict[str, float]:
    """Fail if the fitted object is not a PEFT adapter under the 5% cap."""
    try:
        from peft import PeftModel
    except ImportError as exc:
        raise LoRAGuardError(
            "peft is not installed. Refusing to treat this run as LoRA."
        ) from exc
    if not isinstance(model, PeftModel):
        raise LoRAGuardError(
            "finetune_mode='lora' did not attach peft.PeftModel. "
            f"Got {type(model).__name__}."
        )
    counts = _parameter_counts(model)
    if counts["trainable_ratio"] > LORA_TRAINABLE_CAP:
        raise LoRAGuardError(
            "LoRA trainable ratio "
            f"{counts['trainable_ratio']:.4f} exceeds "
            f"{LORA_TRAINABLE_CAP:.0%} "
            f"({counts['trainable']} of {counts['total']})."
        )
    return counts


def fit_locked_chronos2(
    pipeline: Any,
    train_tasks: Sequence[CausalChronos2Task],
    val_tasks: Sequence[CausalChronos2Task] | None,
    *,
    finetune_mode: str,
    output_dir: Path,
    num_steps: int,
    batch_size: int,
    learning_rate: float,
    lora_config: Any | None = None,
    extra_callbacks: Sequence[Any] | None = None,
    trainer_kwargs: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Fit a copy. The caller's pipeline object stays the pretrained control."""
    assert_chronos_version()
    if finetune_mode not in {"full", "lora"}:
        raise LoRAGuardError(f"Unsupported finetune_mode {finetune_mode}.")
    if len(train_tasks) < 2:
        raise LoRAGuardError("Need at least two locked training tasks.")
    visible_training_slices(train_tasks[: min(4, len(train_tasks))])
    context = train_tasks[0].context_length
    horizon = train_tasks[0].prediction_length
    prepared = tasks_to_prepared(train_tasks)
    validation = tasks_to_prepared(val_tasks) if val_tasks else None
    dest = assert_private_output_path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    from transformers.trainer_callback import TrainerCallback

    class _LossLog(TrainerCallback):
        def __init__(self) -> None:
            self.losses: list[float] = []

        def on_log(
            self,
            args: Any,
            state: Any,
            control: Any,
            logs: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> None:
            payload = logs if logs is not None else kwargs.get("logs") or {}
            if "loss" in payload:
                self.losses.append(float(payload["loss"]))

    loss_log = _LossLog()
    callbacks: list[Any] = [loss_log]
    if extra_callbacks:
        callbacks.extend(extra_callbacks)
    fit_kwargs: dict[str, Any] = {
        "prediction_length": horizon,
        "validation_inputs": validation,
        "finetune_mode": finetune_mode,
        "context_length": context,
        "min_past": context,
        "learning_rate": learning_rate,
        "num_steps": num_steps,
        "batch_size": batch_size,
        "output_dir": dest,
        "disable_data_parallel": True,
        "callbacks": callbacks,
        "report_to": "none",
    }
    if lora_config is not None:
        if finetune_mode != "lora":
            raise LoRAGuardError(
                "lora_config is only valid when finetune_mode='lora'."
            )
        fit_kwargs["lora_config"] = lora_config
    if trainer_kwargs:
        fit_kwargs.update(trainer_kwargs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        finetuned = pipeline.fit(prepared, **fit_kwargs)
    messages = [_public_warning(str(item.message)) for item in caught]
    for text in messages:
        if "Falling back" in text:
            raise LoRAGuardError(
                f"Chronos fell back while finetune_mode={finetune_mode}: {text}"
            )
    info: dict[str, Any] = {
        "finetune_mode": finetune_mode,
        "context_length": context,
        "prediction_length": horizon,
        "num_steps": num_steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "n_train_tasks": len(train_tasks),
        "n_val_tasks": 0 if val_tasks is None else len(val_tasks),
        "warnings": messages,
        "cross_learning": False,
        "logged_loss": loss_log.losses,
    }
    if finetune_mode == "lora":
        info["lora"] = assert_lora_model(finetuned.model)
        info["lora_config"] = _public_lora(lora_config)
    else:
        info["parameters"] = _parameter_counts(finetuned.model)
    exported: list[dict[str, Any]] = []
    for callback in callbacks:
        export = getattr(callback, "export_public", None)
        if export is not None:
            exported.append(export())
    if exported:
        info["callback_exports"] = exported
    return finetuned, info


def _public_lora(config: Any | None) -> dict[str, Any]:
    """LoRA hyperparameters only. Adapter weights stay on disk."""
    if config is None:
        return {"source": "chronos_default"}
    if isinstance(config, dict):
        return {
            "r": int(config.get("r", 0)),
            "lora_alpha": int(config.get("lora_alpha", 0)),
            "target_modules": [
                str(name) for name in config.get("target_modules", ())
            ],
        }
    return {
        "r": int(getattr(config, "r", 0)),
        "lora_alpha": int(getattr(config, "lora_alpha", 0)),
        "target_modules": [
            str(name) for name in getattr(config, "target_modules", ())
        ],
    }
