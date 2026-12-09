"""Validation-stopped sequence training on one GPU at a time.

Early stopping watches the inner training-tail loss. Development MAE is
computed by the caller after the fit returns. Mixed precision is bf16
autocast when a one-batch check against fp32 stays finite and close.
"""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml_research.phase16.gpu_run import release_cuda
from ml_research.phase16.sequence_challengers import (
    CompactLSTM,
    set_torch_seed,
)

OnEpoch = Callable[[int, float, float], None]


@dataclass
class TrainConfig:
    """Knobs that stay fixed inside one fit."""

    seed: int = 42
    max_epochs: int = 30
    patience: int = 5
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    loss: str = "pinball"
    use_bf16: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "loss": self.loss,
            "use_bf16": self.use_bf16,
        }


def release_gpu() -> None:
    gc.collect()
    release_cuda()


def sequence_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    kind: str,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Ignore non-finite targets. ``weights`` aligns with the head width."""
    finite = torch.isfinite(target)
    safe = torch.where(finite, target, torch.zeros_like(target))
    if kind == "pinball":
        quantiles = pred.new_tensor((0.05, 0.5, 0.95)).view(1, 1, 3)
        err = safe.unsqueeze(-1) - pred
        point = torch.maximum(quantiles * err, (quantiles - 1.0) * err)
        point = point.mean(dim=-1)
    elif kind == "mse":
        point = (pred[:, :, 1] - safe) ** 2
    elif kind == "huber":
        point = F.huber_loss(
            pred[:, :, 1], safe, reduction="none", delta=1.0
        )
    else:
        raise ValueError(f"Unknown loss {kind}.")
    point = torch.where(finite, point, torch.zeros_like(point))
    weighted = point * weights.view(1, -1)
    denom = (finite.to(point.dtype) * weights.view(1, -1)).sum().clamp_min(
        1.0
    )
    return weighted.sum() / denom


def _target_stats(
    targets: np.ndarray, fit_index: np.ndarray
) -> tuple[float, float]:
    sample = np.asarray(targets[fit_index], dtype=np.float64)
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        return 0.0, 1.0
    center = float(sample.mean())
    scale = float(sample.std())
    if scale < 1e-6:
        scale = 1.0
    return center, scale


def _scale_targets(
    targets: np.ndarray, center: float, scale: float
) -> np.ndarray:
    out = np.asarray(targets, dtype=np.float32).copy()
    finite = np.isfinite(out)
    out[finite] = (out[finite] - np.float32(center)) / np.float32(scale)
    return out


def amp_status(device: torch.device) -> dict[str, Any]:
    """Accept bf16 only when a tiny forward stays close to fp32."""
    if device.type != "cuda":
        return {"mode": "fp32", "reason": "cpu", "max_abs": None}
    if not torch.cuda.is_bf16_supported():
        return {"mode": "fp32", "reason": "bf16_unsupported", "max_abs": None}
    net = CompactLSTM(2, 8, 1, 4).to(device)
    inputs = torch.randn(4, 16, 2, device=device)
    with torch.no_grad():
        fp32 = net(inputs).float()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            bf16 = net(inputs).float()
    max_abs = float(torch.max(torch.abs(fp32 - bf16)).item())
    finite = bool(torch.isfinite(bf16).all().item())
    del net, inputs, fp32, bf16
    release_gpu()
    if not finite or max_abs > 0.1:
        return {
            "mode": "fp32",
            "reason": "bf16_check_failed",
            "max_abs": max_abs,
        }
    return {"mode": "bf16", "reason": "validated", "max_abs": max_abs}


def _autocast(enabled: bool) -> torch.autocast:
    return torch.autocast(
        device_type="cuda", dtype=torch.bfloat16, enabled=enabled
    )


def fit_model(
    net: nn.Module,
    features: np.ndarray,
    targets: np.ndarray,
    fit_index: np.ndarray,
    val_index: np.ndarray,
    config: TrainConfig,
    horizon_weights: np.ndarray,
    *,
    device: torch.device | None = None,
    amp: str = "bf16",
    on_epoch: OnEpoch | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Fit ``net`` and restore the best inner-validation weights."""
    if device is None:
        device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
    if features.shape[0] != targets.shape[0]:
        raise ValueError("Features and targets have different row counts.")
    if horizon_weights.shape[0] != targets.shape[1]:
        raise ValueError("Loss weights do not match the head width.")
    set_torch_seed(config.seed)
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    use_bf16 = amp == "bf16" and device.type == "cuda" and config.use_bf16
    center, scale = _target_stats(targets, fit_index)
    scaled = _scale_targets(targets, center, scale)
    weights = torch.tensor(horizon_weights, dtype=torch.float32, device=device)
    net = net.to(device)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    best_state: dict[str, torch.Tensor] | None = None
    best_val = float("inf")
    stale = 0
    stopped = False
    curve: list[dict[str, float]] = []
    batch = max(1, int(config.batch_size))
    try:
        for epoch in range(int(config.max_epochs)):
            net.train()
            order = np.random.permutation(len(fit_index))
            ids = fit_index[order]
            total = 0.0
            count = 0
            for start in range(0, len(ids), batch):
                chosen = ids[start : start + batch]
                xb = torch.from_numpy(features[chosen]).to(device)
                yb = torch.from_numpy(scaled[chosen]).to(device)
                opt.zero_grad(set_to_none=True)
                with _autocast(use_bf16):
                    loss = sequence_loss(net(xb), yb, config.loss, weights)
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                opt.step()
                total += float(loss.detach()) * int(xb.shape[0])
                count += int(xb.shape[0])
            train_loss = total / max(count, 1)
            val_loss = _val_loss(
                net,
                features,
                scaled,
                val_index,
                config,
                weights,
                device,
                use_bf16,
            )
            curve.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                }
            )
            if on_epoch is not None:
                on_epoch(epoch, val_loss, train_loss)
            if math.isfinite(val_loss) and val_loss + 1e-6 < best_val:
                best_val = val_loss
                stale = 0
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in net.state_dict().items()
                }
            else:
                stale += 1
                if stale >= int(config.patience):
                    stopped = True
                    break
        if best_state is None:
            raise RuntimeError(
                "Sequence fit produced no finite validation loss."
            )
        net.load_state_dict(best_state)
    finally:
        net.to("cpu")
        release_gpu()
    net.eval()
    info = {
        "best_val": best_val,
        "epochs_ran": len(curve),
        "stopped_early": stopped,
        "curve": curve,
        "target_center": center,
        "target_scale": scale,
        "amp": "bf16" if use_bf16 else "fp32",
        "loss": config.loss,
        "seed": config.seed,
        "max_epochs": config.max_epochs,
    }
    return net, info


def _val_loss(
    net: nn.Module,
    features: np.ndarray,
    scaled: np.ndarray,
    val_index: np.ndarray,
    config: TrainConfig,
    weights: torch.Tensor,
    device: torch.device,
    use_bf16: bool,
) -> float:
    if len(val_index) == 0:
        return float("inf")
    net.eval()
    total = 0.0
    count = 0
    batch = max(1, int(config.batch_size))
    with torch.no_grad():
        for start in range(0, len(val_index), batch):
            chosen = val_index[start : start + batch]
            xb = torch.from_numpy(features[chosen]).to(device)
            yb = torch.from_numpy(scaled[chosen]).to(device)
            with _autocast(use_bf16):
                loss = sequence_loss(net(xb), yb, config.loss, weights)
            if not torch.isfinite(loss):
                continue
            total += float(loss.detach()) * int(xb.shape[0])
            count += int(xb.shape[0])
    if count == 0:
        return float("inf")
    return total / count


def predict_path(
    net: nn.Module,
    features: np.ndarray,
    info: dict[str, Any],
    emitted_indices: tuple[int, ...],
    *,
    origin: np.ndarray | None = None,
    batch_size: int = 64,
    device: torch.device | None = None,
) -> np.ndarray:
    """Median forecast scattered onto 48 absolute-glucose steps."""
    if device is None:
        device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
    use_bf16 = info.get("amp") == "bf16" and device.type == "cuda"
    center = float(info["target_center"])
    scale = float(info["target_scale"])
    net = net.to(device)
    net.eval()
    parts: list[np.ndarray] = []
    try:
        with torch.no_grad():
            for start in range(0, features.shape[0], batch_size):
                xb = torch.from_numpy(features[start : start + batch_size]).to(
                    device
                )
                with _autocast(use_bf16):
                    out = net(xb)
                parts.append(out.float().cpu().numpy())
    finally:
        net.to("cpu")
        release_gpu()
    quantiles = np.concatenate(parts, axis=0)
    median = quantiles[:, :, 1].astype(np.float64) * scale + center
    if origin is not None:
        median = median + np.asarray(origin, dtype=np.float64)[:, None]
    full = np.full((features.shape[0], 48), np.nan, dtype=np.float64)
    for column, step in enumerate(emitted_indices):
        full[:, step] = median[:, column]
    return full
