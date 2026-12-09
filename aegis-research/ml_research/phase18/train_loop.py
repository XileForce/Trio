"""Sequence fits that read materialized windows without slicing them.

A context length other than the array's own length is refused. Missing
values stay behind the observation mask. Context dropout, when enabled,
runs on training batches only.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ml_research.phase16.sequence_challengers import set_torch_seed
from ml_research.phase17.neural_data import (
    apply_channel_stats,
    observation_mask,
    pack_typed,
)
from ml_research.phase17.neural_trainer import (
    TrainConfig,
    release_gpu,
    sequence_loss,
)
from ml_research.phase17.typed_channels import ChannelRole

Augment = Callable[
    [np.ndarray, Sequence[str], np.random.Generator], np.ndarray
]


def refuse_context_slice(source: np.ndarray, context_len: int) -> None:
    if int(source.shape[1]) != int(context_len):
        raise ValueError(
            "Refusing to slice a shorter context from a longer window."
        )


def channel_stats_chunked(
    source: np.ndarray,
    rows: np.ndarray,
    roles: tuple[ChannelRole, ...],
    context_len: int,
    *,
    chunk: int = 2048,
) -> list[dict[str, float | str]]:
    """Z-score on fit rows only. Two passes match ``np.mean`` and ``np.std``."""
    refuse_context_slice(source, context_len)
    chosen = np.asarray(rows, dtype=np.int64)
    width = len(roles)
    sums = np.zeros(width, dtype=np.float64)
    counts = np.zeros(width, dtype=np.int64)
    for start in range(0, len(chosen), chunk):
        raw = np.array(
            source[chosen[start : start + chunk]], dtype=np.float32, copy=True
        )
        observed = observation_mask(raw, roles) > 0.5
        for col, role in enumerate(roles):
            if role.kind != "value":
                continue
            values = raw[:, :, col][observed[:, :, col]]
            values = values[np.isfinite(values)].astype(np.float64, copy=False)
            sums[col] += float(values.sum()) if values.size else 0.0
            counts[col] += int(values.size)
    means = np.zeros(width, dtype=np.float64)
    for col in range(width):
        if counts[col]:
            means[col] = sums[col] / counts[col]
    sumsq = np.zeros(width, dtype=np.float64)
    for start in range(0, len(chosen), chunk):
        raw = np.array(
            source[chosen[start : start + chunk]], dtype=np.float32, copy=True
        )
        observed = observation_mask(raw, roles) > 0.5
        for col, role in enumerate(roles):
            if role.kind != "value":
                continue
            values = raw[:, :, col][observed[:, :, col]]
            values = values[np.isfinite(values)].astype(np.float64, copy=False)
            if values.size == 0:
                continue
            diff = values - means[col]
            sumsq[col] += float(np.dot(diff, diff))
    stats: list[dict[str, float | str]] = []
    for col, role in enumerate(roles):
        if role.kind != "value":
            stats.append(
                {"center": 0.0, "scale": 1.0, "method": "identity"}
            )
            continue
        if counts[col] == 0:
            center, scale = 0.0, 1.0
        else:
            center = float(means[col])
            scale = math.sqrt(sumsq[col] / counts[col])
            if scale < 1e-6:
                scale = 1.0
        stats.append(
            {"center": center, "scale": float(scale), "method": "zscore"}
        )
    return stats


def pack_rows(
    source: np.ndarray,
    rows: np.ndarray,
    names: Sequence[str],
    roles: tuple[ChannelRole, ...],
    stats: list[dict[str, Any]],
    context_len: int,
) -> np.ndarray:
    """Scale and pack one batch. The window length must already match."""
    refuse_context_slice(source, context_len)
    raw = np.array(source[np.asarray(rows)], dtype=np.float32, copy=True)
    observed = observation_mask(raw, roles)
    scaled = apply_channel_stats(raw, observed, roles, stats)
    return pack_typed(scaled, observed)


def last_glucose(raw: np.ndarray, names: Sequence[str]) -> np.ndarray:
    """Last observed glucose in an already-cut window, in mg/dL."""
    roles_index = {name: pos for pos, name in enumerate(names)}
    glucose = np.asarray(raw[:, :, roles_index["glucose"]], dtype=np.float64)
    if "glucose_observed" in roles_index:
        flag = raw[:, :, roles_index["glucose_observed"]] > 0.5
        observed = flag & np.isfinite(glucose)
    else:
        observed = np.isfinite(glucose)
    reversed_obs = observed[:, ::-1]
    has = reversed_obs.any(axis=1)
    last = observed.shape[1] - 1 - np.argmax(reversed_obs, axis=1)
    out = np.full(glucose.shape[0], np.nan, dtype=np.float64)
    if np.any(has):
        rows = np.flatnonzero(has)
        out[rows] = glucose[rows, last[rows]]
    return out


def head_targets(
    targets: np.ndarray,
    emitted: tuple[int, ...],
    *,
    origin: np.ndarray | None,
) -> np.ndarray:
    absolute = np.asarray(targets, dtype=np.float64)[:, list(emitted)]
    if origin is None:
        return absolute
    delta = absolute - np.asarray(origin, dtype=np.float64)[:, None]
    missing = ~np.isfinite(origin)
    delta[missing] = np.nan
    return delta


def _scale(targets: np.ndarray, center: float, scale: float) -> np.ndarray:
    out = np.asarray(targets, dtype=np.float32).copy()
    finite = np.isfinite(out)
    out[finite] = (out[finite] - np.float32(center)) / np.float32(scale)
    return out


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


def _per_row_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    kind: str,
    weights: torch.Tensor,
) -> torch.Tensor:
    finite = torch.isfinite(target)
    safe = torch.where(finite, target, torch.zeros_like(target))
    if kind == "pinball":
        quantiles = pred.new_tensor((0.05, 0.5, 0.95)).view(1, 1, 3)
        error = safe.unsqueeze(-1) - pred
        point = torch.maximum(quantiles * error, (quantiles - 1.0) * error)
        point = point.mean(dim=-1)
    elif kind == "mse":
        point = (pred[:, :, 1] - safe) ** 2
    elif kind == "huber":
        point = torch.nn.functional.huber_loss(
            pred[:, :, 1], safe, reduction="none", delta=1.0
        )
    else:
        raise ValueError(f"Unknown loss {kind}.")
    point = torch.where(finite, point, torch.zeros_like(point))
    weighted = point * weights.view(1, -1)
    denom = (finite.to(point.dtype) * weights.view(1, -1)).sum(dim=1)
    denom = denom.clamp_min(1.0)
    return weighted.sum(dim=1) / denom


def _loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    config: TrainConfig,
    weights: torch.Tensor,
    row_weights: torch.Tensor | None,
) -> torch.Tensor:
    if row_weights is None:
        return sequence_loss(pred, target, config.loss, weights)
    per_row = _per_row_loss(pred, target, config.loss, weights)
    return (per_row * row_weights).sum() / row_weights.sum().clamp_min(1e-6)


def fit_windows(
    net: nn.Module,
    source: np.ndarray,
    names: Sequence[str],
    roles: tuple[ChannelRole, ...],
    stats: list[dict[str, Any]],
    targets: np.ndarray,
    fit_index: np.ndarray,
    val_index: np.ndarray,
    config: TrainConfig,
    horizon_weights: np.ndarray,
    context_len: int,
    *,
    device: torch.device,
    amp: str,
    row_weights: np.ndarray | None = None,
    augment: Augment | None = None,
    frozen_target: tuple[float, float] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Fit ``net`` in place and restore the best inner-validation weights."""
    refuse_context_slice(source, context_len)
    expected = getattr(net, "context_length", None)
    if expected is not None and int(expected) != int(context_len):
        raise ValueError("Model context does not match the window.")
    if targets.shape[0] != source.shape[0]:
        raise ValueError("Targets do not match the source rows.")
    if horizon_weights.shape[0] != targets.shape[1]:
        raise ValueError("Loss weights do not match the head width.")
    set_torch_seed(config.seed)
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    use_bf16 = amp == "bf16" and device.type == "cuda" and config.use_bf16
    if frozen_target is None:
        center, scale = _target_stats(targets, fit_index)
    else:
        center, scale = frozen_target
    scaled = _scale(targets, center, scale)
    weights = torch.tensor(
        horizon_weights, dtype=torch.float32, device=device
    )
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
    augmented = 0
    batch = max(1, int(config.batch_size))
    rng = np.random.default_rng(config.seed)
    try:
        for epoch in range(int(config.max_epochs)):
            net.train()
            order = rng.permutation(len(fit_index))
            ids = np.asarray(fit_index, dtype=np.int64)[order]
            total = 0.0
            count = 0
            epoch_rng = np.random.default_rng(config.seed + 10007 * (epoch + 1))
            for start in range(0, len(ids), batch):
                chosen = ids[start : start + batch]
                packed = pack_rows(
                    source, chosen, names, roles, stats, context_len
                )
                if augment is not None:
                    packed = augment(packed, names, epoch_rng)
                    augmented += 1
                xb = torch.from_numpy(np.ascontiguousarray(packed)).to(device)
                yb = torch.from_numpy(
                    np.ascontiguousarray(scaled[chosen])
                ).to(device)
                row_w = None
                if row_weights is not None:
                    row_w = torch.from_numpy(
                        np.asarray(row_weights[chosen], dtype=np.float32)
                    ).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=use_bf16,
                ):
                    loss = _loss(net(xb), yb, config, weights, row_w)
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                opt.step()
                total += float(loss.detach()) * int(xb.shape[0])
                count += int(xb.shape[0])
            train_loss = total / max(count, 1)
            val_loss = _val_loss(
                net,
                source,
                names,
                roles,
                stats,
                scaled,
                val_index,
                config,
                weights,
                context_len,
                device,
                use_bf16,
                row_weights,
            )
            curve.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                }
            )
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
        "augmented_batches": augmented,
    }
    return net, info


def _val_loss(
    net: nn.Module,
    source: np.ndarray,
    names: Sequence[str],
    roles: tuple[ChannelRole, ...],
    stats: list[dict[str, Any]],
    scaled: np.ndarray,
    val_index: np.ndarray,
    config: TrainConfig,
    weights: torch.Tensor,
    context_len: int,
    device: torch.device,
    use_bf16: bool,
    row_weights: np.ndarray | None,
) -> float:
    if len(val_index) == 0:
        return float("inf")
    net.eval()
    total = 0.0
    count = 0
    batch = max(1, int(config.batch_size))
    ids = np.asarray(val_index, dtype=np.int64)
    with torch.no_grad():
        for start in range(0, len(ids), batch):
            chosen = ids[start : start + batch]
            packed = pack_rows(
                source, chosen, names, roles, stats, context_len
            )
            xb = torch.from_numpy(np.ascontiguousarray(packed)).to(device)
            yb = torch.from_numpy(np.ascontiguousarray(scaled[chosen])).to(
                device
            )
            row_w = None
            if row_weights is not None:
                row_w = torch.from_numpy(
                    np.asarray(row_weights[chosen], dtype=np.float32)
                ).to(device)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                loss = _loss(net(xb), yb, config, weights, row_w)
            if not torch.isfinite(loss):
                continue
            total += float(loss.detach()) * int(xb.shape[0])
            count += int(xb.shape[0])
    if count == 0:
        return float("inf")
    return total / count


def predict_absolute(
    net: nn.Module,
    source: np.ndarray,
    rows: np.ndarray,
    names: Sequence[str],
    roles: tuple[ChannelRole, ...],
    stats: list[dict[str, Any]],
    info: dict[str, Any],
    emitted: tuple[int, ...],
    context_len: int,
    *,
    device: torch.device,
    delta: bool,
    batch_size: int = 256,
    transform: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Median path and quantiles on the 48-step grid, in mg/dL."""
    refuse_context_slice(source, context_len)
    expected = getattr(net, "context_length", None)
    if expected is not None and int(expected) != int(context_len):
        raise ValueError("Model context does not match the window.")
    use_bf16 = info.get("amp") == "bf16" and device.type == "cuda"
    center = float(info["target_center"])
    scale = float(info["target_scale"])
    chosen = np.asarray(rows, dtype=np.int64)
    median = np.full((len(chosen), 48), np.nan, dtype=np.float64)
    quantiles = np.full((len(chosen), 48, 3), np.nan, dtype=np.float64)
    net = net.to(device)
    net.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(chosen), batch_size):
                batch_rows = chosen[start : start + batch_size]
                raw = np.array(source[batch_rows], dtype=np.float32, copy=True)
                observed = observation_mask(raw, roles)
                scaled = apply_channel_stats(raw, observed, roles, stats)
                packed = pack_typed(scaled, observed)
                if transform is not None:
                    packed = transform(packed)
                xb = torch.from_numpy(np.ascontiguousarray(packed)).to(device)
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=use_bf16,
                ):
                    out = net(xb).float().cpu().numpy()
                restored = out.astype(np.float64) * scale + center
                if delta:
                    origin = last_glucose(raw, names)
                    restored = restored + origin[:, None, None]
                    missing = ~np.isfinite(origin)
                    restored[missing] = np.nan
                stop = start + len(batch_rows)
                for column, step in enumerate(emitted):
                    quantiles[start:stop, step, :] = restored[:, column, :]
                    median[start:stop, step] = restored[:, column, 1]
    finally:
        net.to("cpu")
        release_gpu()
    return median, quantiles
