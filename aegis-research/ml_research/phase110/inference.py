"""Batch inference that keeps a batch-256 reference.

The forward, autocast, and parameter dtype stay as the caller set them.
Outputs are cloned off the reusable input buffer before the next copy.
A larger batch is used only when it matches that reference and a timed
probe says it moves more rows per second.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import torch

from ml_research.phase110.transfers import (
    REFERENCE_INFERENCE_BATCH,
    TransferPool,
    choose_inference_batch,
)

Forward = Callable[..., torch.Tensor]
_CHOICE: dict[tuple[int, str, int, bool], tuple[int, bool]] = {}


def predict_quantiles_reference(
    forward: Forward,
    packed: np.ndarray,
    device: torch.device,
    *,
    use_bf16: bool,
    batch_size: int = REFERENCE_INFERENCE_BATCH,
    tabular: np.ndarray | None = None,
) -> np.ndarray:
    """Previous loop: one blocking transfer and one host copy per batch."""
    values = np.ascontiguousarray(packed, dtype=np.float32)
    parts: list[np.ndarray] = []
    for start in range(0, values.shape[0], int(batch_size)):
        stop = min(values.shape[0], start + int(batch_size))
        xb = torch.from_numpy(values[start:stop]).to(device)
        tb = _tabular_tensor(tabular, start, stop, device, non_blocking=False)
        with torch.no_grad():
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=use_bf16 and device.type == "cuda",
            ):
                out = _call(forward, xb, tb).float().cpu().numpy()
        parts.append(out)
    if not parts:
        return np.empty((0, 0, 0), dtype=np.float32)
    return np.concatenate(parts, axis=0)


def predict_quantiles(
    forward: Forward,
    packed: np.ndarray,
    device: torch.device,
    *,
    use_bf16: bool,
    batch_size: int,
    tabular: np.ndarray | None = None,
    pool: TransferPool | None = None,
) -> np.ndarray:
    """Pinned copies, then one host transfer of the cloned outputs."""
    values = np.ascontiguousarray(packed, dtype=np.float32)
    if values.shape[0] == 0:
        return np.empty((0, 0, 0), dtype=np.float32)
    slots = pool or TransferPool(device)
    parts: list[torch.Tensor] = []
    enabled = use_bf16 and device.type == "cuda"
    for start in range(0, values.shape[0], int(batch_size)):
        stop = min(values.shape[0], start + int(batch_size))
        slot = start // int(batch_size)
        xb = slots.fill(values[start:stop], slot)
        tb = _tabular_tensor(tabular, start, stop, device, non_blocking=True)
        with torch.no_grad():
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=enabled
            ):
                parts.append(_call(forward, xb, tb).float().clone())
        slots.release(slot)
        if len(parts) >= 32:
            parts = [_flush(parts)]
    out = _flush(parts).cpu().numpy()
    return np.asarray(out, dtype=np.float32)


def predict_matching_reference(
    forward: Forward,
    packed: np.ndarray,
    device: torch.device,
    *,
    use_bf16: bool,
    tabular: np.ndarray | None = None,
    probe_key: int | None = None,
) -> tuple[np.ndarray, int, dict[str, float | None]]:
    """Use a larger batch only when it matches the reference and is faster."""
    values = np.ascontiguousarray(packed, dtype=np.float32)
    row_bytes = int(values[0].nbytes) if values.shape[0] else 1
    cap, measured = choose_inference_batch(
        device, row_bytes, int(values.shape[0])
    )
    small = values.shape[0] <= REFERENCE_INFERENCE_BATCH
    if cap == REFERENCE_INFERENCE_BATCH or small:
        out = predict_quantiles_reference(
            forward,
            values,
            device,
            use_bf16=use_bf16,
            batch_size=REFERENCE_INFERENCE_BATCH,
            tabular=tabular,
        )
        return out, REFERENCE_INFERENCE_BATCH, measured
    identity = int(probe_key) if probe_key is not None else id(forward)
    chosen, use_pool = _select_batch(
        forward,
        values,
        device,
        use_bf16=use_bf16,
        tabular=tabular,
        cap=int(cap),
        identity=identity,
    )
    runner = predict_quantiles if use_pool else predict_quantiles_reference
    out = runner(
        forward,
        values,
        device,
        use_bf16=use_bf16,
        batch_size=chosen,
        tabular=tabular,
    )
    return out, chosen, measured


def _select_batch(
    forward: Forward,
    values: np.ndarray,
    device: torch.device,
    *,
    use_bf16: bool,
    tabular: np.ndarray | None,
    cap: int,
    identity: int,
) -> tuple[int, bool]:
    """Pick the fastest matching batch at or under the VRAM cap."""
    candidates = [
        size
        for size in (256, 512, 1024, 2048)
        if size <= cap and size <= int(values.shape[0])
    ]
    if not candidates:
        return REFERENCE_INFERENCE_BATCH, False
    key = (identity, device.type, int(cap), bool(use_bf16))
    cached = _CHOICE.get(key)
    if cached is not None:
        return cached
    best = (REFERENCE_INFERENCE_BATCH, False)
    best_rate: float | None = None
    for size in candidates:
        window = values[:size]
        tab = None if tabular is None else tabular[:size]
        ref = predict_quantiles_reference(
            forward,
            window,
            device,
            use_bf16=use_bf16,
            batch_size=REFERENCE_INFERENCE_BATCH,
            tabular=tab,
        )
        fast = predict_quantiles(
            forward,
            window,
            device,
            use_bf16=use_bf16,
            batch_size=size,
            tabular=tab,
        )
        if not np.array_equal(ref, fast, equal_nan=True):
            continue
        elapsed = _time_call(
            predict_quantiles,
            forward,
            window,
            device,
            use_bf16=use_bf16,
            batch_size=size,
            tabular=tab,
        )
        rate = elapsed / float(size)
        if best_rate is None or rate < best_rate:
            best_rate = rate
            best = (size, True)
    _CHOICE[key] = best
    return best


def _time_call(
    runner: Callable[..., np.ndarray],
    forward: Forward,
    window: np.ndarray,
    device: torch.device,
    **kwargs: object,
) -> float:
    runner(forward, window, device, **kwargs)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    runner(forward, window, device, **kwargs)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - started


def _flush(parts: list[torch.Tensor]) -> torch.Tensor:
    if len(parts) == 1:
        return parts[0]
    return torch.cat(parts, dim=0)


def _call(
    forward: Forward, xb: torch.Tensor, tb: torch.Tensor | None
) -> torch.Tensor:
    if tb is None:
        return forward(xb)
    return forward(xb, tb)


def _tabular_tensor(
    tabular: np.ndarray | None,
    start: int,
    stop: int,
    device: torch.device,
    *,
    non_blocking: bool,
) -> torch.Tensor | None:
    if tabular is None:
        return None
    block = np.ascontiguousarray(tabular[start:stop], dtype=np.float32)
    tensor = torch.from_numpy(block)
    if device.type == "cuda" and non_blocking:
        pinned = tensor.pin_memory()
        return pinned.to(device, non_blocking=True)
    return tensor.to(device)
