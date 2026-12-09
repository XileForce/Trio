"""Pinned transfers and a measured inference batch size.

Training keeps the caller’s batch size. A larger inference batch is a
separate choice, taken only after VRAM is read and a later probe matches
the batch-256 reference.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

REFERENCE_INFERENCE_BATCH = 256
_INFERENCE_CAP = 2048


class TransferPool:
    """Two pinned slots so one copy can overlap the other forward."""

    def __init__(self, device: torch.device, n_slots: int = 2) -> None:
        self.device = device
        self.n_slots = int(n_slots)
        self.cuda = device.type == "cuda"
        self.pinned: list[torch.Tensor | None] = [None] * self.n_slots
        self.gpu: list[torch.Tensor | None] = [None] * self.n_slots
        self.copy_stream: torch.cuda.Stream | None = None
        self.done: list[Any] = []
        self.copied: list[Any] = []
        if self.cuda:
            self.copy_stream = torch.cuda.Stream(device=device)
            self.done = [torch.cuda.Event() for _ in range(self.n_slots)]
            self.copied = [torch.cuda.Event() for _ in range(self.n_slots)]
            for event in self.done:
                event.record()

    def fill(self, array: np.ndarray, slot: int) -> torch.Tensor:
        src = np.ascontiguousarray(array, dtype=np.float32)
        if not self.cuda:
            return torch.from_numpy(src)
        index = int(slot) % self.n_slots
        pinned = self.pinned[index]
        gpu = self.gpu[index]
        if pinned is None or tuple(pinned.shape) != tuple(src.shape):
            torch.cuda.current_stream(self.device).synchronize()
            pinned = torch.empty(
                src.shape, dtype=torch.float32, pin_memory=True
            )
            gpu = torch.empty(
                src.shape, dtype=torch.float32, device=self.device
            )
            self.pinned[index] = pinned
            self.gpu[index] = gpu
        assert self.copy_stream is not None
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(self.done[index])
            pinned.copy_(torch.from_numpy(src))
            assert gpu is not None
            gpu.copy_(pinned, non_blocking=True)
            self.copied[index].record(self.copy_stream)
        torch.cuda.current_stream(self.device).wait_event(self.copied[index])
        assert gpu is not None
        return gpu

    def release(self, slot: int) -> None:
        if self.cuda:
            self.done[int(slot) % self.n_slots].record()


def measure_vram(device: torch.device) -> dict[str, float | None]:
    """Allocated, reserved, and free bytes before a batch decision."""
    if device.type != "cuda":
        return {
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "free_mb": None,
            "total_mb": None,
        }
    free, total = torch.cuda.mem_get_info(device)
    return {
        "allocated_mb": round(
            torch.cuda.memory_allocated(device) / (1024**2), 2
        ),
        "reserved_mb": round(torch.cuda.memory_reserved(device) / (1024**2), 2),
        "free_mb": round(free / (1024**2), 2),
        "total_mb": round(total / (1024**2), 2),
    }


def choose_inference_batch(
    device: torch.device,
    row_bytes: int,
    n_rows: int,
    *,
    reference: int = REFERENCE_INFERENCE_BATCH,
) -> tuple[int, dict[str, float | None]]:
    """Pick a batch from free VRAM. The reference size stays available."""
    measured = measure_vram(device)
    if n_rows <= reference or device.type != "cuda":
        return reference, measured
    free_mb = measured["free_mb"] or 0.0
    budget = max(0.0, float(free_mb) - 1024.0)
    per_row = max(int(row_bytes) * 8, 1)
    fit = int((budget * (1024**2)) // per_row)
    fit = max(reference, (fit // reference) * reference)
    chosen = min(_INFERENCE_CAP, fit, int(n_rows))
    if chosen < reference:
        chosen = reference
    return int(chosen), measured
