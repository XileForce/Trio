"""Single-GPU bookkeeping. Reset peaks and empty the cache around each job."""

from __future__ import annotations

import time
from typing import Any

import torch


def release_cuda() -> None:
    if not torch.cuda.is_available():
        return
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


class GpuRun:
    """Record peak allocated and reserved VRAM for one sequential job."""

    def __init__(self, n_windows: int) -> None:
        self.n_windows = int(n_windows)
        self.started = 0.0
        self.record: dict[str, Any] = {}

    def __enter__(self) -> GpuRun:
        release_cuda()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.started = time.perf_counter()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        elapsed = time.perf_counter() - self.started
        allocated = 0
        reserved = 0
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            allocated = int(torch.cuda.max_memory_allocated())
            reserved = int(torch.cuda.max_memory_reserved())
        self.record = {
            "runtime_sec": round(elapsed, 3),
            "peak_allocated_mb": round(allocated / (1024.0 * 1024.0), 2),
            "peak_reserved_mb": round(reserved / (1024.0 * 1024.0), 2),
            "n_windows": self.n_windows,
            "throughput_per_sec": round(self.n_windows / max(elapsed, 1e-9), 3),
            "device": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else "cpu"
            ),
        }
        release_cuda()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
