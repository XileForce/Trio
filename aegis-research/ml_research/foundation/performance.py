"""Peak resource tracking. Samples during a block, not at process exit."""

from __future__ import annotations

import threading
from typing import Any

import psutil

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


class PeakResourceTracker:
    """Track peak RSS and CUDA allocated bytes while the block runs."""

    def __init__(self, poll_sec: float = 0.05) -> None:
        self.poll_sec = poll_sec
        self.peak_rss_bytes = 0
        self.end_rss_bytes = 0
        self.peak_vram_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc = psutil.Process()

    def __enter__(self) -> PeakResourceTracker:
        self.peak_rss_bytes = int(self._proc.memory_info().rss)
        self._stop.clear()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            self.peak_vram_bytes = int(torch.cuda.max_memory_allocated())
        self._thread = threading.Thread(
            target=self._poll, name="aegis-peak-rss", daemon=True
        )
        self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.end_rss_bytes = int(self._proc.memory_info().rss)
        self.peak_rss_bytes = max(self.peak_rss_bytes, self.end_rss_bytes)
        if torch is not None and torch.cuda.is_available():
            self.peak_vram_bytes = max(
                self.peak_vram_bytes, int(torch.cuda.max_memory_allocated())
            )

    def _poll(self) -> None:
        while not self._stop.is_set():
            rss = int(self._proc.memory_info().rss)
            if rss > self.peak_rss_bytes:
                self.peak_rss_bytes = rss
            self._stop.wait(self.poll_sec)

    def snapshot(self) -> dict[str, float]:
        """Peak and end-of-block memory in mebibytes."""
        return {
            "peak_rss_mb": round(self.peak_rss_bytes / (1024.0 * 1024.0), 2),
            "end_rss_mb": round(self.end_rss_bytes / (1024.0 * 1024.0), 2),
            "peak_vram_mb": round(self.peak_vram_bytes / (1024.0 * 1024.0), 2),
        }


def latency_and_throughput(
    n_windows: int, elapsed_sec: float, single_window_sec: float | None
) -> dict[str, Any]:
    """Keep one-window latency distinct from batched windows per second."""
    elapsed = max(float(elapsed_sec), 1e-9)
    out: dict[str, Any] = {
        "n_windows": int(n_windows),
        "batch_elapsed_sec": round(float(elapsed_sec), 4),
        "batched_throughput_per_sec": round(n_windows / elapsed, 3)
        if n_windows
        else 0.0,
    }
    if single_window_sec is not None:
        out["single_window_latency_sec"] = round(float(single_window_sec), 4)
    return out
