"""One thread budget shared by BLAS, LightGBM, and PyTorch.

Each library would otherwise take every core. The policy slices one
budget so simultaneous work does not oversubscribe the machine. It does
not change LightGBM row order inside a frozen booster.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import torch

_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def recommend_threads(cpu_count: int, *, reserve: int = 2) -> dict[str, int]:
    """Leave ``reserve`` cores for the UI and give the rest a shared slice."""
    cpu = max(1, int(cpu_count))
    budget = max(1, cpu - max(0, int(reserve)))
    per = max(1, budget // 3)
    return {
        "cpu_count": cpu,
        "budget": budget,
        "blas": per,
        "lightgbm": per,
        "torch": per,
        "test_workers": 1,
    }


def apply_thread_policy(policy: dict[str, int]) -> dict[str, Any]:
    """Apply the slice. The returned state restores the previous process."""
    previous_env = {key: os.environ.get(key) for key in _ENV_KEYS}
    previous_torch = int(torch.get_num_threads())
    text = str(int(policy["blas"]))
    for key in _ENV_KEYS:
        os.environ[key] = text
    torch.set_num_threads(int(policy["torch"]))
    return {"env": previous_env, "torch": previous_torch}


def restore_thread_policy(state: dict[str, Any]) -> None:
    for key, value in state["env"].items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    torch.set_num_threads(int(state["torch"]))


def benchmark_worker_counts(
    candidates: list[int],
    work: Callable[[int], None],
) -> list[dict[str, float | int]]:
    """Time ``work(threads)`` once per candidate. The caller picks the work."""
    rows: list[dict[str, float | int]] = []
    for count in candidates:
        begin = _now()
        work(int(count))
        rows.append(
            {"threads": int(count), "seconds": round(_now() - begin, 6)}
        )
    rows.sort(key=lambda item: float(item["seconds"]))
    return rows


def _now() -> float:
    import time

    return time.perf_counter()
