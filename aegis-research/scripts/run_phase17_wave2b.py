"""Run the Wave 2B neural screen. Personal arrays stay on disk.

The printed JSON is the aggregate view. Learning curves and scale
statistics stay in the private summary and the checkpoint sidecars.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml_research.phase17.wave2b import (  # noqa: E402
    public_summary,
    run_wave2b,
)


def _census(path: Path) -> dict[str, int | bool]:
    if not path.exists():
        return {"present": False, "files": 0, "bytes": 0, "max_mtime_ns": 0}
    files = [item for item in path.rglob("*") if item.is_file()]
    mtime = max((item.stat().st_mtime_ns for item in files), default=0)
    return {
        "present": True,
        "files": len(files),
        "bytes": int(sum(item.stat().st_size for item in files)),
        "max_mtime_ns": int(mtime),
    }


def _protected(root: Path) -> dict[str, dict[str, int | bool]]:
    relative = (
        "data_local/freeze",
        "data_local/cache/chronos3",
        "data_local/cache/phase15_dev",
        "data_local/cache/phase15_holdout",
        "data_local/cache/phase16_tier4",
        "data_local/cache/phase16_wave2",
        "data_local/cache/phase17_wave1",
        "models_local/frozen_phase1_3",
        "models_local/epochs",
        "models_local/chronos-3-mini",
        "models_local/phase17_wave1",
    )
    return {name: _census(root / name) for name in relative}


def main() -> int:
    before = _protected(ROOT)
    started = time.perf_counter()
    summary = run_wave2b(ROOT)
    after = _protected(ROOT)
    if before != after:
        raise RuntimeError(
            "A protected freeze, cache, or Wave 1 model changed."
        )
    public = public_summary(summary)
    public["protected_caches_unchanged"] = True
    public["script_wall_seconds"] = round(time.perf_counter() - started, 3)
    print(json.dumps(public, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
