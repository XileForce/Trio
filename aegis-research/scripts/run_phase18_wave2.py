"""Run Phase 1.8C and 1.8D. Personal arrays stay on disk.

The freeze epochs, Chronos-3 caches, and Wave 1 sequence tensors are
counted before and after. A change in those directories stops the run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml_research.phase18.wave2 import publish, run_wave2  # noqa: E402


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
        "data_local/cache/phase18_sequences",
        "models_local/frozen_phase1_3",
        "models_local/epochs",
        "models_local/chronos-3-mini",
        "models_local/phase17_wave1",
    )
    return {name: _census(root / name) for name in relative}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all")
    parser.add_argument("--handoff", default="")
    args = parser.parse_args()
    before = _protected(ROOT)
    handoff = Path(args.handoff) if args.handoff else None
    summary = run_wave2(
        ROOT,
        stage=args.stage,
        handoff_path=handoff,
    )
    after = _protected(ROOT)
    if before != after:
        raise RuntimeError(
            "A protected freeze, cache, or Wave 1 tensor changed."
        )
    summary["protected_unchanged"] = True
    publish(ROOT, summary, handoff_path=handoff)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
