"""Run a Phase 1.10 tier, stage, or the local performance profile."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml_research.phase110.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
