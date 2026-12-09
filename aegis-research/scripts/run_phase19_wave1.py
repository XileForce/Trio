"""Run the Phase 1.9A–1.9E baseline audit. Does not push."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml_research.phase19.audit_run import run_wave1  # noqa: E402


def main() -> int:
    run_wave1(ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
