"""Run Wave 2 training screens one GPU job at a time."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml_research.phase16.wave2_train import main  # noqa: E402

if __name__ == "__main__":
    main()
