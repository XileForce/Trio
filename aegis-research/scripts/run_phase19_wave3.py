"""Run Phase 1.9J–1.9N and write the public aggregate."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_research.phase19.wave3 import run_wave3  # noqa: E402
from ml_research.phase19.wave3_report import render_wave3_report  # noqa: E402


def main() -> None:
    public = run_wave3(ROOT)
    text = render_wave3_report(public)
    dest = ROOT / "docs" / "36_PHASE1_9JKLMN_NEURAL_ENSEMBLES_CALIBRATION.md"
    dest.write_text(text, encoding="utf-8")
    print(f"[phase19-wave3] wrote {dest.name}", flush=True)


if __name__ == "__main__":
    main()
