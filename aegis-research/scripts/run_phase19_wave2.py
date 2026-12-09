"""Build Phase 1.9 features and screen them on the calibration slice."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_research.phase19.wave2 import run_wave2  # noqa: E402
from ml_research.phase19.wave2_report import render_wave2_report  # noqa: E402


def main() -> None:
    summary = run_wave2(ROOT)
    text = render_wave2_report(summary)
    dest = ROOT / "docs" / "35_PHASE1_9FGHI_FEATURE_REGISTRY_AND_SCREENING.md"
    dest.write_text(text, encoding="utf-8")
    print(f"wrote {dest.name}", flush=True)


if __name__ == "__main__":
    main()
