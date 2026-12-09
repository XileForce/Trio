"""Write the shared raw-archive LightGBM trajectory fixture."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_research.phase17.raw_trajectory import (  # noqa: E402
    write_shared_fixture,
)


def main() -> None:
    repo = ROOT.parent
    research, swift = write_shared_fixture(repo)
    digest = hashlib.sha256(research.read_bytes()).hexdigest()
    print(f"{research} {research.stat().st_size} {digest}")
    print(f"{swift} {swift.stat().st_size} {digest}")


if __name__ == "__main__":
    main()
