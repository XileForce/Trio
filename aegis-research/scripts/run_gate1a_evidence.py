"""Run Gate 1A and write the evidence bundle under data_local."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml_research.phase16.gate1a import execute_gate1a, write_evidence  # noqa: E402


def main() -> int:
    payload = execute_gate1a()
    path = write_evidence(
        payload,
        ROOT / "data_local" / "reports" / "phase16_gate1a" / "evidence.json",
    )
    print(f"overall={payload['overall_status']}")
    print(f"commit={payload['commit']}")
    print(f"evidence={path}")
    for name, record in payload["domains"].items():
        print(f"{name}={record['result']} exit={record['exit_code']}")
    return 0 if payload["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
