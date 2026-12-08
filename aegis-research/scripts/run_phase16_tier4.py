"""Run the Phase 1.6 Tier 4 holdout and freeze. One GPU at a time."""

from __future__ import annotations

from ml_research.phase16.tier4_run import execute, shutdown_cuda


def main() -> int:
    try:
        summary = execute()
    finally:
        shutdown_cuda()
    gate_b = (summary.get("gate_1b") or {}).get("verdict")
    gate_c = (summary.get("gate_1c") or {}).get("verdict")
    distill = (summary.get("distillation") or {}).get("run")
    print(
        f"status={summary.get('status')} gate_1b={gate_b} "
        f"gate_1c={gate_c} distillation={distill}"
    )
    return 0 if summary.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
