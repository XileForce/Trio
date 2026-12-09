"""Run Phase 1.7 Wave 3 ensembles, evaluation, and the research freeze.

The printed JSON is an aggregate summary. Personal arrays stay on disk.
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml_research.phase16.tier4_run import shutdown_cuda  # noqa: E402
from ml_research.phase17.wave3 import execute  # noqa: E402


def main() -> int:
    try:
        summary = execute(ROOT)
    finally:
        gc.collect()
        shutdown_cuda()
    public = {
        "retained_components": summary["retained_components"],
        "n_eligible_stride1": summary["n_eligible_stride1"],
        "n_bounded": summary["n_bounded"],
        "chronos_join_n": summary["chronos_join_n"],
        "chronos3_join_n": summary["chronos3_join_n"],
        "rare_events": summary["rare_events"],
        "distillation_run": summary["distillation"]["run"],
        "distillation_reason": summary["distillation"]["reason"],
        "freeze_passed": summary["freeze"]["manifest_passed"],
        "e2e_passed": summary["freeze"]["e2e"]["passed"],
        "prospective": summary["freeze"]["prospective"]["prospective_evidence"],
        "gate_1c": summary["freeze"]["prospective"]["gate_1c"],
        "protected_caches_unchanged": summary["protected_caches_unchanged"],
        "bottleneck_stage": summary["bottleneck_stage"],
        "stage_seconds": summary["stage_seconds"],
        "ensembles": {
            name: {
                "status": row.get("status"),
                "selected_scheme": row.get("selected_scheme"),
                "dev_path_mae": row.get("dev_path_mae"),
                "holdout_path_mae": row.get("holdout_path_mae"),
            }
            for name, row in summary["ensembles"].items()
        },
    }
    print(json.dumps(public, indent=2))
    return 0 if summary["freeze"]["e2e"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
