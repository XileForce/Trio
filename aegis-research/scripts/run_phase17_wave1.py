"""Run the Wave 1 cache audit and bounded LightGBM trajectory comparison.

Personal arrays stay under data_local and models_local. The printed JSON
contains aggregate metrics only.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml_research.config import Phase1Config  # noqa: E402
from ml_research.ingest import load_processed_tables  # noqa: E402
from ml_research.phase17.cache_audit import audit_phase16_caches  # noqa: E402
from ml_research.phase17.lightgbm_trajectories import (  # noqa: E402
    TrajectoryTrainConfig,
    run_bounded_development_comparison,
    select_bounded_origins,
)
from ml_research.phase17.provenance_cache import ProvenanceCache  # noqa: E402
from ml_research.phase17.sequence_contract import verify_cohorts  # noqa: E402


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
        "models_local/frozen_phase1_3",
        "models_local/epochs",
        "models_local/chronos-3-mini",
    )
    return {name: _census(root / name) for name in relative}


def _public_metrics(report: dict) -> dict:
    """Drop anything that is not an aggregate score."""
    kept = {
        "protocol_id": report["protocol_id"],
        "window_id": report["window_id"],
        "not_comparable_with": report["not_comparable_with"],
        "interpolation_used": report["interpolation_used"],
        "horizon_steps": report["horizon_steps"],
        "n_train": report["n_train"],
        "n_dev": report["n_dev"],
        "n_holdout": report["n_holdout"],
        "cohorts": report["cohorts"],
        "weight_source": report["weight_source"],
        "stage_seconds": report["stage_seconds"],
        "bottleneck_stage": report["bottleneck_stage"],
        "config": report["config"],
        "metrics": {},
    }
    for contract, families in report["metrics"].items():
        kept["metrics"][contract] = {}
        for kind, body in families.items():
            kept["metrics"][contract][kind] = {
                "n_finite_steps": body["n_finite_steps"],
                "artifact_bytes": body["artifact_bytes"],
                "holdout_predict_ms": body["holdout_predict_ms"],
                "dev_mae": {
                    minute: body["dev"][minute]["mae"]
                    for minute in ("15", "30", "60", "120", "180", "240")
                },
                "holdout_mae": {
                    minute: body["holdout"][minute]["mae"]
                    for minute in ("15", "30", "60", "120", "180", "240")
                },
                "dev_trajectory_mae": body["dev"]["trajectory"]["mae"],
                "holdout_trajectory_mae": body["holdout"]["trajectory"]["mae"],
                "holdout_n": body["holdout"]["60"]["n_eval"],
            }
    return kept


def main() -> int:
    stages: dict[str, float] = {}
    before = _protected(ROOT)
    tick = time.perf_counter()
    audit = audit_phase16_caches(ROOT)
    stages["cache_audit"] = round(time.perf_counter() - tick, 4)
    report_dir = ROOT / "data_local" / "reports" / "phase17_wave1"
    report_dir.mkdir(parents=True, exist_ok=True)
    audit_public = {
        "policy": audit["policy"],
        "n_artifacts": audit["n_artifacts"],
        "status_counts": audit["status_counts"],
        "n_reuse_allowed": audit["n_reuse_allowed"],
        "preserved_incumbents": audit["preserved_incumbents"],
        "phase15_chronos_rewritten": audit["phase15_chronos_rewritten"],
    }
    (report_dir / "cache_audit.json").write_text(
        json.dumps(audit_public, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    tick = time.perf_counter()
    tables = load_processed_tables(ROOT / "data_local" / "processed")
    stages["load_tables"] = round(time.perf_counter() - tick, 4)
    origins = select_bounded_origins(tables["cgm"]["event_utc"])
    sample = origins[:: max(len(origins) // 24, 1)][:24]
    tick = time.perf_counter()
    cohorts = verify_cohorts(tables, sample, context_len=32)
    stages["sequence_cohort_sample"] = round(time.perf_counter() - tick, 4)
    tick = time.perf_counter()
    compared = run_bounded_development_comparison(
        tables,
        Phase1Config(),
        train_config=TrajectoryTrainConfig(
            n_estimators=40,
            num_leaves=31,
            residual_estimators=20,
            min_train_rows=30,
        ),
        model_dir=ROOT / "models_local" / "phase17_wave1",
        cache=ProvenanceCache(ROOT / "data_local" / "cache" / "phase17_wave1"),
    )
    stages["lightgbm_comparison"] = round(time.perf_counter() - tick, 4)
    for name, seconds in compared["stage_seconds"].items():
        stages[f"lightgbm_{name}"] = seconds
    after = _protected(ROOT)
    if before != after:
        raise RuntimeError("A protected freeze or Phase 1.6 cache changed.")
    public = _public_metrics(compared)
    skip = {"lightgbm_total", "lightgbm_comparison"}
    named = {
        key: value for key, value in stages.items() if key not in skip
    }
    public["run_stage_seconds"] = stages
    public["run_bottleneck_stage"] = max(named, key=lambda name: named[name])
    public["sequence_cohort_sample"] = {
        "n_origins": cohorts["n_origins"],
        "cgm_only_n": cohorts["cgm_only_n"],
        "contextual_n": cohorts["contextual_n"],
        "context_len": 32,
    }
    public["protected_caches_unchanged"] = True
    (report_dir / "summary.json").write_text(
        json.dumps(public, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(public, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
