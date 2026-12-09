"""Reusable CLI for future Apple Health exports and frozen evaluations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from ml_research.phase112.incremental_ingest import incremental_ingest_export
from ml_research.phase112.real_pipeline import build_personalized_graph


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 1.12 incremental ingest and frozen evaluation CLI."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest")
    p_ing.add_argument("--xml", type=Path, required=True)
    p_ing.add_argument("--out", type=Path, required=True)
    p_ing.add_argument("--prev-processed", type=Path, default=None)
    p_ing.add_argument("--prev-xml", type=Path, default=None)
    p_ing.add_argument("--dry-run", action="store_true")

    p_eval = sub.add_parser("evaluate-frozen")
    p_eval.add_argument("--root", type=Path, required=True)
    p_eval.add_argument("--processed", type=Path, required=True)
    p_eval.add_argument("--epoch", type=Path, required=True)
    p_eval.add_argument("--short-horizon-dir", type=Path, default=None)
    p_eval.add_argument("--resume", action="store_true")
    p_eval.add_argument("--acceptance", action="store_true")

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.cmd == "ingest":
        res: dict[str, Any] = incremental_ingest_export(
            args.xml,
            args.out,
            previous_processed_dir=args.prev_processed,
            previous_xml_path=args.prev_xml,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2, default=str))
        return 0

    cfg = {
        "snapshot": {"processed": str(args.processed)},
        "causal": {"window": "new_only"},
        "features": {"contract": "phase18_masked_feature_matrix_v1"},
        "partitions": {"mode": "post_boundary"},
        "incumbent": {"epoch": str(args.epoch)},
        "challenger": {"status": "none"},
        "predictions": {"cache": "strict"},
        "ensemble": {"scheme": "equal"},
        "calibration": {"source": "epoch"},
        "metrics": {"n_boot": 200},
        "report": {"format": "markdown"},
        "acceptance": {"gate": "1a"},
    }
    graph, _ = build_personalized_graph(
        args.root,
        cfg,
        processed_dir=args.processed,
        epoch_dir=args.epoch,
        short_horizon_dir=args.short_horizon_dir,
        allow_acceptance=args.acceptance,
    )
    out = graph.execute(resume=args.resume)
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
