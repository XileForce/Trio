"""Command line for one stage, a resume, a warm tier, or acceptance.

Acceptance is refused unless the tier is D. A dry run prints the plan
and does not call the stage hooks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from ml_research.phase110.stages import StageGraph
from ml_research.phase110.tiers import _config, run_tier


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 1.10 stage graph and tier runner."
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tier", choices=("A", "B", "C", "D"), default="A")
    parser.add_argument("--stage", default=None)
    parser.add_argument("--downstream", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--acceptance", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--mode", choices=("synthetic", "research"), default="synthetic"
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.acceptance and args.tier != "D":
        print("Only tier D runs acceptance.", file=sys.stderr)
        return 2
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    if args.profile:
        from ml_research.phase110.benchmark import run_benchmark

        payload = run_benchmark(root / "profile")
        _emit(payload)
        return 0
    if args.inspect and not args.stage and not args.acceptance:
        graph = _graph(
            root, allow_acceptance=args.tier == "D", mode=args.mode
        )
        _emit(graph.inspect())
        return 0
    if args.stage or args.resume or args.dry_run or args.cold:
        graph = _graph(
            root, allow_acceptance=args.tier == "D", mode=args.mode
        )
        result = graph.execute(
            only=args.stage,
            downstream=args.downstream,
            dry_run=args.dry_run,
            cold=args.cold,
            resume=args.resume,
        )
        _emit(result)
        return 0
    if args.acceptance:
        from ml_research.phase16.gate1a import execute_gate1a

        payload = execute_gate1a()
        print(f"overall={payload['overall_status']}")
        return 0 if payload["overall_status"] == "PASS" else 1
    result = run_tier(args.tier, root)
    _emit(result)
    return 0 if result["status"] == "HIT" else 1


def _graph(
    root: Path, *, allow_acceptance: bool, mode: str = "synthetic"
) -> StageGraph:
    path = root / "stage_config.json"
    if path.is_file():
        config = json.loads(path.read_text(encoding="utf-8"))
    else:
        config = _config(32)
        path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    if mode == "research":
        from ml_research.phase110.real_stages import build_research_graph

        graph, _ = build_research_graph(
            root, config, allow_acceptance=allow_acceptance
        )
        return graph
    return StageGraph(root, config, allow_acceptance=allow_acceptance, mode=mode)


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, default=str))
