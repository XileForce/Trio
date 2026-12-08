"""Run Chronos-3 Mini and LightGBM mobile export feasibility checks.

Artifacts are written outside the repository. The checkpoint must already
be the pinned local Chronos-3 Mini directory. No phone installation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml_research.mobile_export.chronos_conversion import (
    run_chronos_conversion_probe,
)
from ml_research.mobile_export.chronos_pathways import (
    run_chronos_export_feasibility,
)
from ml_research.mobile_export.lightgbm_mobile import (
    run_lightgbm_export_feasibility,
)
from ml_research.mobile_export.sequence_feasibility import (
    run_sequence_export_feasibility,
)


def main() -> None:
    """Evaluate export pathways and write a JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models_local/chronos-3-mini"),
        help="Pinned local Chronos-3 Mini directory",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/aegis-mobile-export"),
        help="Directory for conversion artifacts and the JSON report",
    )
    parser.add_argument(
        "--skip-palettization",
        action="store_true",
        help="Skip 4-bit palettization of Chronos-3 Mini",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "lightgbm": run_lightgbm_export_feasibility(args.out_dir / "lightgbm"),
        "sequence": run_sequence_export_feasibility(args.out_dir / "sequence"),
        "chronos3_mini": run_chronos_export_feasibility(
            args.model_dir,
            args.out_dir / "chronos",
            include_palettization=not args.skip_palettization,
        ),
        "chronos3_mini_conversion_probe": run_chronos_conversion_probe(
            args.out_dir / "chronos_probe"
        ),
    }
    destination = args.out_dir / "feasibility.json"
    destination.write_text(json.dumps(report, indent=2, default=str))
    print(destination)


if __name__ == "__main__":
    main()
