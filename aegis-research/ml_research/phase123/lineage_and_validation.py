"""Phase 1.23 & 2T: Short-horizon lineage resolution & multi-record parity."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.artifacts import load_frozen_bundle
from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.ingest import load_processed_tables
from ml_research.manifest import sha256_file
from ml_research.phase120.freeze_and_registry import verify_research_freeze
from ml_research.phase121.shadow_archive import (
    reconcile_archive_with_outcomes,
    verify_shadow_archive,
)


def resolve_short_horizon_lineage(
    aegis_root: Path, *, n_origins: int = 32
) -> dict[str, Any]:
    """Verify both short-horizon lineages against their own reference paths."""
    root = Path(aegis_root).resolve()
    freeze_ver = verify_research_freeze(root)
    cfg = Phase1Config()

    ev_dir = root / "data_local/phase114_real_eval"
    prep = np.load(ev_dir / "artifacts/causal_prep.npz")
    origins = prep["origins"][:n_origins].astype(np.int64)
    ref_json = json.loads(
        (ev_dir / "artifacts/predictions_incumbent.json").read_text(
            encoding="utf-8"
        )
    )
    pc_dir = ev_dir / "prediction_cache"

    tbl = load_processed_tables(root / "data_local/processed_v2")
    x_nat, n_nat, _ = build_feature_matrix(tbl, origins, cfg)
    nat_map = {n: i for i, n in enumerate(n_nat)}

    d13 = root / "models_local/frozen_phase1_3"
    d15 = root / "data_local/freeze/phase15_epoch"
    lineage_records: dict[str, Any] = {}

    for hname, skey in (("30m", "short_30m"), ("60m", "short_60m")):
        stem = f"C1_NEAR_RT_{hname}_LightGBM"

        # 1. Phase 1.5 epoch used by phase114_real_eval (docs/59, docs/65)
        b15 = d15 / f"{stem}.bundle.json"
        m15 = d15 / f"{stem}.manifest_v2.json"
        bun15 = load_frozen_bundle(b15, m15, cfg)
        x15 = x_nat[:, [nat_map[c] for c in bun15.feature_names]]
        pt15, _, _, abs15, _ = bun15.predict(x15)
        ps15 = np.where(abs15, np.nan, pt15).astype(np.float32)
        ref15 = np.load(
            pc_dir / ref_json["short_horizon_keys"][skey] / "median.npy"
        )[:n_origins, 0]
        diff15 = float(np.max(np.abs(ps15 - ref15)))
        mask_mm15 = int(np.sum(np.isfinite(ps15) != np.isfinite(ref15)))

        # 2. Phase 1.3 epoch bound in phase120a_research_freeze_v2 (docs/77)
        b13 = d13 / f"{stem}.bundle.json"
        m13 = d13 / f"{stem}.manifest_v2.json"
        bun13 = load_frozen_bundle(b13, m13, cfg)
        x13 = x_nat[:, [nat_map[c] for c in bun13.feature_names]]
        pt13, _, _, abs13, _ = bun13.predict(x13)
        # Re-load independently to confirm deterministic self-restoration
        bun13_re = load_frozen_bundle(b13, m13, cfg)
        pt13_re, _, _, abs13_re, _ = bun13_re.predict(x13)
        diff13 = float(np.max(np.abs(pt13 - pt13_re)))
        mask_mm13 = int(np.sum(abs13 != abs13_re))

        lineage_records[hname] = {
            "phase15_epoch": {
                "dir": "data_local/freeze/phase15_epoch",
                "bundle_sha256": sha256_file(b15),
                "manifest_sha256": sha256_file(m15),
                "referenced_by": [
                    "docs/59_PHASE1_14_2K_ACCEPTANCE_AND_BLOCKERS.md",
                    "docs/65_PHASE1_16_PORTFOLIO_AND_OBSERVATIONAL_READINESS.md",
                    "data_local/phase114_real_eval",
                ],
                "max_abs_diff_vs_phase114_cache": diff15,
                "mask_mismatches": mask_mm15,
                "parity_ok": (diff15 <= 1e-5 and mask_mm15 == 0),
            },
            "frozen_phase1_3": {
                "dir": "models_local/frozen_phase1_3",
                "bundle_sha256": sha256_file(b13),
                "manifest_sha256": sha256_file(m13),
                "referenced_by": [
                    "docs/77_PHASE1_19_RELIABILITY_AND_FROZEN_CANDIDATE_INVENTORY.md",
                    "phase120a_research_freeze_v2",
                    "ml_research/phase120/new_export_eval.py",
                ],
                "max_abs_diff_self_restoration": diff13,
                "mask_mismatches": mask_mm13,
                "parity_ok": (diff13 == 0.0 and mask_mm13 == 0),
            },
        }

    out = {
        "schema_version": "phase123_short_horizon_lineage_addendum_v1",
        "freeze_receipt_sha256": freeze_ver["freeze_receipt_sha256"],
        "freeze_overwritten": False,
        "n_origins": n_origins,
        "selection_performed": False,
        "note": (
            "Both lineages preserved intact; neither was re-selected against "
            "holdout outcomes."
        ),
        "horizons": lineage_records,
    }
    out_p = (
        root
        / "data_local/reports/phase123_short_horizon_lineage_addendum_v1.json"
    )
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(out, indent=2, sort_keys=True), encoding="utf-8"
    )
    return out


def verify_multi_record_swift_archive(aegis_root: Path) -> dict[str, Any]:
    """Run 3-record AegisSyntheticHarness in WSL2 and verify in Python."""
    repo_root = Path(aegis_root).resolve().parent
    wsl_obs = (
        f"/mnt/{repo_root.drive[0].lower()}"
        f"{repo_root.as_posix()[2:]}/aegis-observational"
    )
    out_wsl = "/tmp/aegis_synth_phase123"
    cmd = (
        f"cd {wsl_obs} && rm -rf {out_wsl} && "
        f"swift run AegisSyntheticHarness --fixtures-dir Tests/Fixtures "
        f"--out-dir {out_wsl} --reps 25"
    )
    res = subprocess.run(
        ["wsl", "-e", "bash", "-lc", cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"AegisSyntheticHarness failed ({res.returncode}): {res.stderr}"
        )
    swift_summary = json.loads(res.stdout.strip().splitlines()[-1])

    with tempfile.TemporaryDirectory() as tmpd:
        tdir = Path(tmpd)
        for fname in ("shadow_forecasts.jsonl", "archive_manifest.json"):
            cat_res = subprocess.run(
                ["wsl", "-e", "bash", "-lc", f"cat {out_wsl}/{fname}"],
                capture_output=True,
                check=True,
            )
            (tdir / fname).write_bytes(cat_res.stdout)

        loaded = verify_shadow_archive(
            tdir,
            allowed_model_identities={
                "synthetic_representative_ensemble_v1",
                "synthetic_short_horizon_v1",
            },
        )
        by_id = {r["record_id"]: r for r in loaded}
        # Reconcile with partial CGM (through +120m from 1_800_000_000)
        ev = [1_800_000_000 + h * 60 for h in range(5, 125, 5)]
        cgm_tbl = {
            "event_utc": ev,
            "available_utc": [t + 15 for t in ev],
            "glucose_mgdl": [115.0 + 0.2 * i for i in range(len(ev))],
        }
        rec = reconcile_archive_with_outcomes(
            tdir,
            cgm_tbl,
            horizon_min=60,
            horizons_min=[30, 60, 120, 240],
            source_id="synthetic_cgm_v1",
        )
    return {
        "swift_summary": swift_summary,
        "record_count": len(loaded),
        "record_ids": sorted(by_id.keys()),
        "r2_unavailable_count": sum(
            1
            for v in by_id["swift_synth_002"]["forecast_availability"].values()
            if v is False
        ),
        "r3_horizons": by_id["swift_synth_003"]["supported_horizons_min"],
        "reconciled_counts": rec["trajectory_status_counts"],
    }


def main() -> None:
    aegis_dir = Path(__file__).resolve().parents[2]
    lin = resolve_short_horizon_lineage(aegis_dir)
    sw = verify_multi_record_swift_archive(aegis_dir)
    print(
        "Lineage 30m phase15_ok:",
        lin["horizons"]["30m"]["phase15_epoch"]["parity_ok"],
    )
    print(
        "Lineage 30m phase13_ok:",
        lin["horizons"]["30m"]["frozen_phase1_3"]["parity_ok"],
    )
    print(
        "Swift multi-record:",
        sw["record_count"],
        sw["record_ids"],
        "r2_unavail:",
        sw["r2_unavailable_count"],
    )


if __name__ == "__main__":
    main()
