"""Phase 1.20 Wave 5: Reusable frozen new-export evaluation runner.

Usage:
    uv run --directory aegis-research python -m
    ml_research.phase120.new_export_eval --mode check
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from ml_research.artifacts import load_frozen_bundle
from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.ingest import load_processed_tables
from ml_research.manifest import sha256_file
from ml_research.phase118.run_reassessment import fast_block_mae_diff_ci
from ml_research.phase119.audit_matrix import HORIZONS, _sha256_array
from ml_research.phase119.causal_features_125 import build_causal_125_features
from ml_research.phase119.run_phase119 import (
    _evaluate_horizon_models,
    _save_pred,
)
from ml_research.phase120.freeze_and_registry import (
    EvaluationHistoryRegistry,
    build_research_freeze_manifest,
)

NEW_EXPORT_RUNNER_VERSION = "phase120.new_export_eval.v1"


def _extract_causal_targets(
    cgm_tbl: dict[str, list[Any]], origins_utc: np.ndarray
) -> np.ndarray:
    """Extract future CGM outcomes (6h/48 steps) for offline retro eval."""
    ev = np.asarray(cgm_tbl["event_utc"], dtype=np.int64)
    val = np.asarray(cgm_tbl["glucose_mgdl"], dtype=np.float64)
    if ev.size > 1 and bool(np.any(ev[1:] < ev[:-1])):
        order = np.argsort(ev, kind="mergesort")
        ev, val = ev[order], val[order]
    n = origins_utc.size
    targets = np.full((n, 48), np.nan, dtype=np.float64)
    for step in (5, 11, 23, 47):
        when = origins_utc + (step + 1) * 300
        pos = np.searchsorted(ev, when, side="left")
        for shift in (0, -1):
            cand = np.clip(pos + shift, 0, max(0, ev.size - 1))
            if ev.size == 0:
                continue
            close = np.abs(ev[cand] - when) <= 150
            need = np.isnan(targets[:, step]) & close
            targets[need, step] = val[cand[need]]
    return targets


def run_new_export_evaluation(
    aegis_root: Path,
    *,
    snapshot_dir: Path | None = None,
    mode: str = "check",
    registry: EvaluationHistoryRegistry | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate frozen research candidates on genuinely post-boundary snapshots.

    Never refits or recalibrates. Returns READY_AWAITING_NEW_OBSERVATIONS
    when no post-boundary origins exist.
    """
    t0 = time.perf_counter()
    root = Path(aegis_root).resolve()
    fman = build_research_freeze_manifest(root)
    reg = registry or EvaluationHistoryRegistry.initialize_from_workspace(root)

    snap = (
        Path(snapshot_dir).resolve()
        if snapshot_dir is not None
        else (root / "data_local/processed_v2").resolve()
    )
    tbl = load_processed_tables(snap)
    ev_all = np.asarray(tbl["cgm"]["event_utc"], dtype=np.int64)
    av_all = np.asarray(tbl["cgm"]["available_utc"], dtype=np.int64)
    # Candidate 5-min origins where CGM is available at origin
    avail_ev = np.sort(np.unique(ev_all[av_all <= ev_all]))
    new_origins = reg.filter_new_origins(avail_ev)

    if new_origins.size == 0 or mode == "check":
        return {
            "runner_version": NEW_EXPORT_RUNNER_VERSION,
            "status": "READY_AWAITING_NEW_OBSERVATIONS",
            "evidence_classification": "no_post_boundary_observations",
            "freeze_version": fman["freeze_version"],
            "min_independent_origin_utc": reg.min_independent_origin_utc,
            "n_eligible_new_origins": int(new_origins.size),
            "fits": 0,
            "recalibrations": 0,
            "runtime_sec": round(time.perf_counter() - t0, 3),
        }

    reg.assert_no_overlap(new_origins)
    sc = json.loads(
        (
            root / "data_local/cache/phase19_wave2/selected_contract.json"
        ).read_text(encoding="utf-8")
    )
    sel_names = list(sc["selected_names"])
    x_125 = build_causal_125_features(root, tbl, new_origins, sel_names)
    targets = _extract_causal_targets(tbl["cgm"], new_origins)
    bg_now = np.asarray(x_125[:, 0], dtype=np.float64)

    pred_root = (
        Path(out_dir).resolve()
        if out_dir is not None
        else (root / "data_local/phase120_new_export_eval")
    )
    pred_root.mkdir(parents=True, exist_ok=True)

    # Predict with frozen Arm B & dedicated short-horizon models (zero fitting)
    p1_cfg = Phase1Config()
    x_nat, n_nat, _ = build_feature_matrix(tbl, new_origins, p1_cfg)
    nat_map = {n: i for i, n in enumerate(n_nat)}

    results_by_h: dict[str, Any] = {}
    for hname, step in HORIZONS:
        arm_b_txt = (
            root / "data_local/models/phase119_arm_b_v1" / hname / "model.txt"
        )
        arm_b_meta = json.loads(
            (arm_b_txt.with_name("metadata.json")).read_text(encoding="utf-8")
        )
        mb = lgb.Booster(model_file=str(arm_b_txt))
        pb = mb.predict(x_125).astype(np.float32)
        _save_pred(
            pred_root / "predictions",
            "Arm_B_direct",
            "new_export",
            hname,
            pb,
            new_origins,
            arm_b_meta["model_sha256"],
        )
        models_h: dict[str, np.ndarray] = {"Arm_B_direct": pb}
        if hname in ("30m", "60m"):
            stem = f"C1_NEAR_RT_{hname}_LightGBM"
            art_p = (
                root / "models_local/frozen_phase1_3" / f"{stem}.bundle.json"
            )
            man_p = (
                root
                / "models_local/frozen_phase1_3"
                / f"{stem}.manifest_v2.json"
            )
            bundle = load_frozen_bundle(art_p, man_p, p1_cfg)
            pt, _, _, abstain, _ = bundle.predict(
                x_nat[:, [nat_map[c] for c in bundle.feature_names]]
            )
            ps = np.where(abstain, np.nan, pt).astype(np.float32)
            _save_pred(
                pred_root / "predictions",
                "dedicated_short_lgbm",
                "new_export",
                hname,
                ps,
                new_origins,
                sha256_file(art_p),
            )
            models_h["dedicated_short_lgbm"] = ps

        h_res = _evaluate_horizon_models(models_h, targets[:, step], bg_now)
        if "dedicated_short_lgbm" in models_h:
            h_res["paired_ArmB_minus_short_6h"] = fast_block_mae_diff_ci(
                new_origins,
                targets[:, step],
                models_h["dedicated_short_lgbm"],
                pb,
                block_hours=6,
            )
        results_by_h[hname] = h_res

    rep = {
        "runner_version": NEW_EXPORT_RUNNER_VERSION,
        "status": "EVALUATED_RETROSPECTIVE_REPLAY",
        "evidence_classification": "new_retrospective_export_replay",
        "prospective_claim_permitted": False,
        "n_new_origins": int(new_origins.size),
        "new_origins_sha256": _sha256_array(new_origins),
        "fits": 0,
        "recalibrations": 0,
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "by_horizon": results_by_h,
    }
    tmp = pred_root / "new_export_eval_report.json.tmp"
    tmp.write_text(json.dumps(rep, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, pred_root / "new_export_eval_report.json")
    return rep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot-dir", type=Path, default=None)
    parser.add_argument(
        "--mode", choices=("check", "evaluate"), default="check"
    )
    args = parser.parse_args()
    aegis_dir = Path(__file__).resolve().parents[2]
    res = run_new_export_evaluation(
        aegis_dir, snapshot_dir=args.snapshot_dir, mode=args.mode
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
