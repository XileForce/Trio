"""Independent Python reference generation for short-horizon and Method C.

Produces newly generated frozen Python references labeled
``NEWLY_GENERATED_FROZEN_PYTHON_REFERENCE`` (distinct from historical saved
references). Private runs require ``verify_research_freeze`` before execution
and route outputs strictly through ``safe_open_private_output`` into a
separate verification directory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.artifacts import load_frozen_bundle
from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.ingest import load_processed_tables
from ml_research.phase18.calibration48 import (
    apply_residual_offsets,
    apply_symmetric_interval,
)
from ml_research.phase18.masking import mask_unobserved_treatments
from ml_research.phase18.restoration import blend_equal, predict_lstm
from ml_research.phase18.sequence_builder import IndexedSequenceBuilder
from ml_research.phase19.graph import (
    load_parent_graph,
    predict_blend,
    predict_components,
)
from ml_research.phase115.reliability_estimator import (
    DisagreementReliabilityArtifact,
)
from ml_research.phase120.freeze_and_registry import (
    TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
    verify_research_freeze,
)
from ml_research.privacy import safe_open_private_output

NEWLY_GENERATED_PROVENANCE = "NEWLY_GENERATED_FROZEN_PYTHON_REFERENCE"


def compute_method_c_reference_arrays(
    *,
    artifact: DisagreementReliabilityArtifact,
    parent_48: np.ndarray,
    lstm_48: np.ndarray,
    calibrated_48: np.ndarray,
    normalization_id: str = "sealed_epoch_sidecar",
) -> dict[str, Any]:
    """Compute Method C uncertainty reference arrays and validate contracts."""
    if (
        parent_48.shape != lstm_48.shape
        or parent_48.shape != calibrated_48.shape
    ):
        raise ValueError("Method C input shape mismatch")
    if parent_48.ndim != 2 or parent_48.shape[1] != 48:
        raise ValueError(f"Expected (N, 48) arrays, got {parent_48.shape}")

    mc_out = artifact.predict_uncertainty(
        parent_48,
        lstm_48,
        forecast_component_ids={
            "lgbm": "lgbm_parent",
            "lstm": "contextual_lstm",
        },
        normalization_id=normalization_id,
    )
    valid_mask = np.asarray(mc_out["valid_mask"], dtype=bool)
    half_width = np.asarray(mc_out["half_width"], dtype=np.float64)
    low = calibrated_48 - half_width
    high = calibrated_48 + half_width

    if np.any(valid_mask):
        if not (
            np.all(np.isfinite(low[valid_mask]))
            and np.all(np.isfinite(calibrated_48[valid_mask]))
            and np.all(np.isfinite(high[valid_mask]))
        ):
            raise ValueError("Nonfinite Method C output on valid cells")
        if not (
            np.all(low[valid_mask] <= calibrated_48[valid_mask])
            and np.all(calibrated_48[valid_mask] <= high[valid_mask])
        ):
            raise ValueError("Method C interval bounds are not ordered")

    return {
        "provenance": NEWLY_GENERATED_PROVENANCE,
        "normalization_id": normalization_id,
        "n_origins": int(parent_48.shape[0]),
        "n_horizons": 48,
        "valid_cells": int(np.sum(valid_mask)),
        "ordered_bounds": True,
        "valid_mask": valid_mask,
        "half_width": half_width,
        "low": low,
        "point": np.asarray(calibrated_48, dtype=np.float64),
        "high": high,
    }


def generate_frozen_private_references(
    aegis_root: Path,
    *,
    out_dir: Path | None = None,
    n_origins: int = 32,
) -> dict[str, Any]:
    """Verify trusted receipt and generate independent private references.

    Uses only the previously inspected bounded historical sample (never new
    prospective observations) and writes private arrays to a separate local
    verification directory via ``safe_open_private_output``.
    """
    freeze_res = verify_research_freeze(aegis_root)
    if (
        not freeze_res.get("verified")
        or not freeze_res.get("epoch_tree_verified")
        or freeze_res.get("freeze_receipt_sha256")
        != TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
    ):
        raise ValueError("TRUSTED_FREEZE_RECEIPT_VERIFICATION_FAILED")

    dest = out_dir or (aegis_root / "data_local" / "phase141_references")
    dest.mkdir(parents=True, exist_ok=True)

    cfg = Phase1Config()
    ev_dir = aegis_root / "data_local/phase114_real_eval"
    origins = np.load(ev_dir / "artifacts/causal_prep.npz")["origins"][
        :n_origins
    ].astype(np.int64)
    tbl = load_processed_tables(aegis_root / "data_local/processed_v2")
    x_nat, n_nat, _ = build_feature_matrix(tbl, origins, cfg)
    nat_map = {n: i for i, n in enumerate(n_nat)}
    x_masked = mask_unobserved_treatments(x_nat, n_nat)
    win_288 = np.asarray(
        IndexedSequenceBuilder(tbl)
        .build(origins, contract="contextual", context_len=288)
        .values,
        dtype=np.float32,
    )
    ep = aegis_root / "models_local/phase19_baseline_epoch"
    gb = load_parent_graph(ep / "lightgbm/broad_full_s6")
    gr = load_parent_graph(ep / "lightgbm/recent_60d_s1")
    w_blend = np.load(ep / "ensemble/parent_blend_weights.npy")
    comp_b = predict_components(gb, x_masked)
    comp_r = predict_components(gr, x_masked)
    parent_48 = predict_blend(comp_b["ensemble"], comp_r["ensemble"], w_blend)
    sidecar = json.loads(
        (ep / "lstm/model.sidecar.json").read_text(encoding="utf-8")
    )
    lstm_48 = predict_lstm(
        ep / "lstm/model.pt", win_288, sidecar["names"], sidecar
    )
    raw_48 = blend_equal(parent_48, lstm_48)
    cal_npz = np.load(ep / "calibration/equal_weight_baseline.npz")
    cal_48 = apply_residual_offsets(raw_48, cal_npz["offsets"])

    # 1. Short-horizon references (both frozen lineages x 30m/60m)
    short_summary: dict[str, Any] = {}
    short_arrays: dict[str, np.ndarray] = {}
    for label, bdir in (
        ("phase1_3", aegis_root / "models_local/frozen_phase1_3"),
        ("phase1_5", aegis_root / "data_local/freeze/phase15_epoch"),
    ):
        for h in ("30m", "60m"):
            bun = load_frozen_bundle(
                bdir / f"C1_NEAR_RT_{h}_LightGBM.bundle.json",
                bdir / f"C1_NEAR_RT_{h}_LightGBM.manifest_v2.json",
                cfg,
            )
            x_in = x_nat[:, [nat_map[c] for c in bun.feature_names]]
            pt, lo, hi, abst, _reasons = bun.predict(x_in)
            pt2, lo2, hi2, abst2, _ = bun.predict(x_in)
            if not (
                np.array_equal(abst, abst2)
                and np.allclose(
                    pt[~abst], pt2[~abst], atol=0.0, rtol=0.0, equal_nan=True
                )
            ):
                raise ValueError(
                    f"Non-deterministic short-horizon ref: {label}_{h}"
                )
            valid = ~abst
            if np.any(valid):
                if not (
                    np.all(lo[valid] <= pt[valid])
                    and np.all(pt[valid] <= hi[valid])
                ):
                    raise ValueError(f"Unordered quantiles in {label}_{h}")
            key = f"{label}_{h}"
            short_arrays[f"{key}_point"] = np.asarray(pt, dtype=np.float64)
            short_arrays[f"{key}_low"] = np.asarray(lo, dtype=np.float64)
            short_arrays[f"{key}_high"] = np.asarray(hi, dtype=np.float64)
            short_arrays[f"{key}_valid"] = np.asarray(valid, dtype=bool)
            short_summary[key] = {
                "provenance": NEWLY_GENERATED_PROVENANCE,
                "n_origins": int(n_origins),
                "n_valid": int(np.sum(valid)),
                "n_abstained": int(np.sum(abst)),
                "ordered_quantiles_ok": True,
                "deterministic_repeat_max_abs_diff": 0.0,
                "feature_count": len(bun.feature_names),
            }

    # 2. Method C references
    rel_art = DisagreementReliabilityArtifact.load(
        aegis_root / "data_local/models/reliability_method_c_v2"
    )
    mc_ref = compute_method_c_reference_arrays(
        artifact=rel_art,
        parent_48=parent_48,
        lstm_48=lstm_48,
        calibrated_48=cal_48,
        normalization_id="sealed_epoch_sidecar",
    )
    cal_npz = np.load(
        aegis_root / "models_local/phase19_baseline_epoch/calibration/"
        "equal_weight_baseline.npz"
    )
    _sym_lo, _sym_hi = apply_symmetric_interval(cal_48, cal_npz["floor"])

    # Persist private reference arrays via safe_open_private_output
    npz_path = dest / "frozen_references_32_origins.npz"
    with safe_open_private_output(npz_path, mode="wb") as f:
        np.savez(
            f,
            **short_arrays,
            method_c_valid_mask=mc_ref["valid_mask"],
            method_c_half_width=mc_ref["half_width"],
            method_c_low=mc_ref["low"],
            method_c_point=mc_ref["point"],
            method_c_high=mc_ref["high"],
        )

    summary = {
        "provenance": NEWLY_GENERATED_PROVENANCE,
        "freeze_receipt_sha256": TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
        "n_origins": int(n_origins),
        "short_horizon": short_summary,
        "method_c": {
            "provenance": mc_ref["provenance"],
            "normalization_id": mc_ref["normalization_id"],
            "valid_cells": mc_ref["valid_cells"],
            "ordered_bounds": mc_ref["ordered_bounds"],
        },
    }
    meta_path = dest / "reference_metadata.json"
    with safe_open_private_output(meta_path, mode="w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    return summary
