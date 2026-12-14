"""Independent Python reference generation for short-horizon and Method C.

Produces newly generated frozen Python references labeled
``NEWLY_GENERATED_FROZEN_PYTHON_REFERENCE`` (distinct from historical saved
references). Private runs require ``verify_research_freeze`` before execution
and route outputs strictly through ``assert_private_output_path`` and
``safe_open_private_output`` into a separate verification directory without
silently overwriting existing accepted reference sets.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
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
from ml_research.privacy import (
    assert_private_output_path,
    safe_open_private_output,
)

NEWLY_GENERATED_PROVENANCE = "NEWLY_GENERATED_FROZEN_PYTHON_REFERENCE"
REFERENCE_MANIFEST_SCHEMA = "aegis.phase141_reference_manifest.v1"


def validate_short_horizon_repeat_and_quantiles(
    predict_fn: Callable[
        [np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any],
    ],
    x_in: np.ndarray,
    *,
    expected_origins: int,
    label: str,
) -> dict[str, Any]:
    """Run two independent short-horizon passes and verify pt/lo/hi/abst."""
    if x_in.ndim != 2 or x_in.shape[0] == 0:
        raise ValueError(f"Empty or invalid short-horizon input for {label}")

    pt, lo, hi, abst, _ = predict_fn(x_in)
    pt2, lo2, hi2, abst2, _ = predict_fn(x_in)

    pt = np.asarray(pt, dtype=np.float64)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    abst = np.asarray(abst, dtype=bool)
    pt2 = np.asarray(pt2, dtype=np.float64)
    lo2 = np.asarray(lo2, dtype=np.float64)
    hi2 = np.asarray(hi2, dtype=np.float64)
    abst2 = np.asarray(abst2, dtype=bool)

    actual_origins = int(pt.shape[0])
    if actual_origins != expected_origins or actual_origins == 0:
        raise ValueError(
            f"Incomplete short-horizon sample for {label}: "
            f"{actual_origins} != {expected_origins}"
        )
    if not (
        lo.shape == pt.shape == hi.shape == abst.shape
        and pt2.shape == pt.shape
        and lo2.shape == pt.shape
        and hi2.shape == pt.shape
        and abst2.shape == pt.shape
    ):
        raise ValueError(
            f"Shape mismatch across short-horizon outputs: {label}"
        )

    if not np.array_equal(abst, abst2):
        raise ValueError(f"Non-deterministic abstention mask: {label}")

    valid = ~abst
    max_repeat_diff = 0.0
    if np.any(valid):
        for name, a, b in (
            ("point", pt[valid], pt2[valid]),
            ("low", lo[valid], lo2[valid]),
            ("high", hi[valid], hi2[valid]),
        ):
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                raise ValueError(
                    f"Nonfinite valid {name} values in {label}"
                )
            diff = float(np.max(np.abs(a - b)))
            if not np.isfinite(diff) or diff > 0.0:
                raise ValueError(
                    f"Non-deterministic {name} repeat in {label}: {diff}"
                )
            max_repeat_diff = max(max_repeat_diff, diff)
        if not (
            np.all(lo[valid] <= pt[valid])
            and np.all(pt[valid] <= hi[valid])
        ):
            raise ValueError(f"Unordered quantiles in {label}")

    return {
        "provenance": NEWLY_GENERATED_PROVENANCE,
        "n_origins": actual_origins,
        "n_valid": int(np.sum(valid)),
        "n_abstained": int(np.sum(abst)),
        "ordered_quantiles_ok": bool(np.any(valid)),
        "deterministic_repeat_max_abs_diff": max_repeat_diff,
        "point": pt,
        "low": lo,
        "high": hi,
        "valid": valid,
    }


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
    if (
        parent_48.ndim != 2
        or parent_48.shape[0] == 0
        or parent_48.shape[1] != 48
    ):
        raise ValueError(
            f"Expected (N>0, 48) arrays, got {parent_48.shape}"
        )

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


def build_reference_manifest(
    *,
    sample_id: str,
    origin_ids: np.ndarray,
    freeze_receipt_sha256: str,
    short_summary: dict[str, Any],
    method_c_summary: dict[str, Any],
) -> dict[str, Any]:
    """Build an origin-bound reference manifest with explicit provenance."""
    origin_bytes = np.asarray(origin_ids, dtype=np.int64).tobytes()
    origin_sha = hashlib.sha256(origin_bytes).hexdigest()
    return {
        "schema_version": REFERENCE_MANIFEST_SCHEMA,
        "provenance": NEWLY_GENERATED_PROVENANCE,
        "freeze_receipt_sha256": freeze_receipt_sha256,
        "sample_id": sample_id,
        "n_origins": int(len(origin_ids)),
        "origin_binding_sha256": origin_sha,
        "short_horizon": short_summary,
        "method_c": method_c_summary,
    }


def generate_frozen_private_references(
    aegis_root: Path,
    *,
    out_dir: Path | None = None,
    n_origins: int = 32,
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Verify trusted receipt and generate independent private references.

    Validates output destination before creating directories and refuses to
    overwrite existing accepted reference sets unless explicitly requested.
    """
    freeze_res = verify_research_freeze(aegis_root)
    if (
        not freeze_res.get("verified")
        or not freeze_res.get("epoch_tree_verified")
        or freeze_res.get("freeze_receipt_sha256")
        != TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
    ):
        raise ValueError("TRUSTED_FREEZE_RECEIPT_VERIFICATION_FAILED")

    raw_dest = out_dir or (aegis_root / "data_local" / "phase141_references")
    dest = assert_private_output_path(raw_dest)
    npz_path = assert_private_output_path(
        dest / "frozen_references_32_origins.npz"
    )
    meta_path = assert_private_output_path(dest / "reference_metadata.json")
    if not allow_overwrite and (npz_path.exists() or meta_path.exists()):
        raise FileExistsError(
            f"Refusing silent overwrite of existing reference set in {dest}"
        )
    dest.mkdir(parents=True, exist_ok=True)

    cfg = Phase1Config()
    ev_dir = aegis_root / "data_local/phase114_real_eval"
    origins = np.load(ev_dir / "artifacts/causal_prep.npz")["origins"][
        :n_origins
    ].astype(np.int64)
    if len(origins) != n_origins or len(origins) == 0:
        raise ValueError(
            f"Incomplete origin sample: {len(origins)} != {n_origins}"
        )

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

    short_summary: dict[str, Any] = {}
    short_arrays: dict[str, np.ndarray] = {}
    for label, bdir, horizon_min in (
        ("phase1_3", aegis_root / "models_local/frozen_phase1_3", 30),
        ("phase1_3", aegis_root / "models_local/frozen_phase1_3", 60),
        ("phase1_5", aegis_root / "data_local/freeze/phase15_epoch", 30),
        ("phase1_5", aegis_root / "data_local/freeze/phase15_epoch", 60),
    ):
        h = f"{horizon_min}m"
        bun = load_frozen_bundle(
            bdir / f"C1_NEAR_RT_{h}_LightGBM.bundle.json",
            bdir / f"C1_NEAR_RT_{h}_LightGBM.manifest_v2.json",
            cfg,
        )
        x_in = x_nat[:, [nat_map[c] for c in bun.feature_names]]
        checked = validate_short_horizon_repeat_and_quantiles(
            bun.predict,
            x_in,
            expected_origins=len(origins),
            label=f"{label}_{h}",
        )
        key = f"{label}_{h}"
        short_arrays[f"{key}_point"] = checked.pop("point")
        short_arrays[f"{key}_low"] = checked.pop("low")
        short_arrays[f"{key}_high"] = checked.pop("high")
        short_arrays[f"{key}_valid"] = checked.pop("valid")
        checked["component_role"] = f"short_horizon_{label}_{h}"
        checked["horizon_minutes"] = horizon_min
        checked["feature_count"] = len(bun.feature_names)
        checked["feature_schema_sha256"] = hashlib.sha256(
            json.dumps(list(bun.feature_names)).encode("utf-8")
        ).hexdigest()
        short_summary[key] = checked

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
    _sym_lo, _sym_hi = apply_symmetric_interval(cal_48, cal_npz["floor"])

    open_mode = "wb" if allow_overwrite else "xb"
    text_mode = "w" if allow_overwrite else "x"
    with safe_open_private_output(npz_path, mode=open_mode) as f:
        np.savez(
            f,
            origin_ids=origins,
            **short_arrays,
            method_c_valid_mask=mc_ref["valid_mask"],
            method_c_half_width=mc_ref["half_width"],
            method_c_low=mc_ref["low"],
            method_c_point=mc_ref["point"],
            method_c_high=mc_ref["high"],
        )

    summary = build_reference_manifest(
        sample_id="phase114_real_eval_bounded_32_origins",
        origin_ids=origins,
        freeze_receipt_sha256=TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
        short_summary=short_summary,
        method_c_summary={
            "provenance": mc_ref["provenance"],
            "component_role": "uncertainty_method_c",
            "horizons": list(range(5, 245, 5)),
            "normalization_id": mc_ref["normalization_id"],
            "valid_cells": mc_ref["valid_cells"],
            "ordered_bounds": mc_ref["ordered_bounds"],
        },
    )
    with safe_open_private_output(meta_path, mode=text_mode) as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    return summary
