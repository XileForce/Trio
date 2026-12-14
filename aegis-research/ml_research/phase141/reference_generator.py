"""Independent Python reference generation for short-horizon and Method C.

Produces newly generated frozen Python references labeled
``NEWLY_GENERATED_FROZEN_PYTHON_REFERENCE`` (distinct from historical saved
references). Private runs require ``verify_research_freeze`` before execution
and route outputs strictly through ``assert_private_output_path`` and
``safe_open_private_output`` into a separate verification directory without
silently overwriting existing accepted reference sets.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import uuid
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
from ml_research.privacy import assert_private_output_path

NEWLY_GENERATED_PROVENANCE = "NEWLY_GENERATED_FROZEN_PYTHON_REFERENCE"
REFERENCE_MANIFEST_SCHEMA = "aegis.phase142_reference_manifest.v1"


def compute_archive_bindings(npz_path: Path) -> dict[str, Any]:
    """Cryptographically bind an NPZ archive, its arrays, and validity masks."""
    archive_bytes = npz_path.read_bytes()
    archive_sha = hashlib.sha256(archive_bytes).hexdigest()
    entries: dict[str, dict[str, Any]] = {}
    mask_hasher = hashlib.sha256()
    with np.load(npz_path, allow_pickle=False) as data:
        for key in sorted(data.files):
            arr = np.asarray(data[key])
            entries[key] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "sha256": hashlib.sha256(arr.tobytes(order="C")).hexdigest(),
            }
            if key.endswith("_valid") or key == "method_c_valid_mask":
                mask_hasher.update(key.encode("utf-8"))
                mask_hasher.update(np.asarray(arr, dtype=bool).tobytes())
    return {
        "reference_archive_sha256": archive_sha,
        "archive_entries": entries,
        "validity_mask_sha256": mask_hasher.hexdigest(),
    }


def verify_reference_bundle(
    npz_path: Path,
    manifest_path: Path,
    *,
    expected_freeze_receipt: str = TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
) -> dict[str, Any]:
    """Fail-closed cryptographic verification of a reference NPZ + manifest."""
    if not npz_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Missing reference archive or manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != REFERENCE_MANIFEST_SCHEMA:
        raise ValueError(
            f"Invalid manifest schema: {manifest.get('schema_version')}"
        )
    if manifest.get("provenance") != NEWLY_GENERATED_PROVENANCE:
        raise ValueError(
            f"Unexpected reference provenance: {manifest.get('provenance')}"
        )
    if manifest.get("freeze_receipt_sha256") != expected_freeze_receipt:
        raise ValueError("Frozen receipt mismatch in reference manifest")

    actual = compute_archive_bindings(npz_path)
    if (
        manifest.get("reference_archive_sha256")
        != actual["reference_archive_sha256"]
    ):
        raise ValueError("Reference archive SHA-256 mismatch")
    if manifest.get("archive_entries") != actual["archive_entries"]:
        raise ValueError("Reference archive array entry mismatch")
    if manifest.get("validity_mask_sha256") != actual["validity_mask_sha256"]:
        raise ValueError("Reference validity mask SHA-256 mismatch")

    with np.load(npz_path, allow_pickle=False) as data:
        if "origin_ids" not in data.files:
            raise ValueError("Reference archive missing origin_ids")
        origins = np.asarray(data["origin_ids"], dtype=np.int64)
        origin_sha = hashlib.sha256(origins.tobytes()).hexdigest()
        if manifest.get("origin_binding_sha256") != origin_sha:
            raise ValueError("Reference origin_ids binding mismatch")
        if int(manifest.get("n_origins", -1)) != int(len(origins)):
            raise ValueError("Reference n_origins mismatch")

    return {
        "verified": True,
        "reference_archive_sha256": actual["reference_archive_sha256"],
        "n_origins": int(manifest["n_origins"]),
        "schema_version": REFERENCE_MANIFEST_SCHEMA,
    }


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
    archive_bindings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an origin-bound reference manifest with explicit provenance."""
    origin_bytes = np.asarray(origin_ids, dtype=np.int64).tobytes()
    origin_sha = hashlib.sha256(origin_bytes).hexdigest()
    component_identities = sorted(
        list(short_summary.keys()) + ["uncertainty_method_c"]
    )
    horizon_ordering = {
        k: [int(v["horizon_minutes"])]
        for k, v in short_summary.items()
        if "horizon_minutes" in v
    }
    horizon_ordering["uncertainty_method_c"] = list(
        method_c_summary.get("horizons", list(range(5, 245, 5)))
    )
    manifest: dict[str, Any] = {
        "schema_version": REFERENCE_MANIFEST_SCHEMA,
        "provenance": NEWLY_GENERATED_PROVENANCE,
        "freeze_receipt_sha256": freeze_receipt_sha256,
        "sample_id": sample_id,
        "n_origins": int(len(origin_ids)),
        "origin_binding_sha256": origin_sha,
        "component_identities": component_identities,
        "horizon_ordering": horizon_ordering,
        "short_horizon": short_summary,
        "method_c": method_c_summary,
    }
    if archive_bindings is not None:
        manifest.update(archive_bindings)
    return manifest


def publish_reference_bundle_transactionally(
    dest: Path,
    *,
    arrays: dict[str, np.ndarray],
    sample_id: str,
    origin_ids: np.ndarray,
    freeze_receipt_sha256: str,
    short_summary: dict[str, Any],
    method_c_summary: dict[str, Any],
    allow_overwrite: bool = False,
    simulate_failure_before_publish: bool = False,
) -> dict[str, Any]:
    """Stage, cryptographically verify, and atomically publish references."""
    validated_dest = assert_private_output_path(dest)
    npz_target = assert_private_output_path(
        validated_dest / "frozen_references_32_origins.npz"
    )
    meta_target = assert_private_output_path(
        validated_dest / "reference_metadata.json"
    )
    if not allow_overwrite and (npz_target.exists() or meta_target.exists()):
        raise FileExistsError(
            f"Refusing silent overwrite of existing reference set in "
            f"{validated_dest}"
        )

    validated_dest.parent.mkdir(parents=True, exist_ok=True)
    lock_path = validated_dest.parent / f".{validated_dest.name}.lock"
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        if not allow_overwrite and (
            npz_target.exists() or meta_target.exists()
        ):
            raise FileExistsError(
                f"Refusing silent overwrite of existing reference set in "
                f"{validated_dest}"
            )
        with tempfile.TemporaryDirectory(
            dir=validated_dest.parent,
            prefix=f".{validated_dest.name}.stage.",
        ) as tmp:
            stage_dir = Path(tmp)
            stage_npz = stage_dir / "frozen_references_32_origins.npz"
            stage_meta = stage_dir / "reference_metadata.json"
            with open(stage_npz, "xb") as f:
                np.savez(f, origin_ids=origin_ids, **arrays)
            bindings = compute_archive_bindings(stage_npz)
            summary = build_reference_manifest(
                sample_id=sample_id,
                origin_ids=origin_ids,
                freeze_receipt_sha256=freeze_receipt_sha256,
                short_summary=short_summary,
                method_c_summary=method_c_summary,
                archive_bindings=bindings,
            )
            with open(stage_meta, "x", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, sort_keys=True)
            verify_reference_bundle(
                stage_npz,
                stage_meta,
                expected_freeze_receipt=freeze_receipt_sha256,
            )
            if simulate_failure_before_publish:
                raise RuntimeError(
                    "Simulated reference publication interruption"
                )
            backup_dir: Path | None = None
            if validated_dest.exists():
                backup_dir = (
                    validated_dest.parent
                    / f".{validated_dest.name}.bak.{uuid.uuid4().hex[:8]}"
                )
                validated_dest.rename(backup_dir)
            try:
                stage_dir.rename(validated_dest)
            except Exception:
                if (
                    backup_dir is not None
                    and backup_dir.exists()
                    and not validated_dest.exists()
                ):
                    backup_dir.rename(validated_dest)
                raise
            if backup_dir is not None and backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
        return summary
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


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

    return publish_reference_bundle_transactionally(
        dest,
        arrays={
            **short_arrays,
            "method_c_valid_mask": mc_ref["valid_mask"],
            "method_c_half_width": mc_ref["half_width"],
            "method_c_low": mc_ref["low"],
            "method_c_point": mc_ref["point"],
            "method_c_high": mc_ref["high"],
        },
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
        allow_overwrite=allow_overwrite,
    )


CROSS_LANGUAGE_REFERENCE_SCHEMA = "aegis.phase143_reference_bundle.v1"


def compute_cross_language_origin_binding(origin_ids: list[str]) -> str:
    """Canonical newline-joined UTF-8 SHA-256 shared with Swift."""
    payload = "\n".join(str(o) for o in origin_ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_cross_language_validity_mask_sha256(
    components: dict[str, dict[str, Any]],
) -> str:
    """Canonical bitstring SHA-256 over sorted component validity masks."""
    hasher = hashlib.sha256()
    for cid in sorted(components.keys()):
        mask = components[cid]["valid_mask"]
        bits = "".join("1" if bool(v) else "0" for row in mask for v in row)
        hasher.update(f"{cid}:{bits}\n".encode("utf-8"))
    return hasher.hexdigest()


def export_cross_language_reference_bundle(
    dest_dir: Path,
    *,
    sample_id: str,
    origin_ids: list[str],
    freeze_receipt_sha256: str,
    provenance: str,
    components: dict[str, dict[str, Any]],
    feature_contracts: dict[str, list[str]],
    allow_overwrite: bool = True,
    simulate_failure_before_publish: bool = False,
) -> tuple[Path, Path]:
    """Transactionally export canonical snake_case JSON archive + manifest."""
    dest_dir = Path(dest_dir)
    archive_path = dest_dir / "reference_archive.json"
    manifest_path = dest_dir / "reference_manifest.json"
    if not allow_overwrite and (
        archive_path.exists() or manifest_path.exists()
    ):
        raise FileExistsError(
            f"Refusing silent overwrite of cross-language bundle in {dest_dir}"
        )

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = dest_dir.parent / f".{dest_dir.name}.xlang.lock"
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        if not allow_overwrite and (
            archive_path.exists() or manifest_path.exists()
        ):
            raise FileExistsError(
                f"Refusing silent overwrite of cross-language bundle in "
                f"{dest_dir}"
            )

        archive_doc = {
            "schema_version": CROSS_LANGUAGE_REFERENCE_SCHEMA,
            "origin_ids": [str(o) for o in origin_ids],
            "components": {
                cid: {
                    "horizons": [int(h) for h in spec["horizons"]],
                    "output_channels": list(
                        spec.get("output_channels", ["point"])
                    ),
                    "shape": [int(d) for d in spec["shape"]],
                    "dtype": str(spec.get("dtype", "float64")),
                    "values": [
                        [float(x) for x in row] for row in spec["values"]
                    ],
                    "valid_mask": [
                        [bool(m) for m in row] for row in spec["valid_mask"]
                    ],
                }
                for cid, spec in sorted(components.items())
            },
        }
        archive_bytes = json.dumps(
            archive_doc, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        archive_sha = hashlib.sha256(archive_bytes).hexdigest()

        manifest_doc = {
            "schema_version": CROSS_LANGUAGE_REFERENCE_SCHEMA,
            "provenance": provenance,
            "freeze_receipt_sha256": freeze_receipt_sha256,
            "sample_id": sample_id,
            "n_origins": len(origin_ids),
            "origin_ids": [str(o) for o in origin_ids],
            "origin_binding_sha256": compute_cross_language_origin_binding(
                origin_ids
            ),
            "component_identities": sorted(components.keys()),
            "horizon_ordering": {
                cid: [int(h) for h in components[cid]["horizons"]]
                for cid in sorted(components.keys())
            },
            "output_channels": {
                cid: list(components[cid].get("output_channels", ["point"]))
                for cid in sorted(components.keys())
            },
            "feature_contracts": {
                cid: list(feature_contracts[cid])
                for cid in sorted(feature_contracts.keys())
            },
            "reference_archive_sha256": archive_sha,
            "validity_mask_sha256": (
                compute_cross_language_validity_mask_sha256(components)
            ),
        }
        manifest_bytes = json.dumps(
            manifest_doc, sort_keys=True, indent=2, allow_nan=False
        ).encode("utf-8")

        with tempfile.TemporaryDirectory(
            dir=dest_dir.parent, prefix=f".{dest_dir.name}.stage."
        ) as tmp:
            stage = Path(tmp)
            st_arc = stage / "reference_archive.json"
            st_man = stage / "reference_manifest.json"
            st_arc.write_bytes(archive_bytes)
            st_man.write_bytes(manifest_bytes)
            if hashlib.sha256(st_arc.read_bytes()).hexdigest() != archive_sha:
                raise ValueError("Staged archive digest verification failed")
            if simulate_failure_before_publish:
                raise RuntimeError("Simulated cross-language publish interrupt")
            dest_dir.mkdir(parents=True, exist_ok=True)
            st_arc.replace(archive_path)
            st_man.replace(manifest_path)
        return archive_path, manifest_path
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def export_complete_cross_language_references(
    aegis_root: Path,
    *,
    out_dir: Path | None = None,
    n_origins: int = 32,
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Export all 11 frozen portfolio components in cross-language schema."""
    import torch

    from ml_research.phase17.neural_data import (
        apply_channel_stats,
        observation_mask,
        pack_typed,
    )
    from ml_research.phase17.typed_channels import (
        ModelSpec,
        build_model,
        roles_for,
    )
    from ml_research.phase18.artifacts import load_checkpoint

    freeze_res = verify_research_freeze(aegis_root)
    if (
        not freeze_res.get("verified")
        or not freeze_res.get("epoch_tree_verified")
        or freeze_res.get("freeze_receipt_sha256")
        != TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
    ):
        raise ValueError("TRUSTED_FREEZE_RECEIPT_VERIFICATION_FAILED")

    dest = assert_private_output_path(
        out_dir or (aegis_root / "data_local" / "phase146_references")
    )
    if not allow_overwrite and (
        (dest / "reference_archive.json").exists()
        or (dest / "reference_manifest.json").exists()
    ):
        raise FileExistsError(
            f"Refusing silent overwrite of existing reference set in {dest}"
        )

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
    broad_48 = np.asarray(comp_b["ensemble"], dtype=np.float64)
    recent_48 = np.asarray(comp_r["ensemble"], dtype=np.float64)
    parent_48 = predict_blend(broad_48, recent_48, w_blend)

    sidecar = json.loads(
        (ep / "lstm/model.sidecar.json").read_text(encoding="utf-8")
    )
    spec = ModelSpec.from_dict(sidecar["spec"])
    net = build_model(spec)
    load_checkpoint(ep / "lstm/model.pt", net)
    roles = roles_for(tuple(sidecar["names"]))
    obs = observation_mask(win_288, roles)
    scaled = apply_channel_stats(
        win_288, obs, roles, list(sidecar["channel_stats"])
    )
    packed = pack_typed(scaled, obs)
    net.eval()
    with torch.no_grad():
        raw_lstm = (
            net(torch.from_numpy(np.ascontiguousarray(packed)))
            .float()
            .cpu()
            .numpy()
        )
    lstm_3ch = raw_lstm.astype(np.float64) * float(
        sidecar["target_scale"]
    ) + float(sidecar["target_center"])
    lstm_48 = lstm_3ch[:, :, 1]

    raw_48 = blend_equal(parent_48, lstm_48)
    cal_npz = np.load(ep / "calibration/equal_weight_baseline.npz")
    cal_pt = apply_residual_offsets(raw_48, cal_npz["offsets"])
    cal_lo, cal_hi = apply_symmetric_interval(cal_pt, cal_npz["floor"])

    rel_art = DisagreementReliabilityArtifact.load(
        aegis_root / "data_local/models/reliability_method_c_v2"
    )
    mc_ref = compute_method_c_reference_arrays(
        artifact=rel_art,
        parent_48=parent_48,
        lstm_48=lstm_48,
        calibrated_48=cal_pt,
        normalization_id="sealed_epoch_sidecar",
    )

    horizons_48 = [5 * (i + 1) for i in range(48)]
    origin_strs = [str(int(o)) for o in origins]
    components: dict[str, dict[str, Any]] = {}
    feature_contracts: dict[str, list[str]] = {}

    def _mask_entry(
        cid: str,
        horizons: list[int],
        channels: list[str],
        shape: list[int],
        arr: np.ndarray,
        valid: np.ndarray,
        feats: list[str],
    ) -> None:
        components[cid] = {
            "horizons": horizons,
            "output_channels": channels,
            "shape": shape,
            "dtype": "float64",
            "values": np.where(valid, arr, 0.0).tolist(),
            "valid_mask": valid.tolist(),
        }
        feature_contracts[cid] = feats

    for label, bdir, h_min in (
        ("phase1_3", aegis_root / "models_local/frozen_phase1_3", 30),
        ("phase1_3", aegis_root / "models_local/frozen_phase1_3", 60),
        ("phase1_5", aegis_root / "data_local/freeze/phase15_epoch", 30),
        ("phase1_5", aegis_root / "data_local/freeze/phase15_epoch", 60),
    ):
        h = f"{h_min}m"
        bun = load_frozen_bundle(
            bdir / f"C1_NEAR_RT_{h}_LightGBM.bundle.json",
            bdir / f"C1_NEAR_RT_{h}_LightGBM.manifest_v2.json",
            cfg,
        )
        x_in = x_nat[:, [nat_map[c] for c in bun.feature_names]]
        chk = validate_short_horizon_repeat_and_quantiles(
            bun.predict,
            x_in,
            expected_origins=len(origins),
            label=f"{label}_{h}",
        )
        vals_3 = np.stack([chk["point"], chk["low"], chk["high"]], axis=1)
        m_3 = np.stack([chk["valid"]] * 3, axis=1)
        _mask_entry(
            f"{label}_{h}",
            [h_min],
            ["point", "low", "high"],
            [len(origins), 3],
            vals_3,
            m_3,
            list(bun.feature_names),
        )

    ext_feats = list(gb["feature_names"])
    for cid, arr in (
        ("broad_lightgbm", broad_48),
        ("recent_lightgbm", recent_48),
        ("parent_lightgbm", parent_48),
        ("extended_ensemble", raw_48),
    ):
        feats = (
            ext_feats
            if "lightgbm" in cid and cid != "parent_lightgbm"
            else ["h"]
        )
        _mask_entry(
            cid,
            horizons_48,
            ["point"],
            [len(origins), 48],
            arr,
            np.isfinite(arr),
            feats,
        )

    lstm_m = np.isfinite(lstm_3ch).reshape(len(origins), 144)
    _mask_entry(
        "contextual_lstm",
        horizons_48,
        ["q05", "q50", "q95"],
        [len(origins), 48, 3],
        lstm_3ch.reshape(len(origins), 144),
        lstm_m,
        list(sidecar["names"]),
    )

    cal_3ch = np.stack([cal_pt, cal_lo, cal_hi], axis=2).reshape(
        len(origins), 144
    )
    cal_m = np.isfinite(cal_3ch)
    _mask_entry(
        "calibrated_forecast",
        horizons_48,
        ["point", "low", "high"],
        [len(origins), 48, 3],
        cal_3ch,
        cal_m,
        ["h"],
    )

    mc_3ch = np.stack(
        [mc_ref["half_width"], mc_ref["low"], mc_ref["high"]], axis=2
    ).reshape(len(origins), 144)
    mc_m = np.stack([mc_ref["valid_mask"]] * 3, axis=2).reshape(
        len(origins), 144
    )
    _mask_entry(
        "method_c_uncertainty",
        horizons_48,
        ["half_width", "low", "high"],
        [len(origins), 48, 3],
        mc_3ch,
        mc_m,
        ["h"],
    )

    _, man_path = export_cross_language_reference_bundle(
        dest,
        sample_id="phase114_real_eval_bounded_32_origins",
        origin_ids=origin_strs,
        freeze_receipt_sha256=TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
        provenance=NEWLY_GENERATED_PROVENANCE,
        components=components,
        feature_contracts=feature_contracts,
    )
    return json.loads(man_path.read_text(encoding="utf-8"))
