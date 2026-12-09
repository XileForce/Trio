"""Streaming incremental Apple Health ingestion and reconciliation.

Preserves existing processed snapshots, streams new exports once, classifies
new/unchanged/modified/missing/duplicate records per stream, computes causal
affected-window invalidation separately for inputs and outcome labels, and
supports atomic publication and interrupted-run recovery.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ml_research.config import Phase1Config
from ml_research.ingest import _schema_hash, ingest_export

INCREMENTAL_VERSION = "phase112_incremental_ingest_v1"

# Causal lookback windows (seconds) per feature family
FAMILY_LOOKBACK_SEC: dict[str, int] = {
    "cgm_history": 24 * 3600,
    "context_288": 24 * 3600,
    "insulin_history": 8 * 3600,
    "meals_history": 6 * 3600,
    "wearables_history": 48 * 3600,
    "workouts_history": 7 * 86400,
    "circadian_time": 0,
}
OUTCOME_HORIZON_SEC = 4 * 3600

_TABLE_KEYS: dict[str, tuple[str, ...]] = {
    "cgm_raw": ("event_utc", "source_name"),
    "cgm": ("event_utc", "source_name"),
    "insulin": ("start_utc", "end_utc", "delivery_reason", "source_name"),
    "meals": ("event_utc", "nutrient_type", "source_name"),
    "wearables": ("start_utc", "end_utc", "record_type", "source_name"),
    "workouts": ("start_utc", "end_utc", "activity_type", "source_name"),
}

_TABLE_TIME_COL: dict[str, str] = {
    "cgm_raw": "event_utc",
    "cgm": "event_utc",
    "insulin": "start_utc",
    "meals": "event_utc",
    "wearables": "start_utc",
    "workouts": "start_utc",
}

_TABLE_VALUE_COLS: dict[str, tuple[str, ...]] = {
    "cgm_raw": (
        "glucose_mgdl",
        "available_utc",
        "hk_creation_utc",
        "utc_offset_min",
    ),
    "cgm": (
        "glucose_mgdl",
        "available_utc",
        "hk_creation_utc",
        "utc_offset_min",
    ),
    "insulin": ("units", "available_utc", "hk_creation_utc"),
    "meals": ("amount", "available_utc", "hk_creation_utc"),
    "wearables": ("value", "available_utc", "hk_creation_utc"),
    "workouts": ("duration_sec", "total_energy_kcal", "available_utc"),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class SourceSnapshot:
    snapshot_id: str
    xml_path: str
    xml_sha256: str
    xml_bytes: int
    schema_hash: str
    respect_hk_creation_on_cgm: bool
    created_utc: int
    table_hashes: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": INCREMENTAL_VERSION,
            "snapshot_id": self.snapshot_id,
            "xml_path": self.xml_path,
            "xml_sha256": self.xml_sha256,
            "xml_bytes": self.xml_bytes,
            "schema_hash": self.schema_hash,
            "respect_hk_creation_on_cgm": self.respect_hk_creation_on_cgm,
            "created_utc": self.created_utc,
            "table_hashes": self.table_hashes,
        }


def build_snapshot_manifest(
    xml_path: Path,
    processed_dir: Path,
    *,
    snapshot_id: str,
    respect_hk_creation_on_cgm: bool = False,
) -> SourceSnapshot:
    xml_p = Path(xml_path).resolve()
    proc_p = Path(processed_dir).resolve()
    xml_sha = sha256_file(xml_p)
    xml_bytes = int(xml_p.stat().st_size)
    table_hashes: dict[str, str] = {}
    for p in sorted(proc_p.glob("*.parquet")):
        table_hashes[p.name] = sha256_file(p)
    return SourceSnapshot(
        snapshot_id=snapshot_id,
        xml_path=str(xml_p),
        xml_sha256=xml_sha,
        xml_bytes=xml_bytes,
        schema_hash=_schema_hash(),
        respect_hk_creation_on_cgm=bool(respect_hk_creation_on_cgm),
        created_utc=int(time.time()),
        table_hashes=table_hashes,
    )


def _reconcile_table(
    name: str, prev_path: Path | None, curr_path: Path
) -> dict[str, Any]:
    keys = list(_TABLE_KEYS[name])
    val_cols = [c for c in _TABLE_VALUE_COLS[name] if c]
    t_col = _TABLE_TIME_COL[name]

    curr_df = pl.read_parquet(curr_path)
    curr_total = int(curr_df.height)
    if prev_path is None or not prev_path.is_file():
        min_t = int(curr_df[t_col].min()) if curr_total else None
        max_t = int(curr_df[t_col].max()) if curr_total else None
        return {
            "table": name,
            "previous_rows": 0,
            "updated_rows": curr_total,
            "new_rows": curr_total,
            "unchanged_rows": 0,
            "modified_rows": 0,
            "missing_from_new_export": 0,
            "duplicate_keys_in_new": 0,
            "affected_min_utc": min_t,
            "affected_max_utc": max_t,
            "affected_times_utc": [min_t, max_t] if min_t is not None else [],
        }

    prev_df = pl.read_parquet(prev_path)
    prev_total = int(prev_df.height)

    # Deduplicate by composite key deterministically for comparison while
    # counting intra-export duplicates.
    curr_dups = int(curr_df.height - curr_df.unique(subset=keys).height)
    # Detect conflicting same-key rows (same composite key, differing values)
    conflict_count = 0
    if curr_dups > 0:
        non_key = [c for c in curr_df.columns if c not in keys]
        if non_key:
            n_distinct_full = int(curr_df.unique().height)
            n_distinct_keys = int(curr_df.unique(subset=keys).height)
            conflict_count = max(0, n_distinct_full - n_distinct_keys)
    curr_u = curr_df.unique(subset=keys, keep="first")
    prev_u = prev_df.unique(subset=keys, keep="first")

    all_non_key = [
        c for c in curr_u.columns if c not in keys and c in prev_u.columns
    ]
    avail_vals = (
        all_non_key
        if all_non_key
        else [
            c for c in val_cols if c in curr_u.columns and c in prev_u.columns
        ]
    )
    curr_flagged = curr_u.with_columns(pl.lit(True).alias("_in_curr"))
    prev_flagged = prev_u.select(keys + avail_vals).with_columns(
        pl.lit(True).alias("_in_prev")
    )
    merged = curr_flagged.join(
        prev_flagged, on=keys, how="full", suffix="_prev", coalesce=True
    )
    is_new = merged["_in_curr"].fill_null(False) & ~merged[
        "_in_prev"
    ].fill_null(False)
    is_missing = ~merged["_in_curr"].fill_null(False) & merged[
        "_in_prev"
    ].fill_null(False)
    both = merged["_in_curr"].fill_null(False) & merged["_in_prev"].fill_null(
        False
    )

    diff_expr = pl.lit(False)
    for col in avail_vals:
        c_new = merged[col]
        c_old = merged[f"{col}_prev"]
        if c_new.dtype in (pl.Float32, pl.Float64):
            neq = (c_new.is_null() != c_old.is_null()) | (
                (~c_new.is_null() & ~c_old.is_null())
                & (
                    (c_new.is_nan() != c_old.is_nan())
                    | (~c_new.is_nan() & ((c_new - c_old).abs() > 1e-6))
                )
            )
        else:
            neq = (c_new.is_null() != c_old.is_null()) | (
                (~c_new.is_null() & ~c_old.is_null()) & (c_new != c_old)
            )
        diff_expr = diff_expr | neq.fill_null(False)

    is_modified = both & diff_expr
    is_unchanged = both & ~diff_expr

    n_new = int(merged.filter(is_new).height)
    n_mod = int(merged.filter(is_modified).height)
    n_unch = int(merged.filter(is_unchanged).height)
    n_miss = int(merged.filter(is_missing).height)

    affected_df = merged.filter(is_new | is_modified | is_missing)
    if affected_df.height > 0 and t_col in affected_df.columns:
        aff_min = int(affected_df[t_col].min())
        aff_max = int(affected_df[t_col].max())
    else:
        aff_min = None
        aff_max = None

    return {
        "table": name,
        "previous_rows": prev_total,
        "updated_rows": curr_total,
        "new_rows": n_new,
        "unchanged_rows": n_unch,
        "modified_rows": n_mod,
        "missing_from_new_export": n_miss,
        "duplicate_keys_in_new": curr_dups,
        "conflicting_key_collisions": conflict_count,
        "affected_min_utc": aff_min,
        "affected_max_utc": aff_max,
    }


def compute_affected_windows(
    reconciliation: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute causal input-feature and outcome-label invalidation ranges."""
    stream_to_family = {
        "cgm": ("cgm_history", "context_288"),
        "insulin": ("insulin_history",),
        "meals": ("meals_history",),
        "wearables": ("wearables_history",),
        "workouts": ("workouts_history",),
    }
    input_ranges: dict[str, dict[str, int] | None] = {}
    for stream, families in stream_to_family.items():
        info = reconciliation.get(stream, {})
        lo = info.get("affected_min_utc")
        hi = info.get("affected_max_utc")
        for fam in families:
            if lo is None or hi is None:
                input_ranges[fam] = None
            else:
                lookback = FAMILY_LOOKBACK_SEC[fam]
                input_ranges[fam] = {
                    "min_origin_utc": int(lo),
                    "max_origin_utc": int(hi) + lookback,
                }

    cgm_info = reconciliation.get("cgm", {})
    cgm_lo = cgm_info.get("affected_min_utc")
    cgm_hi = cgm_info.get("affected_max_utc")
    if cgm_lo is None or cgm_hi is None:
        outcome_range = None
    else:
        outcome_range = {
            "min_origin_utc": int(cgm_lo) - OUTCOME_HORIZON_SEC,
            "max_origin_utc": int(cgm_hi),
        }

    return {
        "input_feature_invalidation": input_ranges,
        "outcome_label_invalidation": outcome_range,
    }


def incremental_ingest_export(
    xml_path: str | Path,
    output_dir: str | Path,
    *,
    previous_processed_dir: str | Path | None = None,
    previous_xml_path: str | Path | None = None,
    config: Phase1Config | None = None,
    manual_csv_path: str | Path | None = None,
    snapshot_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Stream-ingest an Apple Health export and reconcile against snapshot.

    Uses atomic staging + rename so interrupted runs stay isolated.
    """
    t0 = time.perf_counter()
    cfg = config or Phase1Config()
    in_path = Path(xml_path).resolve()
    out_dir = Path(output_dir).resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"Apple Health export not found: {in_path}")

    xml_sha = sha256_file(in_path)
    prev_dir = (
        Path(previous_processed_dir).resolve()
        if previous_processed_dir is not None
        else None
    )
    prev_xml = (
        Path(previous_xml_path).resolve()
        if previous_xml_path is not None
        else None
    )
    prev_xml_sha = (
        sha256_file(prev_xml) if prev_xml and prev_xml.is_file() else None
    )

    if dry_run:
        return {
            "dry_run": True,
            "xml_path": str(in_path),
            "xml_sha256": xml_sha,
            "previous_xml_sha256": prev_xml_sha,
            "identical_source": prev_xml_sha == xml_sha
            if prev_xml_sha
            else False,
            "output_dir": str(out_dir),
        }

    # Fast-path: identical XML, parser config, manual context, and valid tables
    cfg_sig = {
        "respect_hk_creation_on_cgm": bool(cfg.respect_hk_creation_on_cgm),
        "cgm_source_priority": list(cfg.cgm_source_priority),
        "schema_hash": _schema_hash(),
    }
    m_csv = (
        Path(manual_csv_path)
        if manual_csv_path is not None
        else in_path.parent.parent / "manual_context.csv"
    )
    manual_sha = sha256_file(m_csv) if m_csv.is_file() else "none"
    snap_manifest_p = prev_dir / "snapshot_manifest.json" if prev_dir else None
    if (
        prev_dir is not None
        and prev_xml_sha is not None
        and prev_xml_sha == xml_sha
        and (prev_dir / "ingestion_manifest.json").is_file()
        and snap_manifest_p is not None
        and snap_manifest_p.is_file()
        and out_dir == prev_dir
    ):
        snap_old = json.loads(snap_manifest_p.read_text(encoding="utf-8"))
        tables_ok = all(
            (prev_dir / name).is_file()
            and sha256_file(prev_dir / name) == digest
            for name, digest in (snap_old.get("table_hashes") or {}).items()
        )
        if (
            tables_ok
            and snap_old.get("config_sig") == cfg_sig
            and snap_old.get("manual_sha256") == manual_sha
        ):
            existing = json.loads(
                (prev_dir / "ingestion_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            return {
                "reused_identical_snapshot": True,
                "xml_sha256": xml_sha,
                "manifest": existing,
                "elapsed_sec": round(time.perf_counter() - t0, 4),
            }

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = out_dir.parent / f".{out_dir.name}.staging.{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    try:
        ingest_export(
            in_path,
            staging,
            config=cfg,
            manual_csv_path=manual_csv_path,
        )
        reconciliation: dict[str, dict[str, Any]] = {}
        for tbl in (
            "cgm_raw",
            "cgm",
            "insulin",
            "meals",
            "wearables",
            "workouts",
        ):
            prev_p = prev_dir / f"{tbl}.parquet" if prev_dir else None
            curr_p = staging / f"{tbl}.parquet"
            reconciliation[tbl] = _reconcile_table(tbl, prev_p, curr_p)

        invalidation = compute_affected_windows(reconciliation)
        snap = build_snapshot_manifest(
            in_path,
            staging,
            snapshot_id=snapshot_id or f"snap_{xml_sha[:12]}",
            respect_hk_creation_on_cgm=cfg.respect_hk_creation_on_cgm,
        )
        snap_dict = snap.to_dict()
        snap_dict["config_sig"] = cfg_sig
        snap_dict["manual_sha256"] = manual_sha
        report = {
            "version": INCREMENTAL_VERSION,
            "xml_sha256": xml_sha,
            "previous_xml_sha256": prev_xml_sha,
            "snapshot": snap_dict,
            "reconciliation": reconciliation,
            "invalidation": invalidation,
            "elapsed_sec": round(time.perf_counter() - t0, 4),
        }
        (staging / "snapshot_manifest.json").write_text(
            json.dumps(snap_dict, indent=2), encoding="utf-8"
        )
        (staging / "reconciliation_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        if out_dir.exists():
            backup = out_dir.parent / f".{out_dir.name}.prev.{os.getpid()}"
            if backup.exists():
                shutil.rmtree(backup)
            os.replace(out_dir, backup)
            try:
                os.replace(staging, out_dir)
            except Exception:
                os.replace(backup, out_dir)
                raise
            shutil.rmtree(backup, ignore_errors=True)
        else:
            os.replace(staging, out_dir)
        return report
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise


def classify_affected_origins(
    origins_utc: np.ndarray,
    invalidation: dict[str, Any],
    *,
    has_cumulative_features: bool = False,
) -> dict[str, np.ndarray]:
    """Partition origins into input-affected vs reusable and outcome."""
    _np = np

    cuts = _np.asarray(origins_utc, dtype=_np.int64)
    n = int(cuts.size)
    if has_cumulative_features:
        input_affected = _np.ones(n, dtype=bool)
    else:
        input_affected = _np.zeros(n, dtype=bool)
        ranges = (
            invalidation.get("input_feature_invalidation") or {}
        ).values()
        for rng in ranges:
            if not isinstance(rng, dict):
                continue
            lo = int(rng["min_origin_utc"])
            hi = int(rng["max_origin_utc"])
            input_affected |= (cuts >= lo) & (cuts <= hi)

    outcome_affected = _np.zeros(n, dtype=bool)
    out_rng = invalidation.get("outcome_label_invalidation")
    if isinstance(out_rng, dict):
        lo = int(out_rng["min_origin_utc"])
        hi = int(out_rng["max_origin_utc"])
        outcome_affected |= (cuts >= lo) & (cuts <= hi)

    return {
        "input_affected_mask": input_affected,
        "input_reusable_mask": ~input_affected,
        "outcome_affected_mask": outcome_affected,
    }


def incremental_reuse_arrays(
    prev_origins: np.ndarray,
    prev_values: np.ndarray,
    curr_origins: np.ndarray,
    recompute_fn: Any,
    invalidation: dict[str, Any],
    *,
    has_cumulative_features: bool = False,
) -> tuple[np.ndarray, dict[str, int]]:
    """Reuse unaffected origin rows from prev_values; recompute affected."""
    _np = np

    prev_o = _np.asarray(prev_origins, dtype=_np.int64)
    curr_o = _np.asarray(curr_origins, dtype=_np.int64)
    prev_v = _np.asarray(prev_values)
    masks = classify_affected_origins(
        curr_o, invalidation, has_cumulative_features=has_cumulative_features
    )
    reusable_mask = masks["input_reusable_mask"]
    prev_map = {int(o): idx for idx, o in enumerate(prev_o)}

    recompute_mask = _np.ones(curr_o.size, dtype=bool)
    reused_idx: list[tuple[int, int]] = []
    for i, orig in enumerate(curr_o):
        if reusable_mask[i] and int(orig) in prev_map:
            recompute_mask[i] = False
            reused_idx.append((i, prev_map[int(orig)]))

    out_shape = (curr_o.size,) + prev_v.shape[1:]
    out = _np.empty(out_shape, dtype=prev_v.dtype)
    for dst_i, src_i in reused_idx:
        out[dst_i] = prev_v[src_i]

    recompute_positions = _np.flatnonzero(recompute_mask)
    if recompute_positions.size > 0:
        fresh = recompute_fn(curr_o[recompute_positions])
        out[recompute_positions] = fresh

    return out, {
        "total_origins": int(curr_o.size),
        "reused_origins": int(len(reused_idx)),
        "recomputed_origins": int(recompute_positions.size),
    }
