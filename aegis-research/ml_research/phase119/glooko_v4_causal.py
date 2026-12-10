"""Phase 1.19 Wave 3: Fail-closed Glooko v4 cache & causal coverage semantics.

Fixes Phase 1.18 gaps:
1. Fail-closed ``verify_glooko_cache_integrity_v4``: requires non-empty
   ``table_parquet_sha256`` for all canonical tables; missing/empty raises.
2. Regenerates verified cache directly from immutable ``glooko_export``
   source rather than trusting an unverified cache.
3. Removes ALL bolus/insulin-presence dependence and Apple Health min..max
   extrapolation from ``_build_causal_coverage_intervals_v4``. Coverage is
   derived strictly from aligned CGM segments minus the documented
   March 8 - June 5, 2025 insulin-data gap.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from ml_research.phase116.glooko_ingest import (
    parse_glooko_source,
    reconcile_bolus_cross_source,
)
from ml_research.phase117.glooko_training_ready import (
    BOLUS_FEATURE_NAMES,
    audit_glooko_segments,
    verify_glooko_cache_integrity,
)
from ml_research.phase118.glooko_v3_causal import (
    _sha256_file,
    convert_naive_ts_with_segment_tz,
)

ENRICHED_V4_VERSION = "apple_health_glooko_v4"
V4_IMPL_VERSION = "phase119.glooko_v4_causal.v1"
CANONICAL_GLOOKO_TABLES: tuple[str, ...] = (
    "cgm",
    "bolus",
    "basal_scheduled",
    "basal_suspend",
    "daily_totals",
)
# Documented 90-day Glooko insulin-data gap: March 8 - June 5, 2025 inclusive
KNOWN_GAP_START_LOCAL = datetime(2025, 3, 8, 0, 0)
KNOWN_GAP_END_EXCL_LOCAL = datetime(2025, 6, 6, 0, 0)


def verify_glooko_cache_integrity_v4(cache_dir: Path) -> dict[str, Any]:
    """Fail-closed verification of Glooko canonical cache & SHA-256 hashes."""
    cdir = Path(cache_dir).resolve()
    base = verify_glooko_cache_integrity(cdir)
    man = base["manifest"]
    tables = base["tables"]

    if not man.get("archive_sha256") or not man.get("parser_version"):
        raise ValueError(
            "Glooko manifest missing archive_sha256 or parser_version."
        )

    recorded_hashes = man.get("table_parquet_sha256")
    if not isinstance(recorded_hashes, dict) or not recorded_hashes:
        raise ValueError(
            "Glooko manifest missing non-empty table_parquet_sha256 "
            "(fail-closed)."
        )

    actual_hashes: dict[str, str] = {}
    for tname in CANONICAL_GLOOKO_TABLES:
        pq_p = cdir / f"{tname}.parquet"
        if not pq_p.is_file():
            raise ValueError(f"Missing canonical Glooko parquet: {pq_p}")
        actual_hashes[tname] = _sha256_file(pq_p)

    if actual_hashes != recorded_hashes:
        raise ValueError(
            "Glooko cache table content checksum mismatch "
            "(tampering or corruption detected)."
        )

    req_cols = {
        "cgm": {"naive_ts", "glucose_mgdl"},
        "bolus": {"naive_ts", "insulin_delivered_u"},
    }
    for tname, cols in req_cols.items():
        if not tables[tname].is_empty() and not cols.issubset(
            set(tables[tname].columns)
        ):
            raise ValueError(f"Schema mismatch in Glooko table {tname}.")

    return {"manifest": man, "tables": tables, "table_hashes": actual_hashes}


def regenerate_verified_glooko_cache_v4(
    glooko_source: Path, cache_dir: Path
) -> dict[str, Any]:
    """Parse immutable Glooko source into a fresh dir & stamp SHA-256."""
    cdir = Path(cache_dir).resolve()
    staging_root = cdir / "_fresh_parse"
    if staging_root.exists():
        shutil.rmtree(staging_root)
    staging_root.mkdir(parents=True, exist_ok=True)
    try:
        parsed = parse_glooko_source(glooko_source, cache_dir=staging_root)
        parsed_dir = Path(parsed["cache_dir"]).resolve()
        man_p = parsed_dir / "glooko_source_manifest.json"
        man = json.loads(man_p.read_text(encoding="utf-8"))
        if not man.get("archive_sha256"):
            raise ValueError("Parsed Glooko manifest missing archive_sha256")
        hashes = {
            tname: _sha256_file(parsed_dir / f"{tname}.parquet")
            for tname in CANONICAL_GLOOKO_TABLES
        }
        man["table_parquet_sha256"] = hashes
        man["schema_version"] = "glooko_canonical_v4_verified"
        tmp_m = parsed_dir / "glooko_source_manifest.json.tmp"
        tmp_m.write_text(
            json.dumps(man, indent=2, sort_keys=True), encoding="utf-8"
        )
        os.replace(tmp_m, man_p)
        verify_glooko_cache_integrity_v4(parsed_dir)
        final_dir = cdir / parsed_dir.name
        if final_dir.exists():
            shutil.rmtree(final_dir)
        os.replace(parsed_dir, final_dir)
        return verify_glooko_cache_integrity_v4(final_dir)
    finally:
        if staging_root.exists():
            shutil.rmtree(staging_root, ignore_errors=True)


def _subtract_interval(
    intervals: list[tuple[int, int]], cut_s: int, cut_e: int
) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in intervals:
        if cut_e <= s or cut_s >= e:
            out.append((s, e))
        else:
            if s < cut_s:
                out.append((s, cut_s))
            if cut_e < e:
                out.append((cut_e, e))
    return out


def _build_causal_coverage_intervals_v4(
    seg_audit: dict[str, Any],
) -> tuple[list[tuple[int, int]], dict[str, str], list[tuple[int, int]]]:
    """Build causal coverage strictly from aligned CGM segments minus gap.

    - Zero dependence on bolus/insulin presence (cannot leak future boluses).
    - Zero min..max Apple Health extrapolation across sparse records.
    - Excludes the documented March 8 - June 5, 2025 90-day insulin gap.
    """
    seg_tz_map: dict[str, str] = {}
    raw_intervals: list[tuple[int, int]] = []
    gap_cuts: list[tuple[int, int]] = []
    epoch0 = datetime(2022, 1, 1)

    for seg in seg_audit.get("segments", []):
        if seg.get("status") != "ALIGNED_ELIGIBLE" or not seg.get("best_tz"):
            continue
        blk_id = str(seg["segment"])
        tz_name = str(seg["best_tz"])
        seg_tz_map[blk_id] = tz_name
        blk_num = int(blk_id.split("_")[1])
        dt_s = epoch0 + timedelta(days=blk_num * 30)
        dt_e = epoch0 + timedelta(days=(blk_num + 1) * 30)
        tz = ZoneInfo(tz_name)
        s_utc = int(dt_s.replace(tzinfo=tz, fold=0).timestamp())
        e_utc = int(dt_e.replace(tzinfo=tz, fold=0).timestamp())
        raw_intervals.append((s_utc, e_utc))

        gs = int(KNOWN_GAP_START_LOCAL.replace(tzinfo=tz, fold=0).timestamp())
        ge = int(
            KNOWN_GAP_END_EXCL_LOCAL.replace(tzinfo=tz, fold=0).timestamp()
        )
        gap_cuts.append((gs, ge))

    raw_intervals.sort()
    merged: list[tuple[int, int]] = []
    for s_u, e_u in raw_intervals:
        if merged and s_u <= merged[-1][1] + 60:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e_u))
        else:
            merged.append((s_u, e_u))

    for gs, ge in set(gap_cuts):
        merged = _subtract_interval(merged, gs, ge)

    return merged, seg_tz_map, sorted(set(gap_cuts))


def build_apple_health_glooko_v4(
    apple_processed_dir: Path,
    glooko_cache_dir: Path,
    out_dir: Path,
    *,
    glooko_source: Path | None = None,
) -> dict[str, Any]:
    """Build Phase 1.19 causal apple_health_glooko_v4 overlay."""
    ap = Path(apple_processed_dir).resolve()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    cdir = Path(glooko_cache_dir).resolve()
    if (
        glooko_source is not None
        and not (cdir / "glooko_source_manifest.json").is_file()
    ):
        verified = regenerate_verified_glooko_cache_v4(glooko_source, cdir)
    else:
        try:
            verified = verify_glooko_cache_integrity_v4(cdir)
        except ValueError:
            if glooko_source is None:
                raise
            verified = regenerate_verified_glooko_cache_v4(glooko_source, cdir)

    g_tables = verified["tables"]
    g_man = verified["manifest"]
    cgm_ap = pl.read_parquet(ap / "cgm.parquet")
    ins_ap = pl.read_parquet(ap / "insulin.parquet")
    seg_audit = audit_glooko_segments(g_tables["cgm"], cgm_ap)

    cov_intervals, seg_tz_map, gap_cuts = _build_causal_coverage_intervals_v4(
        seg_audit
    )

    ap_bol = ins_ap.filter(pl.col("delivery_reason") == "bolus")
    ins_ts_col = "start_utc" if "start_utc" in ins_ap.columns else "event_utc"

    g_bol = g_tables["bolus"]
    gb_utc: list[int] = []
    gb_elig: list[bool] = []
    dst_ambig = dst_nonexist = unaligned_seg = 0
    for ts_s in g_bol["naive_ts"].to_list():
        dt = datetime.strptime(ts_s[:10], "%Y-%m-%d")
        epoch_day = (dt - datetime(2022, 1, 1)).days
        blk_id = f"block_{epoch_day // 30:03d}"
        tz_name = seg_tz_map.get(blk_id)
        if not tz_name:
            gb_utc.append(-1)
            gb_elig.append(False)
            unaligned_seg += 1
            continue
        u_ts, status = convert_naive_ts_with_segment_tz(ts_s, tz_name)
        if u_ts is None:
            gb_utc.append(-1)
            gb_elig.append(False)
            if status == "dst_fallback_ambiguous":
                dst_ambig += 1
            else:
                dst_nonexist += 1
        else:
            gb_utc.append(u_ts)
            gb_elig.append(True)

    gb_utc_arr = np.asarray(gb_utc, dtype=np.int64)
    gb_elig_arr = np.asarray(gb_elig, dtype=bool)
    rec = reconcile_bolus_cross_source(
        ap_bol[ins_ts_col].to_numpy()
        if not ap_bol.is_empty()
        else np.array([], dtype=np.int64),
        ap_bol["units"].to_numpy()
        if not ap_bol.is_empty()
        else np.array([], dtype=np.float64),
        gb_utc_arr,
        g_bol["insulin_delivered_u"].to_numpy(),
    )

    add_mask = (gb_utc_arr >= 0) & gb_elig_arr & rec["glooko_only_mask"]
    n_add = int(np.sum(add_mask))
    g_bol_df = pl.DataFrame(
        {
            "event_utc": gb_utc_arr[add_mask],
            "available_utc": gb_utc_arr[add_mask],
            "units": g_bol["insulin_delivered_u"].to_numpy()[add_mask],
            "source_name": ["Glooko_Bolus"] * n_add,
            "availability_class": ["retrospective_event_time"] * n_add,
            "source_row_id": g_bol["source_row_id"].to_numpy()[add_mask],
        }
    )
    ap_bol_df = pl.DataFrame(
        {
            "event_utc": ap_bol[ins_ts_col].to_numpy().astype(np.int64),
            "available_utc": ap_bol["available_utc"]
            .to_numpy()
            .astype(np.int64),
            "units": ap_bol["units"].to_numpy().astype(np.float64),
            "source_name": ap_bol["source_name"].to_list(),
            "availability_class": ["apple_health_recorded"] * ap_bol.height,
            "source_row_id": list(range(ap_bol.height)),
        }
    )
    unified_bolus = pl.concat([ap_bol_df, g_bol_df]).sort("event_utc")
    tmp_ub = out_p / "bolus_unified_v4.parquet.tmp"
    unified_bolus.write_parquet(tmp_ub)
    os.replace(tmp_ub, out_p / "bolus_unified_v4.parquet")

    manifest = {
        "dataset_version": ENRICHED_V4_VERSION,
        "impl_version": V4_IMPL_VERSION,
        "bolus_feature_names": list(BOLUS_FEATURE_NAMES),
        "n_bolus_features": len(BOLUS_FEATURE_NAMES),
        "apple_source_dir": str(ap),
        "apple_cgm_sha256": _sha256_file(ap / "cgm.parquet"),
        "apple_insulin_sha256": _sha256_file(ap / "insulin.parquet"),
        "glooko_archive_sha256": g_man["archive_sha256"],
        "glooko_table_hashes": verified["table_hashes"],
        "bolus_unified_sha256": _sha256_file(
            out_p / "bolus_unified_v4.parquet"
        ),
        "segment_alignment": {
            k: v for k, v in seg_audit.items() if k != "eligible_days"
        },
        "rejected_glooko_bolus": {
            "unaligned_segment": unaligned_seg,
            "dst_fallback_ambiguous": dst_ambig,
            "dst_spring_nonexistent": dst_nonexist,
        },
        "apple_bolus_count": ap_bol.height,
        "glooko_bolus_added_count": n_add,
        "unified_bolus_count": unified_bolus.height,
        "coverage_intervals_utc": cov_intervals,
        "excluded_gap_intervals_utc": gap_cuts,
        "apple_health_continuous_coverage": "UNKNOWN_NOT_EXTRAPOLATED",
        "actual_automated_basal_completeness": "PARTIAL_UNKNOWN_OMNIPOD5",
    }
    m_tmp = out_p / "enrichment_v4_manifest.json.tmp"
    m_tmp.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(m_tmp, out_p / "enrichment_v4_manifest.json")
    return manifest


if __name__ == "__main__":
    aegis_dir = Path(__file__).resolve().parents[2]
    repo_root = aegis_dir.parent
    glooko_src = repo_root / "glooko_export"
    man = build_apple_health_glooko_v4(
        aegis_dir / "data_local/processed_v2",
        aegis_dir / "data_local/cache/glooko_v4_verified",
        aegis_dir / "data_local/processed_glooko_v4",
        glooko_source=glooko_src,
    )
    print(
        "Glooko v4 built:",
        {
            "n_bolus_features": man["n_bolus_features"],
            "added": man["glooko_bolus_added_count"],
            "unified": man["unified_bolus_count"],
            "cov_intervals": len(man["coverage_intervals_utc"]),
            "rejected": man["rejected_glooko_bolus"],
        },
    )
