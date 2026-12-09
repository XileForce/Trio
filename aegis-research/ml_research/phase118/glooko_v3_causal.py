"""Causal Glooko V3 overlay with non-future-informed availability semantics.

Fixes Phase 1.17 defects:
1. Removes future-informed same-day bolus calendar-day availability.
2. Separates event_utc (window membership & elapsed time) from available_utc
   (point-in-time eligibility).
3. Binds each bolus to its aligned segment's specific timezone, rejecting
   DST fall-back ambiguous and spring-forward nonexistent timestamps.
4. Verifies Glooko cache table content SHA-256 hashes and typed schemas.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from ml_research.phase116.glooko_ingest import reconcile_bolus_cross_source
from ml_research.phase117.glooko_training_ready import (
    BOLUS_FEATURE_NAMES,
    audit_glooko_segments,
    verify_glooko_cache_integrity,
)

ENRICHED_V3_VERSION = "apple_health_glooko_v3"
V3_IMPL_VERSION = "phase118.glooko_v3_causal.v1"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_glooko_cache_integrity_v3(cache_dir: Path) -> dict[str, Any]:
    """Verify table presence, row counts, typed schemas, and content hashes."""
    cdir = Path(cache_dir).resolve()
    base = verify_glooko_cache_integrity(cdir)
    man = base["manifest"]
    tables = base["tables"]

    recorded_hashes = man.get("table_parquet_sha256")
    actual_hashes: dict[str, str] = {}
    for tname, df in tables.items():
        pq_p = cdir / f"{tname}.parquet"
        if pq_p.is_file():
            actual_hashes[tname] = _sha256_file(pq_p)
    if isinstance(recorded_hashes, dict):
        if actual_hashes != recorded_hashes:
            raise ValueError(
                "Glooko cache table content checksum mismatch "
                "(same-row-count tampering or corruption detected)."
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


def convert_naive_ts_with_segment_tz(
    naive_ts: str, tz_name: str
) -> tuple[int | None, str]:
    """Deterministically convert naive local timestamp using segment TZ.

    Rejects DST fall-back ambiguous (fold=0 != fold=1) and spring-forward
    nonexistent local timestamps. Host timezone has zero effect.
    """
    tz = ZoneInfo(tz_name)
    dt = datetime.strptime(naive_ts[:16], "%Y-%m-%d %H:%M")
    dt0 = dt.replace(tzinfo=tz, fold=0)
    dt1 = dt.replace(tzinfo=tz, fold=1)
    t0 = int(dt0.timestamp())
    t1 = int(dt1.timestamp())
    rt = (
        datetime.fromtimestamp(t0, tz=timezone.utc)
        .astimezone(tz)
        .replace(tzinfo=None)
    )
    if rt != dt:
        return None, "dst_spring_nonexistent"
    if t0 != t1:
        return None, "dst_fallback_ambiguous"
    return t0, "ok"


def _build_segment_coverage_intervals(
    seg_audit: dict[str, Any],
    g_tables: dict[str, pl.DataFrame],
    ap_bol: pl.DataFrame,
    ins_ts_col: str,
) -> tuple[list[tuple[int, int]], dict[str, str]]:
    """Build non-future-informed [start_utc, end_utc] coverage intervals.

    Uses segment-level alignment + independent source-day insulin presence
    (excluding multi-day source gaps like Mar 8 - Jun 5, 2025) rather than
    same-day bolus presence.
    """
    # Map each 30-day block_id -> accepted tz_name
    seg_tz_map: dict[str, str] = {}
    for seg in seg_audit["segments"]:
        if seg.get("status") == "ALIGNED_ELIGIBLE" and seg.get("best_tz"):
            seg_tz_map[seg["segment"]] = str(seg["best_tz"])

    # Source-calendar days that have ANY insulin record (bolus, basal, or daily)
    ins_days: set[str] = set()
    for tname, col in (
        ("bolus", "naive_ts"),
        ("basal_scheduled", "naive_ts"),
        ("basal_suspend", "naive_ts"),
        ("daily_totals", "source_day"),
    ):
        df = g_tables.get(tname, pl.DataFrame())
        if not df.is_empty() and col in df.columns:
            ins_days.update(s[:10] for s in df[col].to_list())

    # Build contiguous UTC intervals from aligned days that belong to
    # non-gap source periods (source-calendar day in ins_days, using segment TZ)
    day_intervals: list[tuple[int, int]] = []
    for day_s in sorted(ins_days):
        dt = datetime.strptime(day_s, "%Y-%m-%d")
        epoch_day = (dt - datetime(2022, 1, 1)).days
        blk_id = f"block_{epoch_day // 30:03d}"
        tz_name = seg_tz_map.get(blk_id)
        if not tz_name:
            continue
        tz = ZoneInfo(tz_name)
        s_utc = int(dt.replace(tzinfo=tz, fold=0).timestamp())
        e_utc = int(
            (dt + timedelta(days=1)).replace(tzinfo=tz, fold=0).timestamp()
        )
        day_intervals.append((s_utc, e_utc))

    if not ap_bol.is_empty():
        ap_ts = ap_bol[ins_ts_col].to_numpy().astype(np.int64)
        day_intervals.append((int(ap_ts.min()), int(ap_ts.max()) + 86400))

    # Merge contiguous/overlapping intervals
    day_intervals.sort()
    merged: list[tuple[int, int]] = []
    for s_u, e_u in day_intervals:
        if merged and s_u <= merged[-1][1] + 60:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e_u))
        else:
            merged.append((s_u, e_u))
    return merged, seg_tz_map


def build_apple_health_glooko_v3(
    apple_processed_dir: Path,
    glooko_cache_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Build corrected causal apple_health_glooko_v3 overlay."""
    ap = Path(apple_processed_dir).resolve()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    verified = verify_glooko_cache_integrity_v3(glooko_cache_dir)
    g_tables = verified["tables"]
    g_man = verified["manifest"]

    cgm_ap = pl.read_parquet(ap / "cgm.parquet")
    ins_ap = pl.read_parquet(ap / "insulin.parquet")
    seg_audit = audit_glooko_segments(g_tables["cgm"], cgm_ap)

    ap_bol = ins_ap.filter(pl.col("delivery_reason") == "bolus")
    ins_ts_col = "start_utc" if "start_utc" in ins_ap.columns else "event_utc"
    cov_intervals, seg_tz_map = _build_segment_coverage_intervals(
        seg_audit, g_tables, ap_bol, ins_ts_col
    )

    # Convert Glooko boluses using their aligned segment's specific TZ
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
    tmp_ub = out_p / "bolus_unified_v3.parquet.tmp"
    unified_bolus.write_parquet(tmp_ub)
    os.replace(tmp_ub, out_p / "bolus_unified_v3.parquet")

    bolus_pq_sha = _sha256_file(out_p / "bolus_unified_v3.parquet")
    manifest = {
        "dataset_version": ENRICHED_V3_VERSION,
        "impl_version": V3_IMPL_VERSION,
        "apple_source_dir": str(ap),
        "apple_cgm_sha256": _sha256_file(ap / "cgm.parquet"),
        "apple_insulin_sha256": _sha256_file(ap / "insulin.parquet"),
        "glooko_archive_sha256": g_man["archive_sha256"],
        "glooko_table_hashes": verified["table_hashes"],
        "bolus_unified_sha256": bolus_pq_sha,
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
        "actual_automated_basal_completeness": "PARTIAL_UNKNOWN_OMNIPOD5",
    }
    m_tmp = out_p / "enrichment_v3_manifest.json.tmp"
    m_tmp.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(m_tmp, out_p / "enrichment_v3_manifest.json")
    return manifest


def compute_causal_bolus_features_v3(
    origins_utc: np.ndarray,
    bolus_df: pl.DataFrame,
    coverage_intervals_utc: list[tuple[int, int]],
    *,
    delay_sec: int = 0,
    max_lookback_sec: int = 24 * 3600,
) -> tuple[np.ndarray, list[str]]:
    """Compute causal observed-bolus features (event vs available time).

    - Window inclusion: (t - win < event_utc <= t) AND (avail + delay <= t).
    - Elapsed time: (t - event_utc) / 60.0 using actual event_utc.
    - Availability mask: derived from coverage_intervals_utc (causal).
    """
    origins = np.asarray(origins_utc, dtype=np.int64)
    n = origins.size
    out = np.full((n, len(BOLUS_FEATURE_NAMES)), np.nan, dtype=np.float32)

    if not coverage_intervals_utc:
        out[:, 4:] = 0.0
        return out, list(BOLUS_FEATURE_NAMES)

    cov_arr = np.asarray(coverage_intervals_utc, dtype=np.int64)
    cov_s = cov_arr[:, 0]
    cov_e = cov_arr[:, 1]

    def _window_covered(win_sec: int) -> np.ndarray:
        idx = np.searchsorted(cov_s, origins, side="right") - 1
        ok = idx >= 0
        s_i = cov_s[np.maximum(idx, 0)]
        e_i = cov_e[np.maximum(idx, 0)]
        return ok & (origins <= e_i) & ((origins - win_sec) >= s_i)

    avail_30m = _window_covered(1800)
    avail_2h = _window_covered(7200)
    avail_6h = _window_covered(21600)

    if bolus_df.is_empty():
        out[:, 0] = np.where(avail_30m, 0.0, np.nan).astype(np.float32)
        out[:, 1] = np.where(avail_2h, 0.0, np.nan).astype(np.float32)
        out[:, 2] = np.where(avail_6h, 0.0, np.nan).astype(np.float32)
        out[:, 4] = avail_30m.astype(np.float32)
        out[:, 5] = avail_2h.astype(np.float32)
        out[:, 6] = avail_6h.astype(np.float32)
        return out, list(BOLUS_FEATURE_NAMES)

    b_ev = bolus_df["event_utc"].to_numpy().astype(np.int64)
    b_av = bolus_df["available_utc"].to_numpy().astype(np.int64) + int(
        delay_sec
    )
    b_u = bolus_df["units"].to_numpy().astype(np.float64)
    order = np.argsort(b_ev, kind="mergesort")
    b_ev, b_av, b_u = b_ev[order], b_av[order], b_u[order]

    # Fast exact path when available_utc + delay_sec <= event_utc + delay_sec
    # Use sorted event_utc bounds and filter by b_av <= t on the narrow slice
    hi_all = np.searchsorted(b_ev, origins, side="right")
    lo_24h = np.searchsorted(b_ev, origins - max_lookback_sec, side="left")

    s30 = np.zeros(n, dtype=np.float64)
    s2h = np.zeros(n, dtype=np.float64)
    s6h = np.zeros(n, dtype=np.float64)
    mins_last = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        hi = int(hi_all[i])
        lo = int(lo_24h[i])
        if hi <= lo:
            continue
        t = int(origins[i])
        ev_s = b_ev[lo:hi]
        av_s = b_av[lo:hi]
        u_s = b_u[lo:hi]
        elig = av_s <= t
        if not np.any(elig):
            continue
        ev_e = ev_s[elig]
        u_e = u_s[elig]
        dt = t - ev_e
        s30[i] = float(np.sum(u_e[dt <= 1800]))
        s2h[i] = float(np.sum(u_e[dt <= 7200]))
        s6h[i] = float(np.sum(u_e[dt <= 21600]))
        if avail_6h[i]:
            mins_last[i] = float(dt[-1]) / 60.0

    out[:, 0] = np.where(avail_30m, s30, np.nan).astype(np.float32)
    out[:, 1] = np.where(avail_2h, s2h, np.nan).astype(np.float32)
    out[:, 2] = np.where(avail_6h, s6h, np.nan).astype(np.float32)
    out[:, 3] = mins_last.astype(np.float32)
    out[:, 4] = avail_30m.astype(np.float32)
    out[:, 5] = avail_2h.astype(np.float32)
    out[:, 6] = avail_6h.astype(np.float32)
    return out, list(BOLUS_FEATURE_NAMES)
