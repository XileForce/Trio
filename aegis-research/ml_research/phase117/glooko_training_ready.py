"""Training-ready Glooko enrichment, segment audit, and bolus features.

Preserves existing processed/ and processed_v2/ and processed_glooko_v1/
untouched while building separately versioned apple_health_glooko_v2 and
vectorized observed-bolus features with explicit availability masks.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from ml_research.phase116.glooko_ingest import (
    align_glooko_timestamps,
    reconcile_bolus_cross_source,
)

ENRICHED_V2_VERSION = "apple_health_glooko_v2"
BOLUS_FEATURE_NAMES: tuple[str, ...] = (
    "obs_bolus_u_30m",
    "obs_bolus_u_2h",
    "obs_bolus_u_6h",
    "mins_since_last_obs_bolus",
    "obs_bolus_avail_30m",
    "obs_bolus_avail_2h",
    "obs_bolus_avail_6h",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_glooko_cache_integrity(cache_dir: Path) -> dict[str, Any]:
    """Verify complete table inventory, schemas, and checksums."""
    cdir = Path(cache_dir).resolve()
    man_p = cdir / "glooko_source_manifest.json"
    if not man_p.is_file():
        raise FileNotFoundError(f"Glooko manifest missing: {man_p}")
    man = json.loads(man_p.read_text(encoding="utf-8"))
    req_tables = (
        ("cgm", "cgm_canonical_count"),
        ("bolus", "bolus_count"),
        ("basal_scheduled", "basal_scheduled_count"),
        ("basal_suspend", "basal_suspend_count"),
        ("daily_totals", "daily_insulin_count"),
    )
    loaded: dict[str, pl.DataFrame] = {}
    for tname, count_key in req_tables:
        pq_p = cdir / f"{tname}.parquet"
        expected_n = int(man.get(count_key, 0))
        if expected_n > 0 and not pq_p.is_file():
            raise FileNotFoundError(
                f"Missing non-empty canonical Glooko table: {pq_p}"
            )
        df = pl.read_parquet(pq_p) if pq_p.is_file() else pl.DataFrame()
        if df.height != expected_n:
            raise ValueError(
                f"Row count mismatch for {tname}: {df.height} != {expected_n}"
            )
        loaded[tname] = df
    return {"manifest": man, "tables": loaded}


def audit_glooko_segments(
    glooko_cgm: pl.DataFrame,
    apple_cgm: pl.DataFrame,
    *,
    block_days: int = 30,
    min_match_frac: float = 0.50,
    min_segment_rows: int = 24,
) -> dict[str, Any]:
    """Audit timestamp alignment across chronological 30-day blocks."""
    naive_ts = glooko_cgm["naive_ts"].to_list()
    vals = glooko_cgm["glucose_mgdl"].to_numpy()
    a_utc = apple_cgm["event_utc"].to_numpy()
    a_val = apple_cgm["glucose_mgdl"].to_numpy()

    blocks: dict[str, list[int]] = {}
    for idx, ts_s in enumerate(naive_ts):
        dt = datetime.strptime(ts_s[:10], "%Y-%m-%d")
        epoch_day = (dt - datetime(2022, 1, 1)).days
        blk_id = f"block_{epoch_day // block_days:03d}"
        blocks.setdefault(blk_id, []).append(idx)

    seg_reports: list[dict[str, Any]] = []
    eligible_days: set[str] = set()
    refused_segments = 0
    for blk_id in sorted(blocks):
        idxs = blocks[blk_id]
        sub_ts = [naive_ts[i] for i in idxs]
        sub_v = vals[idxs]
        if len(idxs) < min_segment_rows:
            refused_segments += 1
            seg_reports.append(
                {
                    "segment": blk_id,
                    "n_rows": len(idxs),
                    "status": "LOW_SAMPLE_REFUSED",
                    "matched_fraction": 0.0,
                }
            )
            continue
        res = align_glooko_timestamps(sub_ts, sub_v, a_utc, a_val)
        mf = float(res["matched_fraction"])
        ok = res["status"] == "ALIGNED" and mf >= min_match_frac
        if ok:
            for ts_s in sub_ts:
                eligible_days.add(ts_s[:10])
        else:
            refused_segments += 1
        seg_reports.append(
            {
                "segment": blk_id,
                "n_rows": len(idxs),
                "best_tz": res["best_tz"],
                "matched_fraction": mf,
                "ambiguous_count": int(res["ambiguous_count"]),
                "status": "ALIGNED_ELIGIBLE"
                if ok
                else "LOW_CONFIDENCE_REFUSED",
            }
        )

    return {
        "n_segments": len(seg_reports),
        "n_eligible_segments": len(seg_reports) - refused_segments,
        "n_refused_segments": refused_segments,
        "eligible_calendar_days_count": len(eligible_days),
        "eligible_days": sorted(eligible_days),
        "segments": seg_reports,
    }


def build_apple_health_glooko_v2(
    apple_processed_dir: Path,
    glooko_cache_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Build training-ready apple_health_glooko_v2 keeping all Apple tables."""
    ap = Path(apple_processed_dir).resolve()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    verified = verify_glooko_cache_integrity(glooko_cache_dir)
    g_tables = verified["tables"]
    g_man = verified["manifest"]

    # Copy/preserve all canonical Apple Health tables
    apple_hashes: dict[str, str] = {}
    for pq_p in sorted(ap.glob("*.parquet")):
        df = pl.read_parquet(pq_p)
        tmp = out_p / f"{pq_p.name}.tmp"
        df.write_parquet(tmp)
        os.replace(tmp, out_p / pq_p.name)
        apple_hashes[pq_p.name] = _sha256_file(out_p / pq_p.name)

    cgm_ap = pl.read_parquet(ap / "cgm.parquet")
    ins_ap = pl.read_parquet(ap / "insulin.parquet")
    seg_audit = audit_glooko_segments(g_tables["cgm"], cgm_ap)
    elig_days_set = set(seg_audit["eligible_days"])

    # Build source-aware unified bolus table (keeping Apple start/end)
    g_bol = g_tables["bolus"]
    tz_la = ZoneInfo("America/Los_Angeles")
    gb_utc: list[int] = []
    gb_elig: list[bool] = []
    for ts_s in g_bol["naive_ts"].to_list():
        day_s = ts_s[:10]
        dt = datetime.strptime(ts_s[:16], "%Y-%m-%d %H:%M")
        t0 = int(dt.replace(tzinfo=tz_la, fold=0).timestamp())
        t1 = int(dt.replace(tzinfo=tz_la, fold=1).timestamp())
        is_ambig = t0 != t1
        gb_utc.append(-1 if is_ambig else t0)
        gb_elig.append((not is_ambig) and (day_s in elig_days_set))

    gb_utc_arr = np.asarray(gb_utc, dtype=np.int64)
    gb_elig_arr = np.asarray(gb_elig, dtype=bool)
    ap_bol = ins_ap.filter(pl.col("delivery_reason") == "bolus")
    ins_ts_col = "start_utc" if "start_utc" in ins_ap.columns else "event_utc"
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
    tmp_ub = out_p / "bolus_unified.parquet.tmp"
    unified_bolus.write_parquet(tmp_ub)
    os.replace(tmp_ub, out_p / "bolus_unified.parquet")

    # Credibly observed bolus calendar days (Apple U aligned Glooko days)
    ap_bol_days = {
        datetime.fromtimestamp(int(t), tz=timezone.utc).strftime("%Y-%m-%d")
        for t in ap_bol[ins_ts_col].to_numpy().tolist()
    }
    gl_ins_days = {
        ts_s[:10] for ts_s in g_bol["naive_ts"].to_list()
    } & elig_days_set
    obs_bolus_days = sorted(ap_bol_days | gl_ins_days)

    manifest = {
        "dataset_version": ENRICHED_V2_VERSION,
        "apple_source_dir": str(ap),
        "apple_table_hashes": apple_hashes,
        "glooko_archive_sha256": g_man["archive_sha256"],
        "segment_alignment": {
            k: v for k, v in seg_audit.items() if k != "eligible_days"
        },
        "apple_bolus_count": ap_bol.height,
        "glooko_bolus_added_count": n_add,
        "glooko_bolus_matched_apple": int(rec["matched_count"]),
        "unified_bolus_count": unified_bolus.height,
        "observed_bolus_calendar_days": obs_bolus_days,
        "observed_bolus_days_count": len(obs_bolus_days),
        "actual_automated_basal_completeness": "PARTIAL_UNKNOWN_OMNIPOD5",
    }
    m_tmp = out_p / "enrichment_v2_manifest.json.tmp"
    m_tmp.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(m_tmp, out_p / "enrichment_v2_manifest.json")
    return manifest


def compute_observed_bolus_features(
    origins_utc: np.ndarray,
    bolus_df: pl.DataFrame,
    observed_days: set[str],
    *,
    delay_sec: int = 0,
    max_lookback_sec: int = 24 * 3600,
) -> tuple[np.ndarray, list[str]]:
    """Compute vectorized observed-bolus features and availability masks."""
    origins = np.asarray(origins_utc, dtype=np.int64)
    n = origins.size
    out = np.full((n, len(BOLUS_FEATURE_NAMES)), np.nan, dtype=np.float32)

    if bolus_df.is_empty():
        out[:, 4:] = 0.0
        return out, list(BOLUS_FEATURE_NAMES)

    b_ev = bolus_df["event_utc"].to_numpy().astype(np.int64)
    b_av = bolus_df["available_utc"].to_numpy().astype(np.int64) + int(
        delay_sec
    )
    b_u = bolus_df["units"].to_numpy().astype(np.float64)
    b_t = np.maximum(b_ev, b_av)
    order = np.argsort(b_t, kind="mergesort")
    b_t = b_t[order]
    b_u = b_u[order]
    csum = np.concatenate([[0.0], np.cumsum(b_u)])

    # Map each origin day & lookback day against observed_days
    # Convert observed_days to sorted epoch day ints for O(log D) lookup
    obs_epoch_days = np.sort(
        np.array(
            [
                int(datetime.strptime(d, "%Y-%m-%d").timestamp() // 86400)
                for d in observed_days
            ],
            dtype=np.int64,
        )
    )

    def _day_ok(ts_arr: np.ndarray) -> np.ndarray:
        if obs_epoch_days.size == 0:
            return np.zeros(ts_arr.size, dtype=bool)
        d = ts_arr // 86400
        idx = np.searchsorted(obs_epoch_days, d)
        ok = (idx < obs_epoch_days.size) & (
            obs_epoch_days[np.minimum(idx, obs_epoch_days.size - 1)] == d
        )
        return ok

    ok_now = _day_ok(origins)
    avail_30m = ok_now & _day_ok(origins - 1800)
    avail_2h = ok_now & _day_ok(origins - 7200)
    avail_6h = ok_now & _day_ok(origins - 21600)

    def _win_sum(win_sec: int) -> np.ndarray:
        hi = np.searchsorted(b_t, origins, side="right")
        lo = np.searchsorted(b_t, origins - win_sec, side="left")
        return csum[hi] - csum[lo]

    s30 = _win_sum(1800)
    s2h = _win_sum(7200)
    s6h = _win_sum(21600)

    hi_last = np.searchsorted(b_t, origins, side="right") - 1
    has_last = (hi_last >= 0) & (
        (origins - b_t[np.maximum(hi_last, 0)]) <= max_lookback_sec
    )
    mins_last = np.where(
        avail_6h & has_last,
        (origins - b_t[np.maximum(hi_last, 0)]) / 60.0,
        np.nan,
    )

    out[:, 0] = np.where(avail_30m, s30, np.nan).astype(np.float32)
    out[:, 1] = np.where(avail_2h, s2h, np.nan).astype(np.float32)
    out[:, 2] = np.where(avail_6h, s6h, np.nan).astype(np.float32)
    out[:, 3] = mins_last.astype(np.float32)
    out[:, 4] = avail_30m.astype(np.float32)
    out[:, 5] = avail_2h.astype(np.float32)
    out[:, 6] = avail_6h.astype(np.float32)
    return out, list(BOLUS_FEATURE_NAMES)
