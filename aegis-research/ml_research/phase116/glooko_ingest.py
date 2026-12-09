"""Optimized reusable Glooko importer, timestamp aligner, and reconciler.

Preserves raw Glooko archives immutably, validates schemas, separates
observed boluses from scheduled basal/suspends/daily totals, aligns naive
local timestamps against Apple Health CGM, and builds the separately versioned
``apple_health_glooko_v1`` dataset without modifying existing snapshots.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

PARSER_VERSION = "phase116.glooko_importer.v2"
SCHEMA_VERSION = "apple_health_glooko_v1"
DEFAULT_ARCHIVE_NAME = "export_Ryan_Aguiar_MASTER_2022-09-20_to_2026-11-27.zip"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(tmp, path)


def _atomic_write_parquet(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.write_parquet(tmp)
    os.replace(tmp, path)


def _safe_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in {"nan", "null", "none", "n/a", "-"}:
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    return val if np.isfinite(val) else None


def discover_glooko_archive(
    repo_root: Path, filename: str = DEFAULT_ARCHIVE_NAME
) -> Path | None:
    """Locate the immutable Glooko ZIP archive without modifying it."""
    root = Path(repo_root).resolve()
    candidates = (
        root / "glooko_export" / filename,
        root / "aegis-research" / "glooko_export" / filename,
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _read_glooko_csv_bytes(
    raw_bytes: bytes, member: str
) -> tuple[list[str], list[dict[str, Any]], bytes]:
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()
    if not lines:
        raise ValueError(f"Glooko CSV member is empty: {member}")

    # Glooko exports begin with a metadata preamble (Name:...,Date Range:...)
    start_idx = 0
    if (
        len(lines) >= 2
        and "timestamp" not in lines[0].lower()
        and not lines[0].lower().startswith("date,")
    ):
        start_idx = 1
    reader = csv.DictReader(io.StringIO("\n".join(lines[start_idx:])))
    headers = list(reader.fieldnames or [])
    if not headers:
        raise ValueError(f"Missing CSV header in Glooko member: {member}")
    rows: list[dict[str, Any]] = []
    for row_idx, row in enumerate(reader):
        clean = {
            k: (v.strip() if isinstance(v, str) else v)
            for k, v in row.items()
            if k is not None
        }
        clean["_source_member"] = member
        clean["_source_row_id"] = row_idx
        rows.append(clean)
    return headers, rows, raw_bytes


def _deduplicate_exact(
    rows: list[dict[str, Any]], key_cols: tuple[str, ...]
) -> tuple[list[dict[str, Any]], int, int]:
    """Deduplicate exact rows while keeping same-timestamp non-duplicates."""
    seen_exact: set[tuple[Any, ...]] = set()
    canon: list[dict[str, Any]] = []
    dup_removed = 0
    ts_dev_counts: Counter[tuple[Any, ...]] = Counter()
    for r in rows:
        sig = tuple(
            (k, v) for k, v in sorted(r.items()) if not k.startswith("_source_")
        )
        if sig in seen_exact:
            dup_removed += 1
            continue
        seen_exact.add(sig)
        canon.append(r)
        ts_dev = tuple(r.get(k) for k in key_cols)
        ts_dev_counts[ts_dev] += 1
    same_ts_extra = sum(c - 1 for c in ts_dev_counts.values() if c > 1)
    return canon, dup_removed, same_ts_extra


def _parse_glooko_members(
    source_name: str,
    source_sha: str,
    members: list[tuple[str, bytes]],
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Parse Glooko CSV members with content-addressed caching."""
    if cache_dir is not None:
        cdir = Path(cache_dir) / f"{source_sha[:16]}"
        man_p = cdir / "glooko_source_manifest.json"
        if man_p.is_file():
            man = json.loads(man_p.read_text(encoding="utf-8"))
            if (
                man.get("archive_sha256") == source_sha
                and man.get("parser_version") == PARSER_VERSION
                and man.get("schema_version") == SCHEMA_VERSION
            ):
                tables: dict[str, pl.DataFrame] = {}
                for tname in (
                    "cgm",
                    "bolus",
                    "basal_scheduled",
                    "basal_suspend",
                    "daily_totals",
                ):
                    pq_p = cdir / f"{tname}.parquet"
                    tables[tname] = (
                        pl.read_parquet(pq_p)
                        if pq_p.is_file()
                        else pl.DataFrame()
                    )
                return {
                    "manifest": man,
                    "cache_dir": str(cdir),
                    "cached": True,
                    "tables": tables,
                }

    csv_hashes: dict[str, str] = {}
    inventory: dict[str, dict[str, Any]] = {}
    parsed_tables: dict[str, list[dict[str, Any]]] = {}

    for member, raw_b in sorted(members, key=lambda x: x[0]):
        headers, rows, _ = _read_glooko_csv_bytes(raw_b, member)
        csv_hashes[member] = _sha256_bytes(raw_b)
        ts_col = next(
            (
                h
                for h in headers
                if "timestamp" in h.lower() or h.lower() == "date"
            ),
            headers[0],
        )
        dev_col = next(
            (
                h
                for h in headers
                if "serial" in h.lower() or "device" in h.lower()
            ),
            "",
        )
        key_cols = (ts_col, dev_col) if dev_col else (ts_col,)
        canon, dup_rm, same_ts = _deduplicate_exact(rows, key_cols)
        inventory[member] = {
            "raw_rows": len(rows),
            "canonical_rows": len(canon),
            "exact_duplicates_removed": dup_rm,
            "same_timestamp_additional_rows": same_ts,
            "headers": headers,
        }
        parsed_tables[member] = canon

    bolus_rows = _extract_bolus(parsed_tables)
    basal_sched, basal_susp = _extract_basal(parsed_tables)
    daily_rows = _extract_daily_totals(parsed_tables)
    cgm_rows = _extract_cgm(parsed_tables)

    daily_reconcile = _reconcile_daily_bolus(bolus_rows, daily_rows)
    missing_insulin_gaps = _detect_missing_insulin_days(
        cgm_rows, bolus_rows, basal_sched + basal_susp, daily_rows
    )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "parser_version": PARSER_VERSION,
        "archive_name": source_name,
        "archive_sha256": source_sha,
        "csv_count": len(csv_hashes),
        "csv_hashes": csv_hashes,
        "inventory": inventory,
        "bolus_count": len(bolus_rows),
        "basal_scheduled_count": len(basal_sched),
        "basal_suspend_count": len(basal_susp),
        "daily_insulin_count": len(daily_rows),
        "cgm_canonical_count": len(cgm_rows),
        "daily_reconciliation": daily_reconcile,
        "missing_insulin_gaps": missing_insulin_gaps,
        "status": "PROCESSED",
    }

    out: dict[str, Any] = {
        "manifest": manifest,
        "cached": False,
        "tables": {
            "cgm": pl.DataFrame(cgm_rows) if cgm_rows else pl.DataFrame(),
            "bolus": pl.DataFrame(bolus_rows) if bolus_rows else pl.DataFrame(),
            "basal_scheduled": (
                pl.DataFrame(basal_sched) if basal_sched else pl.DataFrame()
            ),
            "basal_suspend": (
                pl.DataFrame(basal_susp) if basal_susp else pl.DataFrame()
            ),
            "daily_totals": (
                pl.DataFrame(daily_rows) if daily_rows else pl.DataFrame()
            ),
        },
    }

    if cache_dir is not None:
        cdir = Path(cache_dir) / f"{source_sha[:16]}"
        for tname, df in out["tables"].items():
            if not df.is_empty():
                _atomic_write_parquet(df, cdir / f"{tname}.parquet")
        _atomic_write_json(cdir / "glooko_source_manifest.json", manifest)
        out["cache_dir"] = str(cdir)
    return out


def parse_glooko_zip(
    zip_path: Path, cache_dir: Path | None = None
) -> dict[str, Any]:
    """Parse Glooko ZIP archive with content-addressed caching."""
    zp = Path(zip_path).resolve()
    if not zp.is_file():
        raise FileNotFoundError(f"Glooko archive not found: {zp}")
    archive_sha = _sha256_file(zp)
    with zipfile.ZipFile(zp, "r") as zf:
        members = [
            (m, zf.read(m))
            for m in sorted(zf.namelist())
            if m.lower().endswith(".csv")
        ]
    return _parse_glooko_members(zp.name, archive_sha, members, cache_dir)


def parse_glooko_directory(
    dir_path: Path, cache_dir: Path | None = None
) -> dict[str, Any]:
    """Parse unzipped Glooko export directory with content-addressed caching."""
    dp = Path(dir_path).resolve()
    if not dp.is_dir():
        raise FileNotFoundError(f"Glooko directory not found: {dp}")
    csv_paths = sorted(dp.rglob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files in Glooko directory: {dp}")
    h = hashlib.sha256()
    members: list[tuple[str, bytes]] = []
    for p in csv_paths:
        rel = p.relative_to(dp).as_posix()
        raw = p.read_bytes()
        h.update(rel.encode("utf-8"))
        h.update(_sha256_bytes(raw).encode("utf-8"))
        members.append((rel, raw))
    return _parse_glooko_members(dp.name, h.hexdigest(), members, cache_dir)


def parse_glooko_source(
    source_path: Path, cache_dir: Path | None = None
) -> dict[str, Any]:
    """Parse either a Glooko ZIP archive or an unzipped directory."""
    sp = Path(source_path).resolve()
    if sp.is_dir():
        return parse_glooko_directory(sp, cache_dir=cache_dir)
    return parse_glooko_zip(sp, cache_dir=cache_dir)


def _find_member(
    tables: dict[str, list[dict[str, Any]]], needle: str
) -> str | None:
    for k in tables:
        if Path(k).name.lower() == needle.lower():
            return k
    return None


def _extract_cgm(
    tables: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    m = _find_member(tables, "cgm_data_1.csv")
    if not m:
        return []
    out: list[dict[str, Any]] = []
    for r in tables[m]:
        ts = r.get("Timestamp") or r.get("Date") or ""
        val = _safe_float(
            r.get("CGM Glucose Value (mg/dl)")
            or r.get("CGM Glucose Value (mg/dL)")
            or r.get("Glucose Value (mg/dL)")
        )
        if not ts or val is None:
            continue
        out.append(
            {
                "naive_ts": ts,
                "glucose_mgdl": val,
                "device_serial": r.get("Serial Number") or "",
                "source_row_id": int(r["_source_row_id"]),
            }
        )
    return out


def _extract_bolus(
    tables: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    m = _find_member(tables, "bolus_data_1.csv")
    if not m:
        return []
    out: list[dict[str, Any]] = []
    for r in tables[m]:
        ts = r.get("Timestamp") or ""
        delivered = _safe_float(r.get("Insulin Delivered (U)"))
        if not ts or delivered is None:
            continue
        out.append(
            {
                "naive_ts": ts,
                "insulin_type": r.get("Insulin Type") or "",
                "bg_input_mgdl": _safe_float(
                    r.get("Blood Glucose Input (mg/dl)")
                    or r.get("Blood Glucose Input (mg/dL)")
                ),
                "carbs_input_g": _safe_float(r.get("Carbs Input (g)")),
                "carb_ratio": _safe_float(r.get("Carbs Ratio")),
                "insulin_delivered_u": delivered,
                "initial_delivery_u": _safe_float(
                    r.get("Initial Delivery (U)")
                ),
                "extended_delivery_u": _safe_float(
                    r.get("Extended Delivery (U)")
                ),
                "device_serial": r.get("Serial Number") or "",
                "source_row_id": int(r["_source_row_id"]),
            }
        )
    return out


def _extract_basal(
    tables: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    m = _find_member(tables, "basal_data_1.csv")
    if not m:
        return [], []
    sched: list[dict[str, Any]] = []
    susp: list[dict[str, Any]] = []
    for r in tables[m]:
        ts = r.get("Timestamp") or ""
        if not ts:
            continue
        itype = (r.get("Insulin Type") or "").strip()
        row = {
            "naive_ts": ts,
            "insulin_type": itype,
            "duration_min": _safe_float(r.get("Duration (minutes)")),
            "percentage": _safe_float(r.get("Percentage (%)")),
            "rate_u_hr": _safe_float(r.get("Rate")),
            "insulin_delivered_u": _safe_float(r.get("Insulin Delivered (U)")),
            "device_serial": r.get("Serial Number") or "",
            "source_row_id": int(r["_source_row_id"]),
            "is_schedule_proxy_only": _safe_float(
                r.get("Insulin Delivered (U)")
            )
            is None,
        }
        if itype.lower() == "suspend":
            susp.append(row)
        else:
            sched.append(row)
    return sched, susp


def _extract_daily_totals(
    tables: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    m = _find_member(tables, "insulin_data_1.csv")
    if not m:
        return []
    out: list[dict[str, Any]] = []
    for r in tables[m]:
        day = r.get("Date") or r.get("Timestamp") or ""
        if not day:
            continue
        out.append(
            {
                "source_day": day[:10],
                "total_bolus_u": _safe_float(r.get("Total Bolus (U)")),
                "total_basal_u": _safe_float(r.get("Total Basal (U)")),
                "total_insulin_u": _safe_float(r.get("Total Insulin (U)")),
                "device_serial": r.get("Serial Number") or "",
                "source_row_id": int(r["_source_row_id"]),
            }
        )
    return out


def _reconcile_daily_bolus(
    bolus_rows: list[dict[str, Any]], daily_rows: list[dict[str, Any]]
) -> dict[str, int]:
    bolus_by_day: Counter[str] = Counter()
    for b in bolus_rows:
        bolus_by_day[b["naive_ts"][:10]] += float(b["insulin_delivered_u"])
    complete = partial = conflicting = 0
    for d in daily_rows:
        day = d["source_day"]
        tot_b = d.get("total_bolus_u")
        if tot_b is None:
            continue
        obs_b = bolus_by_day.get(day, 0.0)
        diff = abs(obs_b - float(tot_b))
        if diff <= 0.1:
            complete += 1
        elif obs_b < float(tot_b):
            partial += 1
        else:
            conflicting += 1
    return {
        "complete_bolus_days": complete,
        "partial_bolus_days": partial,
        "conflicting_days": conflicting,
        "total_daily_rows": len(daily_rows),
    }


def _detect_missing_insulin_days(
    cgm_rows: list[dict[str, Any]],
    bolus_rows: list[dict[str, Any]],
    basal_rows: list[dict[str, Any]],
    daily_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    cgm_days = {r["naive_ts"][:10] for r in cgm_rows}
    ins_days = (
        {r["naive_ts"][:10] for r in bolus_rows}
        | {r["naive_ts"][:10] for r in basal_rows}
        | {r["source_day"] for r in daily_rows}
    )
    missing_days = sorted(cgm_days - ins_days)
    return {
        "cgm_days_count": len(cgm_days),
        "insulin_any_days_count": len(ins_days),
        "cgm_only_no_insulin_days_count": len(missing_days),
        "first_missing_day": missing_days[0] if missing_days else None,
        "last_missing_day": missing_days[-1] if missing_days else None,
    }


def align_glooko_timestamps(
    naive_timestamps: list[str],
    glooko_mgdl: np.ndarray,
    apple_utc: np.ndarray,
    apple_mgdl: np.ndarray,
    *,
    candidate_tzs: tuple[str, ...] = (
        "America/Los_Angeles",
        "America/Denver",
        "America/Chicago",
        "America/New_York",
        "UTC",
    ),
    max_time_diff_sec: int = 180,
    max_val_diff_mgdl: float = 5.0,
) -> dict[str, Any]:
    """Align naive Glooko timestamps to UTC using Apple Health CGM."""
    n = len(naive_timestamps)
    if n == 0 or apple_utc.size == 0:
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "best_tz": None,
            "matched_fraction": 0.0,
            "aligned_utc": np.full(n, -1, dtype=np.int64),
            "ambiguous_mask": np.ones(n, dtype=bool),
        }

    order = np.argsort(apple_utc)
    a_utc = np.asarray(apple_utc[order], dtype=np.int64)
    a_val = np.asarray(apple_mgdl[order], dtype=np.float64)
    g_val = np.asarray(glooko_mgdl, dtype=np.float64)

    parsed_dt = [
        datetime.strptime(ts[:16], "%Y-%m-%d %H:%M") for ts in naive_timestamps
    ]

    scores: dict[str, dict[str, Any]] = {}
    best_tz: str | None = None
    best_matches = -1
    best_utc = np.full(n, -1, dtype=np.int64)
    best_ambig = np.zeros(n, dtype=bool)

    for tz_name in candidate_tzs:
        tz = ZoneInfo(tz_name)
        cand_utc = np.empty(n, dtype=np.int64)
        ambig = np.zeros(n, dtype=bool)
        for i, dt in enumerate(parsed_dt):
            t0 = int(dt.replace(tzinfo=tz, fold=0).timestamp())
            t1 = int(dt.replace(tzinfo=tz, fold=1).timestamp())
            if t0 != t1:
                ambig[i] = True
                cand_utc[i] = t0
            else:
                cand_utc[i] = t0

        idx = np.searchsorted(a_utc, cand_utc)
        idx_l = np.clip(idx - 1, 0, a_utc.size - 1)
        idx_r = np.clip(idx, 0, a_utc.size - 1)
        dl = np.abs(cand_utc - a_utc[idx_l])
        dr = np.abs(a_utc[idx_r] - cand_utc)
        choose_r = dr < dl
        dt_sec = np.where(choose_r, dr, dl)
        dv = np.abs(g_val - np.where(choose_r, a_val[idx_r], a_val[idx_l]))
        matched = (dt_sec <= max_time_diff_sec) & (dv <= max_val_diff_mgdl)
        n_match = int(np.sum(matched))
        scores[tz_name] = {
            "matched_count": n_match,
            "matched_fraction": round(n_match / n, 4),
            "median_residual_sec": (
                round(float(np.median(dt_sec[matched])), 2) if n_match else None
            ),
            "ambiguous_dst_count": int(np.sum(ambig)),
        }
        if n_match > best_matches:
            best_matches = n_match
            best_tz = tz_name
            best_utc = cand_utc
            best_ambig = ambig

    # Mask ambiguous DST fall-back records
    best_utc = np.where(best_ambig, -1, best_utc)
    conf = round(best_matches / n, 4) if n else 0.0
    status = (
        "ALIGNED" if conf >= 0.05 and best_matches >= 24 else "LOW_CONFIDENCE"
    )
    return {
        "status": status,
        "best_tz": best_tz,
        "matched_count": best_matches,
        "matched_fraction": conf,
        "ambiguous_count": int(np.sum(best_ambig)),
        "aligned_utc": best_utc,
        "ambiguous_mask": best_ambig,
        "candidate_scores": scores,
    }


def reconcile_bolus_cross_source(
    apple_bolus_utc: np.ndarray,
    apple_bolus_u: np.ndarray,
    glooko_bolus_utc: np.ndarray,
    glooko_bolus_u: np.ndarray,
    *,
    max_time_diff_sec: int = 120,
    max_unit_diff: float = 0.05,
) -> dict[str, Any]:
    """Match Glooko boluses against Apple Health boluses (one-to-one)."""
    if apple_bolus_utc.size == 0:
        return {
            "matched_count": 0,
            "glooko_only_mask": np.ones(glooko_bolus_utc.size, dtype=bool),
        }
    order = np.argsort(apple_bolus_utc)
    a_utc = apple_bolus_utc[order]
    a_u = apple_bolus_u[order]
    used_apple = np.zeros(a_utc.size, dtype=bool)
    glooko_only = np.ones(glooko_bolus_utc.size, dtype=bool)
    matched = 0

    for gi in np.argsort(glooko_bolus_utc):
        gt = int(glooko_bolus_utc[gi])
        gu = float(glooko_bolus_u[gi])
        if gt < 0:
            continue
        lo = int(np.searchsorted(a_utc, gt - max_time_diff_sec, side="left"))
        hi = int(np.searchsorted(a_utc, gt + max_time_diff_sec, side="right"))
        for ai in range(lo, hi):
            if not used_apple[ai] and abs(float(a_u[ai]) - gu) <= max_unit_diff:
                used_apple[ai] = True
                glooko_only[gi] = False
                matched += 1
                break
    return {"matched_count": matched, "glooko_only_mask": glooko_only}


def build_apple_health_glooko_v1(
    apple_processed_dir: Path,
    glooko_parsed: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Build separately versioned apple_health_glooko_v1 enriched tables."""
    ap = Path(apple_processed_dir).resolve()
    out_p = Path(out_dir).resolve()
    cgm_ap = pl.read_parquet(ap / "cgm.parquet")
    ins_ap = pl.read_parquet(ap / "insulin.parquet")

    g_tables = glooko_parsed.get("tables") or {}
    g_cgm = g_tables.get("cgm", pl.DataFrame())
    g_bolus = g_tables.get("bolus", pl.DataFrame())

    # Align Glooko timestamps
    if not g_cgm.is_empty():
        align = align_glooko_timestamps(
            g_cgm["naive_ts"].to_list(),
            g_cgm["glucose_mgdl"].to_numpy(),
            cgm_ap["event_utc"].to_numpy(),
            cgm_ap["glucose_mgdl"].to_numpy(),
        )
    else:
        align = {"status": "EMPTY", "best_tz": None, "matched_fraction": 0.0}

    # Reconcile boluses without double-counting
    g_bolus_added = 0
    if not g_bolus.is_empty() and align.get("best_tz"):
        tz = ZoneInfo(str(align["best_tz"]))
        gb_utc = []
        gb_ambig = []
        for ts_s in g_bolus["naive_ts"].to_list():
            dt = datetime.strptime(ts_s[:16], "%Y-%m-%d %H:%M")
            t0 = int(dt.replace(tzinfo=tz, fold=0).timestamp())
            t1 = int(dt.replace(tzinfo=tz, fold=1).timestamp())
            gb_ambig.append(t0 != t1)
            gb_utc.append(-1 if t0 != t1 else t0)
        gb_utc_arr = np.asarray(gb_utc, dtype=np.int64)
        ap_bol = ins_ap.filter(pl.col("delivery_reason") == "bolus")
        ins_ts_col = (
            "start_utc" if "start_utc" in ins_ap.columns else "event_utc"
        )
        rec = reconcile_bolus_cross_source(
            ap_bol[ins_ts_col].to_numpy()
            if not ap_bol.is_empty()
            else np.array([], dtype=np.int64),
            ap_bol["units"].to_numpy()
            if not ap_bol.is_empty()
            else np.array([], dtype=np.float64),
            gb_utc_arr,
            g_bolus["insulin_delivered_u"].to_numpy(),
        )
        add_mask = (gb_utc_arr >= 0) & rec["glooko_only_mask"]
        g_bolus_added = int(np.sum(add_mask))
        if g_bolus_added > 0:
            g_add_df = pl.DataFrame(
                {
                    "event_utc": gb_utc_arr[add_mask],
                    "available_utc": gb_utc_arr[add_mask],
                    "units": g_bolus["insulin_delivered_u"].to_numpy()[
                        add_mask
                    ],
                    "delivery_reason": ["bolus"] * g_bolus_added,
                    "source_name": ["Glooko_Bolus"] * g_bolus_added,
                    "is_schedule_proxy": [False] * g_bolus_added,
                }
            )
            ap_norm = ins_ap.select(
                [
                    pl.col(ins_ts_col).cast(pl.Int64).alias("event_utc"),
                    pl.col("available_utc").cast(pl.Int64),
                    pl.col("units").cast(pl.Float64),
                    pl.col("delivery_reason").cast(pl.Utf8),
                    pl.col("source_name").cast(pl.Utf8),
                    pl.lit(False).alias("is_schedule_proxy"),
                ]
            )
            unified_ins = pl.concat([ap_norm, g_add_df]).sort("event_utc")
            _atomic_write_parquet(
                unified_ins, out_p / "insulin_unified.parquet"
            )

    # Preserve Apple Health canonical CGM unchanged
    _atomic_write_parquet(cgm_ap, out_p / "cgm.parquet")
    manifest = {
        "dataset_version": SCHEMA_VERSION,
        "apple_source_dir": str(ap),
        "glooko_manifest": glooko_parsed["manifest"],
        "alignment": {
            k: v
            for k, v in align.items()
            if k not in ("aligned_utc", "ambiguous_mask")
        },
        "apple_cgm_count": cgm_ap.height,
        "apple_insulin_count": ins_ap.height,
        "glooko_bolus_added_count": g_bolus_added,
        "actual_automated_basal_completeness": "PARTIAL_UNKNOWN_OMNIPOD5",
    }
    _atomic_write_json(out_p / "reconciliation_manifest.json", manifest)
    return manifest
