"""Offline parser & comparison contract for Nightscout Trio devicestatus.

Reads owner-exported Nightscout devicestatus JSON (produced by Trio's
NightscoutStatus -> OpenAPSStatus -> Determination -> predBGs contract)
without modifying Trio or accessing the active phone container.

Verified Trio horizon convention (ForecastGenerator+Forecasts.swift):
- predBGs[family][0] is startingGlucose (t + 0 min, current BG).
- predBGs[family][k] for k >= 1 is the forecast at t + 5*k min.
  Therefore future 5m..240m steps (48 steps: +5m .. +240m) map from
  predBGs[1:49]; truncated curves leave trailing horizons as NaN.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

TRIO_CURVE_FAMILIES: tuple[str, ...] = ("IOB", "ZT", "COB", "UAM")
DETERMINATION_TYPES: tuple[str, ...] = ("enacted", "suggested")
MAX_HORIZON_STEPS = 48  # +5m .. +240m


def _parse_iso_utc(raw: Any) -> int:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Invalid timestamp: {raw!r}")
    txt = raw.strip()
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    dt = datetime.fromisoformat(txt)
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp missing timezone: {raw!r}")
    return int(round(dt.timestamp()))


def _parse_optional_iso_utc(raw: Any) -> int | None:
    if raw is None:
        return None
    return _parse_iso_utc(raw)


def _extract_det_record(
    det: dict[str, Any],
    *,
    det_type: str,
    device: str,
    version: str,
    upload_utc: int | None,
    raw_upload_str: str | None = None,
    record_id: str | None = None,
) -> dict[str, Any] | None:
    pred_bgs = det.get("predBGs")
    if pred_bgs is None:
        return None
    if not isinstance(pred_bgs, dict):
        raise ValueError(f"Malformed predBGs in {det_type}")

    raw_ts = det.get("timestamp")
    raw_deliver = det.get("deliverAt")
    creation_utc = _parse_optional_iso_utc(raw_ts)
    deliver_at_utc = _parse_optional_iso_utc(raw_deliver)
    det_id = str(det.get("id") or record_id or "") or None
    if creation_utc is not None:
        origin_utc = creation_utc
        ts_source = "creation_timestamp"
    elif deliver_at_utc is not None:
        origin_utc = deliver_at_utc
        ts_source = "deliver_at"
    elif upload_utc is not None:
        origin_utc = upload_utc
        ts_source = "upload_created_at_fallback"
    else:
        raise ValueError(f"Missing all timestamps in {det_type}")

    if origin_utc <= 0:
        raise ValueError(f"Non-positive origin timestamp: {origin_utc}")

    curves: dict[str, np.ndarray] = {}
    t0_bg: dict[str, float | None] = {}
    for fam in TRIO_CURVE_FAMILIES:
        arr = np.full(MAX_HORIZON_STEPS, np.nan, dtype=np.float64)
        vals = pred_bgs.get(fam)
        t0_val: float | None = None
        if vals is not None:
            if not isinstance(vals, list) or len(vals) == 0:
                raise ValueError(f"Malformed/empty {fam} curve at {origin_utc}")
            for raw_idx, v in enumerate(vals[: MAX_HORIZON_STEPS + 1]):
                if v is None:
                    continue
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError(
                        f"Non-numeric {fam}[{raw_idx}] at {origin_utc}"
                    )
                fv = float(v)
                if not np.isfinite(fv):
                    raise ValueError(
                        f"Nonfinite prediction in {fam} at {origin_utc}"
                    )
                if raw_idx == 0:
                    t0_val = fv  # t + 0 min (startingGlucose)
                else:
                    arr[raw_idx - 1] = fv  # step k-1 => +5*k min
        curves[fam] = arr
        t0_bg[fam] = t0_val

    raw_bg = det.get("bg")
    origin_bg = None if raw_bg is None else float(raw_bg)
    if origin_bg is not None and not np.isfinite(origin_bg):
        raise ValueError(f"Nonfinite origin bg at {origin_utc}")

    return {
        "determination_id": det_id,
        "determination_type": det_type,
        "origin_utc": origin_utc,
        "timestamp_source": ts_source,
        "creation_utc": creation_utc,
        "deliver_at_utc": deliver_at_utc,
        "upload_utc": upload_utc,
        "raw_timestamp_str": raw_ts if isinstance(raw_ts, str) else None,
        "raw_deliver_at_str": (
            raw_deliver if isinstance(raw_deliver, str) else None
        ),
        "raw_upload_str": (
            raw_upload_str if isinstance(raw_upload_str, str) else None
        ),
        "origin_bg": origin_bg,
        "t0_curve_bg": t0_bg,
        "device": device,
        "version": version,
        "curves": curves,
    }


def parse_trio_devicestatus_records(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Parse Nightscout devicestatus JSON keeping enacted/suggested separate."""
    if not isinstance(records, list):
        raise ValueError("devicestatus payload must be a JSON list")

    buckets: dict[str, dict[int, dict[str, Any]]] = {
        dt: {} for dt in DETERMINATION_TYPES
    }
    dedup_counts: dict[str, int] = {dt: 0 for dt in DETERMINATION_TYPES}
    quarantined_top_level_count = 0
    versions: set[str] = set()
    devices: set[str] = set()

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"Malformed record at index {idx}")
        openaps = rec.get("openaps")
        if not isinstance(openaps, dict):
            continue
        # Top-level openaps.iob / pump / uploader reflect upload-time state
        # on backfilled records and MUST never be attached to historical ones.
        if "iob" in openaps or "pump" in rec:
            quarantined_top_level_count += 1
        raw_up = rec.get("created_at")
        upload_utc = _parse_optional_iso_utc(raw_up)
        rec_id = str(rec.get("_id") or "") or None
        device = str(rec.get("device") or "unknown")
        version = str(openaps.get("version") or "unknown")

        for dt in DETERMINATION_TYPES:
            det = openaps.get(dt)
            if det is None:
                continue
            if not isinstance(det, dict):
                raise ValueError(f"Malformed {dt} object at index {idx}")
            parsed = _extract_det_record(
                det,
                det_type=dt,
                device=device,
                version=version,
                upload_utc=upload_utc,
                raw_upload_str=raw_up if isinstance(raw_up, str) else None,
                record_id=rec_id,
            )
            if parsed is None:
                continue
            versions.add(version)
            devices.add(device)
            o_utc = parsed["origin_utc"]
            if o_utc in buckets[dt]:
                prev = buckets[dt][o_utc]
                same_curves = all(
                    np.array_equal(
                        prev["curves"][f], parsed["curves"][f], equal_nan=True
                    )
                    for f in TRIO_CURVE_FAMILIES
                )
                same_meta = (
                    prev["origin_bg"] == parsed["origin_bg"]
                    and prev["t0_curve_bg"] == parsed["t0_curve_bg"]
                    and prev["version"] == parsed["version"]
                    and prev["device"] == parsed["device"]
                )
                if not (same_curves and same_meta):
                    raise ValueError(
                        f"Conflicting {dt} devicestatus at origin {o_utc}"
                    )
                if parsed["upload_utc"] is not None and (
                    prev["upload_utc"] is None
                    or parsed["upload_utc"] < prev["upload_utc"]
                ):
                    prev["upload_utc"] = parsed["upload_utc"]
                dedup_counts[dt] += 1
            else:
                buckets[dt][o_utc] = parsed

    out_by_type: dict[str, Any] = {}
    for dt in DETERMINATION_TYPES:
        origins = np.asarray(sorted(buckets[dt].keys()), dtype=np.int64)
        n = int(origins.size)
        curves = {
            fam: np.full((n, MAX_HORIZON_STEPS), np.nan, dtype=np.float64)
            for fam in TRIO_CURVE_FAMILIES
        }
        ts_sources = []
        meta_records = []
        for i, o in enumerate(origins):
            entry = buckets[dt][int(o)]
            for fam in TRIO_CURVE_FAMILIES:
                curves[fam][i] = entry["curves"][fam]
            ts_sources.append(entry["timestamp_source"])
            meta_records.append(
                {
                    "determination_id": entry["determination_id"],
                    "origin_utc": entry["origin_utc"],
                    "timestamp_source": entry["timestamp_source"],
                    "creation_utc": entry["creation_utc"],
                    "deliver_at_utc": entry["deliver_at_utc"],
                    "upload_utc": entry["upload_utc"],
                    "raw_timestamp_str": entry["raw_timestamp_str"],
                    "raw_deliver_at_str": entry["raw_deliver_at_str"],
                    "raw_upload_str": entry["raw_upload_str"],
                    "device": entry["device"],
                    "version": entry["version"],
                }
            )
        out_by_type[dt] = {
            "origins_utc": origins,
            "curves": curves,
            "timestamp_sources": ts_sources,
            "metadata": meta_records,
            "n_origins": n,
            "deduplicated_count": dedup_counts[dt],
        }

    return {
        "horizon_convention": "index0_t0_index1_5m",
        "by_determination_type": out_by_type,
        "quarantined_top_level_state_records": quarantined_top_level_count,
        "versions": sorted(versions),
        "devices": sorted(devices),
    }


def load_trio_devicestatus_file(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return parse_trio_devicestatus_records(data)


def align_trio_forecasts_for_evaluation(
    parsed: dict[str, Any],
    eval_origins: np.ndarray,
    *,
    determination_type: str = "enacted",
    max_lag_sec: int = 0,
    exclude_upload_fallback: bool = True,
) -> dict[str, Any]:
    """Align one Trio determination type separately to eval_origins.

    Requires exact origin matching by default (max_lag_sec=0) and excludes
    upload_created_at_fallback origins from primary paired evaluation.
    """
    if determination_type not in DETERMINATION_TYPES:
        raise ValueError(
            f"Unsupported determination_type: {determination_type!r}"
        )
    if max_lag_sec < 0:
        raise ValueError("max_lag_sec must be non-negative")

    bucket = parsed["by_determination_type"][determination_type]
    all_src_o = np.asarray(bucket["origins_utc"], dtype=np.int64)
    ts_sources = list(bucket["timestamp_sources"])
    if exclude_upload_fallback:
        keep_idx = np.array(
            [
                i
                for i, src in enumerate(ts_sources)
                if src != "upload_created_at_fallback"
            ],
            dtype=np.int64,
        )
    else:
        keep_idx = np.arange(all_src_o.size, dtype=np.int64)
    excluded_fallback_count = int(all_src_o.size - keep_idx.size)
    src_o = all_src_o[keep_idx]

    tgt_o = np.asarray(eval_origins, dtype=np.int64)
    n_tgt = int(tgt_o.size)
    aligned = {
        fam: np.full((n_tgt, MAX_HORIZON_STEPS), np.nan, dtype=np.float64)
        for fam in TRIO_CURVE_FAMILIES
    }
    matched = np.zeros(n_tgt, dtype=bool)
    lag_sec = np.full(n_tgt, -1, dtype=np.int64)
    matched_src_origins = np.full(n_tgt, -1, dtype=np.int64)

    if src_o.size > 0 and n_tgt > 0:
        pos = np.searchsorted(src_o, tgt_o, side="right") - 1
        for i, p in enumerate(pos):
            if p >= 0:
                lag = int(tgt_o[i]) - int(src_o[p])
                if lag <= max_lag_sec:
                    src_i = int(keep_idx[p])
                    matched[i] = True
                    lag_sec[i] = lag
                    matched_src_origins[i] = int(all_src_o[src_i])
                    for fam in TRIO_CURVE_FAMILIES:
                        aligned[fam][i] = bucket["curves"][fam][src_i]

    availability_by_family = {
        fam: {
            "n_origins_with_any_step": int(
                np.sum(np.any(np.isfinite(aligned[fam]), axis=1))
            ),
            "n_valid_cells": int(np.sum(np.isfinite(aligned[fam]))),
        }
        for fam in TRIO_CURVE_FAMILIES
    }
    return {
        "determination_type": determination_type,
        "eval_origins": tgt_o,
        "matched_origin_mask": matched,
        "matched_source_origins_utc": matched_src_origins,
        "lag_sec": lag_sec,
        "n_matched_origins": int(np.sum(matched)),
        "excluded_upload_fallback_count": excluded_fallback_count,
        "curves": aligned,
        "availability_by_family": availability_by_family,
    }


def _iso_utc(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def summarize_devicestatus_coverage(
    parsed: dict[str, Any],
    *,
    min_independent_origin_utc: int = 1_796_973_600,
) -> dict[str, Any]:
    """Summarize aggregate devicestatus coverage without raw health values."""
    by_type: dict[str, Any] = {}
    for dt in DETERMINATION_TYPES:
        bucket = parsed["by_determination_type"][dt]
        origins = np.asarray(bucket["origins_utc"], dtype=np.int64)
        post = origins[origins >= min_independent_origin_utc]
        if post.size == 0:
            by_type[dt] = {
                "n_origins_total": int(origins.size),
                "n_origins_post_boundary": 0,
                "deduplicated_count": int(bucket["deduplicated_count"]),
                "upload_fallback_count": 0,
                "earliest_origin_utc": None,
                "latest_origin_utc": None,
                "span_days": 0.0,
                "n_blocks_6h": 0,
                "n_eligible_blocks_6h": 0,
                "available_families": [],
                "per_family_horizon_steps": {},
                "upload_delay_sec": None,
                "earliest_14d_retro_utc": None,
                "earliest_28d_prosp_utc": None,
            }
            continue
        earliest = int(post.min())
        latest = int(post.max())
        span_days = round((latest - earliest) / 86_400.0, 3)
        n_blocks = int(np.unique(post // (6 * 3600)).size)
        post_mask = origins >= min_independent_origin_utc
        ts_sources = bucket["timestamp_sources"]
        meta_rows = bucket["metadata"]
        elig_mask = np.zeros(origins.size, dtype=bool)
        for i in range(origins.size):
            if not post_mask[i]:
                continue
            if ts_sources[i] == "upload_created_at_fallback":
                continue
            if any(
                np.any(np.isfinite(bucket["curves"][fam][i]))
                for fam in TRIO_CURVE_FAMILIES
            ):
                elig_mask[i] = True
        n_elig_blocks = (
            int(np.unique(origins[elig_mask] // (6 * 3600)).size)
            if np.any(elig_mask)
            else 0
        )
        fallback_cnt = int(
            sum(
                1
                for i in range(origins.size)
                if post_mask[i]
                and ts_sources[i] == "upload_created_at_fallback"
            )
        )
        delays = [
            int(meta_rows[i]["upload_utc"]) - int(meta_rows[i]["origin_utc"])
            for i in range(origins.size)
            if post_mask[i]
            and meta_rows[i]["upload_utc"] is not None
            and ts_sources[i] != "upload_created_at_fallback"
        ]
        delay_summary = (
            {
                "min": min(delays),
                "median": float(np.median(delays)),
                "max": max(delays),
            }
            if delays
            else None
        )
        per_fam_steps: dict[str, dict[str, Any]] = {}
        fams = []
        total_future_cells = 0
        for fam in TRIO_CURVE_FAMILIES:
            sub = bucket["curves"][fam][post_mask]
            counts = np.sum(np.isfinite(sub), axis=1)
            nz = counts[counts > 0]
            if nz.size > 0:
                fams.append(fam)
                fam_cells = int(np.sum(nz))
                total_future_cells += fam_cells
                per_fam_steps[fam] = {
                    "n_origins": int(nz.size),
                    "total_cells": fam_cells,
                    "min_steps": int(nz.min()),
                    "median_steps": float(np.median(nz)),
                    "max_steps": int(nz.max()),
                }
        backfilled_cnt = int(sum(1 for d in delays if d > 300))
        retro_utc = earliest + 14 * 86_400
        prosp_utc = earliest + 28 * 86_400
        by_type[dt] = {
            "n_origins_total": int(origins.size),
            "n_origins_post_boundary": int(post.size),
            "deduplicated_count": int(bucket["deduplicated_count"]),
            "upload_fallback_count": fallback_cnt,
            "backfilled_delay_gt_300s_count": backfilled_cnt,
            "total_future_cells": total_future_cells,
            "earliest_origin_utc": earliest,
            "earliest_origin_iso": _iso_utc(earliest),
            "latest_origin_utc": latest,
            "latest_origin_iso": _iso_utc(latest),
            "span_days": span_days,
            "n_blocks_6h": n_blocks,
            "n_eligible_blocks_6h": n_elig_blocks,
            "available_families": fams,
            "per_family_horizon_steps": per_fam_steps,
            "upload_delay_sec": delay_summary,
            "earliest_14d_retro_utc": retro_utc,
            "earliest_14d_retro_iso": _iso_utc(retro_utc),
            "earliest_28d_prosp_utc": prosp_utc,
            "earliest_28d_prosp_iso": _iso_utc(prosp_utc),
        }
    return {
        "horizon_convention": parsed["horizon_convention"],
        "min_independent_origin_utc": min_independent_origin_utc,
        "quarantined_top_level_state_records": parsed[
            "quarantined_top_level_state_records"
        ],
        "versions": parsed["versions"],
        "by_determination_type": by_type,
    }


def summarize_nightscout_entries_and_treatments(
    entries_path: Path,
    treatments_path: Path,
) -> dict[str, Any]:
    """Summarize aggregate Nightscout entries & treatments completeness."""
    entries = json.loads(entries_path.read_text(encoding="utf-8"))
    treatments = json.loads(treatments_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not isinstance(treatments, list):
        raise ValueError("entries and treatments must be JSON lists")

    entry_ts: list[int] = []
    valid_sgv = 0
    for rec in entries:
        if not isinstance(rec, dict):
            continue
        ts = _parse_optional_iso_utc(rec.get("dateString"))
        if ts is None and isinstance(rec.get("date"), (int, float)):
            ts = int(round(float(rec["date"]) / 1000.0))
        if ts is not None:
            entry_ts.append(ts)
        sgv = rec.get("sgv")
        if isinstance(sgv, (int, float)) and np.isfinite(float(sgv)):
            valid_sgv += 1

    by_event_type: dict[str, int] = {}
    treat_ts: list[int] = []
    for rec in treatments:
        if not isinstance(rec, dict):
            continue
        et = str(rec.get("eventType") or "unknown")
        by_event_type[et] = by_event_type.get(et, 0) + 1
        ts = _parse_optional_iso_utc(
            rec.get("created_at") or rec.get("timestamp")
        )
        if ts is not None:
            treat_ts.append(ts)

    return {
        "entries": {
            "total_records": len(entries),
            "valid_finite_sgv": valid_sgv,
            "unique_timestamps": len(set(entry_ts)),
            "earliest_iso": _iso_utc(min(entry_ts)) if entry_ts else None,
            "latest_iso": _iso_utc(max(entry_ts)) if entry_ts else None,
        },
        "treatments": {
            "total_records": len(treatments),
            "by_event_type": dict(sorted(by_event_type.items())),
            "earliest_iso": _iso_utc(min(treat_ts)) if treat_ts else None,
            "latest_iso": _iso_utc(max(treat_ts)) if treat_ts else None,
        },
    }


def audit_origin_grid_and_blocks(
    parsed: dict[str, Any],
    entries_path: Path,
    *,
    max_cgm_lag_sec: int = 300,
) -> dict[str, Any]:
    """Metadata-only check of Trio origins vs CGM timestamps and 6h blocks."""
    entries = json.loads(entries_path.read_text(encoding="utf-8"))
    cgm_ts_list: list[int] = []
    for rec in entries:
        if not isinstance(rec, dict):
            continue
        ts = _parse_optional_iso_utc(rec.get("dateString"))
        if ts is None and isinstance(rec.get("date"), (int, float)):
            ts = int(round(float(rec["date"]) / 1000.0))
        if ts is not None:
            cgm_ts_list.append(ts)
    cgm_ts = np.asarray(sorted(set(cgm_ts_list)), dtype=np.int64)

    by_type: dict[str, Any] = {}
    for dt in DETERMINATION_TYPES:
        bucket = parsed["by_determination_type"][dt]
        origins = np.asarray(bucket["origins_utc"], dtype=np.int64)
        ts_sources = bucket["timestamp_sources"]
        exact_cgm = 0
        within_lag = 0
        lags: list[int] = []
        valid_mask = np.zeros(origins.size, dtype=bool)
        matured_mask = np.zeros(origins.size, dtype=bool)
        if cgm_ts.size > 0 and origins.size > 0:
            pos = np.searchsorted(cgm_ts, origins, side="right") - 1
            # 60m outcome maturity: any CGM within [o+3600-180, o+3600+180]
            pos_60 = np.searchsorted(cgm_ts, origins + 3600, side="left")
            for i, p in enumerate(pos):
                if p >= 0:
                    lag = int(origins[i] - cgm_ts[p])
                    if lag == 0:
                        exact_cgm += 1
                    if 0 <= lag <= max_cgm_lag_sec:
                        within_lag += 1
                        lags.append(lag)
                has_fc = ts_sources[i] != "upload_created_at_fallback" and any(
                    np.any(np.isfinite(bucket["curves"][f][i]))
                    for f in TRIO_CURVE_FAMILIES
                )
                valid_mask[i] = has_fc
                p60 = int(pos_60[i])
                has_60 = False
                for cand in (p60 - 1, p60):
                    if 0 <= cand < cgm_ts.size and abs(
                        int(cgm_ts[cand]) - int(origins[i] + 3600)
                    ) <= 180:
                        has_60 = True
                matured_mask[i] = has_60

        paired_mask = valid_mask & matured_mask
        by_type[dt] = {
            "n_origins": int(origins.size),
            "exact_cgm_timestamp_matches": exact_cgm,
            "cgm_lag_0_to_300s_matches": within_lag,
            "cgm_to_forecast_lag_sec": (
                {
                    "min": min(lags),
                    "median": float(np.median(lags)),
                    "max": max(lags),
                }
                if lags
                else None
            ),
            "occupied_6h_blocks": (
                int(np.unique(origins // 21600).size) if origins.size else 0
            ),
            "valid_trio_forecast_6h_blocks": (
                int(np.unique(origins[valid_mask] // 21600).size)
                if np.any(valid_mask)
                else 0
            ),
            "matured_outcome_6h_blocks": (
                int(np.unique(origins[matured_mask] // 21600).size)
                if np.any(matured_mask)
                else 0
            ),
            "comparable_paired_6h_blocks": (
                int(np.unique(origins[paired_mask] // 21600).size)
                if np.any(paired_mask)
                else 0
            ),
        }

    # Compare suggested vs enacted curves where timestamps are within 60s
    sug = parsed["by_determination_type"]["suggested"]
    ena = parsed["by_determination_type"]["enacted"]
    so = np.asarray(sug["origins_utc"], dtype=np.int64)
    eo = np.asarray(ena["origins_utc"], dtype=np.int64)
    paired_se = 0
    identical_se = 0
    se_deltas: list[int] = []
    if so.size > 0 and eo.size > 0:
        pos = np.searchsorted(so, eo, side="right") - 1
        for i, p in enumerate(pos):
            if p >= 0 and int(eo[i] - so[p]) <= 60:
                paired_se += 1
                se_deltas.append(int(eo[i] - so[p]))
                if all(
                    np.array_equal(
                        ena["curves"][f][i], sug["curves"][f][p], equal_nan=True
                    )
                    for f in TRIO_CURVE_FAMILIES
                ):
                    identical_se += 1

    return {
        "by_determination_type": by_type,
        "suggested_vs_enacted": {
            "paired_within_60s": paired_se,
            "identical_curves": identical_se,
            "differing_curves": paired_se - identical_se,
            "enacted_minus_suggested_sec": (
                {
                    "min": min(se_deltas),
                    "median": float(np.median(se_deltas)),
                    "max": max(se_deltas),
                }
                if se_deltas
                else None
            ),
        },
    }


def check_devicestatus_pagination(
    records: list[dict[str, Any]],
    *,
    requested_count: int | None = None,
) -> dict[str, Any]:
    """Check whether a Nightscout devicestatus export hit its page limit."""
    n = len(records)
    truncated = requested_count is not None and n >= requested_count
    return {
        "record_count": n,
        "requested_count": requested_count,
        "possibly_truncated": truncated,
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description="Verify Nightscout devicestatus export offline."
    )
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--requested-count", type=int, default=None)
    args = p.parse_args()
    raw = json.loads(args.input.read_text(encoding="utf-8"))
    parsed = parse_trio_devicestatus_records(raw)
    summary = summarize_devicestatus_coverage(parsed)
    summary["pagination"] = check_devicestatus_pagination(
        raw, requested_count=args.requested_count
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
