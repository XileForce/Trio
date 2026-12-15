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

import json
from datetime import datetime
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
) -> dict[str, Any] | None:
    pred_bgs = det.get("predBGs")
    if pred_bgs is None:
        return None
    if not isinstance(pred_bgs, dict):
        raise ValueError(f"Malformed predBGs in {det_type}")

    creation_utc = _parse_optional_iso_utc(det.get("timestamp"))
    deliver_at_utc = _parse_optional_iso_utc(det.get("deliverAt"))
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
        "determination_type": det_type,
        "origin_utc": origin_utc,
        "timestamp_source": ts_source,
        "creation_utc": creation_utc,
        "deliver_at_utc": deliver_at_utc,
        "upload_utc": upload_utc,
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
    versions: set[str] = set()
    devices: set[str] = set()

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"Malformed record at index {idx}")
        openaps = rec.get("openaps")
        if not isinstance(openaps, dict):
            continue
        upload_utc = _parse_optional_iso_utc(rec.get("created_at"))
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
                    "origin_utc": entry["origin_utc"],
                    "timestamp_source": entry["timestamp_source"],
                    "creation_utc": entry["creation_utc"],
                    "deliver_at_utc": entry["deliver_at_utc"],
                    "upload_utc": entry["upload_utc"],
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
) -> dict[str, Any]:
    """Align one Trio determination type separately to eval_origins.

    Requires exact origin matching by default (max_lag_sec=0). Lagged matches
    are only allowed when max_lag_sec > 0 and return explicit lag_sec values
    so downstream targets can be aligned to the actual forecast origin.
    """
    if determination_type not in DETERMINATION_TYPES:
        raise ValueError(
            f"Unsupported determination_type: {determination_type!r}"
        )
    if max_lag_sec < 0:
        raise ValueError("max_lag_sec must be non-negative")

    bucket = parsed["by_determination_type"][determination_type]
    src_o = np.asarray(bucket["origins_utc"], dtype=np.int64)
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
                    matched[i] = True
                    lag_sec[i] = lag
                    matched_src_origins[i] = int(src_o[p])
                    for fam in TRIO_CURVE_FAMILIES:
                        aligned[fam][i] = bucket["curves"][fam][p]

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
        "curves": aligned,
        "availability_by_family": availability_by_family,
    }
