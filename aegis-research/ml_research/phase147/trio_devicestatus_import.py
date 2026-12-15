"""Offline parser & comparison contract for Nightscout Trio devicestatus.

Reads owner-exported Nightscout devicestatus JSON (produced by Trio's
NightscoutStatus -> OpenAPSStatus -> Determination -> predBGs contract)
without modifying Trio or accessing the active phone container.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

TRIO_CURVE_FAMILIES: tuple[str, ...] = ("IOB", "ZT", "COB", "UAM")
MAX_HORIZON_STEPS = 48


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


def parse_trio_devicestatus_records(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Parse Nightscout devicestatus records into 48-step curve arrays."""
    if not isinstance(records, list):
        raise ValueError("devicestatus payload must be a JSON list")

    by_origin: dict[int, dict[str, Any]] = {}
    versions: set[str] = set()

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"Malformed record at index {idx}")
        openaps = rec.get("openaps")
        if not isinstance(openaps, dict):
            continue
        det = openaps.get("enacted") or openaps.get("suggested")
        if not isinstance(det, dict):
            continue

        ts_raw = (
            det.get("timestamp")
            or det.get("deliverAt")
            or rec.get("created_at")
        )
        origin_utc = _parse_iso_utc(ts_raw)
        if origin_utc <= 0:
            raise ValueError(f"Non-positive origin timestamp: {origin_utc}")

        pred_bgs = det.get("predBGs")
        if pred_bgs is None:
            continue
        if not isinstance(pred_bgs, dict):
            raise ValueError(f"Malformed predBGs at origin {origin_utc}")

        curves: dict[str, np.ndarray] = {}
        for fam in TRIO_CURVE_FAMILIES:
            arr = np.full(MAX_HORIZON_STEPS, np.nan, dtype=np.float64)
            vals = pred_bgs.get(fam)
            if vals is not None:
                if not isinstance(vals, list):
                    raise ValueError(f"Malformed {fam} curve at {origin_utc}")
                for step, v in enumerate(vals[:MAX_HORIZON_STEPS]):
                    if v is not None:
                        fv = float(v)
                        if not np.isfinite(fv):
                            raise ValueError(
                                f"Nonfinite prediction in {fam} at {origin_utc}"
                            )
                        arr[step] = fv
            curves[fam] = arr

        if origin_utc in by_origin:
            prev = by_origin[origin_utc]
            conflict = any(
                not np.array_equal(prev["curves"][f], curves[f], equal_nan=True)
                for f in TRIO_CURVE_FAMILIES
            )
            raise ValueError(
                f"{'Conflicting' if conflict else 'Duplicate'} "
                f"devicestatus record at origin {origin_utc}"
            )

        ver = str(openaps.get("version") or "unknown")
        versions.add(ver)
        by_origin[origin_utc] = {
            "origin_utc": origin_utc,
            "origin_bg": (
                None if det.get("bg") is None else float(det["bg"])
            ),
            "version": ver,
            "curves": curves,
        }

    origins = np.asarray(sorted(by_origin.keys()), dtype=np.int64)
    n = int(origins.size)
    out_curves = {
        fam: np.full((n, MAX_HORIZON_STEPS), np.nan, dtype=np.float64)
        for fam in TRIO_CURVE_FAMILIES
    }
    for i, o in enumerate(origins):
        for fam in TRIO_CURVE_FAMILIES:
            out_curves[fam][i] = by_origin[int(o)]["curves"][fam]

    return {
        "origins_utc": origins,
        "curves": out_curves,
        "versions": sorted(versions),
        "n_origins": n,
    }


def load_trio_devicestatus_file(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return parse_trio_devicestatus_records(data)


def align_trio_forecasts_for_evaluation(
    parsed: dict[str, Any],
    eval_origins: np.ndarray,
    *,
    max_lag_sec: int = 0,
) -> dict[str, Any]:
    """Align each Trio curve family separately to eval_origins.

    Never pools curves across families as independent observations.
    """
    src_o = np.asarray(parsed["origins_utc"], dtype=np.int64)
    tgt_o = np.asarray(eval_origins, dtype=np.int64)
    n_tgt = int(tgt_o.size)
    aligned = {
        fam: np.full((n_tgt, MAX_HORIZON_STEPS), np.nan, dtype=np.float64)
        for fam in TRIO_CURVE_FAMILIES
    }
    matched = np.zeros(n_tgt, dtype=bool)

    if src_o.size > 0 and n_tgt > 0:
        pos = np.searchsorted(src_o, tgt_o, side="right") - 1
        for i, p in enumerate(pos):
            if p >= 0 and (int(tgt_o[i]) - int(src_o[p])) <= max_lag_sec:
                matched[i] = True
                for fam in TRIO_CURVE_FAMILIES:
                    aligned[fam][i] = parsed["curves"][fam][p]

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
        "eval_origins": tgt_o,
        "matched_origin_mask": matched,
        "n_matched_origins": int(np.sum(matched)),
        "curves": aligned,
        "availability_by_family": availability_by_family,
    }
