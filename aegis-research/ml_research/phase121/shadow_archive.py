"""Phase 1.21 Section 28: Standalone Aegis observational archive & export."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.manifest import sha256_file

SHADOW_ARCHIVE_SCHEMA = "aegis_shadow_archive_v1"
PROHIBITED_RECORD_KEYS: frozenset[str] = frozenset(
    {
        "bolus_command",
        "temp_basal_command",
        "pump_action",
        "treatment_recommendation",
        "healthkit_write_payload",
        "override_target",
    }
)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(tmp, path)


def _record_digest(rec: dict[str, Any]) -> str:
    raw = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_record(rec: dict[str, Any]) -> None:
    req = (
        "record_id",
        "origin_utc",
        "generated_utc",
        "model_identity",
        "freeze_receipt_sha256",
        "ml_forecasts",
        "native_trio_scenarios",
        "uncertainty",
        "input_availability",
        "inference_perf_ms",
        "evidence_classification",
    )
    missing = [k for k in req if k not in rec]
    if missing:
        raise ValueError(f"Shadow archive record missing keys: {missing}")
    bad = PROHIBITED_RECORD_KEYS.intersection(rec.keys())
    if bad:
        raise ValueError(
            f"Prohibited treatment/HealthKit keys in record: {bad}"
        )
    # Preserve separate native Trio scenario semantics (IOB, COB, UAM, ZT)
    nat = rec["native_trio_scenarios"]
    if not isinstance(nat, dict):
        raise ValueError(
            "native_trio_scenarios must be a dict keyed by scenario"
        )
    for k in nat:
        if k not in {"IOB", "COB", "UAM", "ZT"}:
            raise ValueError(f"Unsupported native Trio scenario key: {k}")


def export_shadow_archive(
    archive_dir: Path,
    records: list[dict[str, Any]],
    *,
    snapshot_id: str,
) -> dict[str, Any]:
    """Write compressed .jsonl.gz archive + fail-closed manifest."""
    adir = Path(archive_dir).resolve()
    adir.mkdir(parents=True, exist_ok=True)
    seen: dict[str, str] = {}
    ordered: list[dict[str, Any]] = []
    for rec in sorted(
        records, key=lambda r: (int(r["origin_utc"]), str(r["record_id"]))
    ):
        _validate_record(rec)
        rid = str(rec["record_id"])
        dig = _record_digest(rec)
        if rid in seen:
            if seen[rid] != dig:
                raise ValueError(f"Conflicting duplicate record_id: {rid}")
            continue
        seen[rid] = dig
        ordered.append(rec)

    gz_p = adir / "shadow_forecasts.jsonl.gz"
    tmp_gz = adir / "shadow_forecasts.jsonl.gz.tmp"
    with gzip.open(tmp_gz, "wt", encoding="utf-8") as f:
        for rec in ordered:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    os.replace(tmp_gz, gz_p)

    man = {
        "schema_version": SHADOW_ARCHIVE_SCHEMA,
        "snapshot_id": snapshot_id,
        "record_count": len(ordered),
        "record_digests": seen,
        "archive_gz_sha256": sha256_file(gz_p),
        "healthkit_write_prohibited": True,
        "treatment_authority": False,
    }
    _atomic_json(adir / "archive_manifest.json", man)
    return man


def verify_shadow_archive(archive_dir: Path) -> list[dict[str, Any]]:
    """Verify .jsonl.gz checksum, schema, and record invariants."""
    adir = Path(archive_dir).resolve()
    man = json.loads(
        (adir / "archive_manifest.json").read_text(encoding="utf-8")
    )
    if man.get("schema_version") != SHADOW_ARCHIVE_SCHEMA:
        raise ValueError("Unsupported shadow archive schema_version")
    if man.get("healthkit_write_prohibited") is not True:
        raise ValueError("Archive missing healthkit_write_prohibited invariant")
    gz_p = adir / "shadow_forecasts.jsonl.gz"
    if sha256_file(gz_p) != man.get("archive_gz_sha256"):
        raise ValueError("Shadow archive gzip checksum mismatch")
    out: list[dict[str, Any]] = []
    with gzip.open(gz_p, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                _validate_record(rec)
                out.append(rec)
    if len(out) != int(man.get("record_count", -1)):
        raise ValueError("Shadow archive record count mismatch")
    return out


def incremental_merge_archives(
    base_dir: Path, new_records: list[dict[str, Any]], *, snapshot_id: str
) -> dict[str, Any]:
    """Merge new records into verified archive without mutating originals."""
    existing = verify_shadow_archive(base_dir)
    return export_shadow_archive(
        base_dir, existing + list(new_records), snapshot_id=snapshot_id
    )


def reconcile_archive_with_outcomes(
    archive_dir: Path,
    cgm_tbl: dict[str, list[Any]],
    *,
    horizon_min: int = 60,
) -> dict[str, Any]:
    """Reconcile immutable forecasts with CGM in a separate output file."""
    adir = Path(archive_dir).resolve()
    recs = verify_shadow_archive(adir)
    ev = np.asarray(cgm_tbl["event_utc"], dtype=np.int64)
    val = np.asarray(cgm_tbl["glucose_mgdl"], dtype=np.float64)
    if ev.size > 1 and bool(np.any(ev[1:] < ev[:-1])):
        order = np.argsort(ev, kind="mergesort")
        ev, val = ev[order], val[order]

    matched: list[dict[str, Any]] = []
    for rec in recs:
        target_t = int(rec["origin_utc"]) + horizon_min * 60
        obs = None
        if ev.size > 0:
            idx = int(np.searchsorted(ev, target_t))
            for cand in (idx, idx - 1):
                if 0 <= cand < ev.size and abs(int(ev[cand]) - target_t) <= 150:
                    obs = float(val[cand])
                    break
        matched.append(
            {
                "record_id": rec["record_id"],
                "origin_utc": int(rec["origin_utc"]),
                "horizon_min": horizon_min,
                "observed_cgm_mgdl": obs,
            }
        )
    out = {
        "schema_version": SHADOW_ARCHIVE_SCHEMA,
        "horizon_min": horizon_min,
        "n_records": len(matched),
        "n_matured_outcomes": sum(
            1 for m in matched if m["observed_cgm_mgdl"] is not None
        ),
        "outcomes": matched,
    }
    _atomic_json(adir / "reconciled_outcomes.json", out)
    return out
