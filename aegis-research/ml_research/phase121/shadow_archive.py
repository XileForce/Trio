"""Phase 1.21/1.22: Unified Aegis observational archive & reconciliation."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.manifest import sha256_file

SHADOW_ARCHIVE_SCHEMA = "aegis_shadow_archive_v1"
SHADOW_ARCHIVE_SCHEMA_V2 = "aegis_shadow_archive_v2"
ALLOWED_EVIDENCE_CLASSES_V2: frozenset[str] = frozenset(
    {"synthetic_fixture", "retrospective_replay", "post_freeze_replay"}
)
ALLOWED_SCENARIO_KEYS: frozenset[str] = frozenset({"IOB", "COB", "UAM", "ZT"})
PROHIBITED_RECORD_KEYS: frozenset[str] = frozenset(
    {
        "bolus_command",
        "temp_basal_command",
        "pump_action",
        "pump_command",
        "treatment_recommendation",
        "insulin_recommendation",
        "dosing_action",
        "therapy_setting_change",
        "healthkit_write",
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
    raw = json.dumps(rec, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _check_no_prohibited_keys(obj: Any) -> None:
    if isinstance(obj, dict):
        bad = PROHIBITED_RECORD_KEYS.intersection(obj.keys())
        if bad:
            raise ValueError(
                f"Prohibited treatment/HealthKit keys in record: {bad}"
            )
        for v in obj.values():
            _check_no_prohibited_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _check_no_prohibited_keys(item)


def _is_finite_num(v: Any) -> bool:
    return (
        isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(float(v))
    )


def _validate_scenarios(nat: Any) -> None:
    if not isinstance(nat, dict):
        raise ValueError(
            "native_trio_scenarios must be a dict keyed by scenario"
        )
    for k in nat:
        if k not in ALLOWED_SCENARIO_KEYS:
            raise ValueError(f"Unsupported native Trio scenario key: {k}")


def validate_record_v2(rec: dict[str, Any]) -> None:
    """Strict typed schema validation for aegis_shadow_archive_v2."""
    req = (
        "record_id",
        "origin_utc",
        "input_cutoff_utc",
        "generated_utc",
        "recorded_utc",
        "model_identity",
        "freeze_receipt_sha256",
        "feature_contract_id",
        "calibration_identity",
        "supported_horizons_min",
        "forecast_units",
        "ml_forecasts",
        "forecast_availability",
        "uncertainty",
        "native_trio_scenarios",
        "inference_perf_ms",
        "evidence_classification",
    )
    missing = [k for k in req if k not in rec]
    if missing:
        raise ValueError(f"Archive v2 record missing keys: {missing}")
    _check_no_prohibited_keys(rec)

    for str_k in (
        "record_id",
        "model_identity",
        "freeze_receipt_sha256",
        "feature_contract_id",
        "calibration_identity",
    ):
        val = rec[str_k]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Archive v2 invalid non-empty string: {str_k}")

    if rec["forecast_units"] != "mg/dL":
        raise ValueError(f"Unsupported forecast_units: {rec['forecast_units']}")

    ev_cls = rec["evidence_classification"]
    if ev_cls not in ALLOWED_EVIDENCE_CLASSES_V2:
        raise ValueError(
            f"Unsupported or unauthorized evidence_classification: {ev_cls}"
        )

    for ts_k in (
        "input_cutoff_utc",
        "origin_utc",
        "generated_utc",
        "recorded_utc",
    ):
        if not isinstance(rec[ts_k], int) or isinstance(rec[ts_k], bool):
            raise ValueError(f"Archive v2 timestamp must be int: {ts_k}")
    t_cut = rec["input_cutoff_utc"]
    t_org = rec["origin_utc"]
    t_gen = rec["generated_utc"]
    t_rec = rec["recorded_utc"]
    if not (t_cut <= t_org <= t_gen <= t_rec):
        raise ValueError(
            "Invalid timestamp ordering: require "
            "input_cutoff_utc <= origin_utc <= generated_utc <= recorded_utc"
        )

    horizons = rec["supported_horizons_min"]
    if (
        not isinstance(horizons, list)
        or not horizons
        or not all(
            isinstance(h, int)
            and not isinstance(h, bool)
            and 5 <= h <= 240
            and h % 5 == 0
            for h in horizons
        )
    ):
        raise ValueError(f"Unsupported supported_horizons_min: {horizons}")

    ml_fc = rec["ml_forecasts"]
    if not isinstance(ml_fc, dict) or not ml_fc:
        raise ValueError("ml_forecasts must be a non-empty dict")
    for h_key, h_val in ml_fc.items():
        if h_val is not None and not _is_finite_num(h_val):
            raise ValueError(f"Non-finite ml_forecasts[{h_key}]: {h_val}")

    unc = rec["uncertainty"]
    if not isinstance(unc, dict):
        raise ValueError("uncertainty must be a dict")
    if all(k in unc for k in ("low", "point", "high")):
        lo, pt, hi = unc["low"], unc["point"], unc["high"]
        if not (
            _is_finite_num(lo) and _is_finite_num(pt) and _is_finite_num(hi)
        ):
            raise ValueError("Non-finite uncertainty bounds")
        if not (float(lo) <= float(pt) <= float(hi)):
            raise ValueError(f"Inverted uncertainty bounds: {lo}, {pt}, {hi}")
    for h_key, bnd in unc.items():
        if isinstance(bnd, dict) and all(
            k in bnd for k in ("low", "point", "high")
        ):
            lo, pt, hi = bnd["low"], bnd["point"], bnd["high"]
            if not (
                _is_finite_num(lo) and _is_finite_num(pt) and _is_finite_num(hi)
            ):
                raise ValueError(f"Non-finite uncertainty[{h_key}]")
            if not (float(lo) <= float(pt) <= float(hi)):
                raise ValueError(f"Inverted uncertainty[{h_key}] bounds")

    _validate_scenarios(rec["native_trio_scenarios"])
    if not _is_finite_num(rec["inference_perf_ms"]):
        raise ValueError("inference_perf_ms must be finite")


def _validate_record(rec: dict[str, Any], *, schema_version: str) -> None:
    if schema_version == SHADOW_ARCHIVE_SCHEMA_V2:
        validate_record_v2(rec)
        return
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
    _check_no_prohibited_keys(rec)
    _validate_scenarios(rec["native_trio_scenarios"])


def export_shadow_archive(
    archive_dir: Path,
    records: list[dict[str, Any]],
    *,
    snapshot_id: str,
    schema_version: str = SHADOW_ARCHIVE_SCHEMA,
    compress: bool = True,
    max_records: int = 100_000,
    max_bytes: int = 64 * 1024 * 1024,
) -> dict[str, Any]:
    """Write .jsonl/.jsonl.gz archive + fail-closed manifest."""
    if len(records) > max_records:
        raise ValueError(f"Record count {len(records)} exceeds {max_records}")
    adir = Path(archive_dir).resolve()
    adir.mkdir(parents=True, exist_ok=True)
    seen: dict[str, str] = {}
    ordered: list[dict[str, Any]] = []
    for rec in sorted(
        records, key=lambda r: (int(r["origin_utc"]), str(r["record_id"]))
    ):
        _validate_record(rec, schema_version=schema_version)
        rid = str(rec["record_id"])
        dig = _record_digest(rec)
        if rid in seen:
            if seen[rid] != dig:
                raise ValueError(f"Conflicting duplicate record_id: {rid}")
            continue
        seen[rid] = dig
        ordered.append(rec)

    if compress:
        data_p = adir / "shadow_forecasts.jsonl.gz"
        tmp_p = adir / "shadow_forecasts.jsonl.gz.tmp"
        with gzip.open(tmp_p, "wt", encoding="utf-8") as f:
            for rec in ordered:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
    else:
        data_p = adir / "shadow_forecasts.jsonl"
        tmp_p = adir / "shadow_forecasts.jsonl.tmp"
        with open(tmp_p, "w", encoding="utf-8", newline="\n") as f:
            for rec in ordered:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
    if tmp_p.stat().st_size > max_bytes:
        tmp_p.unlink(missing_ok=True)
        raise ValueError(f"Archive exceeds max_bytes ceiling ({max_bytes})")
    os.replace(tmp_p, data_p)

    file_sha = sha256_file(data_p)
    man: dict[str, Any] = {
        "schema_version": schema_version,
        "snapshot_id": snapshot_id,
        "record_count": len(ordered),
        "record_digests": seen,
        "archive_sha256": file_sha,
        "healthkit_write_prohibited": True,
        "treatment_authority": False,
        "provenance_note": "self_generated_checksum_integrity_only",
    }
    if compress:
        man["archive_gz_sha256"] = file_sha
    _atomic_json(adir / "archive_manifest.json", man)
    return man


def verify_shadow_archive(archive_dir: Path) -> list[dict[str, Any]]:
    """Verify file checksum, per-record digests, inventory, and invariants."""
    adir = Path(archive_dir).resolve()
    man = json.loads(
        (adir / "archive_manifest.json").read_text(encoding="utf-8")
    )
    schema = man.get("schema_version")
    if schema not in {SHADOW_ARCHIVE_SCHEMA, SHADOW_ARCHIVE_SCHEMA_V2}:
        raise ValueError(f"Unsupported shadow archive schema_version: {schema}")
    if man.get("healthkit_write_prohibited") is not True:
        raise ValueError("Archive missing healthkit_write_prohibited invariant")
    if man.get("treatment_authority") is not False:
        raise ValueError("Archive missing treatment_authority=False invariant")

    digests = man.get("record_digests")
    if not isinstance(digests, dict):
        raise ValueError("Archive manifest missing record_digests dict")

    gz_p = adir / "shadow_forecasts.jsonl.gz"
    raw_p = adir / "shadow_forecasts.jsonl"
    if "archive_gz_sha256" in man or (gz_p.is_file() and not raw_p.is_file()):
        data_p = gz_p
        exp_sha = man.get("archive_gz_sha256") or man.get("archive_sha256")
        if sha256_file(data_p) != exp_sha:
            raise ValueError("Shadow archive gzip checksum mismatch")
        opener = lambda p: gzip.open(p, "rt", encoding="utf-8")  # noqa: E731
    else:
        data_p = raw_p
        exp_sha = man.get("archive_sha256")
        if not data_p.is_file() or sha256_file(data_p) != exp_sha:
            raise ValueError("Shadow archive checksum mismatch")
        opener = lambda p: open(p, "r", encoding="utf-8")  # noqa: E731

    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with opener(data_p) as f:
        for line in f:
            line_str = line.rstrip("\r\n")
            if not line_str.strip():
                continue
            rec = json.loads(line_str)
            _validate_record(rec, schema_version=schema)
            rid = str(rec["record_id"])
            if rid in seen_ids:
                raise ValueError(f"Duplicate record_id in archive: {rid}")
            seen_ids.add(rid)
            if rid not in digests:
                raise ValueError(f"Missing digest entry for record_id: {rid}")
            raw_dig = hashlib.sha256(line_str.encode("utf-8")).hexdigest()
            if raw_dig != digests[rid] and _record_digest(rec) != digests[rid]:
                raise ValueError(f"Record digest mismatch for record_id: {rid}")
            out.append(rec)

    if len(out) != int(man.get("record_count", -1)):
        raise ValueError("Shadow archive record count mismatch")
    if seen_ids != set(digests.keys()):
        raise ValueError("Shadow archive record_digests inventory mismatch")
    return out


def publish_archive_generation(
    root_dir: Path,
    records: list[dict[str, Any]],
    *,
    snapshot_id: str,
    schema_version: str = SHADOW_ARCHIVE_SCHEMA_V2,
    compress: bool = True,
    max_records: int = 100_000,
    max_bytes: int = 64 * 1024 * 1024,
) -> dict[str, Any]:
    """Publish a new immutable archive generation atomically."""
    rdir = Path(root_dir).resolve()
    rdir.mkdir(parents=True, exist_ok=True)
    for stale in rdir.glob(".tmp_gen_*"):
        if stale.is_dir():
            shutil.rmtree(stale, ignore_errors=True)

    existing_gens = sorted(
        int(p.name[4:])
        for p in rdir.iterdir()
        if p.is_dir() and p.name.startswith("gen_") and p.name[4:].isdigit()
    )
    next_idx = (existing_gens[-1] + 1) if existing_gens else 1
    gen_name = f"gen_{next_idx:04d}"
    tmp_dir = rdir / f".tmp_{gen_name}"
    final_dir = rdir / gen_name
    man = export_shadow_archive(
        tmp_dir,
        records,
        snapshot_id=snapshot_id,
        schema_version=schema_version,
        compress=compress,
        max_records=max_records,
        max_bytes=max_bytes,
    )
    os.replace(tmp_dir, final_dir)
    man["generation"] = gen_name
    man["generation_dir"] = str(final_dir)
    return man


def incremental_merge_archives(
    base_dir: Path, new_records: list[dict[str, Any]], *, snapshot_id: str
) -> dict[str, Any]:
    """Merge new records into existing verified archive without mutating."""
    existing = verify_shadow_archive(base_dir)
    return export_shadow_archive(
        base_dir, existing + list(new_records), snapshot_id=snapshot_id
    )


def _match_obs(
    ev: np.ndarray, val: np.ndarray, target_t: int
) -> tuple[int | None, float | None]:
    if ev.size == 0:
        return None, None
    idx = int(np.searchsorted(ev, target_t))
    best_cand = None
    best_dist = 151
    for cand in (idx, idx - 1):
        if 0 <= cand < ev.size:
            dist = abs(int(ev[cand]) - target_t)
            if dist <= 150 and dist < best_dist:
                best_dist = dist
                best_cand = cand
    if best_cand is None:
        return None, None
    return int(ev[best_cand]), float(val[best_cand])


def reconcile_archive_with_outcomes(
    archive_dir: Path,
    cgm_tbl: dict[str, list[Any]],
    *,
    horizon_min: int = 60,
    horizons_min: list[int] | None = None,
) -> dict[str, Any]:
    """Reconcile immutable forecasts with CGM into a separate JSON file."""
    adir = Path(archive_dir).resolve()
    recs = verify_shadow_archive(adir)
    man = json.loads(
        (adir / "archive_manifest.json").read_text(encoding="utf-8")
    )
    arch_sha = man.get("archive_sha256") or man.get("archive_gz_sha256")
    ev = np.asarray(cgm_tbl["event_utc"], dtype=np.int64)
    val = np.asarray(cgm_tbl["glucose_mgdl"], dtype=np.float64)
    if ev.size > 1 and bool(np.any(ev[1:] < ev[:-1])):
        order = np.argsort(ev, kind="mergesort")
        ev, val = ev[order], val[order]
    max_obs_utc = int(ev[-1]) if ev.size > 0 else -1

    matched: list[dict[str, Any]] = []
    traj_counts = {"complete": 0, "partial": 0, "missing": 0, "immature": 0}
    n_matured_primary = 0
    for rec in recs:
        org = int(rec["origin_utc"])
        rec_horizons = (
            list(horizons_min)
            if horizons_min is not None
            else list(rec.get("supported_horizons_min") or [horizon_min])
        )
        h_rows: dict[str, Any] = {}
        n_mat = n_miss = n_imm = 0
        for h in rec_horizons:
            target_t = org + int(h) * 60
            obs_t, obs_v = _match_obs(ev, val, target_t)
            if obs_v is not None:
                st = "mature"
                n_mat += 1
            elif max_obs_utc < target_t:
                st = "immature"
                n_imm += 1
            else:
                st = "missing"
                n_miss += 1
            h_rows[f"{h}m"] = {
                "horizon_min": int(h),
                "target_utc": target_t,
                "matched_obs_utc": obs_t,
                "observed_cgm_mgdl": obs_v,
                "outcome_status": st,
            }
        if n_mat == len(rec_horizons):
            t_st = "complete"
        elif n_mat > 0:
            t_st = "partial"
        elif n_imm == len(rec_horizons):
            t_st = "immature"
        else:
            t_st = "missing"
        traj_counts[t_st] += 1

        prim_key = f"{horizon_min}m"
        prim_obs = (
            h_rows[prim_key]["observed_cgm_mgdl"]
            if prim_key in h_rows
            else _match_obs(ev, val, org + horizon_min * 60)[1]
        )
        if prim_obs is not None:
            n_matured_primary += 1
        matched.append(
            {
                "record_id": rec["record_id"],
                "origin_utc": org,
                "evidence_classification": rec["evidence_classification"],
                "trajectory_status": t_st,
                "horizon_min": horizon_min,
                "observed_cgm_mgdl": prim_obs,
                "horizons": h_rows,
            }
        )
    out = {
        "schema_version": man["schema_version"],
        "archive_sha256": arch_sha,
        "horizon_min": horizon_min,
        "n_records": len(matched),
        "n_matured_outcomes": n_matured_primary,
        "trajectory_status_counts": traj_counts,
        "outcomes": matched,
    }
    _atomic_json(adir / "reconciled_outcomes.json", out)
    return out
