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


def validate_record_v2(
    rec: dict[str, Any],
    *,
    allowed_model_identities: set[str] | frozenset[str] | None = None,
) -> None:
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

    if (
        allowed_model_identities is not None
        and rec["model_identity"] not in allowed_model_identities
    ):
        raise ValueError(
            f"Unrecognized model_identity: {rec['model_identity']}"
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
        or horizons != sorted(set(horizons))
    ):
        raise ValueError(f"Unsupported supported_horizons_min: {horizons}")

    expected_keys = {f"{h}m" for h in horizons}
    ml_fc = rec["ml_forecasts"]
    if not isinstance(ml_fc, dict) or set(ml_fc.keys()) != expected_keys:
        raise ValueError(
            "ml_forecasts keys must exactly match supported_horizons_min"
        )
    avail = rec["forecast_availability"]
    if not isinstance(avail, dict) or set(avail.keys()) != expected_keys:
        raise ValueError(
            "forecast_availability keys must match supported_horizons_min"
        )

    unc = rec["uncertainty"]
    if not isinstance(unc, dict):
        raise ValueError("uncertainty must be a dict")
    if not set(unc.keys()).issubset(expected_keys | {"low", "point", "high"}):
        raise ValueError("uncertainty contains unsupported horizon keys")

    for h_key in expected_keys:
        av_flag = avail[h_key]
        if not isinstance(av_flag, bool):
            raise ValueError(f"forecast_availability[{h_key}] must be bool")
        h_val = ml_fc[h_key]
        if not av_flag:
            if h_val is not None:
                raise ValueError(
                    f"Unavailable ml_forecasts[{h_key}] must be None"
                )
            if h_key in unc and unc[h_key] is not None:
                raise ValueError(
                    f"Unavailable uncertainty[{h_key}] must be absent/None"
                )
        else:
            if not _is_finite_num(h_val):
                raise ValueError(
                    f"Available ml_forecasts[{h_key}] must be finite"
                )
            if h_key in unc and unc[h_key] is not None:
                bnd = unc[h_key]
                if not isinstance(bnd, dict) or not all(
                    k in bnd for k in ("low", "point", "high")
                ):
                    raise ValueError(f"Malformed uncertainty[{h_key}]")
                lo, pt, hi = bnd["low"], bnd["point"], bnd["high"]
                if not (
                    _is_finite_num(lo)
                    and _is_finite_num(pt)
                    and _is_finite_num(hi)
                ):
                    raise ValueError(f"Non-finite uncertainty[{h_key}]")
                if not (float(lo) <= float(pt) <= float(hi)):
                    raise ValueError(f"Inverted uncertainty[{h_key}] bounds")
                if abs(float(pt) - float(h_val)) > 1e-9:
                    raise ValueError(
                        f"uncertainty[{h_key}].point != ml_forecasts[{h_key}]"
                    )

    if all(k in unc for k in ("low", "point", "high")):
        lo, pt, hi = unc["low"], unc["point"], unc["high"]
        if not (
            _is_finite_num(lo) and _is_finite_num(pt) and _is_finite_num(hi)
        ):
            raise ValueError("Non-finite uncertainty bounds")
        if not (float(lo) <= float(pt) <= float(hi)):
            raise ValueError(f"Inverted uncertainty bounds: {lo}, {pt}, {hi}")

    _validate_scenarios(rec["native_trio_scenarios"])
    if not _is_finite_num(rec["inference_perf_ms"]):
        raise ValueError("inference_perf_ms must be finite")


def _validate_record(
    rec: dict[str, Any],
    *,
    schema_version: str,
    allowed_model_identities: set[str] | frozenset[str] | None = None,
) -> None:
    if schema_version == SHADOW_ARCHIVE_SCHEMA_V2:
        validate_record_v2(
            rec, allowed_model_identities=allowed_model_identities
        )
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


def verify_shadow_archive(
    archive_dir: Path,
    *,
    max_records: int = 100_000,
    max_bytes: int = 64 * 1024 * 1024,
    max_line_bytes: int = 1_048_576,
    allowed_model_identities: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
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
    total_bytes = 0
    with opener(data_p) as f:
        for line in f:
            line_bytes = len(line.encode("utf-8"))
            if line_bytes > max_line_bytes:
                raise ValueError("Archive line exceeds max_line_bytes")
            total_bytes += line_bytes
            if total_bytes > max_bytes:
                raise ValueError("Archive decompressed size exceeds max_bytes")
            line_str = line.rstrip("\r\n")
            if not line_str.strip():
                continue
            if len(out) >= max_records:
                raise ValueError("Archive record count exceeds max_records")
            rec = json.loads(line_str)
            _validate_record(
                rec,
                schema_version=schema,
                allowed_model_identities=allowed_model_identities,
            )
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


def merge_archive_generation(
    root_dir: Path,
    base_gen_dir: Path,
    new_records: list[dict[str, Any]],
    *,
    snapshot_id: str,
    schema_version: str = SHADOW_ARCHIVE_SCHEMA_V2,
    compress: bool = True,
    max_records: int = 100_000,
    max_bytes: int = 64 * 1024 * 1024,
) -> dict[str, Any]:
    """Verify base generation read-only and publish merged immutable gen."""
    existing = verify_shadow_archive(
        base_gen_dir, max_records=max_records, max_bytes=max_bytes
    )
    return publish_archive_generation(
        root_dir,
        existing + list(new_records),
        snapshot_id=snapshot_id,
        schema_version=schema_version,
        compress=compress,
        max_records=max_records,
        max_bytes=max_bytes,
    )


def incremental_merge_archives(
    base_dir: Path, new_records: list[dict[str, Any]], *, snapshot_id: str
) -> dict[str, Any]:
    """Legacy in-place merge for v1 backward compatibility."""
    existing = verify_shadow_archive(base_dir)
    return export_shadow_archive(
        base_dir, existing + list(new_records), snapshot_id=snapshot_id
    )


def _match_obs(
    ev: np.ndarray,
    avail: np.ndarray | None,
    val: np.ndarray,
    target_t: int,
) -> tuple[int | None, int | None, float | None]:
    if ev.size == 0:
        return None, None, None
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
        return None, None, None
    av_t = int(avail[best_cand]) if avail is not None else None
    return int(ev[best_cand]), av_t, float(val[best_cand])


def reconcile_archive_with_outcomes(
    archive_dir: Path,
    cgm_tbl: dict[str, list[Any]],
    *,
    horizon_min: int = 60,
    horizons_min: list[int] | None = None,
    source_id: str = "cgm_source",
) -> dict[str, Any]:
    """Reconcile immutable forecasts with CGM into a separate JSON file."""
    adir = Path(archive_dir).resolve()
    recs = verify_shadow_archive(adir)
    man = json.loads(
        (adir / "archive_manifest.json").read_text(encoding="utf-8")
    )
    arch_sha = man.get("archive_sha256") or man.get("archive_gz_sha256")
    ev = np.asarray(cgm_tbl["event_utc"], dtype=np.int64)
    has_avail = (
        "available_utc" in cgm_tbl and cgm_tbl["available_utc"] is not None
    )
    avail = (
        np.asarray(cgm_tbl["available_utc"], dtype=np.int64)
        if has_avail
        else None
    )
    val = np.asarray(cgm_tbl["glucose_mgdl"], dtype=np.float64)
    if avail is not None:
        if avail.shape != ev.shape:
            raise ValueError("cgm_tbl available_utc length != event_utc")
        if bool(np.any(avail < ev)):
            raise ValueError(
                "Invalid CGM availability: available_utc < event_utc"
            )
    avail_prov = (
        "verified_available_utc"
        if has_avail
        else "unverified_availability_absent"
    )
    if ev.size > 1 and bool(np.any(ev[1:] < ev[:-1])):
        order = np.argsort(ev, kind="mergesort")
        ev, val = ev[order], val[order]
        if avail is not None:
            avail = avail[order]
    max_obs_utc = int(ev[-1]) if ev.size > 0 else -1
    src_hash = hashlib.sha256(
        ev.tobytes()
        + (avail.tobytes() if avail is not None else b"NO_AVAIL")
        + val.tobytes()
    ).hexdigest()

    matched: list[dict[str, Any]] = []
    traj_counts = {"complete": 0, "partial": 0, "missing": 0, "immature": 0}
    n_matured_primary = 0
    n_scored_predictions = 0
    for rec in recs:
        org = int(rec["origin_utc"])
        supported = list(rec.get("supported_horizons_min") or [horizon_min])
        supported_set = set(supported)
        fc_avail_map = rec.get("forecast_availability") or {}
        fc_val_map = rec.get("ml_forecasts") or {}
        req_horizons = (
            list(horizons_min) if horizons_min is not None else supported
        )
        h_rows: dict[str, Any] = {}
        n_mat = n_miss = n_imm = n_sup = 0
        for h in req_horizons:
            h_key = f"{h}m"
            target_t = org + int(h) * 60
            if int(h) not in supported_set:
                h_rows[h_key] = {
                    "horizon_min": int(h),
                    "target_utc": target_t,
                    "matched_obs_utc": None,
                    "matched_available_utc": None,
                    "observed_cgm_mgdl": None,
                    "outcome_status": "unsupported_horizon",
                    "forecast_available": False,
                    "scored_prediction": False,
                }
                continue
            n_sup += 1
            fc_ok = bool(
                fc_avail_map.get(h_key, True)
                and fc_val_map.get(h_key) is not None
            )
            obs_t, av_t, obs_v = _match_obs(ev, avail, val, target_t)
            if obs_v is not None:
                if math.isfinite(obs_v) and 20.0 <= obs_v <= 600.0:
                    st = "mature"
                    n_mat += 1
                else:
                    st = "invalid_observation"
                    obs_v = None
                    n_miss += 1
            elif max_obs_utc < target_t:
                st = "immature"
                n_imm += 1
            else:
                st = "missing"
                n_miss += 1
            scored = bool(st == "mature" and fc_ok)
            if scored:
                n_scored_predictions += 1
            h_rows[h_key] = {
                "horizon_min": int(h),
                "target_utc": target_t,
                "matched_obs_utc": obs_t,
                "matched_available_utc": av_t,
                "observed_cgm_mgdl": obs_v,
                "outcome_status": st,
                "forecast_available": fc_ok,
                "scored_prediction": scored,
            }
        if n_sup > 0 and n_mat == n_sup:
            t_st = "complete"
        elif n_mat > 0:
            t_st = "partial"
        elif n_sup > 0 and n_imm == n_sup:
            t_st = "immature"
        else:
            t_st = "missing"
        traj_counts[t_st] += 1

        prim_key = f"{horizon_min}m"
        prim_obs = None
        if (
            prim_key in h_rows
            and h_rows[prim_key]["outcome_status"] == "mature"
        ):
            prim_obs = h_rows[prim_key]["observed_cgm_mgdl"]
            n_matured_primary += 1
        elif horizon_min in supported_set:
            _, _, pv = _match_obs(ev, avail, val, org + horizon_min * 60)
            if pv is not None and math.isfinite(pv) and 20.0 <= pv <= 600.0:
                prim_obs = pv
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
        "source_id": source_id,
        "source_cgm_sha256": src_hash,
        "availability_provenance": avail_prov,
        "prospective_claim_permitted": False,
        "horizon_min": horizon_min,
        "n_records": len(matched),
        "n_matured_outcomes": n_matured_primary,
        "n_scored_predictions": n_scored_predictions,
        "trajectory_status_counts": traj_counts,
        "outcomes": matched,
    }
    _atomic_json(adir / "reconciled_outcomes.json", out)
    return out


def _is_generation_dir(name: str) -> bool:
    """True for Swift UUID and Python gen_NNNN generation directories."""
    if name.startswith("gen_") and name[4:].isdigit():
        return True
    if len(name) == 36 and name.count("-") == 4:
        try:
            import uuid

            uuid.UUID(name)
            return True
        except ValueError:
            return False
    return False


def iter_archive_generations(root_dir: Path) -> list[Path]:
    """Yield immutable archive generation directories, skipping segment
    manifest files, hidden entries and any non-generation content.

    Backwards compatible: flat archive v2 roots without segmentation yield the
    same inventory as before; segmentation is additive metadata only.
    """
    rdir = Path(root_dir).resolve()
    out = []
    for entry in sorted(rdir.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_dir() and _is_generation_dir(entry.name):
            out.append(entry)
    return out


SEGMENT_SCHEMA_VERSION = "aegis_shadow_segment_v1"
MAX_SEGMENT_SIZE = 512


def _segment_index_from_name(name: str) -> int:
    stem = name[len("segment_"):-len(".json")]
    if (
        not stem.isdigit()
        or name != f"segment_{int(stem):04d}.json"
        or int(stem) < 1
    ):
        raise ValueError(f"Unsafe or malformed segment filename: {name!r}")
    return int(stem)


def _is_symlink_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junc = getattr(path, "is_junction", None)
    if callable(is_junc) and is_junc():
        return True
    try:
        attrs = getattr(os.lstat(path), "st_file_attributes", 0)
        if attrs & 0x400:
            return True
    except OSError:
        pass
    return False


def _reject_links(rdir: Path) -> None:
    for entry in rdir.iterdir():
        if _is_symlink_or_junction(entry):
            raise ValueError(f"Unexpected filesystem link: {entry.name}")
        if entry.is_dir() and _is_generation_dir(entry.name):
            for child in entry.iterdir():
                if _is_symlink_or_junction(child):
                    raise ValueError(
                        f"Unexpected filesystem link: {entry.name}/{child.name}"
                    )


def verify_segment_manifests(
    root_dir: Path,
    expected_inventory: dict[str, Any] | None = None,
    max_segment_size: int = MAX_SEGMENT_SIZE,
) -> list[dict[str, Any]]:
    """Validate aegis_shadow_segment_v1 manifests: schema, filenames,
    contiguity,
    chain linkage, self-digest, size bounds, unique membership, and constituent
    cross-checks against the actual generation records and manifests on disk.

    A segment manifest is never authoritative on its own: every generation in
    the archive is re-verified with verify_shadow_archive, and record identity
    is checked globally (identical replay accepted, conflicting duplicates
    rejected). When an independently retained `expected_inventory`
    (segmentCount, lastSegmentSHA256, sealedGenerationCount) is supplied,
    missing
    or substituted segment history is rejected.
    """
    rdir = Path(root_dir).resolve()
    _reject_links(rdir)
    actual: dict[str, tuple[str, str, str]] = {}
    identities: dict[str, str] = {}
    for gen_dir in iter_archive_generations(rdir):
        records = verify_shadow_archive(gen_dir)
        if len(records) != 1:
            raise ValueError(f"Generation record count: {gen_dir.name}")
        payload = (gen_dir / "shadow_forecasts.jsonl").read_bytes()
        line = payload[:-1] if payload.endswith(b"\n") else payload
        record_id = records[0]["record_id"]
        record_digest = hashlib.sha256(line).hexdigest()
        prior = identities.setdefault(record_id, record_digest)
        if prior != record_digest:
            raise ValueError(
                f"Conflicting duplicate record identity: {record_id}"
            )
        archive_sha = hashlib.sha256(payload).hexdigest()
        actual[gen_dir.name] = (record_id, record_digest, archive_sha)

    files = {}
    for p in rdir.iterdir():
        if p.name.startswith("segment_") and p.name.endswith(".json"):
            files[_segment_index_from_name(p.name)] = p
    indices = sorted(files)
    if indices != list(range(1, len(indices) + 1)):
        raise ValueError("Non-contiguous segment indices")
    segments = []
    previous = ""
    members: set[str] = set()
    for index in indices:
        obj = json.loads(files[index].read_bytes().decode("utf-8"))
        if obj.get("schema_version") != SEGMENT_SCHEMA_VERSION:
            raise ValueError("Unsupported segment schema_version")
        if obj.get("segment_index") != index:
            raise ValueError("Segment index does not match filename")
        if obj.get("previous_segment_sha256") != previous:
            raise ValueError("Segment chain linkage mismatch")
        body = {k: v for k, v in obj.items() if k != "segment_sha256"}
        canonical = json.dumps(
            body, sort_keys=True, separators=(",", ":")
        ).encode()
        digest = obj.get("segment_sha256")
        if hashlib.sha256(canonical).hexdigest() != digest:
            raise ValueError("Segment self-digest mismatch")
        generations = obj.get("generations")
        if not isinstance(generations, dict) or obj.get(
            "generation_count"
        ) != len(generations):
            raise ValueError("Segment generation inventory mismatch")
        if not 1 <= len(generations) <= max_segment_size:
            raise ValueError(f"Segment size out of bounds: {files[index].name}")
        for name, entry in generations.items():
            if not _is_generation_dir(name) or "/" in name or "\\" in name:
                raise ValueError(f"Unsafe generation path in segment: {name!r}")
            if name in members:
                raise ValueError(f"Duplicate segment membership: {name}")
            members.add(name)
            if name not in actual:
                raise ValueError(f"Sealed generation missing: {name}")
            record_id, record_digest, archive_sha = actual[name]
            if archive_sha != entry.get("archive_sha256"):
                raise ValueError("Sealed generation archive digest mismatch")
            if record_digest != entry.get("record_digest"):
                raise ValueError("Sealed generation record digest mismatch")
            if record_id != entry.get("record_id"):
                raise ValueError("Sealed generation record identity mismatch")
        previous = digest
        segments.append(obj)

    if expected_inventory is not None:
        if len(segments) < int(expected_inventory.get("segmentCount", -1)):
            raise ValueError(
                "Segment history incomplete relative to expected inventory"
            )
        observed = {
            "segmentCount": len(segments),
            "lastSegmentSHA256": previous,
            "sealedGenerationCount": len(members),
        }
        if observed != {k: expected_inventory.get(k) for k in observed}:
            raise ValueError(
                "Segment history inconsistent with expected inventory"
            )
    return segments


def verify_segmented_archive(
    root_dir: Path,
    expected_inventory: dict[str, Any] | None = None,
    max_segment_size: int = MAX_SEGMENT_SIZE,
) -> dict[str, Any]:
    """Full read-only integrity verification with an explicit history status.

    Status values mirror the Swift ArchiveIntegrityReport:
    verified_against_independent_inventory,
    consistent_without_independent_inventory,
    unsegmented_history_unverified (a legacy unsegmented archive cannot be
    distinguished from one whose entire segment history was removed).
    """
    segments = verify_segment_manifests(
        root_dir, expected_inventory, max_segment_size
    )
    if expected_inventory is not None:
        status = "verified_against_independent_inventory"
    elif segments:
        status = "consistent_without_independent_inventory"
    else:
        status = "unsegmented_history_unverified"
    return {
        "status": status,
        "segment_count": len(segments),
        "generation_count": len(iter_archive_generations(Path(root_dir))),
        "sealed_generation_count": sum(s["generation_count"] for s in segments),
    }
