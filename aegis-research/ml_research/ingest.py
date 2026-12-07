"""Streaming Apple Health XML-to-Parquet ingestion for Project Aegis."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import lxml.etree as etree
import pyarrow as pa
import pyarrow.parquet as pq

from ml_research.audit_health_export import (
    BLOOD_GLUCOSE_TYPE,
    INSULIN_REASON_KEYS,
    INSULIN_TYPE,
    _open_xml_stream,
    anonymize_source_name,
    parse_hk_timestamp,
)
from ml_research.config import Phase1Config

MEAL_TYPE_MAP = {
    "HKQuantityTypeIdentifierDietaryCarbohydrates": "carbs_g",
    "HKQuantityTypeIdentifierDietaryFatTotal": "fat_g",
    "HKQuantityTypeIdentifierDietaryProtein": "protein_g",
}

INTERVAL_DELAYED_WEARABLE_TYPES = frozenset(
    {
        "HKCategoryTypeIdentifierSleepAnalysis",
        "HKQuantityTypeIdentifierRestingHeartRate",
    }
)

POINT_WEARABLE_TYPES = frozenset(
    {
        "HKQuantityTypeIdentifierHeartRate",
        "HKQuantityTypeIdentifierHeartRateVariabilitySDNN",
        "HKQuantityTypeIdentifierActiveEnergyBurned",
        "HKQuantityTypeIdentifierBasalEnergyBurned",
        "HKQuantityTypeIdentifierStepCount",
        "HKQuantityTypeIdentifierAppleExerciseTime",
    }
)

ALL_WEARABLE_TYPES = INTERVAL_DELAYED_WEARABLE_TYPES | POINT_WEARABLE_TYPES

CGM_SCHEMA = pa.schema(
    [
        ("event_utc", pa.int64()),
        ("event_end_utc", pa.int64()),
        ("hk_creation_utc", pa.int64()),
        ("record_created_utc", pa.int64()),
        ("first_observed_utc", pa.int64()),
        ("available_utc", pa.int64()),
        ("availability_source", pa.string()),
        ("availability_confidence", pa.string()),
        ("availability_assumption", pa.string()),
        ("record_revision", pa.int32()),
        ("creation_delay_sec", pa.float64()),
        ("glucose_mgdl", pa.float64()),
        ("source_name", pa.string()),
        ("local_hour", pa.float32()),
        ("day_of_week", pa.int8()),
        ("utc_offset_min", pa.int16()),
        ("is_tz_shift", pa.bool_()),
        ("prev_gap_sec", pa.float64()),
        ("is_sensor_gap", pa.bool_()),
        ("is_post_gap_warmup", pa.bool_()),
        ("is_anomalous_jump", pa.bool_()),
    ]
)

CGM_RAW_SCHEMA = pa.schema(
    [
        ("event_utc", pa.int64()),
        ("event_end_utc", pa.int64()),
        ("hk_creation_utc", pa.int64()),
        ("record_created_utc", pa.int64()),
        ("first_observed_utc", pa.int64()),
        ("available_utc", pa.int64()),
        ("availability_source", pa.string()),
        ("availability_confidence", pa.string()),
        ("availability_assumption", pa.string()),
        ("record_revision", pa.int32()),
        ("creation_delay_sec", pa.float64()),
        ("glucose_mgdl", pa.float64()),
        ("source_name", pa.string()),
        ("source_priority", pa.int16()),
        ("local_hour", pa.float32()),
        ("day_of_week", pa.int8()),
        ("utc_offset_min", pa.int16()),
        ("is_tz_shift", pa.bool_()),
    ]
)

INSULIN_SCHEMA = pa.schema(
    [
        ("start_utc", pa.int64()),
        ("end_utc", pa.int64()),
        ("event_end_utc", pa.int64()),
        ("hk_creation_utc", pa.int64()),
        ("record_created_utc", pa.int64()),
        ("first_observed_utc", pa.int64()),
        ("available_utc", pa.int64()),
        ("availability_source", pa.string()),
        ("availability_confidence", pa.string()),
        ("availability_assumption", pa.string()),
        ("record_revision", pa.int32()),
        ("units", pa.float64()),
        ("delivery_reason", pa.string()),
        ("insulin_type", pa.string()),
        ("scheduled_basal_rate_u_hr", pa.float64()),
        ("programmed_temp_basal_rate", pa.float64()),
        ("is_automatically_issued", pa.int8()),
        ("is_manually_entered", pa.int8()),
        ("is_suspend", pa.int8()),
        ("delivery_status", pa.string()),
        ("source_name", pa.string()),
    ]
)

MEALS_SCHEMA = pa.schema(
    [
        ("event_utc", pa.int64()),
        ("event_end_utc", pa.int64()),
        ("hk_creation_utc", pa.int64()),
        ("record_created_utc", pa.int64()),
        ("first_observed_utc", pa.int64()),
        ("available_utc", pa.int64()),
        ("availability_source", pa.string()),
        ("availability_confidence", pa.string()),
        ("availability_assumption", pa.string()),
        ("record_revision", pa.int32()),
        ("nutrient_type", pa.string()),
        ("grams", pa.float64()),
        ("source_name", pa.string()),
    ]
)

MANUAL_CONTEXT_SCHEMA = pa.schema(
    [
        ("event_utc", pa.int64()),
        ("logged_utc", pa.int64()),
        ("available_utc", pa.int64()),
        ("tag", pa.string()),
        ("value", pa.float64()),
        ("confirmed_state", pa.string()),
        ("is_retrospective_entry", pa.bool_()),
    ]
)

WEARABLES_SCHEMA = pa.schema(
    [
        ("record_type", pa.string()),
        ("start_utc", pa.int64()),
        ("end_utc", pa.int64()),
        ("event_end_utc", pa.int64()),
        ("hk_creation_utc", pa.int64()),
        ("record_created_utc", pa.int64()),
        ("first_observed_utc", pa.int64()),
        ("available_utc", pa.int64()),
        ("availability_source", pa.string()),
        ("availability_confidence", pa.string()),
        ("availability_assumption", pa.string()),
        ("record_revision", pa.int32()),
        ("value", pa.float64()),
        ("category", pa.string()),
        ("source_name", pa.string()),
    ]
)

WORKOUTS_SCHEMA = pa.schema(
    [
        ("start_utc", pa.int64()),
        ("end_utc", pa.int64()),
        ("event_end_utc", pa.int64()),
        ("hk_creation_utc", pa.int64()),
        ("record_created_utc", pa.int64()),
        ("first_observed_utc", pa.int64()),
        ("available_utc", pa.int64()),
        ("availability_source", pa.string()),
        ("availability_confidence", pa.string()),
        ("availability_assumption", pa.string()),
        ("record_revision", pa.int32()),
        ("activity_type", pa.string()),
        ("duration_min", pa.float64()),
        ("total_kcal", pa.float64()),
        ("source_name", pa.string()),
    ]
)


def _source_rank(source_name: str, priority: tuple[str, ...]) -> int:
    lower = source_name.lower()
    for idx, name in enumerate(priority):
        if name.lower() == lower or name.lower() in lower:
            return idx
    return len(priority)


def _reason_bucket(raw: str | None) -> str:
    if raw is None or raw == "":
        return "unspecified"
    norm = raw.strip().lower()
    if norm in {"1", "basal"}:
        return "basal"
    if norm in {"2", "bolus"}:
        return "bolus"
    return "unspecified"


def _local_wall_clock(epoch_sec: int, offset_min: int) -> tuple[float, int]:
    tz = timezone(timedelta(minutes=offset_min))
    dt = datetime.fromtimestamp(epoch_sec, tz=tz)
    local_hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
    return float(local_hour), int(dt.weekday())


def _deduplicate_cgm(
    raw_rows: list[dict[str, Any]],
    config: Phase1Config,
) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate physical CGM readings within +-150s by source priority."""
    if not raw_rows:
        return [], 0

    for row in raw_rows:
        row["_rank"] = _source_rank(
            row["source_name"], config.cgm_source_priority
        )

    # Keep raw copies with priority & tz-shift before canonical deduplication
    raw_sorted = [dict(r) for r in raw_rows]
    raw_sorted.sort(
        key=lambda r: (
            r["event_utc"],
            r["_rank"],
            abs(r["creation_delay_sec"]),
        )
    )
    prev_raw_off: int | None = None
    for r in raw_sorted:
        r["source_priority"] = int(r.pop("_rank"))
        r["is_tz_shift"] = (
            prev_raw_off is not None and r["utc_offset_min"] != prev_raw_off
        )
        prev_raw_off = r["utc_offset_min"]

    # Sort by timestamp, then best source priority, then smallest delay
    raw_rows.sort(
        key=lambda r: (
            r["event_utc"],
            r["_rank"],
            abs(r["creation_delay_sec"]),
        )
    )

    kept: list[dict[str, Any]] = []
    dropped = 0
    for row in raw_rows:
        if not kept:
            kept.append(dict(row))
            continue
        prev = kept[-1]
        dt = row["event_utc"] - prev["event_utc"]
        if dt <= 150:
            # Same physical reading window: keep higher priority (lower rank)
            if (row["_rank"], abs(row["creation_delay_sec"])) < (
                prev["_rank"],
                abs(prev["creation_delay_sec"]),
            ):
                kept[-1] = dict(row)
            dropped += 1
        else:
            kept.append(dict(row))

    # Enrich quality, timezone shift, and gap/warmup flags causally
    warmup_left = 0
    prev_offset: int | None = None
    for idx, row in enumerate(kept):
        row.pop("_rank", None)
        is_tz_shift = (
            prev_offset is not None and row["utc_offset_min"] != prev_offset
        )
        prev_offset = row["utc_offset_min"]
        row["is_tz_shift"] = is_tz_shift

        if idx == 0:
            row["prev_gap_sec"] = 0.0
            row["is_sensor_gap"] = False
            row["is_post_gap_warmup"] = False
            row["is_anomalous_jump"] = False
        else:
            prev = kept[idx - 1]
            gap_sec = float(row["event_utc"] - prev["event_utc"])
            row["prev_gap_sec"] = gap_sec
            is_gap = gap_sec > float(config.abstention.post_gap_trigger_sec)
            row["is_sensor_gap"] = is_gap
            if is_gap:
                warmup_left = config.abstention.post_gap_warmup_steps
            row["is_post_gap_warmup"] = warmup_left > 0
            if warmup_left > 0:
                warmup_left -= 1

            dt_min = gap_sec / 60.0
            if 0.0 < dt_min <= 15.0:
                roc = abs(row["glucose_mgdl"] - prev["glucose_mgdl"]) / dt_min
                row["is_anomalous_jump"] = roc > 5.0
            else:
                row["is_anomalous_jump"] = False

    return kept, dropped, raw_sorted


def _deduplicate_cgm_compat_unpack(
    raw_rows: list[dict[str, Any]], config: Phase1Config
) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]]]:
    return _deduplicate_cgm(raw_rows, config)


def _deduplicate_insulin(
    raw_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Sort and deduplicate identical insulin records."""
    if not raw_rows:
        return []
    raw_rows.sort(
        key=lambda r: (
            r["start_utc"],
            r["end_utc"],
            r["delivery_reason"],
            round(r["units"], 4),
        )
    )
    seen: set[tuple[int, int, str, float]] = set()
    kept: list[dict[str, Any]] = []
    for row in raw_rows:
        key = (
            row["start_utc"],
            row["end_utc"],
            row["delivery_reason"],
            round(row["units"], 4),
        )
        if key not in seen:
            seen.add(key)
            kept.append(row)
    return kept


def _read_manual_context_csv(
    csv_path: Path | None,
) -> list[dict[str, Any]]:
    if csv_path is None or not csv_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for rec in reader:
            ev = int(rec["event_utc"])
            lg = int(rec.get("logged_utc", ev))
            val = float(rec.get("value", 1.0))
            if val >= 0.5:
                c_state = "confirmed_present"
            elif val == 0.0:
                c_state = "confirmed_absent"
            else:
                c_state = "unknown"
            rows.append(
                {
                    "event_utc": ev,
                    "logged_utc": lg,
                    "available_utc": max(ev, lg),
                    "tag": str(rec["tag"]).strip(),
                    "value": val,
                    "confirmed_state": c_state,
                    "is_retrospective_entry": lg > (ev + 300),
                }
            )
    rows.sort(key=lambda r: (r["event_utc"], r["tag"]))
    return rows


def _write_table(
    rows: list[dict[str, Any]],
    schema: pa.Schema,
    out_path: Path,
) -> None:
    if rows:
        table = pa.Table.from_pylist(rows, schema=schema)
    else:
        empty_cols = {name: [] for name in schema.names}
        table = pa.Table.from_pydict(empty_cols, schema=schema)
    pq.write_table(table, out_path, compression="zstd")


def _schema_hash() -> str:
    joined = "|".join(
        f"{name}:{schema.names}"
        for name, schema in (
            ("cgm", CGM_SCHEMA),
            ("insulin", INSULIN_SCHEMA),
            ("meals", MEALS_SCHEMA),
            ("manual_context", MANUAL_CONTEXT_SCHEMA),
            ("wearables", WEARABLES_SCHEMA),
            ("workouts", WORKOUTS_SCHEMA),
        )
    )
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def ingest_export(
    xml_path: str | Path,
    output_dir: str | Path,
    config: Phase1Config | None = None,
    manual_csv_path: str | Path | None = None,
) -> dict[str, Any]:
    """Stream Apple Health export.xml into standardized Parquet tables."""
    cfg = config or Phase1Config()
    in_path = Path(xml_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cgm_raw: list[dict[str, Any]] = []
    insulin_raw: list[dict[str, Any]] = []
    meals_raw: list[dict[str, Any]] = []
    wearables_raw: list[dict[str, Any]] = []
    workouts_raw: list[dict[str, Any]] = []

    with _open_xml_stream(in_path) as (stream, _):
        ctx = etree.iterparse(
            stream,
            events=("end",),
            tag=("Record", "Workout"),
            recover=True,
            huge_tree=True,
        )
        for _, elem in ctx:
            tag = elem.tag
            attrib = elem.attrib
            if tag == "Record":
                rec_type = attrib.get("type", "")
                if rec_type == BLOOD_GLUCOSE_TYPE:
                    sp = parse_hk_timestamp(attrib.get("startDate"))
                    if sp is not None:
                        ev_utc, offset_min, _ = sp
                        cp = parse_hk_timestamp(attrib.get("creationDate"))
                        hk_c = cp[0] if cp is not None else ev_utc
                        avail = (
                            max(ev_utc, hk_c)
                            if cfg.respect_hk_creation_on_cgm
                            else ev_utc
                        )
                        unit = attrib.get("unit", "mg/dL")
                        try:
                            val = float(attrib.get("value", "nan"))
                        except ValueError:
                            val = float("nan")
                        if not math.isnan(val):
                            bg_mgdl = (
                                val * 18.0182
                                if unit.lower() == "mmol/l"
                                else val
                            )
                            lh, dow = _local_wall_clock(ev_utc, offset_min)
                            cgm_raw.append(
                                {
                                    "event_utc": ev_utc,
                                    "event_end_utc": ev_utc,
                                    "hk_creation_utc": hk_c,
                                    "record_created_utc": hk_c,
                                    "first_observed_utc": -1,
                                    "available_utc": avail,
                                    "availability_source": (
                                        "record_created_utc"
                                        if cfg.respect_hk_creation_on_cgm
                                        else "event_utc"
                                    ),
                                    "availability_confidence": (
                                        "medium"
                                        if cfg.respect_hk_creation_on_cgm
                                        else "oracle"
                                    ),
                                    "availability_assumption": (
                                        "CONSERVATIVE_HISTORICAL_HEALTHKIT"
                                        if cfg.respect_hk_creation_on_cgm
                                        else "ORACLE_AVAILABILITY_RESEARCH_ONLY"
                                    ),
                                    "record_revision": 1,
                                    "creation_delay_sec": float(hk_c - ev_utc),
                                    "glucose_mgdl": float(bg_mgdl),
                                    "source_name": anonymize_source_name(
                                        attrib.get("sourceName")
                                    ),
                                    "local_hour": lh,
                                    "day_of_week": dow,
                                    "utc_offset_min": offset_min,
                                }
                            )
                elif rec_type == INSULIN_TYPE:
                    sp = parse_hk_timestamp(attrib.get("startDate"))
                    if sp is not None:
                        st_utc = sp[0]
                        ep = parse_hk_timestamp(attrib.get("endDate"))
                        en_utc = ep[0] if ep is not None else st_utc
                        cp = parse_hk_timestamp(attrib.get("creationDate"))
                        hk_c = cp[0] if cp is not None else st_utc
                        try:
                            units = float(attrib.get("value", "nan"))
                        except ValueError:
                            units = float("nan")
                        if not math.isnan(units):
                            raw_reason = None
                            ins_type = ""
                            sched_rate = float("nan")
                            prog_rate = float("nan")
                            auto_issued = -1
                            manual_ent = -1
                            is_susp = -1
                            sync_ver = 1
                            for ch in elem:
                                if ch.tag == "MetadataEntry":
                                    k = ch.attrib.get("key")
                                    v = ch.attrib.get("value", "")
                                    if k in INSULIN_REASON_KEYS:
                                        raw_reason = v
                                    elif (
                                        k
                                        in {
                                            "Trio Insulin Type",
                                            "com.loopkit.InsulinKit."
                                            "MetadataKeyInsulinType",
                                        }
                                        and not ins_type
                                    ):
                                        ins_type = v
                                    elif (
                                        k == "com.loopkit.InsulinKit."
                                        "MetadataKeyScheduledBasalRate"
                                    ):
                                        try:
                                            sched_rate = float(v)
                                        except ValueError:
                                            pass
                                    elif (
                                        k == "com.loopkit.InsulinKit."
                                        "MetadataKeyProgrammedTempBasalRate"
                                    ):
                                        try:
                                            prog_rate = float(v)
                                        except ValueError:
                                            pass
                                    elif (
                                        k == "com.loopkit.InsulinKit."
                                        "MetadataKeyAutomaticallyIssued"
                                    ):
                                        auto_issued = (
                                            1
                                            if v.strip() in {"1", "true"}
                                            else 0
                                        )
                                    elif (
                                        k == "com.loopkit.InsulinKit."
                                        "MetadataKeyManuallyEntered"
                                    ):
                                        manual_ent = (
                                            1
                                            if v.strip() in {"1", "true"}
                                            else 0
                                        )
                                    elif (
                                        k == "com.loopkit.InsulinKit."
                                        "MetadataKeyIsSuspend"
                                    ):
                                        is_susp = (
                                            1
                                            if v.strip() in {"1", "true"}
                                            else 0
                                        )
                                    elif k == "HKMetadataKeySyncVersion":
                                        try:
                                            sync_ver = int(float(v))
                                        except ValueError:
                                            pass
                            r_bucket = _reason_bucket(raw_reason)
                            deliv_status = (
                                "confirmed_delivered"
                                if r_bucket in {"basal", "bolus"}
                                else "unknown"
                            )
                            end_clamped = max(st_utc, en_utc)
                            insulin_raw.append(
                                {
                                    "start_utc": st_utc,
                                    "end_utc": end_clamped,
                                    "event_end_utc": end_clamped,
                                    "hk_creation_utc": hk_c,
                                    "record_created_utc": hk_c,
                                    "first_observed_utc": -1,
                                    "available_utc": st_utc,
                                    "availability_source": "start_utc",
                                    "availability_confidence": "oracle",
                                    "availability_assumption": (
                                        "ORACLE_AVAILABILITY_RESEARCH_ONLY"
                                    ),
                                    "record_revision": sync_ver,
                                    "units": float(units),
                                    "delivery_reason": r_bucket,
                                    "insulin_type": ins_type,
                                    "scheduled_basal_rate_u_hr": sched_rate,
                                    "programmed_temp_basal_rate": prog_rate,
                                    "is_automatically_issued": auto_issued,
                                    "is_manually_entered": manual_ent,
                                    "is_suspend": is_susp,
                                    "delivery_status": deliv_status,
                                    "source_name": anonymize_source_name(
                                        attrib.get("sourceName")
                                    ),
                                }
                            )
                elif rec_type in MEAL_TYPE_MAP:
                    sp = parse_hk_timestamp(attrib.get("startDate"))
                    if sp is not None:
                        ev_utc = sp[0]
                        cp = parse_hk_timestamp(attrib.get("creationDate"))
                        hk_c = cp[0] if cp is not None else ev_utc
                        try:
                            grams = float(attrib.get("value", "nan"))
                        except ValueError:
                            grams = float("nan")
                        if not math.isnan(grams):
                            meals_raw.append(
                                {
                                    "event_utc": ev_utc,
                                    "event_end_utc": ev_utc,
                                    "hk_creation_utc": hk_c,
                                    "record_created_utc": hk_c,
                                    "first_observed_utc": -1,
                                    "available_utc": max(ev_utc, hk_c),
                                    "availability_source": "record_created_utc",
                                    "availability_confidence": "medium",
                                    "availability_assumption": (
                                        "CONSERVATIVE_HISTORICAL_HEALTHKIT"
                                    ),
                                    "record_revision": 1,
                                    "nutrient_type": MEAL_TYPE_MAP[rec_type],
                                    "grams": float(grams),
                                    "source_name": anonymize_source_name(
                                        attrib.get("sourceName")
                                    ),
                                }
                            )
                elif rec_type in ALL_WEARABLE_TYPES:
                    sp = parse_hk_timestamp(attrib.get("startDate"))
                    if sp is not None:
                        st_utc = sp[0]
                        ep = parse_hk_timestamp(attrib.get("endDate"))
                        en_utc = ep[0] if ep is not None else st_utc
                        cp = parse_hk_timestamp(attrib.get("creationDate"))
                        hk_c = cp[0] if cp is not None else st_utc
                        if rec_type in INTERVAL_DELAYED_WEARABLE_TYPES:
                            avail = max(en_utc, hk_c)
                        else:
                            avail = max(st_utc, hk_c)
                        cat = ""
                        val = float("nan")
                        if rec_type.startswith("HKCategory"):
                            cat = attrib.get("value", "")
                        else:
                            try:
                                val = float(attrib.get("value", "nan"))
                            except ValueError:
                                val = float("nan")
                        end_clamped = max(st_utc, en_utc)
                        wearables_raw.append(
                            {
                                "record_type": rec_type,
                                "start_utc": st_utc,
                                "end_utc": end_clamped,
                                "event_end_utc": end_clamped,
                                "hk_creation_utc": hk_c,
                                "record_created_utc": hk_c,
                                "first_observed_utc": -1,
                                "available_utc": avail,
                                "availability_source": "record_created_utc",
                                "availability_confidence": "medium",
                                "availability_assumption": (
                                    "CONSERVATIVE_HISTORICAL_HEALTHKIT"
                                ),
                                "record_revision": 1,
                                "value": val,
                                "category": cat,
                                "source_name": anonymize_source_name(
                                    attrib.get("sourceName")
                                ),
                            }
                        )
            elif tag == "Workout":
                sp = parse_hk_timestamp(attrib.get("startDate"))
                if sp is not None:
                    st_utc = sp[0]
                    ep = parse_hk_timestamp(attrib.get("endDate"))
                    en_utc = ep[0] if ep is not None else st_utc
                    cp = parse_hk_timestamp(attrib.get("creationDate"))
                    hk_c = cp[0] if cp is not None else en_utc
                    try:
                        dur_min = float(attrib.get("duration", "nan"))
                    except ValueError:
                        dur_min = float("nan")
                    kcal = float("nan")
                    if "totalEnergyBurned" in attrib:
                        try:
                            kcal = float(attrib["totalEnergyBurned"])
                        except ValueError:
                            kcal = float("nan")
                    if math.isnan(kcal):
                        for ch in elem:
                            if (
                                ch.tag == "WorkoutStatistics"
                                and ch.attrib.get("type")
                                == "HKQuantityTypeIdentifierActiveEnergyBurned"
                                and "sum" in ch.attrib
                            ):
                                try:
                                    kcal = float(ch.attrib["sum"])
                                except ValueError:
                                    kcal = float("nan")
                                break
                    end_clamped = max(st_utc, en_utc)
                    workouts_raw.append(
                        {
                            "start_utc": st_utc,
                            "end_utc": end_clamped,
                            "event_end_utc": end_clamped,
                            "hk_creation_utc": hk_c,
                            "record_created_utc": hk_c,
                            "first_observed_utc": -1,
                            "available_utc": max(st_utc, hk_c),
                            "availability_source": "record_created_utc",
                            "availability_confidence": "medium",
                            "availability_assumption": (
                                "CONSERVATIVE_HISTORICAL_HEALTHKIT"
                            ),
                            "record_revision": 1,
                            "activity_type": attrib.get(
                                "workoutActivityType", "Unknown"
                            ),
                            "duration_min": dur_min,
                            "total_kcal": kcal,
                            "source_name": anonymize_source_name(
                                attrib.get("sourceName")
                            ),
                        }
                    )

            elem.clear(keep_tail=False)
            parent = elem.getparent()
            if parent is not None:
                while elem.getprevious() is not None:
                    del parent[0]

    cgm_rows, cgm_dropped, cgm_raw_rows = _deduplicate_cgm(cgm_raw, cfg)
    insulin_rows = _deduplicate_insulin(insulin_raw)
    meals_raw.sort(key=lambda r: (r["event_utc"], r["nutrient_type"]))
    wearables_raw.sort(key=lambda r: (r["start_utc"], r["record_type"]))
    workouts_raw.sort(key=lambda r: r["start_utc"])

    m_csv = (
        Path(manual_csv_path)
        if manual_csv_path is not None
        else in_path.parent.parent / "manual_context.csv"
    )
    manual_rows = _read_manual_context_csv(m_csv if m_csv.exists() else None)

    _write_table(cgm_rows, CGM_SCHEMA, out_dir / "cgm.parquet")
    _write_table(cgm_rows, CGM_SCHEMA, out_dir / "cgm_canonical.parquet")
    _write_table(cgm_raw_rows, CGM_RAW_SCHEMA, out_dir / "cgm_raw.parquet")
    _write_table(insulin_rows, INSULIN_SCHEMA, out_dir / "insulin.parquet")
    _write_table(meals_raw, MEALS_SCHEMA, out_dir / "meals.parquet")
    _write_table(
        manual_rows, MANUAL_CONTEXT_SCHEMA, out_dir / "manual_context.parquet"
    )
    _write_table(wearables_raw, WEARABLES_SCHEMA, out_dir / "wearables.parquet")
    _write_table(workouts_raw, WORKOUTS_SCHEMA, out_dir / "workouts.parquet")

    def _span(rows: list[dict[str, Any]], key: str) -> list[str]:
        if not rows:
            return ["N/A", "N/A"]
        lo = date.fromtimestamp(rows[0][key]).isoformat()
        hi = date.fromtimestamp(rows[-1][key]).isoformat()
        return [lo, hi]

    manifest = {
        "schema_hash": _schema_hash(),
        "respect_hk_creation_on_cgm": cfg.respect_hk_creation_on_cgm,
        "cgm_dedup_dropped": cgm_dropped,
        "tables": {
            "cgm": {
                "rows": len(cgm_rows),
                "span": _span(cgm_rows, "event_utc"),
            },
            "insulin": {
                "rows": len(insulin_rows),
                "span": _span(insulin_rows, "start_utc"),
            },
            "meals": {
                "rows": len(meals_raw),
                "span": _span(meals_raw, "event_utc"),
            },
            "manual_context": {
                "rows": len(manual_rows),
                "span": _span(manual_rows, "event_utc"),
            },
            "wearables": {
                "rows": len(wearables_raw),
                "span": _span(wearables_raw, "start_utc"),
            },
            "workouts": {
                "rows": len(workouts_raw),
                "span": _span(workouts_raw, "start_utc"),
            },
        },
    }
    (out_dir / "ingestion_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def load_processed_tables(
    processed_dir: str | Path,
) -> dict[str, dict[str, list[Any]]]:
    """Load all standardized Parquet tables as column-oriented Python dicts."""
    pdir = Path(processed_dir)
    names = (
        "cgm",
        "insulin",
        "meals",
        "manual_context",
        "wearables",
        "workouts",
    )
    out = {
        name: pq.read_table(pdir / f"{name}.parquet").to_pydict()
        for name in names
    }
    for opt in ("cgm_raw", "cgm_canonical"):
        opt_p = pdir / f"{opt}.parquet"
        if opt_p.exists():
            out[opt] = pq.read_table(opt_p).to_pydict()
    return out
