"""Shared Phase 2G evidence contract.

Python and Swift evaluate the same synthetic fixtures. A passing row is
not personal evidence and does not pass Gate 1C. This module does not
start a study, collect a phone export, or read a weight file.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "aegis.evidence.v1"
CONTRACT_VERSION = "phase2g.shared_evidence.v1"
CASES_SCHEMA = "aegis.evidence_contract_cases.v1"
PENDING = "PROSPECTIVE_VALIDATION_PENDING"
REQUIRED_CONSENT = "granted_for_observational_research_only"
GENERATION_DELAY_POLICY = (
    "score_only_after_outcome_available_strictly_after_generation"
)
ARCHITECTURE = "lstm_typed_step_v1"
CONTEXT_STEPS = 288
REJECTED_CONTEXT = 144
CHANNELS = 19
OBSERVATION_MASKS = 19
PACKED_WIDTH = 38
HORIZON_STEPS = 48
PARAMETERS = 31177
STEP_MINUTES = 5
WEIGHTS = "synthetic"
EPOCH_ID = "phase2g-synthetic-lstm"
CLASS_ORDER = (
    "genuine_prospective",
    "post_freeze_replay",
    "previously_inspected_historical_replay",
)
EPOCH_KEYS = (
    "architecture",
    "channels",
    "context_steps",
    "epoch_id",
    "horizon_steps",
    "observation_masks",
    "packed_width",
    "parameters",
    "step_minutes",
    "weights",
)
_GLUCOSE_MIN = 1
_GLUCOSE_MAX = 900

FREEZE_UTC = "2024-06-01T00:00:00Z"
LAST_INSPECTED_UTC = "2024-05-15T00:00:00Z"
HORIZON_MINUTES = (5, 10)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def epoch_identity_text(epoch: dict[str, Any]) -> str:
    """Canonical epoch identity. The stored digest is not part of the text."""
    lines = [f"{key}={epoch[key]}" for key in EPOCH_KEYS]
    return "\n".join(lines) + "\n"


def epoch_identity_sha256(epoch: dict[str, Any]) -> str:
    return _sha256_text(epoch_identity_text(epoch))


def _cell_text(value: Any) -> str:
    if value is None:
        return "missing"
    return str(int(value))


def forecast_identity_text(record: dict[str, Any]) -> str:
    """Original forecast text. Outcome glucose is not included."""
    abstain = ",".join("1" if flag else "0" for flag in record["abstain"])
    lines = [
        f"abstain={abstain}",
        f"availability={record['availability']}",
        f"canonical_id={record['canonical_id']}",
        f"origin_utc={record['origin_utc']}",
        "point="
        + ",".join(_cell_text(value) for value in record["point_mg_dl"]),
        "q05=" + ",".join(_cell_text(value) for value in record["q05_mg_dl"]),
        "q95=" + ",".join(_cell_text(value) for value in record["q95_mg_dl"]),
    ]
    return "\n".join(lines) + "\n"


def forecast_identity_sha256(record: dict[str, Any]) -> str:
    return _sha256_text(forecast_identity_text(record))


def _parse_utc(value: Any) -> datetime | None:
    if (
        not isinstance(value, str)
        or len(value) != 20
        or not value.endswith("Z")
    ):
        return None
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None
    stamped = parsed.replace(tzinfo=timezone.utc)
    if stamped.strftime("%Y-%m-%dT%H:%M:%SZ") != value:
        return None
    return stamped


def _format_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _add_minutes(value: str, minutes: int) -> str | None:
    parsed = _parse_utc(value)
    if parsed is None:
        return None
    return _format_utc(parsed + timedelta(minutes=minutes))


def _whole(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _glucose(value: Any) -> int | None:
    number = _whole(value)
    if number is None or not _GLUCOSE_MIN <= number <= _GLUCOSE_MAX:
        return None
    return number


def _cell(value: Any) -> int | None | str:
    """Return an int, None, or ``bad`` when the JSON cell is unusable."""
    if value is None:
        return None
    number = _glucose(value)
    if number is None:
        return "bad"
    return number


def _report(stop_reason: str | None, *, accepted: bool) -> dict[str, Any]:
    return {
        "accepted": accepted,
        "stop_reason": stop_reason,
        "schema_version": SCHEMA_VERSION,
        "contract_version": CONTRACT_VERSION,
        "gate_1c_pass": False,
        "prospective_evidence": PENDING,
        "study_started": False,
        "synthetic_is_personal_evidence": False,
        "may_display_as_personal_evidence": False,
        "personal_use_authorized": False,
        "phone_export": "NOT_PERFORMED",
        "scored_cells": 0,
        "abstained_cells": 0,
        "absolute_error_sum": 0,
        "missing_outcomes": 0,
        "partial_outcomes": 0,
        "expired_forecasts": 0,
        "duplicates_deduped": 0,
        "conflicts_quarantined": 0,
        "quarantined_ids": [],
        "mae_by_class": {},
        "dispositions": [],
    }


def _reject(reason: str) -> dict[str, Any]:
    return _report(reason, accepted=False)


def _strings_ok(archive: dict[str, Any]) -> str | None:
    if archive.get("schema_version") != SCHEMA_VERSION:
        return "malformed"
    if archive.get("contract_version") != CONTRACT_VERSION:
        return "malformed"
    if archive.get("units") != "mg/dL":
        return "malformed"
    return None


def _authorization(archive: dict[str, Any]) -> str | None:
    started = archive.get("study_started")
    if not isinstance(started, bool):
        return "malformed"
    if started:
        return "study_not_authorized"
    phone = archive.get("collect_from_phone")
    if not isinstance(phone, bool):
        return "malformed"
    if phone:
        return "phone_collection_refused"
    observer = archive.get("live_observer_connected")
    if not isinstance(observer, bool):
        return "malformed"
    if observer:
        return "live_observer_connected"
    phi = archive.get("contains_phi")
    synthetic = archive.get("synthetic")
    personal = archive.get("not_personal_health_data")
    if not all(isinstance(flag, bool) for flag in (phi, synthetic, personal)):
        return "malformed"
    if phi or (synthetic and personal is False):
        return "privacy"
    if synthetic is False:
        return "personal_evidence_refused"
    consent = archive.get("research_consent")
    if not isinstance(consent, str):
        return "malformed"
    if consent == "withdrawn":
        return "consent_withdrawn"
    if consent != REQUIRED_CONSENT:
        return "consent_not_granted"
    if archive.get("generation_delay_policy") != GENERATION_DELAY_POLICY:
        return "prospective_mechanics"
    return None


def _export_contract(epoch: Any) -> str | None:
    if not isinstance(epoch, dict):
        return "malformed"
    if epoch.get("context_steps") == REJECTED_CONTEXT:
        return "export_contract"
    expected = {
        "architecture": ARCHITECTURE,
        "channels": CHANNELS,
        "context_steps": CONTEXT_STEPS,
        "horizon_steps": HORIZON_STEPS,
        "observation_masks": OBSERVATION_MASKS,
        "packed_width": PACKED_WIDTH,
        "parameters": PARAMETERS,
        "step_minutes": STEP_MINUTES,
        "weights": WEIGHTS,
    }
    for key, value in expected.items():
        if epoch.get(key) != value:
            return "export_contract"
    epoch_id = epoch.get("epoch_id")
    if not isinstance(epoch_id, str) or not epoch_id:
        return "malformed"
    return None


def _horizon(archive: dict[str, Any]) -> tuple[str | None, list[int]]:
    minutes = archive.get("horizon_minutes")
    if not isinstance(minutes, list) or not minutes:
        return "inconsistent_horizons", []
    parsed: list[int] = []
    for item in minutes:
        number = _whole(item)
        if number is None or number <= 0:
            return "inconsistent_horizons", []
        parsed.append(number)
    if parsed != sorted(parsed) or len(set(parsed)) != len(parsed):
        return "inconsistent_horizons", []
    return None, parsed


def _limits(
    archive: dict[str, Any], records: list[Any], archive_bytes: int
) -> str | None:
    max_records = _whole(archive.get("max_records"))
    max_bytes = _whole(archive.get("max_archive_bytes"))
    submitted = _whole(archive_bytes)
    if max_records is None or max_records <= 0:
        return "malformed"
    if (
        max_bytes is None
        or max_bytes <= 0
        or submitted is None
        or submitted < 0
    ):
        return "malformed"
    if len(records) > max_records or submitted > max_bytes:
        return "resource_limit"
    return None


def _length_problem(record: dict[str, Any], width: int) -> bool:
    arrays = (
        record.get("target_utc"),
        record.get("outcome_mg_dl"),
        record.get("point_mg_dl"),
        record.get("q05_mg_dl"),
        record.get("q95_mg_dl"),
        record.get("abstain"),
    )
    for values in arrays:
        if not isinstance(values, list) or len(values) != width:
            return True
    return False


def _identity_problem(record: dict[str, Any], epoch_sha: str) -> str | None:
    artifact = record.get("artifact_sha256")
    forecast = record.get("forecast_sha256")
    if not isinstance(artifact, str) or not isinstance(forecast, str):
        return "malformed"
    if artifact != epoch_sha:
        return "artifact_identity_mismatch"
    if forecast != forecast_identity_sha256(record):
        return "artifact_identity_mismatch"
    return None


def _timestamps(
    record: dict[str, Any], horizon: list[int]
) -> tuple[str | None, datetime | None, datetime | None, datetime | None]:
    origin = _parse_utc(record.get("origin_utc"))
    generated = _parse_utc(record.get("forecast_generated_utc"))
    cutoff = _parse_utc(record.get("input_cutoff_utc"))
    recording = _parse_utc(record.get("recording_utc"))
    if None in (origin, generated, cutoff, recording):
        return "bad_time_order", None, None, None
    assert origin and generated and cutoff and recording
    if cutoff > origin or cutoff > generated or generated < origin:
        return "bad_time_order", None, None, None
    if recording < generated:
        return "bad_time_order", None, None, None
    targets: list[datetime] = []
    for offset, raw in zip(horizon, record["target_utc"], strict=True):
        expected = origin + timedelta(minutes=offset)
        parsed = _parse_utc(raw)
        if parsed is None or parsed != expected:
            return "bad_time_order", None, None, None
        targets.append(parsed)
    return None, origin, generated, targets[-1] if targets else None


def _outcome_problem(
    record: dict[str, Any],
    generated: datetime,
    last_target: datetime,
    horizon: list[int],
) -> str | None:
    status = record.get("outcome_status")
    if status not in ("mature", "missing", "partial"):
        return "malformed"
    cells: list[int | None] = []
    for value in record["outcome_mg_dl"]:
        cell = _cell(value)
        if cell == "bad":
            return "malformed"
        cells.append(cell)
    available_raw = record.get("outcome_available_utc")
    available = None if available_raw is None else _parse_utc(available_raw)
    if available_raw is not None and available is None:
        return "bad_time_order"
    origin = _parse_utc(record["origin_utc"])
    assert origin is not None
    target_times = [origin + timedelta(minutes=offset) for offset in horizon]
    if status == "missing":
        if any(cell is not None for cell in cells) or available is not None:
            return "bad_time_order"
        return None
    if status == "mature":
        if any(cell is None for cell in cells) or available is None:
            return "bad_time_order"
        assert available is not None
        if available < last_target:
            return "bad_time_order"
        return None
    present = [index for index, cell in enumerate(cells) if cell is not None]
    missing = [index for index, cell in enumerate(cells) if cell is None]
    if not present or not missing:
        return "bad_time_order"
    if present != list(range(present[-1] + 1)):
        return "bad_time_order"
    if available is None:
        return "bad_time_order"
    last_present = target_times[present[-1]]
    first_missing = target_times[missing[0]]
    if available < last_present or available >= first_missing:
        return "bad_time_order"
    if available <= generated:
        return "bad_time_order"
    return None


def _interval_problem(record: dict[str, Any]) -> str | None:
    points = record["point_mg_dl"]
    lows = record["q05_mg_dl"]
    highs = record["q95_mg_dl"]
    for index, abstain in enumerate(record["abstain"]):
        if not isinstance(abstain, bool):
            return "malformed"
        point = _cell(points[index])
        low = _cell(lows[index])
        high = _cell(highs[index])
        if point == "bad" or low == "bad" or high == "bad" or point is None:
            return "corrupted_intervals"
        assert isinstance(point, int)
        if abstain:
            if (low is None) != (high is None):
                return "corrupted_intervals"
            if low is None:
                continue
        elif low is None or high is None:
            return "corrupted_intervals"
        assert isinstance(low, int) and isinstance(high, int)
        if low > point or point > high or low > high:
            return "corrupted_intervals"
    return None


def _infer_class(
    archive_freeze: datetime,
    last_inspected: datetime,
    origin: datetime,
    generated: datetime,
    outcome_available: datetime | None,
) -> str:
    if origin <= last_inspected:
        return "previously_inspected_historical_replay"
    if generated < archive_freeze:
        return "post_freeze_replay"
    if outcome_available is not None and outcome_available <= generated:
        return "post_freeze_replay"
    return "genuine_prospective"


def _check_record(
    record: Any,
    *,
    horizon: list[int],
    epoch_sha: str,
    freeze: datetime,
    last_inspected: datetime,
) -> str | None:
    if not isinstance(record, dict):
        return "malformed"
    canonical = record.get("canonical_id")
    if not isinstance(canonical, str) or not canonical:
        return "malformed"
    if record.get("availability") not in ("available", "expired"):
        return "malformed"
    if _length_problem(record, len(horizon)):
        return "inconsistent_horizons"
    identity = _identity_problem(record, epoch_sha)
    if identity is not None:
        return identity
    time_problem, origin, generated, last_target = _timestamps(record, horizon)
    if time_problem is not None:
        return time_problem
    assert origin is not None
    assert generated is not None
    assert last_target is not None
    outcome_problem = _outcome_problem(record, generated, last_target, horizon)
    if outcome_problem is not None:
        return outcome_problem
    stated = record.get("record_class")
    if stated not in CLASS_ORDER:
        return "malformed"
    available_raw = record.get("outcome_available_utc")
    available = None if available_raw is None else _parse_utc(available_raw)
    inferred = _infer_class(
        freeze, last_inspected, origin, generated, available
    )
    if stated != inferred:
        return "prospective_mechanics"
    return _interval_problem(record)


def _outcome_identity(record: dict[str, Any]) -> str:
    available = record.get("outcome_available_utc")
    available_text = "missing" if available is None else str(available)
    cells = ",".join(_cell_text(value) for value in record["outcome_mg_dl"])
    return (
        f"outcome_status={record['outcome_status']}\n"
        f"outcome_available={available_text}\n"
        f"outcome={cells}\n"
        f"forecast={record['forecast_sha256']}\n"
    )


def _score_kept(
    records: list[dict[str, Any]], kept: list[int]
) -> dict[str, Any]:
    dispositions = [""] * len(records)
    quarantined: set[str] = set()
    duplicates = 0
    conflicts = 0
    groups: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        groups.setdefault(str(record["canonical_id"]), []).append(index)
    kept_set = set(kept)
    for canonical, indexes in groups.items():
        payloads = {_outcome_identity(records[index]) for index in indexes}
        if len(payloads) == 1:
            duplicates += len(indexes) - 1
            for index in indexes[1:]:
                dispositions[index] = "deduped"
                kept_set.discard(index)
            continue
        conflicts += len(indexes)
        quarantined.add(canonical)
        for index in indexes:
            dispositions[index] = "quarantined"
            kept_set.discard(index)
    scored_cells = 0
    abstained_cells = 0
    absolute_error = 0
    missing_outcomes = 0
    partial_outcomes = 0
    expired_forecasts = 0
    class_scores: dict[str, list[int]] = {}
    for index in range(len(records)):
        if dispositions[index] in ("deduped", "quarantined"):
            continue
        record = records[index]
        if record["outcome_status"] == "missing":
            missing_outcomes += 1
        elif record["outcome_status"] == "partial":
            partial_outcomes += 1
        if record["availability"] == "expired":
            expired_forecasts += 1
        generated = _parse_utc(record["forecast_generated_utc"])
        available = record.get("outcome_available_utc")
        matured = None if available is None else _parse_utc(available)
        mature_after = (
            generated is not None
            and matured is not None
            and matured > generated
            and record["availability"] == "available"
            and record["outcome_status"] != "missing"
        )
        row_scored = 0
        row_abstain = 0
        row_error = 0
        for step, abstain in enumerate(record["abstain"]):
            if abstain:
                row_abstain += 1
                abstained_cells += 1
                continue
            if not mature_after:
                continue
            outcome = record["outcome_mg_dl"][step]
            if outcome is None:
                continue
            point = int(record["point_mg_dl"][step])
            row_error += abs(point - int(outcome))
            row_scored += 1
        scored_cells += row_scored
        absolute_error += row_error
        if row_scored:
            dispositions[index] = "scored"
            label = str(record["record_class"])
            bucket = class_scores.setdefault(label, [0, 0])
            bucket[0] += row_scored
            bucket[1] += row_error
        elif row_abstain == len(record["abstain"]) and mature_after:
            dispositions[index] = "abstained"
        else:
            dispositions[index] = "retained"
    mae_by_class = {
        label: {
            "scored_cells": class_scores[label][0],
            "absolute_error_sum": class_scores[label][1],
        }
        for label in CLASS_ORDER
        if label in class_scores and class_scores[label][0] > 0
    }
    rendered = [
        {
            "canonical_id": records[index]["canonical_id"],
            "record_class": records[index]["record_class"],
            "disposition": dispositions[index],
        }
        for index in range(len(records))
    ]
    return {
        "scored_cells": scored_cells,
        "abstained_cells": abstained_cells,
        "absolute_error_sum": absolute_error,
        "missing_outcomes": missing_outcomes,
        "partial_outcomes": partial_outcomes,
        "expired_forecasts": expired_forecasts,
        "duplicates_deduped": duplicates,
        "conflicts_quarantined": conflicts,
        "quarantined_ids": sorted(quarantined),
        "mae_by_class": mae_by_class,
        "dispositions": rendered,
    }


def evaluate(archive: dict[str, Any], archive_bytes: int) -> dict[str, Any]:
    """Accept or reject one archive. Rejection emits no scores."""
    if not isinstance(archive, dict):
        return _reject("malformed")
    structural = _strings_ok(archive)
    if structural is not None:
        return _reject(structural)
    authorized = _authorization(archive)
    if authorized is not None:
        return _reject(authorized)
    freeze = _parse_utc(archive.get("freeze_utc"))
    inspected = _parse_utc(archive.get("last_inspected_origin_utc"))
    if freeze is None or inspected is None or inspected > freeze:
        return _reject("prospective_mechanics")
    records = archive.get("records")
    if not isinstance(records, list) or not records:
        return _reject("malformed")
    limited = _limits(archive, records, archive_bytes)
    if limited is not None:
        return _reject(limited)
    contract = _export_contract(archive.get("epoch"))
    if contract is not None:
        return _reject(contract)
    epoch = archive["epoch"]
    digest = epoch_identity_sha256(epoch)
    claimed = archive.get("epoch_sha256")
    if not isinstance(claimed, str) or claimed != digest:
        return _reject("artifact_identity_mismatch")
    horizon_problem, horizon = _horizon(archive)
    if horizon_problem is not None:
        return _reject(horizon_problem)
    for record in records:
        reason = _check_record(
            record,
            horizon=horizon,
            epoch_sha=digest,
            freeze=freeze,
            last_inspected=inspected,
        )
        if reason is not None:
            return _reject(reason)
    scored = _score_kept(records, list(range(len(records))))
    report = _report(None, accepted=True)
    report.update(scored)
    return report


def _epoch(context_steps: int = CONTEXT_STEPS) -> dict[str, Any]:
    body = {
        "architecture": ARCHITECTURE,
        "channels": CHANNELS,
        "context_steps": context_steps,
        "epoch_id": EPOCH_ID,
        "horizon_steps": HORIZON_STEPS,
        "observation_masks": OBSERVATION_MASKS,
        "packed_width": PACKED_WIDTH,
        "parameters": PARAMETERS,
        "step_minutes": STEP_MINUTES,
        "weights": WEIGHTS,
    }
    return body


def _shell(**overrides: Any) -> dict[str, Any]:
    epoch = _epoch()
    archive: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "contract_version": CONTRACT_VERSION,
        "synthetic": True,
        "not_personal_health_data": True,
        "contains_phi": False,
        "study_started": False,
        "collect_from_phone": False,
        "live_observer_connected": False,
        "research_consent": REQUIRED_CONSENT,
        "units": "mg/dL",
        "generation_delay_policy": GENERATION_DELAY_POLICY,
        "freeze_utc": FREEZE_UTC,
        "last_inspected_origin_utc": LAST_INSPECTED_UTC,
        "horizon_minutes": list(HORIZON_MINUTES),
        "max_records": 32,
        "max_archive_bytes": 1_000_000,
        "epoch": epoch,
        "epoch_sha256": epoch_identity_sha256(epoch),
        "records": [],
    }
    archive.update(overrides)
    return archive


def _record(
    *,
    canonical_id: str,
    record_class: str,
    origin: str,
    epoch_sha: str,
    point: list[int],
    outcome: list[int | None],
    outcome_status: str,
    outcome_available: str | None,
    availability: str = "available",
    abstain: list[bool] | None = None,
    q05: list[int | None] | None = None,
    q95: list[int | None] | None = None,
    input_cutoff: str | None = None,
    generated: str | None = None,
    recording: str | None = None,
    targets: list[str] | None = None,
    artifact_sha256: str | None = None,
) -> dict[str, Any]:
    width = len(point)
    flags = [False] * width if abstain is None else abstain
    lows: list[int | None] = []
    highs: list[int | None] = []
    for flag, value in zip(flags, point, strict=True):
        lows.append(None if flag else value - 10)
        highs.append(None if flag else value + 10)
    if q05 is not None:
        lows = q05
    if q95 is not None:
        highs = q95
    body: dict[str, Any] = {
        "canonical_id": canonical_id,
        "record_class": record_class,
        "origin_utc": origin,
        "forecast_generated_utc": origin if generated is None else generated,
        "input_cutoff_utc": origin if input_cutoff is None else input_cutoff,
        "recording_utc": origin if recording is None else recording,
        "target_utc": [
            _add_minutes(origin, offset) for offset in HORIZON_MINUTES
        ]
        if targets is None
        else targets,
        "availability": availability,
        "outcome_status": outcome_status,
        "outcome_available_utc": outcome_available,
        "outcome_mg_dl": outcome,
        "point_mg_dl": point,
        "q05_mg_dl": lows,
        "q95_mg_dl": highs,
        "abstain": flags,
        "artifact_sha256": (
            epoch_sha if artifact_sha256 is None else artifact_sha256
        ),
    }
    body["forecast_sha256"] = forecast_identity_sha256(body)
    return body


def _expect(stop_reason: str | None, **counts: Any) -> dict[str, Any]:
    expected = {
        "accepted": stop_reason is None,
        "stop_reason": stop_reason,
        "gate_1c_pass": False,
        "prospective_evidence": PENDING,
        "study_started": False,
        "synthetic_is_personal_evidence": False,
        "may_display_as_personal_evidence": False,
        "personal_use_authorized": False,
        "phone_export": "NOT_PERFORMED",
        "scored_cells": 0,
        "abstained_cells": 0,
        "absolute_error_sum": 0,
        "missing_outcomes": 0,
        "partial_outcomes": 0,
        "expired_forecasts": 0,
        "duplicates_deduped": 0,
        "conflicts_quarantined": 0,
        "quarantined_ids": [],
        "mae_by_class": {},
        "dispositions": [],
    }
    expected.update(counts)
    return expected


def _case(
    name: str,
    archive: dict[str, Any],
    expected: dict[str, Any],
    submitted_bytes: int = 4096,
) -> dict[str, Any]:
    return {
        "name": name,
        "submitted_bytes": submitted_bytes,
        "expected": expected,
        "archive": archive,
    }


def _prospective_origin() -> str:
    return "2024-07-01T12:00:00Z"


def _mature_available(origin: str) -> str:
    text = _add_minutes(origin, 10)
    if text is None:
        raise RuntimeError("origin does not parse")
    return text


def build_cases() -> dict[str, Any]:
    """Synthetic cases. Expected counts are literals, not a second evaluator."""
    epoch_sha = epoch_identity_sha256(_epoch())
    origin = _prospective_origin()
    mature = _mature_available(origin)
    historical_origin = "2024-05-01T12:00:00Z"
    replay_origin = "2024-05-20T12:00:00Z"
    prospective = _record(
        canonical_id="prospective-mature-1",
        record_class="genuine_prospective",
        origin=origin,
        epoch_sha=epoch_sha,
        point=[100, 110],
        outcome=[102, 114],
        outcome_status="mature",
        outcome_available=mature,
    )
    historical = _record(
        canonical_id="historical-replay-1",
        record_class="previously_inspected_historical_replay",
        origin=historical_origin,
        epoch_sha=epoch_sha,
        point=[100, 100],
        outcome=[100, 105],
        outcome_status="mature",
        outcome_available=_mature_available(historical_origin),
    )
    replay = _record(
        canonical_id="post-freeze-replay-1",
        record_class="post_freeze_replay",
        origin=replay_origin,
        epoch_sha=epoch_sha,
        point=[90, 90],
        outcome=[90, 96],
        outcome_status="mature",
        outcome_available=_mature_available(replay_origin),
    )
    missing = _record(
        canonical_id="missing-outcome-1",
        record_class="genuine_prospective",
        origin=origin,
        epoch_sha=epoch_sha,
        point=[100, 110],
        outcome=[None, None],
        outcome_status="missing",
        outcome_available=None,
    )
    partial_available = _add_minutes(origin, 5)
    if partial_available is None:
        raise RuntimeError("partial clock failed")
    partial = _record(
        canonical_id="partial-outcome-1",
        record_class="genuine_prospective",
        origin=origin,
        epoch_sha=epoch_sha,
        point=[103, 110],
        outcome=[100, None],
        outcome_status="partial",
        outcome_available=partial_available,
    )
    duplicate = _record(
        canonical_id="duplicate-forecast-1",
        record_class="genuine_prospective",
        origin=origin,
        epoch_sha=epoch_sha,
        point=[100, 110],
        outcome=[102, 114],
        outcome_status="mature",
        outcome_available=mature,
    )
    conflict_a = _record(
        canonical_id="conflict-forecast-1",
        record_class="genuine_prospective",
        origin=origin,
        epoch_sha=epoch_sha,
        point=[100, 110],
        outcome=[102, 114],
        outcome_status="mature",
        outcome_available=mature,
    )
    conflict_b = _record(
        canonical_id="conflict-forecast-1",
        record_class="genuine_prospective",
        origin=origin,
        epoch_sha=epoch_sha,
        point=[80, 80],
        outcome=[102, 114],
        outcome_status="mature",
        outcome_available=mature,
    )
    expired = _record(
        canonical_id="expired-forecast-1",
        record_class="genuine_prospective",
        origin=origin,
        epoch_sha=epoch_sha,
        point=[100, 110],
        outcome=[102, 114],
        outcome_status="mature",
        outcome_available=mature,
        availability="expired",
    )
    abstained = _record(
        canonical_id="abstention-1",
        record_class="genuine_prospective",
        origin=origin,
        epoch_sha=epoch_sha,
        point=[150, 110],
        outcome=[100, 108],
        outcome_status="mature",
        outcome_available=mature,
        abstain=[True, False],
    )
    bad_identity = _record(
        canonical_id="bad-identity-1",
        record_class="genuine_prospective",
        origin=origin,
        epoch_sha=epoch_sha,
        point=[100, 110],
        outcome=[102, 114],
        outcome_status="mature",
        outcome_available=mature,
        artifact_sha256="0" * 64,
    )
    bad_time = _record(
        canonical_id="bad-time-1",
        record_class="genuine_prospective",
        origin=origin,
        epoch_sha=epoch_sha,
        point=[100, 110],
        outcome=[102, 114],
        outcome_status="mature",
        outcome_available=mature,
        input_cutoff=_add_minutes(origin, 5),
    )
    wide = _record(
        canonical_id="wide-horizon-1",
        record_class="genuine_prospective",
        origin=origin,
        epoch_sha=epoch_sha,
        point=[100, 110, 120],
        outcome=[102, 114, 118],
        outcome_status="mature",
        outcome_available=mature,
        abstain=[False, False, False],
        q05=[90, 100, 110],
        q95=[110, 120, 130],
        targets=[
            _add_minutes(origin, 5),
            _add_minutes(origin, 10),
        ],
    )
    corrupted = _record(
        canonical_id="corrupted-interval-1",
        record_class="genuine_prospective",
        origin=origin,
        epoch_sha=epoch_sha,
        point=[100, 110],
        outcome=[102, 114],
        outcome_status="mature",
        outcome_available=mature,
        q05=[130, 100],
        q95=[120, 130],
    )
    resource_one = _record(
        canonical_id="resource-1",
        record_class="genuine_prospective",
        origin=origin,
        epoch_sha=epoch_sha,
        point=[100, 110],
        outcome=[102, 114],
        outcome_status="mature",
        outcome_available=mature,
    )
    resource_two = _record(
        canonical_id="resource-2",
        record_class="previously_inspected_historical_replay",
        origin=historical_origin,
        epoch_sha=epoch_sha,
        point=[100, 100],
        outcome=[100, 105],
        outcome_status="mature",
        outcome_available=_mature_available(historical_origin),
    )
    cases = [
        _case(
            "prospective_mechanics",
            _shell(records=[prospective]),
            _expect(
                None,
                scored_cells=2,
                absolute_error_sum=6,
                mae_by_class={
                    "genuine_prospective": {
                        "scored_cells": 2,
                        "absolute_error_sum": 6,
                    }
                },
                dispositions=[
                    {
                        "canonical_id": "prospective-mature-1",
                        "record_class": "genuine_prospective",
                        "disposition": "scored",
                    }
                ],
            ),
        ),
        _case(
            "post_freeze_replay",
            _shell(records=[replay]),
            _expect(
                None,
                scored_cells=2,
                absolute_error_sum=6,
                mae_by_class={
                    "post_freeze_replay": {
                        "scored_cells": 2,
                        "absolute_error_sum": 6,
                    }
                },
                dispositions=[
                    {
                        "canonical_id": "post-freeze-replay-1",
                        "record_class": "post_freeze_replay",
                        "disposition": "scored",
                    }
                ],
            ),
        ),
        _case(
            "historical_replay",
            _shell(records=[historical]),
            _expect(
                None,
                scored_cells=2,
                absolute_error_sum=5,
                mae_by_class={
                    "previously_inspected_historical_replay": {
                        "scored_cells": 2,
                        "absolute_error_sum": 5,
                    }
                },
                dispositions=[
                    {
                        "canonical_id": "historical-replay-1",
                        "record_class": (
                            "previously_inspected_historical_replay"
                        ),
                        "disposition": "scored",
                    }
                ],
            ),
        ),
        _case(
            "missing_outcome",
            _shell(records=[missing]),
            _expect(
                None,
                missing_outcomes=1,
                dispositions=[
                    {
                        "canonical_id": "missing-outcome-1",
                        "record_class": "genuine_prospective",
                        "disposition": "retained",
                    }
                ],
            ),
        ),
        _case(
            "partial_outcome",
            _shell(records=[partial]),
            _expect(
                None,
                scored_cells=1,
                absolute_error_sum=3,
                partial_outcomes=1,
                mae_by_class={
                    "genuine_prospective": {
                        "scored_cells": 1,
                        "absolute_error_sum": 3,
                    }
                },
                dispositions=[
                    {
                        "canonical_id": "partial-outcome-1",
                        "record_class": "genuine_prospective",
                        "disposition": "scored",
                    }
                ],
            ),
        ),
        _case(
            "identical_duplicate",
            _shell(records=[duplicate, json.loads(json.dumps(duplicate))]),
            _expect(
                None,
                scored_cells=2,
                absolute_error_sum=6,
                duplicates_deduped=1,
                mae_by_class={
                    "genuine_prospective": {
                        "scored_cells": 2,
                        "absolute_error_sum": 6,
                    }
                },
                dispositions=[
                    {
                        "canonical_id": "duplicate-forecast-1",
                        "record_class": "genuine_prospective",
                        "disposition": "scored",
                    },
                    {
                        "canonical_id": "duplicate-forecast-1",
                        "record_class": "genuine_prospective",
                        "disposition": "deduped",
                    },
                ],
            ),
        ),
        _case(
            "conflicting_duplicate",
            _shell(records=[conflict_a, conflict_b]),
            _expect(
                None,
                conflicts_quarantined=2,
                quarantined_ids=["conflict-forecast-1"],
                dispositions=[
                    {
                        "canonical_id": "conflict-forecast-1",
                        "record_class": "genuine_prospective",
                        "disposition": "quarantined",
                    },
                    {
                        "canonical_id": "conflict-forecast-1",
                        "record_class": "genuine_prospective",
                        "disposition": "quarantined",
                    },
                ],
            ),
        ),
        _case(
            "expired_forecast",
            _shell(records=[expired]),
            _expect(
                None,
                expired_forecasts=1,
                dispositions=[
                    {
                        "canonical_id": "expired-forecast-1",
                        "record_class": "genuine_prospective",
                        "disposition": "retained",
                    }
                ],
            ),
        ),
        _case(
            "abstention",
            _shell(records=[abstained]),
            _expect(
                None,
                scored_cells=1,
                abstained_cells=1,
                absolute_error_sum=2,
                mae_by_class={
                    "genuine_prospective": {
                        "scored_cells": 1,
                        "absolute_error_sum": 2,
                    }
                },
                dispositions=[
                    {
                        "canonical_id": "abstention-1",
                        "record_class": "genuine_prospective",
                        "disposition": "scored",
                    }
                ],
            ),
        ),
        _case(
            "bad_identity",
            _shell(records=[bad_identity]),
            _expect("artifact_identity_mismatch"),
        ),
        _case(
            "bad_time_order",
            _shell(records=[bad_time]),
            _expect("bad_time_order"),
        ),
        _case(
            "inconsistent_horizons",
            _shell(records=[wide]),
            _expect("inconsistent_horizons"),
        ),
        _case(
            "corrupted_intervals",
            _shell(records=[corrupted]),
            _expect("corrupted_intervals"),
        ),
        _case(
            "consent_withdrawal",
            _shell(records=[prospective], research_consent="withdrawn"),
            _expect("consent_withdrawn"),
        ),
        _case(
            "resource_limits",
            _shell(records=[resource_one, resource_two], max_records=1),
            _expect("resource_limit"),
        ),
        _case(
            "rejected_context_144",
            _shell(epoch=_epoch(REJECTED_CONTEXT)),
            _expect("export_contract"),
        ),
        _case(
            "study_not_authorized",
            _shell(records=[prospective], study_started=True),
            _expect("study_not_authorized"),
        ),
    ]
    rejected = cases[-2]["archive"]
    rejected["epoch_sha256"] = epoch_identity_sha256(rejected["epoch"])
    rejected["records"] = [
        _record(
            canonical_id="context-144-1",
            record_class="genuine_prospective",
            origin=origin,
            epoch_sha=rejected["epoch_sha256"],
            point=[100, 110],
            outcome=[102, 114],
            outcome_status="mature",
            outcome_available=mature,
        )
    ]
    return {
        "schema_version": CASES_SCHEMA,
        "contract_version": CONTRACT_VERSION,
        "synthetic": True,
        "not_personal_health_data": True,
        "personal_evidence": False,
        "gate_1c_pass": False,
        "cases": cases,
    }


def fixture_bytes() -> bytes:
    return (
        json.dumps(build_cases(), indent=2, sort_keys=True).encode("utf-8")
        + b"\n"
    )


def write_fixtures(paths: list[Path]) -> None:
    payload = fixture_bytes()
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[2]
    destinations = [
        repo / "aegis-research/tests/fixtures/evidence_contract_cases_v1.json",
        repo
        / "aegis-observational/Tests/Fixtures/evidence_contract_cases_v1.json",
    ]
    write_fixtures(destinations)
    document = json.loads(fixture_bytes())
    mismatches = []
    for case in document["cases"]:
        report = evaluate(case["archive"], case["submitted_bytes"])
        for key, value in case["expected"].items():
            if report[key] != value:
                mismatches.append((case["name"], key, report[key], value))
    if mismatches:
        for item in mismatches:
            print(item)
        raise SystemExit(1)
    print(f"wrote {len(document['cases'])} cases, {len(fixture_bytes())} bytes")
