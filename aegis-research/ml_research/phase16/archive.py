"""Canonical ``aegis.archive.v1`` documents.

Shadow forecasts stored here are paired alternative forecasts under the
treatment policy Trio already followed. They are not counterfactual
treatment outcomes.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import UTC, datetime, timedelta
from typing import Any

SCHEMA_VERSION = "aegis.archive.v1"
TRAJECTORY_TIMING_SCHEMA = "aegis.trajectory_timing.v1"
SHADOW_PREDICTION_MEANING = (
    "paired_alternative_forecast_under_trio_policy_not_counterfactual"
)
BYTE_INTEGRITY_CAVEAT = (
    "SHA-256 proves byte integrity of the archive payload only. "
    "It does not prove causal input availability or that a forecast "
    "was generated prospectively."
)
_UTC_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})"
    r"(?:\.(\d{1,9}))?Z$"
)

_TOP_LEVEL = (
    "schema_version",
    "archive_id",
    "created_at_utc",
    "source_provenance",
    "records",
    "matured_outcomes",
    "revisions",
    "integrity_sha256",
)
_PROVENANCE = (
    "app_version",
    "controller_version",
    "device_class",
    "synthetic",
)


def canonical_body(document: dict[str, Any]) -> bytes:
    """Stable JSON used for the integrity hash. The hash field is excluded."""
    body = {
        key: document[key]
        for key in _TOP_LEVEL
        if key != "integrity_sha256"
    }
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return raw.encode("utf-8")


def integrity_sha256(document: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_body(document)).hexdigest()


def with_integrity(document: dict[str, Any]) -> dict[str, Any]:
    stamped = dict(document)
    stamped["integrity_sha256"] = integrity_sha256(stamped)
    return stamped


def validate_archive(document: dict[str, Any]) -> list[str]:
    """Return schema, provenance, and integrity errors. Empty means valid."""
    errors: list[str] = []
    for key in _TOP_LEVEL:
        if key not in document:
            errors.append(f"missing:{key}")
    if errors:
        return errors
    if document["schema_version"] != SCHEMA_VERSION:
        errors.append("schema_version")
    provenance = document["source_provenance"]
    if not isinstance(provenance, dict):
        errors.append("source_provenance_type")
    else:
        for key in _PROVENANCE:
            if key not in provenance:
                errors.append(f"provenance_missing:{key}")
        if provenance.get("synthetic") is not True and provenance.get(
            "synthetic"
        ) is not False:
            errors.append("provenance_synthetic_flag")
    if document.get("integrity_sha256") != integrity_sha256(document):
        errors.append("integrity_sha256")
    if not isinstance(document["records"], list):
        errors.append("records_type")
        return errors
    if not isinstance(document["matured_outcomes"], list):
        errors.append("outcomes_type")
    if not isinstance(document["revisions"], list):
        errors.append("revisions_type")
    seen_records: set[str] = set()
    seen_forecasts: set[tuple[str, str, str]] = set()
    for record in document["records"]:
        errors.extend(_record_errors(record, seen_records, seen_forecasts))
    record_ids = {
        str(record.get("record_id"))
        for record in document["records"]
        if isinstance(record, dict)
    }
    for outcome in document["matured_outcomes"]:
        errors.extend(_outcome_errors(outcome, record_ids))
    return errors


def _record_errors(
    record: Any,
    seen_records: set[str],
    seen_forecasts: set[tuple[str, str, str]],
) -> list[str]:
    errors: list[str] = []
    if not isinstance(record, dict):
        return ["record_type"]
    for key in (
        "record_id",
        "origin_timestamp_utc",
        "availability_timestamp_utc",
        "cgm_history",
        "native_forecasts",
        "experimental_forecasts",
    ):
        if key not in record:
            errors.append(f"record_missing:{key}")
    record_id = str(record.get("record_id"))
    if record_id in seen_records:
        errors.append(f"duplicate_record:{record_id}")
    seen_records.add(record_id)
    for point in record.get("cgm_history") or []:
        for key in ("timestamp_utc", "value_mg_dl", "status"):
            if key not in point:
                errors.append(f"cgm_missing:{key}")
    for forecast in record.get("native_forecasts") or []:
        for key in (
            "forecast_id",
            "scenario",
            "origin_timestamp_utc",
            "step_minutes",
            "values_mg_dl",
            "available",
            "metadata",
        ):
            if key not in forecast:
                errors.append(f"native_forecast_missing:{key}")
    for forecast in record.get("experimental_forecasts") or []:
        for key in (
            "model_id",
            "artifact_version",
            "feature_contract_version",
            "origin_timestamp_utc",
            "generated_at_utc",
            "step_minutes",
            "point_mg_dl",
            "quantiles",
            "eligible",
            "abstention_reason",
            "resource_metrics",
        ):
            if key not in forecast:
                errors.append(f"experimental_forecast_missing:{key}")
        identity = (
            str(forecast.get("model_id")),
            str(forecast.get("artifact_version")),
            str(forecast.get("origin_timestamp_utc")),
        )
        if identity in seen_forecasts:
            errors.append(f"duplicate_experimental_forecast:{identity[0]}")
        seen_forecasts.add(identity)
        if forecast.get("step_minutes") not in {None, 5}:
            errors.append("experimental_step_minutes")
    return errors


def _outcome_errors(outcome: Any, record_ids: set[str]) -> list[str]:
    if not isinstance(outcome, dict):
        return ["outcome_type"]
    errors: list[str] = []
    for key in (
        "outcome_id",
        "record_id",
        "linked_at_utc",
        "observations",
        "maturity_status",
        "treatment_regime_provenance",
    ):
        if key not in outcome:
            errors.append(f"outcome_missing:{key}")
    if str(outcome.get("record_id")) not in record_ids:
        errors.append("outcome_unknown_record")
    for point in outcome.get("observations") or []:
        for key in ("timestamp_utc", "value_mg_dl", "status"):
            if key not in point:
                errors.append(f"outcome_obs_missing:{key}")
    return errors


def build_synthetic_archive(n_records: int = 48) -> dict[str, Any]:
    """Deterministic synthetic archive. Not a personal export."""
    base = 1_577_836_800
    records = []
    outcomes = []
    for i in range(n_records):
        origin = base + i * 1800
        glucose = [
            round(120.0 + 8.0 * ((i + k) % 5) - 4.0, 2) for k in range(6)
        ]
        history = []
        for back in (2, 1, 0):
            history.append(
                {
                    "timestamp_utc": origin - back * 300,
                    "value_mg_dl": glucose[0] - back,
                    "status": "ok",
                }
            )
        native = [glucose[0] - 1.0] * 6
        experimental = [value + 1.5 for value in glucose]
        records.append(
            {
                "record_id": f"syn-{i:03d}",
                "origin_timestamp_utc": origin,
                "availability_timestamp_utc": origin,
                "cgm_history": history,
                "native_forecasts": [
                    {
                        "forecast_id": f"native-{i:03d}",
                        "scenario": "trio_iob",
                        "origin_timestamp_utc": origin,
                        "step_minutes": 5,
                        "values_mg_dl": native,
                        "available": True,
                        "metadata": {"source": "synthetic"},
                    }
                ],
                "experimental_forecasts": [
                    {
                        "model_id": "synthetic_persistence",
                        "artifact_version": "v0",
                        "feature_contract_version": "aegis.native_obs.v1",
                        "origin_timestamp_utc": origin,
                        "generated_at_utc": origin,
                        "step_minutes": 5,
                        "point_mg_dl": experimental,
                        "quantiles": {
                            "0.05": experimental,
                            "0.95": experimental,
                        },
                        "eligible": i != 3,
                        "abstention_reason": (
                            None if i != 3 else "synthetic_gap"
                        ),
                        "resource_metrics": {"elapsed_ms": 0},
                    }
                ],
            }
        )
        outcomes.append(
            {
                "outcome_id": f"out-{i:03d}",
                "record_id": f"syn-{i:03d}",
                "linked_at_utc": origin + 1800,
                "observations": [
                    {
                        "timestamp_utc": origin + (k + 1) * 300,
                        "value_mg_dl": glucose[k],
                        "status": "ok",
                    }
                    for k in range(6)
                ],
                "maturity_status": "matured",
                "treatment_regime_provenance": "synthetic_policy",
            }
        )
    document = {
        "schema_version": SCHEMA_VERSION,
        "archive_id": "synthetic-archive-v1",
        "created_at_utc": "2020-01-01T00:00:00Z",
        "source_provenance": {
            "app_version": "synthetic",
            "controller_version": "synthetic",
            "device_class": "synthetic",
            "synthetic": True,
        },
        "records": records,
        "matured_outcomes": outcomes,
        "revisions": [],
        "shadow_prediction_meaning": SHADOW_PREDICTION_MEANING,
    }
    return with_integrity(document)


def duplicate_report(document: dict[str, Any]) -> dict[str, list[str]]:
    """Record and forecast identities that occur more than once."""
    records: list[str] = []
    forecasts: list[str] = []
    seen_r: set[str] = set()
    seen_f: set[str] = set()
    for record in document.get("records") or []:
        rid = str(record.get("record_id"))
        if rid in seen_r:
            records.append(rid)
        seen_r.add(rid)
        for forecast in record.get("experimental_forecasts") or []:
            key = (
                f"{forecast.get('model_id')}|"
                f"{forecast.get('artifact_version')}|"
                f"{forecast.get('origin_timestamp_utc')}"
            )
            if key in seen_f:
                forecasts.append(key)
            seen_f.add(key)
    return {"duplicate_records": records, "duplicate_forecasts": forecasts}


def _as_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _utc_parts(value: object) -> tuple[datetime, str] | None:
    """Parse a canonical UTC timestamp. Invalid text stays unavailable."""
    if not isinstance(value, str):
        return None
    match = _UTC_RE.fullmatch(value)
    if match is None:
        return None
    year, month, day, hour, minute, second = (
        int(match.group(index)) for index in range(1, 7)
    )
    fraction = match.group(7) or ""
    try:
        stamp = datetime(year, month, day, hour, minute, second, tzinfo=UTC)
    except ValueError:
        return None
    body = stamp.strftime("%Y-%m-%dT%H:%M:%S")
    canonical = f"{body}.{fraction}Z" if fraction else f"{body}Z"
    if canonical != value:
        return None
    return stamp, fraction


def add_utc_seconds(value: str, seconds: int) -> str | None:
    """Add whole seconds. Fractional seconds are dropped, matching Swift."""
    parsed = _utc_parts(value)
    count = _as_int(seconds)
    if parsed is None or count is None:
        return None
    shifted = parsed[0] + timedelta(seconds=count)
    return shifted.strftime("%Y-%m-%dT%H:%M:%SZ")


def compare_utc(left: object, right: object) -> int | None:
    """Return -1, 0, or 1. Unparseable timestamps compare as unknown."""
    first = _utc_parts(left)
    second = _utc_parts(right)
    if first is None or second is None:
        return None
    left_key = (first[0], (first[1] + "000000000")[:9])
    right_key = (second[0], (second[1] + "000000000")[:9])
    if left_key < right_key:
        return -1
    if left_key > right_key:
        return 1
    return 0


def resolve_trajectory_timestamps(
    timing: dict[str, Any] | None,
) -> list[str] | None:
    """Resolve ``aegis.trajectory_timing.v1``.

    ``None`` means timing is unavailable. Callers must not synthesize
    timestamps and must not include the curve in horizon-matched errors.
    A 48-step ``future_only`` path at 300 seconds covers +5m through +240m.
    """
    if not isinstance(timing, dict):
        return None
    if timing.get("schema_version") != TRAJECTORY_TIMING_SCHEMA:
        return None
    origin = timing.get("origin_utc")
    if not isinstance(origin, str) or _utc_parts(origin) is None:
        return None
    count = _as_int(timing.get("point_count"))
    if count is None or count < 0:
        return None
    first = timing.get("first_predicted_utc")
    offset = timing.get("first_step_offset_seconds")
    if first is not None and offset is not None:
        offset_int = _as_int(offset)
        if offset_int is None or not isinstance(first, str):
            return None
        if add_utc_seconds(origin, offset_int) != first:
            return None
    convention = timing.get("convention")
    if convention == "unknown":
        if first is not None or timing.get("step_seconds") is not None:
            return None
        return None
    if convention == "origin_inclusive":
        if offset != 0:
            return None
        return _even_stamps(origin, 0, timing.get("step_seconds"), count)
    if convention == "future_only":
        offset_int = _as_int(offset)
        if offset_int is None or offset_int <= 0:
            return None
        return _even_stamps(
            origin, offset_int, timing.get("step_seconds"), count
        )
    if convention == "explicit_timestamps":
        explicit = timing.get("explicit_timestamps_utc")
        if (
            not isinstance(explicit, list)
            or len(explicit) != count
            or count == 0
        ):
            return None
        if any(_utc_parts(item) is None for item in explicit):
            return None
        pairs = zip(explicit, explicit[1:], strict=False)
        for earlier, later in pairs:
            order = compare_utc(earlier, later)
            if order is None or order >= 0:
                return None
        return [str(item) for item in explicit]
    return None


def _even_stamps(
    origin: str, offset: int, step: object, count: int
) -> list[str] | None:
    step_int = _as_int(step)
    if step_int is None or step_int <= 0 or count <= 0:
        return None
    stamps: list[str] = []
    for index in range(count):
        stamp = add_utc_seconds(origin, offset + index * step_int)
        if stamp is None:
            return None
        stamps.append(stamp)
    return stamps


def declared_curve_points(scenario: dict[str, Any]) -> int:
    """Points a native curve contributes.

    Expired or absent curves contribute none.
    """
    if scenario.get("available") is not True or scenario.get("expired") is True:
        return 0
    count = _as_int(scenario.get("point_count"))
    if count is None or count < 0:
        return 0
    return count


def counts_as_completed_evidence(maturity_status: object) -> bool:
    """Only the exact token ``matured`` is completed evidence."""
    return maturity_status == "matured"


def model_version_key(
    model_id: str,
    artifact_version_or_hash: str,
    feature_contract_version: str,
    calibration_version: str,
    evaluation_protocol: str,
) -> tuple[str, str, str, str, str]:
    """Composite key. Different generations never share a metric row."""
    return (
        model_id,
        artifact_version_or_hash,
        feature_contract_version,
        calibration_version,
        evaluation_protocol,
    )


def assess_archive_chronology(document: dict[str, Any]) -> dict[str, Any]:
    """Chronology findings. SHA-256 is recorded as byte integrity only."""
    findings: list[dict[str, str]] = []
    seen_records: set[str] = set()
    for record in document.get("records") or []:
        if not isinstance(record, dict):
            continue
        record_id = str(record.get("record_id"))
        if record_id in seen_records:
            findings.append(
                {"code": "duplicate_record_id", "detail": record_id}
            )
        seen_records.add(record_id)
        if (
            compare_utc(
                record.get("availability_timestamp_utc"),
                record.get("origin_timestamp_utc"),
            )
            == 1
        ):
            findings.append(
                {
                    "code": "data_availability_after_origin",
                    "detail": record_id,
                }
            )
        for forecast in record.get("native_forecasts") or []:
            findings.extend(_native_timing_findings(forecast))
        for forecast in record.get("experimental_forecasts") or []:
            findings.extend(_generation_findings(forecast))
            findings.extend(_quantile_findings(forecast))
    seen_observations: set[str] = set()
    for outcome in document.get("matured_outcomes") or []:
        if not isinstance(outcome, dict):
            continue
        outcome_id = str(outcome.get("outcome_id"))
        if outcome.get("retracted") is True:
            findings.append(
                {"code": "retracted_outcome", "detail": outcome_id}
            )
        record_id = str(outcome.get("record_id"))
        linked = outcome.get("linked_at_utc")
        for observation in outcome.get("observations") or []:
            if not isinstance(observation, dict):
                continue
            stamp = observation.get("timestamp_utc")
            if compare_utc(linked, stamp) == -1:
                findings.append(
                    {
                        "code": "outcome_linked_before_observation",
                        "detail": outcome_id,
                    }
                )
            if isinstance(stamp, str):
                key = f"{record_id}|{stamp}"
                if key in seen_observations:
                    findings.append(
                        {"code": "duplicate_observation", "detail": key}
                    )
                seen_observations.add(key)
    findings.append(
        {"code": "byte_integrity_only", "detail": BYTE_INTEGRITY_CAVEAT}
    )
    return {
        "findings": findings,
        "byte_integrity_caveat": BYTE_INTEGRITY_CAVEAT,
    }


def chronology_violation(document: dict[str, Any]) -> str | None:
    """First blocking chronology code, ignoring the byte-integrity note."""
    report = assess_archive_chronology(document)
    for finding in report["findings"]:
        if finding["code"] != "byte_integrity_only":
            return str(finding["code"])
    return None


def completed_outcomes(document: dict[str, Any]) -> list[dict[str, Any]]:
    """Winning non-retracted ``matured`` revision, one row per timestamp."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for outcome in document.get("matured_outcomes") or []:
        if not isinstance(outcome, dict):
            continue
        if outcome.get("maturity_status") != "matured":
            continue
        if outcome.get("retracted") is True:
            continue
        grouped.setdefault(str(outcome.get("record_id")), []).append(outcome)
    selected: list[dict[str, Any]] = []
    for record_id in sorted(grouped):
        winner = max(grouped[record_id], key=_outcome_rank)
        seen: set[str] = set()
        observations: list[Any] = []
        linked = winner.get("linked_at_utc")
        for observation in winner.get("observations") or []:
            if not isinstance(observation, dict):
                continue
            stamp = observation.get("timestamp_utc")
            if not isinstance(stamp, str) or stamp in seen:
                continue
            if compare_utc(linked, stamp) == -1:
                continue
            seen.add(stamp)
            observations.append(observation)
        copy = dict(winner)
        copy["observations"] = observations
        selected.append(copy)
    return selected


def _outcome_rank(outcome: dict[str, Any]) -> tuple[int, str, str]:
    revision = outcome.get("revision_number")
    if isinstance(revision, bool) or not isinstance(revision, int):
        revision = 0
    recorded = outcome.get("recorded_at_utc")
    if not isinstance(recorded, str):
        linked = outcome.get("linked_at_utc")
        recorded = linked if isinstance(linked, str) else ""
    outcome_id = outcome.get("outcome_id")
    identity = outcome_id if isinstance(outcome_id, str) else ""
    return revision, recorded, identity


def prospective_pair_allowed(
    forecast: dict[str, Any], observation_timestamp: str
) -> bool:
    """Prospective shadow evidence requires generation before the outcome."""
    mode = forecast.get("evaluation_mode") or "historical_replay"
    if mode != "prospective_live_shadow":
        return True
    return (
        compare_utc(forecast.get("generated_at_utc"), observation_timestamp)
        == -1
    )


def _native_timing_findings(forecast: Any) -> list[dict[str, str]]:
    if not isinstance(forecast, dict):
        return []
    timing = forecast.get("trajectory_timing")
    if not isinstance(timing, dict):
        return []
    resolved = resolve_trajectory_timestamps(timing)
    forecast_id = str(forecast.get("forecast_id"))
    if resolved is None and timing.get("convention") != "unknown":
        return [{"code": "native_timing_misaligned", "detail": forecast_id}]
    if resolved is None:
        return []
    values = forecast.get("values_mg_dl") or []
    aligned = len(resolved) == len(values)
    if not aligned and forecast.get("available") is not False:
        return [{"code": "native_timing_misaligned", "detail": forecast_id}]
    return []


def _generation_findings(forecast: Any) -> list[dict[str, str]]:
    if not isinstance(forecast, dict):
        return []
    findings: list[dict[str, str]] = []
    model_id = str(forecast.get("model_id"))
    generated_before_origin = (
        compare_utc(
            forecast.get("generated_at_utc"),
            forecast.get("origin_timestamp_utc"),
        )
        == -1
    )
    if generated_before_origin:
        findings.append(
            {
                "code": "forecast_generated_before_origin",
                "detail": model_id,
            }
        )
    timing = forecast.get("trajectory_timing")
    if isinstance(timing, dict) and timing.get("convention") != "unknown":
        if resolve_trajectory_timestamps(timing) is None:
            findings.append(
                {
                    "code": "experimental_timing_misaligned",
                    "detail": model_id,
                }
            )
    return findings


def _quantile_findings(forecast: Any) -> list[dict[str, str]]:
    if not isinstance(forecast, dict):
        return []
    quantiles = forecast.get("quantiles")
    if not isinstance(quantiles, dict):
        return []
    model_id = str(forecast.get("model_id"))

    def probability(key: object) -> float:
        try:
            return float(str(key))
        except ValueError:
            return -1.0

    keys = sorted(quantiles, key=probability)
    for key in keys:
        level = probability(key)
        if not math.isfinite(level) or level <= 0.0 or level >= 1.0:
            return [{"code": "quantile_probability", "detail": model_id}]
    points = forecast.get("point_mg_dl") or []
    if not isinstance(points, list) or len(points) == 0 or len(keys) < 2:
        return []
    for index in range(len(points)):
        previous: float | None = None
        for key in keys:
            values = quantiles.get(key)
            if not isinstance(values, list) or index >= len(values):
                continue
            value = values[index]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return [{"code": "quantile_non_finite", "detail": model_id}]
            number = float(value)
            if not math.isfinite(number):
                return [{"code": "quantile_non_finite", "detail": model_id}]
            if previous is not None and number < previous:
                return [
                    {"code": "quantile_not_monotonic", "detail": model_id}
                ]
            previous = number
    return []
