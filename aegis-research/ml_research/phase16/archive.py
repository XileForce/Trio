"""Canonical ``aegis.archive.v1`` documents.

Shadow forecasts stored here are paired alternative forecasts under the
treatment policy Trio already followed. They are not counterfactual
treatment outcomes.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

SCHEMA_VERSION = "aegis.archive.v1"
SHADOW_PREDICTION_MEANING = (
    "paired_alternative_forecast_under_trio_policy_not_counterfactual"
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
