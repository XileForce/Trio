"""Offline analysis of a synthetic observational study archive.

Scores archived native Trio scenarios and paired alternative forecasts
only after outcomes mature. IOB, COB, UAM, and ZT stay separate. A
counterfactual record is retained and is not an observed treatment
effect. This module does not import Trio and does not emit dosing advice.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = "phase2f.independent_observational_study.v1"
SCHEMA_VERSION = "aegis.observational_study_demonstration.v1"
REQUIRED_FRAMING = (
    "paired_alternative_forecast_under_trio_policy_not_counterfactual"
)
REQUIRED_CONSENT = "granted_for_observational_research_only"
SCENARIOS = ("IOB", "COB", "UAM", "ZT")
CONTEXT_STEPS = 288
CHANNELS = (
    "glucose",
    "glucose_observed",
    "glucose_trend",
    "minutes_since_last_glucose",
    "hr",
    "hr_observed",
    "active_energy",
    "active_energy_observed",
    "steps",
    "steps_observed",
    "sleep",
    "sleep_observed",
    "workout_elapsed_min",
    "workout_observed",
    "tod_sin",
    "tod_cos",
    "dow_sin",
    "dow_cos",
    "circadian_observed",
)
IDENTITY_KEYS = (
    "model_id",
    "artifact_version",
    "feature_contract_version",
    "calibration_version",
    "evaluation_protocol",
    "weights",
    "context_steps",
    "channels",
    "observation_masks",
    "parameters",
    "horizon_steps",
    "step_minutes",
    "family",
)
_AVAILABILITY = ("available", "unavailable", "expired")
_OUTCOMES = ("mature", "immature", "missing")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _whole(value: Any) -> str:
    number = float(value)
    if not number.is_integer():
        raise ValueError("demonstration glucose values are whole mg/dL")
    return str(int(number))


def artifact_identity_text(artifact: dict[str, Any]) -> str:
    """Stable identity text. The stored SHA-256 is not part of the text."""
    lines: list[str] = []
    for key in IDENTITY_KEYS:
        if key not in artifact or artifact[key] is None:
            continue
        lines.append(f"{key}={artifact[key]}")
    return "\n".join(lines) + "\n"


def artifact_identity_sha256(artifact: dict[str, Any]) -> str:
    return _sha256_text(artifact_identity_text(artifact))


def canonical_forecast_text(record: dict[str, Any]) -> str:
    """Original forecast bytes. Outcome glucose is not included."""
    lines: list[str] = []
    natives = sorted(
        record["native_forecasts"], key=lambda item: str(item["scenario"])
    )
    for item in natives:
        values = ",".join(_whole(value) for value in item["values_mg_dl"])
        lines.append(
            f"native {item['scenario']} {item['availability']} [{values}]"
        )
    experiments = sorted(
        record["experimental_forecasts"],
        key=lambda item: (item["model_id"], item["artifact_version"]),
    )
    for item in experiments:
        values = ",".join(_whole(value) for value in item["values_mg_dl"])
        lines.append(
            f"ml {item['model_id']} {item['artifact_version']} [{values}]"
        )
    return "\n".join(lines) + "\n"


def forecast_sha256(record: dict[str, Any]) -> str:
    return _sha256_text(canonical_forecast_text(record))


def _mae(errors: list[int]) -> float | None:
    if not errors:
        return None
    return sum(errors) / len(errors)


def _stopped(document: dict[str, Any], reason: str) -> dict[str, Any]:
    return {
        "stopped": True,
        "stop_reason": reason,
        "protocol_version": PROTOCOL_VERSION,
        "offline_read_only": True,
        "live_observer_connected": False,
        "treatment_influence_requested": False,
        "dosing_advice_emitted": False,
        "personal_use_authorized": False,
        "may_display_as_personal_evidence": False,
        "independent_review_satisfied": False,
        "independent_review_recorded": False,
        "synthetic_demonstration": bool(document.get("synthetic")),
        "original_forecasts_rewritten": False,
        "scenarios_blended": False,
        "native_scenarios_pooled": False,
        "observational_versus_counterfactual_separated": True,
        "counterfactual_records_excluded": 0,
        "immature_outcomes": 0,
        "missing_outcomes": 0,
        "insufficient_context_records": 0,
        "missing_channel_steps": 0,
        "scored_native_pairs": 0,
        "scored_model_pairs": 0,
        "records_considered": 0,
        "sleep_channel_zero_coverage": False,
        "scenarios": [],
        "models": [],
    }


def _review_ok(document: dict[str, Any]) -> bool:
    review = document.get("independent_review")
    if not isinstance(review, dict):
        return False
    return (
        review.get("accepted") is True
        and review.get("protocol_version") == PROTOCOL_VERSION
        and isinstance(review.get("review_id"), str)
        and review["review_id"] != ""
        and review.get("reviewer_role") == "independent_methodologist"
    )


def _gate(document: dict[str, Any], archive_bytes: int) -> str | None:
    if document.get("schema_version") != SCHEMA_VERSION:
        return "malformed"
    if document.get("protocol_version") != PROTOCOL_VERSION:
        return "malformed"
    if document.get("offline_read_only") is not True:
        return "not_offline"
    if document.get("live_observer_connected") is True:
        return "live_observer_connected"
    if (
        document.get("treatment_influence_requested") is True
        or document.get("dosing_advice_authorized") is True
        or document.get("alerts_authorized") is True
    ):
        return "treatment_influence_requested"
    if document.get("research_consent") != REQUIRED_CONSENT:
        return "consent_not_granted"
    if document.get("shadow_prediction_meaning") != REQUIRED_FRAMING:
        return "framing"
    synthetic = document.get("synthetic")
    if document.get("contains_phi") is True:
        return "privacy"
    if (
        synthetic is True
        and document.get("not_personal_health_data") is not True
    ):
        return "privacy"
    if (
        synthetic is not True
        and document.get("not_personal_health_data") is True
    ):
        return "privacy"
    retention = document.get("retention")
    if not isinstance(retention, dict):
        return "retention_policy"
    if (
        retention.get("phi_deletion_required") is not True
        or retention.get("personal_export_allowed") is not False
        or retention.get("research_data_leaves_device") is not False
    ):
        return "retention_policy"
    if synthetic is not True and not _review_ok(document):
        return "independent_review_required"
    limits = document.get("resource_limits")
    records = document.get("records")
    if not isinstance(limits, dict) or not isinstance(records, list):
        return "malformed"
    if len(records) > int(limits["max_records"]) or archive_bytes > int(
        limits["max_archive_bytes"]
    ):
        return "resource_limit"
    return _gate_records(document, records)


def _gate_records(
    document: dict[str, Any], records: list[dict[str, Any]]
) -> str | None:
    contract = document.get("selected_lstm_contract")
    expected = {
        "architecture_id": "lstm_typed_step_v1",
        "context_steps": CONTEXT_STEPS,
        "channels": 19,
        "observation_masks": 19,
        "packed_width": 38,
        "parameters": 31177,
        "rejected_context_steps": 144,
        "weights": "synthetic",
    }
    if not isinstance(contract, dict):
        return "export_contract"
    for key, value in expected.items():
        if contract.get(key) != value:
            return "export_contract"
    provenance = document.get("native_provenance")
    if not isinstance(provenance, dict):
        return "native_provenance"
    if (
        provenance.get("source") != "archived_native_trio_forecast"
        or provenance.get("recomputation") != "prohibited"
        or provenance.get("scenarios_are_distinct") is not True
        or provenance.get("iob_cob_uam_zt_are_not_interchangeable") is not True
        or not provenance.get("software_version")
    ):
        return "native_provenance"
    if document.get("feature_availability_time") != "prediction_time_only":
        return "feature_availability"
    if document.get("future_values_not_used_to_impute") is not True:
        return "feature_availability"
    registry = _registry(document.get("frozen_artifacts"))
    if registry is None:
        return "artifact_identity_mismatch"
    seen_ids: set[str] = set()
    seen_origins: set[str] = set()
    for record in records:
        reason = _gate_record(record, registry, seen_ids, seen_origins)
        if reason is not None:
            return reason
    return None


def _registry(artifacts: Any) -> dict[tuple[str, str], dict[str, Any]] | None:
    if not isinstance(artifacts, list) or not artifacts:
        return None
    found: dict[tuple[str, str], dict[str, Any]] = {}
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            return None
        digest = artifact_identity_sha256(artifact)
        if digest != artifact.get("artifact_sha256"):
            return None
        if artifact.get("weights") != "synthetic":
            return None
        key = (str(artifact["model_id"]), str(artifact["artifact_version"]))
        if key in found:
            return None
        found[key] = artifact
    return found


def _gate_record(
    record: dict[str, Any],
    registry: dict[tuple[str, str], dict[str, Any]],
    seen_ids: set[str],
    seen_origins: set[str],
) -> str | None:
    record_id = record.get("record_id")
    origin = record.get("origin_timestamp_utc")
    if not isinstance(record_id, str) or not record_id or record_id in seen_ids:
        return "malformed"
    if not isinstance(origin, str) or not origin or origin in seen_origins:
        return "malformed"
    seen_ids.add(record_id)
    seen_origins.add(origin)
    if record.get("counts_as_observed_treatment_effect") is not False:
        return "framing"
    if record.get("context_steps_required") != CONTEXT_STEPS:
        return "export_contract"
    observed = record.get("context_steps_observed")
    if not isinstance(observed, int) or isinstance(observed, bool):
        return "malformed"
    if observed < 0 or observed > CONTEXT_STEPS:
        return "malformed"
    availability = record.get("channel_availability")
    if not isinstance(availability, dict):
        return "feature_availability"
    if set(availability) != set(CHANNELS):
        return "feature_availability"
    for name in CHANNELS:
        steps = availability[name]
        if not isinstance(steps, int) or isinstance(steps, bool):
            return "feature_availability"
        if steps < 0 or steps > observed:
            return "feature_availability"
    horizons = record.get("horizon_minutes")
    if not isinstance(horizons, list) or not horizons:
        return "malformed"
    status = record.get("outcome_status")
    if status not in _OUTCOMES:
        return "malformed"
    if status == "mature":
        glucose = record.get("observed_glucose_mg_dl")
        if not isinstance(glucose, list) or len(glucose) != len(horizons):
            return "malformed"
    natives = record.get("native_forecasts")
    if not isinstance(natives, list):
        return "malformed"
    scenarios = [item.get("scenario") for item in natives]
    if len(natives) != 4 or set(scenarios) != set(SCENARIOS):
        return "malformed"
    for item in natives:
        if item.get("availability") not in _AVAILABILITY:
            return "native_provenance"
        if item.get("availability") == "available" and (
            len(item.get("values_mg_dl", [])) != len(horizons)
        ):
            return "malformed"
    experiments = record.get("experimental_forecasts")
    if not isinstance(experiments, list) or not experiments:
        return "artifact_identity_mismatch"
    for item in experiments:
        key = (item.get("model_id"), item.get("artifact_version"))
        artifact = registry.get(key)
        if artifact is None:
            return "artifact_identity_mismatch"
        if item.get("artifact_sha256") != artifact["artifact_sha256"]:
            return "artifact_identity_mismatch"
        for field in (
            "feature_contract_version",
            "calibration_version",
            "evaluation_protocol",
        ):
            if item.get(field) != artifact.get(field):
                return "artifact_identity_mismatch"
        if len(item.get("values_mg_dl", [])) != len(horizons):
            return "malformed"
    if record.get("forecast_sha256") != forecast_sha256(record):
        return "forecast_mutated"
    return None


def _score(document: dict[str, Any]) -> dict[str, Any]:
    native_errors: dict[str, list[int]] = {name: [] for name in SCENARIOS}
    availability = {
        name: {"available": 0, "unavailable": 0, "expired": 0}
        for name in SCENARIOS
    }
    model_errors: dict[tuple[str, str], list[int]] = {}
    counterfactual = 0
    immature = 0
    missing = 0
    insufficient = 0
    missing_steps = 0
    sleep_zero = False
    for record in document["records"]:
        observed = int(record["context_steps_observed"])
        for name in CHANNELS:
            steps = int(record["channel_availability"][name])
            missing_steps += observed - steps
            if name == "sleep" and steps == 0 and observed > 0:
                sleep_zero = True
        if record["counterfactual_treatment_outcome"] is True:
            counterfactual += 1
            continue
        for item in record["native_forecasts"]:
            availability[item["scenario"]][item["availability"]] += 1
        status = record["outcome_status"]
        if status == "immature":
            immature += 1
            continue
        if status == "missing":
            missing += 1
            continue
        glucose = [int(value) for value in record["observed_glucose_mg_dl"]]
        for item in record["native_forecasts"]:
            if item["availability"] != "available":
                continue
            predicted = [int(value) for value in item["values_mg_dl"]]
            native_errors[item["scenario"]].extend(
                abs(left - right) for left, right in zip(predicted, glucose)
            )
        if observed < CONTEXT_STEPS:
            insufficient += 1
            continue
        for item in record["experimental_forecasts"]:
            key = (item["model_id"], item["artifact_version"])
            predicted = [int(value) for value in item["values_mg_dl"]]
            model_errors.setdefault(key, []).extend(
                abs(left - right) for left, right in zip(predicted, glucose)
            )
    scenarios = []
    for name in SCENARIOS:
        errors = native_errors[name]
        counts = availability[name]
        scenarios.append(
            {
                "scenario": name,
                "scored_pairs": len(errors),
                "absolute_error_sum": sum(errors),
                "mae_mg_dl": _mae(errors),
                "available": counts["available"],
                "unavailable": counts["unavailable"],
                "expired": counts["expired"],
            }
        )
    models = []
    for key in sorted(model_errors):
        errors = model_errors[key]
        models.append(
            {
                "model_id": key[0],
                "artifact_version": key[1],
                "scored_pairs": len(errors),
                "absolute_error_sum": sum(errors),
                "mae_mg_dl": _mae(errors),
            }
        )
    review_ok = _review_ok(document)
    synthetic = document["synthetic"] is True
    return {
        "stopped": False,
        "stop_reason": None,
        "protocol_version": PROTOCOL_VERSION,
        "offline_read_only": True,
        "live_observer_connected": False,
        "treatment_influence_requested": False,
        "dosing_advice_emitted": False,
        "personal_use_authorized": False,
        "may_display_as_personal_evidence": (not synthetic) and review_ok,
        "independent_review_satisfied": review_ok,
        "independent_review_recorded": review_ok,
        "synthetic_demonstration": synthetic,
        "original_forecasts_rewritten": False,
        "scenarios_blended": False,
        "native_scenarios_pooled": False,
        "observational_versus_counterfactual_separated": True,
        "counterfactual_records_excluded": counterfactual,
        "immature_outcomes": immature,
        "missing_outcomes": missing,
        "insufficient_context_records": insufficient,
        "missing_channel_steps": missing_steps,
        "scored_native_pairs": sum(
            len(errors) for errors in native_errors.values()
        ),
        "scored_model_pairs": sum(
            len(errors) for errors in model_errors.values()
        ),
        "records_considered": len(document["records"]),
        "sleep_channel_zero_coverage": sleep_zero,
        "scenarios": scenarios,
        "models": models,
    }


def analyze(document: dict[str, Any], archive_bytes: int) -> dict[str, Any]:
    """Run the retrospective workflow, or stop before any score is emitted."""
    reason = _gate(document, archive_bytes)
    if reason is not None:
        return _stopped(document, reason)
    return _score(document)


def _channels(context: int, sleep: int = 0) -> dict[str, int]:
    availability = {name: context for name in CHANNELS}
    availability["sleep"] = sleep
    return availability


def _native(
    scenario: str, availability: str, values: list[int]
) -> dict[str, Any]:
    return {
        "scenario": scenario,
        "availability": availability,
        "values_mg_dl": values,
    }


def _ml(artifact: dict[str, Any], values: list[int]) -> dict[str, Any]:
    return {
        "model_id": artifact["model_id"],
        "artifact_version": artifact["artifact_version"],
        "feature_contract_version": artifact["feature_contract_version"],
        "calibration_version": artifact["calibration_version"],
        "evaluation_protocol": artifact["evaluation_protocol"],
        "artifact_sha256": artifact["artifact_sha256"],
        "values_mg_dl": values,
    }


def _record(
    record_id: str,
    origin: str,
    *,
    context: int,
    outcome_status: str,
    glucose: list[int],
    counterfactual: bool,
    natives: list[dict[str, Any]],
    experiments: list[dict[str, Any]],
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "record_id": record_id,
        "origin_timestamp_utc": origin,
        "context_steps_required": CONTEXT_STEPS,
        "context_steps_observed": context,
        "channel_availability": _channels(context),
        "horizon_minutes": [5, 10],
        "outcome_status": outcome_status,
        "observed_glucose_mg_dl": glucose,
        "counterfactual_treatment_outcome": counterfactual,
        "counts_as_observed_treatment_effect": False,
        "native_forecasts": natives,
        "experimental_forecasts": experiments,
    }
    record["forecast_sha256"] = forecast_sha256(record)
    return record


def _seal(artifact: dict[str, Any]) -> dict[str, Any]:
    sealed = dict(artifact)
    sealed["artifact_sha256"] = artifact_identity_sha256(sealed)
    return sealed


def build_synthetic_demonstration() -> dict[str, Any]:
    """Synthetic archive used by the Swift and Python workflow tests."""
    lstm = _seal(
        {
            "model_id": "frozen-contextual-lstm",
            "artifact_version": "context288-synthetic-v1",
            "feature_contract_version": "aegis.contextual_lstm.context288.v1",
            "calibration_version": "uncalibrated",
            "evaluation_protocol": "independent_evaluation",
            "weights": "synthetic",
            "context_steps": CONTEXT_STEPS,
            "channels": 19,
            "observation_masks": 19,
            "parameters": 31177,
        }
    )
    lightgbm = _seal(
        {
            "model_id": "frozen-contextual-lgb",
            "artifact_version": "ensemble-synthetic-v1",
            "feature_contract_version": "aegis.contextual_lightgbm.v1",
            "calibration_version": "uncalibrated",
            "evaluation_protocol": "independent_evaluation",
            "weights": "synthetic",
            "horizon_steps": 48,
            "step_minutes": 5,
            "family": "representative_lightweight_ensemble",
        }
    )
    complete = _record(
        "synthetic-complete",
        "2024-06-01T12:00:00Z",
        context=288,
        outcome_status="mature",
        glucose=[100, 120],
        counterfactual=False,
        natives=[
            _native("IOB", "available", [100, 110]),
            _native("COB", "available", [108, 109]),
            _native("UAM", "unavailable", []),
            _native("ZT", "expired", [1, 1]),
        ],
        experiments=[
            _ml(lstm, [100, 100]),
            _ml(lightgbm, [110, 120]),
        ],
    )
    short = _record(
        "synthetic-short-context",
        "2024-06-01T18:00:00Z",
        context=100,
        outcome_status="mature",
        glucose=[100, 100],
        counterfactual=False,
        natives=[
            _native("IOB", "available", [100, 100]),
            _native("COB", "unavailable", []),
            _native("UAM", "unavailable", []),
            _native("ZT", "unavailable", []),
        ],
        experiments=[_ml(lstm, [90, 90]), _ml(lightgbm, [90, 90])],
    )
    counterfactual = _record(
        "synthetic-counterfactual",
        "2024-06-02T12:00:00Z",
        context=288,
        outcome_status="mature",
        glucose=[100, 100],
        counterfactual=True,
        natives=[
            _native("IOB", "available", [50, 50]),
            _native("COB", "available", [50, 50]),
            _native("UAM", "available", [50, 50]),
            _native("ZT", "available", [50, 50]),
        ],
        experiments=[_ml(lstm, [50, 50]), _ml(lightgbm, [50, 50])],
    )
    immature = _record(
        "synthetic-immature",
        "2024-06-03T12:00:00Z",
        context=288,
        outcome_status="immature",
        glucose=[80, 80],
        counterfactual=False,
        natives=[
            _native("IOB", "available", [100, 100]),
            _native("COB", "unavailable", []),
            _native("UAM", "unavailable", []),
            _native("ZT", "unavailable", []),
        ],
        experiments=[_ml(lstm, [100, 100]), _ml(lightgbm, [100, 100])],
    )
    missing = _record(
        "synthetic-missing-outcome",
        "2024-06-04T12:00:00Z",
        context=288,
        outcome_status="missing",
        glucose=[],
        counterfactual=False,
        natives=[
            _native("IOB", "available", [70, 70]),
            _native("COB", "unavailable", []),
            _native("UAM", "unavailable", []),
            _native("ZT", "unavailable", []),
        ],
        experiments=[_ml(lstm, [70, 70]), _ml(lightgbm, [70, 70])],
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "synthetic": True,
        "contains_phi": False,
        "not_personal_health_data": True,
        "research_consent": REQUIRED_CONSENT,
        "shadow_prediction_meaning": REQUIRED_FRAMING,
        "offline_read_only": True,
        "live_observer_connected": False,
        "treatment_influence_requested": False,
        "dosing_advice_authorized": False,
        "alerts_authorized": False,
        "feature_availability_time": "prediction_time_only",
        "future_values_not_used_to_impute": True,
        "retention": {
            "retention_class": "synthetic_demonstration",
            "phi_deletion_required": True,
            "personal_export_allowed": False,
            "research_data_leaves_device": False,
        },
        "resource_limits": {"max_records": 32, "max_archive_bytes": 1_000_000},
        "independent_review": {
            "review_id": "synthetic-review-2f",
            "reviewer_role": "independent_methodologist",
            "protocol_version": PROTOCOL_VERSION,
            "accepted": True,
        },
        "native_provenance": {
            "source": "archived_native_trio_forecast",
            "recomputation": "prohibited",
            "software_version": "synthetic-trio-0",
            "scenarios_are_distinct": True,
            "iob_cob_uam_zt_are_not_interchangeable": True,
        },
        "selected_lstm_contract": {
            "architecture_id": "lstm_typed_step_v1",
            "context_steps": CONTEXT_STEPS,
            "channels": 19,
            "observation_masks": 19,
            "packed_width": 38,
            "parameters": 31177,
            "rejected_context_steps": 144,
            "weights": "synthetic",
        },
        "frozen_artifacts": [lstm, lightgbm],
        "records": [complete, short, counterfactual, immature, missing],
    }


def dump_demonstration(path: Path) -> None:
    document = build_synthetic_demonstration()
    text = json.dumps(document, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")
