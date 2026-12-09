"""Matured-outcome scoring of original stored forecasts.

Each record is classified on its own. A mixed archive keeps a separate
report per class. The stored forecast is the only forecast that is
scored. Generation before maturity is not prospective by itself.
Finite glucose is not a maturity proof. This module does not fit a
model, does not replace a stored forecast, and does not collect a
phone export.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.phase18.paired import (
    ENDPOINT_STEPS,
    error_summary,
    row_path_mae,
    time_block_ci,
)
from ml_research.phase110.archive_contract import (
    GENERATION_DELAY_POLICY,
    SCHEMA_VERSION,
)
from ml_research.phase110.duration import (
    evidence_duration,
    prospective_analysis_protocol,
)
from ml_research.phase110.intervals import (
    MalformedInterval,
    interval_report,
    reject_malformed_bounds,
)
from ml_research.phase110.paired_match import matched_paired_comparison

RECORD_CLASSES = (
    "synthetic_engineering",
    "previously_inspected_historical_replay",
    "post_freeze_replay",
    "genuine_prospective",
    "unverifiable",
    "pending",
)
PENDING = "PROSPECTIVE_VALIDATION_PENDING"
_UNSCORED = frozenset({"unverifiable", "pending"})
_SIX_HOURS = 6 * 3600


class FutureEvalError(ValueError):
    """The archive cannot be scored under the future-eval contract."""


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _parse_freeze_utc(text: str) -> int:
    parsed = datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=timezone.utc
    )
    return int(parsed.timestamp())


def classify_record(
    record: dict[str, Any],
    *,
    last_inspected_origin_utc: int,
    freeze_utc: int,
    generation_delay_policy: str | None = None,
) -> str:
    """Classify one record. An explicit class must match the fields."""
    if record.get("synthetic") is True:
        inferred = "synthetic_engineering"
    else:
        origin = _as_int(record.get("origin_utc"))
        if origin is None:
            raise FutureEvalError("Origin time is missing.")
        boundary = int(last_inspected_origin_utc)
        if origin <= boundary:
            inferred = "previously_inspected_historical_replay"
        else:
            inferred = _future_class(
                record,
                origin,
                freeze_utc,
                _policy(record, generation_delay_policy),
            )
    stated = record.get("record_class")
    if stated is not None and str(stated) != inferred:
        raise FutureEvalError("Record class does not match its timestamps.")
    if inferred not in RECORD_CLASSES:
        raise FutureEvalError(f"Unknown record class: {inferred}")
    return inferred


def _policy(record: dict[str, Any], supplied: str | None) -> str | None:
    local = record.get("generation_delay_policy", supplied)
    if local is None:
        return None
    if supplied is not None and record.get("generation_delay_policy") not in (
        None,
        supplied,
    ):
        return None
    return str(local)


def _future_class(
    record: dict[str, Any],
    origin: int,
    freeze_utc: int,
    policy: str | None,
) -> str:
    """Return the class. Generation before maturity is not sufficient."""
    generated = _as_int(record.get("forecast_generated_utc"))
    if generated is None or generated < int(freeze_utc):
        return "post_freeze_replay"
    if generated < origin:
        return "unverifiable"
    cell_instants, length_ok, valid_maturity = _cell_maturity_instants(record)
    if not length_ok or not valid_maturity:
        return "unverifiable"
    if cell_instants is not None:
        recording = _as_int(record.get("recording_utc"))
        cutoff_ts = (
            max(generated, recording) if recording is not None else generated
        )
        any_prospective = any(
            inst is not None and inst > cutoff_ts for inst in cell_instants
        )
        if not any_prospective:
            if any(inst is not None for inst in cell_instants):
                return "post_freeze_replay"
            if _identity_ready(record, origin, generated, policy):
                return "pending"
            return "unverifiable"
        if _identity_ready(record, origin, generated, policy):
            return "genuine_prospective"
        return "unverifiable"
    instant = _maturity_instant(record)
    if instant is not None and instant <= generated:
        return "post_freeze_replay"
    if _proof_complete(record, origin, generated, policy, instant):
        return "genuine_prospective"
    if _identity_ready(record, origin, generated, policy) and instant is None:
        return "pending"
    return "unverifiable"


def _cell_maturity_instants(
    record: dict[str, Any],
) -> tuple[list[int | None] | None, bool, bool]:
    """Return per-target maturity instants, length and order validity."""
    avail_raw = record.get("outcome_available_utc")
    mat_raw = record.get("outcome_matured_utc")
    targets = record.get("target_utc")
    outcome = record.get("outcome")
    if isinstance(targets, list) and isinstance(outcome, list):
        if len(targets) != len(outcome):
            return None, False, False
    if not isinstance(avail_raw, list) and not isinstance(mat_raw, list):
        instant = _maturity_instant(record)
        if instant is not None and isinstance(targets, list) and targets:
            last_target = _as_int(targets[-1])
            if last_target is not None and instant < last_target:
                return None, True, False
        return None, True, True
    ref_len = (
        len(targets)
        if isinstance(targets, list)
        else (len(avail_raw) if isinstance(avail_raw, list) else len(mat_raw))
    )
    if isinstance(avail_raw, list) and len(avail_raw) != ref_len:
        return None, False, False
    if isinstance(mat_raw, list) and len(mat_raw) != ref_len:
        return None, False, False
    if isinstance(outcome, list) and len(outcome) != ref_len:
        return None, False, False
    instants: list[int | None] = []
    for idx in range(ref_len):
        a_val = (
            _as_int(avail_raw[idx])
            if isinstance(avail_raw, list)
            else _as_int(avail_raw)
        )
        m_val = (
            _as_int(mat_raw[idx])
            if isinstance(mat_raw, list)
            else _as_int(mat_raw)
        )
        if a_val is not None and m_val is not None and a_val != m_val:
            return None, True, False
        inst = a_val if a_val is not None else m_val
        if inst is not None and isinstance(targets, list):
            t_val = _as_int(targets[idx])
            if t_val is not None and inst < t_val:
                return None, True, False
        instants.append(inst)
    return instants, True, True


def _maturity_instant(record: dict[str, Any]) -> int | None:
    available = _as_int(record.get("outcome_available_utc"))
    matured = _as_int(record.get("outcome_matured_utc"))
    if available is not None and matured is not None and available != matured:
        return None
    if available is not None:
        return available
    return matured


def _artifact(record: dict[str, Any]) -> str | None:
    value = record.get("artifact_sha256", record.get("artifact_id"))
    if isinstance(value, str) and value:
        return value
    return None


def _targets_ok(record: dict[str, Any], origin: int) -> bool:
    targets = record.get("target_utc")
    if not isinstance(targets, list) or not targets:
        return False
    previous = int(origin)
    for item in targets:
        stamp = _as_int(item)
        if stamp is None or stamp <= previous:
            return False
        previous = stamp
    return True


def _identity_ready(
    record: dict[str, Any],
    origin: int,
    generated: int,
    policy: str | None,
) -> bool:
    recording = _as_int(record.get("recording_utc"))
    cutoff = _as_int(record.get("input_cutoff_utc"))
    if recording is None or cutoff is None:
        return False
    if recording < generated or cutoff > origin or cutoff > generated:
        return False
    if not _targets_ok(record, origin):
        return False
    if _artifact(record) is None:
        return False
    return policy == GENERATION_DELAY_POLICY


def _proof_complete(
    record: dict[str, Any],
    origin: int,
    generated: int,
    policy: str | None,
    instant: int | None,
) -> bool:
    if instant is None or instant <= generated:
        return False
    return _identity_ready(record, origin, generated, policy)


def _pending(detail: str) -> dict[str, Any]:
    return {
        "status": PENDING,
        "prospective_evidence": PENDING,
        "gate_1c": PENDING,
        "gate_1c_pass": False,
        "phone_export": "NOT_PERFORMED",
        "refit": False,
        "replaced_stored_forecast": False,
        "scored": False,
        "n_records": 0,
        "n_duplicates_excluded": 0,
        "n_conflicting_duplicates": 0,
        "n_quarantined_records": 0,
        "n_eligible_future_observations": 0,
        "reports_by_class": {},
        "analysis_protocol": prospective_analysis_protocol(),
        "detail": detail,
    }


def evaluate_archive(
    archive: dict[str, Any] | None,
    *,
    last_inspected_origin_utc: int,
    freeze_utc: int,
) -> dict[str, Any]:
    """Score stored forecasts. Mixed classes are not pooled."""
    if archive is not None and archive.get("collect_from_phone") is True:
        raise FutureEvalError("Refusing to collect from a phone.")
    if archive is not None and archive.get("replace_stored_forecast") is True:
        raise FutureEvalError("Refusing to replace a stored forecast.")
    if archive is not None and archive.get("live_observer_connected") is True:
        raise FutureEvalError("Refusing a live observer.")
    if archive is not None and archive.get("schema_version") == SCHEMA_VERSION:
        raise FutureEvalError(
            "A versioned archive is scored by the evidence contract."
        )
    if archive is None:
        return _pending("no archive was supplied")
    records = archive.get("records")
    if not isinstance(records, list) or not records:
        return _pending("the archive has no records")
    snapshot = copy.deepcopy(records)
    grouped: dict[str, list[dict[str, Any]]] = {
        name: [] for name in RECORD_CLASSES
    }
    policy = archive.get("generation_delay_policy")
    supplied = str(policy) if isinstance(policy, str) else None
    buckets: dict[tuple[str, object], list[dict[str, Any]]] = {}
    order: list[tuple[str, object]] = []
    for record in snapshot:
        label = classify_record(
            record,
            last_inspected_origin_utc=last_inspected_origin_utc,
            freeze_utc=freeze_utc,
            generation_delay_policy=supplied,
        )
        key = _duplicate_key(record, label)
        if key not in buckets:
            order.append(key)
            buckets[key] = []
        buckets[key].append(record)
    duplicates = 0
    conflicts = 0
    quarantined = 0
    for key in order:
        rows = buckets[key]
        label = key[0]
        if len(rows) == 1:
            grouped[label].append(rows[0])
            continue
        points = [_stored_point(row) for row in rows]
        same = all(point == points[0] for point in points)
        if same:
            duplicates += len(rows) - 1
            grouped[label].append(rows[0])
            continue
        conflicts += 1
        quarantined += len(rows)
    reports = {
        name: _score_class(rows, score_outcomes=name not in _UNSCORED)
        for name, rows in grouped.items()
        if rows
    }
    eligible = _eligible_count(reports.get("genuine_prospective"))
    status = PENDING if eligible == 0 else "PENDING_REVIEW"
    return {
        "status": status,
        "prospective_evidence": PENDING if eligible == 0 else "PENDING_REVIEW",
        "gate_1c": PENDING,
        "gate_1c_pass": False,
        "phone_export": "NOT_PERFORMED",
        "refit": False,
        "replaced_stored_forecast": False,
        "ignored_recomputed_forecast": True,
        "calibration_refit": False,
        "scored": True,
        "n_records": int(sum(len(rows) for rows in grouped.values())),
        "n_duplicates_excluded": duplicates,
        "n_conflicting_duplicates": conflicts,
        "n_quarantined_records": quarantined,
        "n_eligible_future_observations": eligible,
        "reports_by_class": reports,
        "analysis_protocol": prospective_analysis_protocol(),
        "detail": "stored forecasts scored without refitting",
    }


def _duplicate_key(record: dict[str, Any], label: str) -> tuple[str, object]:
    canonical = record.get("canonical_id")
    if isinstance(canonical, str) and canonical:
        return label, canonical
    return label, int(record["origin_utc"])


def _eligible_count(report: dict[str, Any] | None) -> int:
    if report is None:
        return 0
    return int(report.get("n_matured_outcomes") or 0)


def _score_class(
    records: list[dict[str, Any]], *, score_outcomes: bool
) -> dict[str, Any]:
    if not score_outcomes:
        return {
            "n_records": len(records),
            "scored_outcomes": False,
            "n_matured_outcomes": 0,
            "reason": "Maturity was not verified for this class.",
            "replaced_stored_forecast": False,
        }
    width = 0
    for record in records:
        point = _stored_point(record)
        width = max(width, len(point))
    primary = [
        record
        for record in records
        if record.get("missing_context") is not True
    ]
    hidden = [
        record for record in records if record.get("missing_context") is True
    ]
    report = _score_rows(primary, width)
    report["n_records"] = len(records)
    report["n_missing_context_records"] = len(hidden)
    report["missing_context"] = (
        _score_rows(hidden, width) if hidden else {"n_records": 0}
    )
    report["replaced_stored_forecast"] = False
    report["calibration_refit"] = False
    return report


def _score_rows(records: list[dict[str, Any]], width: int) -> dict[str, Any]:
    n = len(records)
    if n == 0 or width == 0:
        return {"n_records": 0, "n_matured_outcomes": 0}
    point = np.full((n, width), np.nan, dtype=np.float64)
    low = np.full((n, width), np.nan, dtype=np.float64)
    high = np.full((n, width), np.nan, dtype=np.float64)
    outcome = np.full((n, width), np.nan, dtype=np.float64)
    reference = np.full((n, width), np.nan, dtype=np.float64)
    calibrated = np.full((n, width), np.nan, dtype=np.float64)
    origins = np.empty(n, dtype=np.int64)
    abstain = np.zeros((n, width), dtype=bool)
    missing = 0
    has_interval = False
    has_reference = False
    has_calibrated = False
    for row, record in enumerate(records):
        origins[row] = int(record["origin_utc"])
        stored = _stored_point(record)
        point[row, : len(stored)] = stored
        flags = _abstain_flags(record, len(stored))
        abstain[row, : len(flags)] = flags
        interval = _stored_interval(record)
        if interval is not None:
            has_interval = True
            low[row, : len(interval[0])] = interval[0]
            high[row, : len(interval[1])] = interval[1]
        matured = _matured_outcome(record, width)
        if matured is None:
            missing += 1
        else:
            outcome[row, : len(matured)] = matured
        other = record.get("reference_point")
        if isinstance(other, list):
            has_reference = True
            reference[row, : len(other)] = [
                _finite_or_nan(item) for item in other
            ]
        adjusted = record["stored_forecast"].get("calibrated_point")
        if isinstance(adjusted, list):
            has_calibrated = True
            calibrated[row, : len(adjusted)] = [
                _finite_or_nan(item) for item in adjusted
            ]
    scored_point = point.copy()
    scored_point[abstain] = np.nan
    trajectory = error_summary(outcome, scored_point)
    path = row_path_mae(outcome, scored_point)
    absolute = _absolute_sum(outcome, scored_point)
    matured_rows = int(np.sum(np.any(np.isfinite(outcome), axis=1)))
    matured_cells = int(np.sum(np.isfinite(outcome)))
    eligible_rows = int(
        np.sum(
            np.any(np.isfinite(outcome) & np.isfinite(scored_point), axis=1)
        )
    )
    report: dict[str, Any] = {
        "n_records": n,
        "scored_outcomes": True,
        "n_missing_outcomes": missing,
        "n_matured_outcomes": matured_rows,
        "outcome_coverage": _ratio(matured_rows, n),
        "eligibility_coverage": _ratio(eligible_rows, matured_rows),
        "n_abstained_cells": int(np.sum(abstain)),
        "abstention_rate": _ratio(int(np.sum(abstain)), n * width),
        "trajectory": trajectory,
        "trajectory_error": _mean(path),
        "absolute_error_sum": absolute,
        "horizons": _horizons(
            outcome, scored_point, low, high, abstain, has_interval
        ),
        "evidence_duration": evidence_duration(
            origins,
            matured_targets=matured_cells,
            eligible_origins=eligible_rows,
        ),
        "time_aware_ci": _time_ci(path, origins),
        "paired_comparison": _paired(
            outcome, scored_point, reference, origins, abstain
        )
        if has_reference
        else {"status": "NOT_PROVIDED"},
        "interval": _interval_block(outcome, scored_point, low, high, abstain)
        if has_interval
        else {"status": "NOT_PROVIDED"},
        "calibration_refit": False,
    }
    if has_calibrated:
        calibrated[abstain] = np.nan
        report["calibrated_trajectory"] = error_summary(outcome, calibrated)
        report["raw_trajectory"] = trajectory
    return report


def _stored_point(record: dict[str, Any]) -> list[float]:
    stored = record.get("stored_forecast")
    if not isinstance(stored, dict) or "point" not in stored:
        raise FutureEvalError("A record is missing its stored forecast.")
    point = stored["point"]
    if not isinstance(point, list) or not point:
        raise FutureEvalError("The stored forecast point is empty.")
    return [_finite_or_nan(item) for item in point]


def _abstain_flags(record: dict[str, Any], width: int) -> list[bool]:
    stored = record["stored_forecast"]
    flags = stored.get("abstain")
    if flags is None:
        return [False] * width
    if not isinstance(flags, list) or len(flags) != width:
        raise FutureEvalError("Abstain flags do not match the forecast.")
    return [bool(item) for item in flags]


def _stored_interval(
    record: dict[str, Any],
) -> tuple[list[float], list[float]] | None:
    stored = record["stored_forecast"]
    low = stored.get("low")
    high = stored.get("high")
    if low is None and high is None:
        return None
    if not isinstance(low, list) or not isinstance(high, list):
        raise FutureEvalError("Stored interval edges must be lists.")
    if len(low) != len(high):
        raise FutureEvalError("Stored interval edges differ in length.")
    parsed = (
        [_finite_or_nan(item) for item in low],
        [_finite_or_nan(item) for item in high],
    )
    try:
        reject_malformed_bounds(
            np.asarray(parsed[0], dtype=np.float64),
            np.asarray(parsed[1], dtype=np.float64),
        )
    except MalformedInterval as exc:
        raise FutureEvalError(str(exc)) from exc
    return parsed


def _matured_outcome(record: dict[str, Any], width: int) -> list[float] | None:
    """Return attested cells. Finite glucose by itself is not maturity."""
    outcome = record.get("outcome")
    if not isinstance(outcome, list) or not outcome:
        return None
    if not _maturity_attested(record):
        return None
    values = [_finite_or_nan(item) for item in outcome[:width]]
    generated = _as_int(record.get("forecast_generated_utc"))
    recording = _as_int(record.get("recording_utc"))
    cutoff_ts = (
        max(generated, recording)
        if (generated is not None and recording is not None)
        else generated
    )
    targets = record.get("target_utc")
    cell_instants, length_ok, valid_maturity = _cell_maturity_instants(record)
    if not length_ok or not valid_maturity:
        return None
    if cutoff_ts is not None and cell_instants is not None:
        for idx in range(len(values)):
            if isinstance(targets, list) and idx < len(targets):
                t_val = _as_int(targets[idx])
                if t_val is not None and t_val <= cutoff_ts:
                    values[idx] = float("nan")
            if idx < len(cell_instants):
                inst = cell_instants[idx]
                if inst is None or inst <= cutoff_ts:
                    values[idx] = float("nan")
    if record.get("outcome_status") == "partial":
        seen_gap = False
        for index, value in enumerate(values):
            if not np.isfinite(value):
                seen_gap = True
            elif seen_gap:
                values[index] = float("nan")
    if not any(np.isfinite(item) for item in values):
        return None
    return values


def _maturity_attested(record: dict[str, Any]) -> bool:
    generated = _as_int(record.get("forecast_generated_utc"))
    cell_instants, length_ok, valid_maturity = _cell_maturity_instants(record)
    if not length_ok or not valid_maturity:
        return False
    if cell_instants is not None:
        if generated is not None:
            recording = _as_int(record.get("recording_utc"))
            cutoff_ts = (
                max(generated, recording)
                if recording is not None
                else generated
            )
            return any(
                inst is not None and inst > cutoff_ts for inst in cell_instants
            )
        return any(inst is not None for inst in cell_instants)
    instant = _maturity_instant(record)
    if generated is not None:
        return instant is not None and instant > generated
    status = record.get("outcome_status")
    if status in ("mature", "partial"):
        return True
    if record.get("outcome_matured") is True:
        return True
    return instant is not None


def _finite_or_nan(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise FutureEvalError("Forecast values must be numeric.") from exc
    if not np.isfinite(number):
        return float("nan")
    return number


def _absolute_sum(outcome: np.ndarray, point: np.ndarray) -> float | None:
    ok = np.isfinite(outcome) & np.isfinite(point)
    if not np.any(ok):
        return None
    return round(float(np.sum(np.abs(point[ok] - outcome[ok]))), 6)


def _mean(values: np.ndarray) -> float | None:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return round(float(np.mean(finite)), 6)


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 6)


def _horizons(
    outcome: np.ndarray,
    point: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    abstain: np.ndarray,
    has_interval: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for minute, step in ENDPOINT_STEPS.items():
        key = f"min_{minute}"
        if step >= point.shape[1]:
            out[key] = {"status": "NOT_PROVIDED", "n": 0}
            continue
        summary = error_summary(
            outcome[:, step : step + 1], point[:, step : step + 1]
        )
        summary["status"] = "SCORED" if summary["n"] else "NOT_PROVIDED"
        if has_interval:
            summary["interval"] = _one_interval(
                outcome[:, step],
                point[:, step],
                low[:, step],
                high[:, step],
                abstain[:, step],
            )
        out[key] = summary
    return out


def _one_interval(
    outcome: np.ndarray,
    point: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    abstain: np.ndarray,
) -> dict[str, Any]:
    try:
        return interval_report(
            outcome.reshape(-1, 1),
            point.reshape(-1, 1),
            low.reshape(-1, 1),
            high.reshape(-1, 1),
            abstain.reshape(-1, 1),
        )
    except MalformedInterval as exc:
        raise FutureEvalError(str(exc)) from exc


def _interval_block(
    outcome: np.ndarray,
    point: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    abstain: np.ndarray,
) -> dict[str, Any]:
    try:
        return interval_report(outcome, point, low, high, abstain)
    except MalformedInterval as exc:
        raise FutureEvalError(str(exc)) from exc


def _time_ci(path: np.ndarray, origins: np.ndarray) -> dict[str, Any]:
    return time_block_ci(path, origins, _SIX_HOURS, n_boot=400, seed=42)


def _paired(
    outcome: np.ndarray,
    point: np.ndarray,
    reference: np.ndarray,
    origins: np.ndarray,
    abstain: np.ndarray,
) -> dict[str, Any]:
    compared = matched_paired_comparison(
        outcome,
        point,
        reference,
        origins,
        eligible_model=~abstain,
        n_boot=400,
        seed=42,
    )
    compared["full_path_compared"] = False
    return compared


def evaluate_frozen(
    epoch_dir: str | Path,
    archive: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read sealed epoch, verify full artifact tree, and score archive."""
    from ml_research.phase17.freeze import hash_tree

    root = Path(epoch_dir)
    manifest_path = root / "freeze_manifest.json"
    if not manifest_path.is_file():
        raise FutureEvalError("Frozen epoch manifest is missing.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("epoch_id") != "phase19_baseline_epoch":
        raise FutureEvalError("This evaluator only loads the baseline epoch.")
    if manifest.get("retained_portfolio") is not True:
        raise FutureEvalError("The epoch is not the retained portfolio.")
    recorded_files = manifest.get("files")
    if isinstance(recorded_files, dict):
        actual_files = hash_tree(root)
        actual_files.pop("freeze_manifest.json", None)
        expected_files = dict(recorded_files)
        expected_files.pop("freeze_manifest.json", None)
        if actual_files != expected_files:
            raise FutureEvalError(
                "Sealed epoch artifact tree failed integrity verification."
            )
    boundary = int(manifest["last_inspected_boundary"]["last_origin_utc"])
    freeze_utc = _parse_freeze_utc(str(manifest["freeze_created_utc"]))
    result = evaluate_archive(
        archive,
        last_inspected_origin_utc=boundary,
        freeze_utc=freeze_utc,
    )
    result["epoch_id"] = "phase19_baseline_epoch"
    result["weight_class"] = manifest.get("weight_class")
    result["artifact_tree_verified"] = isinstance(recorded_files, dict)
    result["refit"] = False
    return result


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Score stored forecasts against matured outcomes."
    )
    parser.add_argument("--epoch", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=None)
    args = parser.parse_args()
    archive = None
    if args.archive is not None:
        archive = json.loads(args.archive.read_text(encoding="utf-8"))
    result = evaluate_frozen(args.epoch, archive)
    public = {
        key: result[key]
        for key in (
            "status",
            "prospective_evidence",
            "gate_1c",
            "gate_1c_pass",
            "phone_export",
            "refit",
            "replaced_stored_forecast",
            "scored",
            "n_records",
            "n_duplicates_excluded",
            "n_eligible_future_observations",
        )
        if key in result
    }
    print(json.dumps(public, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
