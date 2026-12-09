"""Matured-outcome scoring of original stored forecasts.

Each record is classified on its own. A mixed archive keeps a separate
report per class. The stored forecast is the only forecast that is
scored. This module does not fit a model, does not replace a stored
forecast, and does not collect a phone export.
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
from ml_research.uncertainty import winkler_interval_score

RECORD_CLASSES = (
    "synthetic_engineering",
    "previously_inspected_historical_replay",
    "post_freeze_replay",
    "genuine_prospective",
)
PENDING = "PROSPECTIVE_VALIDATION_PENDING"
REVIEW = "PENDING_REVIEW"
_SIX_HOURS = 6 * 3600
_ALPHA = 0.10


class FutureEvalError(ValueError):
    """The archive cannot be scored under the future-eval contract."""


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
) -> str:
    """Classify one record. An explicit class must match the fields."""
    if record.get("synthetic") is True:
        inferred = "synthetic_engineering"
    else:
        origin = int(record["origin_utc"])
        boundary = int(last_inspected_origin_utc)
        if origin <= boundary:
            inferred = "previously_inspected_historical_replay"
        else:
            inferred = _future_class(record, origin, freeze_utc)
    stated = record.get("record_class")
    if stated is not None and str(stated) != inferred:
        raise FutureEvalError(
            "Record class does not match its timestamps."
        )
    if inferred not in RECORD_CLASSES:
        raise FutureEvalError(f"Unknown record class: {inferred}")
    return inferred


def _future_class(
    record: dict[str, Any], origin: int, freeze_utc: int
) -> str:
    del origin
    generated = record.get("forecast_generated_utc")
    if generated is None or int(generated) < int(freeze_utc):
        return "post_freeze_replay"
    outcome = record.get("outcome_matured_utc")
    if outcome is not None and int(outcome) <= int(generated):
        return "post_freeze_replay"
    return "genuine_prospective"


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
        "n_eligible_future_observations": 0,
        "reports_by_class": {},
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
    if archive is None:
        return _pending("no archive was supplied")
    records = archive.get("records")
    if not isinstance(records, list) or not records:
        return _pending("the archive has no records")
    snapshot = copy.deepcopy(records)
    grouped: dict[str, list[dict[str, Any]]] = {
        name: [] for name in RECORD_CLASSES
    }
    duplicates = 0
    conflicts = 0
    seen: dict[tuple[str, int], list[float]] = {}
    for record in snapshot:
        label = classify_record(
            record,
            last_inspected_origin_utc=last_inspected_origin_utc,
            freeze_utc=freeze_utc,
        )
        origin = int(record["origin_utc"])
        key = (label, origin)
        point = _stored_point(record)
        if key in seen:
            duplicates += 1
            if seen[key] != point:
                conflicts += 1
            continue
        seen[key] = point
        grouped[label].append(record)
    reports = {
        name: _score_class(rows)
        for name, rows in grouped.items()
        if rows
    }
    eligible = _eligible_count(reports.get("genuine_prospective"))
    status = PENDING if eligible == 0 else REVIEW
    return {
        "status": status,
        "prospective_evidence": PENDING if eligible == 0 else REVIEW,
        "gate_1c": PENDING,
        "gate_1c_pass": False,
        "phone_export": "NOT_PERFORMED",
        "refit": False,
        "replaced_stored_forecast": False,
        "ignored_recomputed_forecast": True,
        "scored": True,
        "n_records": int(sum(len(rows) for rows in grouped.values())),
        "n_duplicates_excluded": duplicates,
        "n_conflicting_duplicates": conflicts,
        "n_eligible_future_observations": eligible,
        "reports_by_class": reports,
        "detail": "stored forecasts scored without refitting",
    }


def _eligible_count(report: dict[str, Any] | None) -> int:
    if report is None:
        return 0
    return int(report.get("n_matured_outcomes") or 0)


def _score_class(records: list[dict[str, Any]]) -> dict[str, Any]:
    width = 0
    for record in records:
        point = _stored_point(record)
        width = max(width, len(point))
    n = len(records)
    point = np.full((n, width), np.nan, dtype=np.float64)
    low = np.full((n, width), np.nan, dtype=np.float64)
    high = np.full((n, width), np.nan, dtype=np.float64)
    outcome = np.full((n, width), np.nan, dtype=np.float64)
    reference = np.full((n, width), np.nan, dtype=np.float64)
    origins = np.empty(n, dtype=np.int64)
    abstain = np.zeros((n, width), dtype=bool)
    missing = 0
    has_interval = False
    has_reference = False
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
    point = point.copy()
    point[abstain] = np.nan
    trajectory = error_summary(outcome, point)
    path = row_path_mae(outcome, point)
    absolute = _absolute_sum(outcome, point)
    matured_rows = int(np.sum(np.any(np.isfinite(outcome), axis=1)))
    report: dict[str, Any] = {
        "n_records": n,
        "n_missing_outcomes": missing,
        "n_matured_outcomes": matured_rows,
        "outcome_coverage": _ratio(matured_rows, n),
        "n_abstained_cells": int(np.sum(abstain)),
        "abstention_rate": _ratio(int(np.sum(abstain)), n * width),
        "trajectory": trajectory,
        "trajectory_error": _mean(path),
        "absolute_error_sum": absolute,
        "horizons": _horizons(outcome, point, low, high, has_interval),
        "independent_duration": _duration(origins),
        "time_aware_ci": _time_ci(path, origins),
        "paired_comparison": _paired(outcome, point, reference, origins)
        if has_reference
        else {"status": "NOT_PROVIDED"},
        "interval": _interval_block(outcome, low, high)
        if has_interval
        else {"status": "NOT_PROVIDED"},
        "replaced_stored_forecast": False,
    }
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
    if not isinstance(flags, list):
        raise FutureEvalError("Abstain flags must be a list.")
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
    return (
        [_finite_or_nan(item) for item in low],
        [_finite_or_nan(item) for item in high],
    )


def _matured_outcome(
    record: dict[str, Any], width: int
) -> list[float] | None:
    outcome = record.get("outcome")
    if outcome is None:
        return None
    if not isinstance(outcome, list) or not outcome:
        return None
    values = [_finite_or_nan(item) for item in outcome[:width]]
    if not any(np.isfinite(item) for item in values):
        return None
    return values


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
                outcome[:, step], low[:, step], high[:, step]
            )
        out[key] = summary
    return out


def _one_interval(
    outcome: np.ndarray, low: np.ndarray, high: np.ndarray
) -> dict[str, Any]:
    ok = np.isfinite(outcome) & np.isfinite(low) & np.isfinite(high)
    n = int(np.sum(ok))
    if n == 0:
        return {"status": "NOT_PROVIDED", "n": 0}
    covered = (outcome[ok] >= low[ok]) & (outcome[ok] <= high[ok])
    width = high[ok] - low[ok]
    score = winkler_interval_score(outcome[ok], low[ok], high[ok], _ALPHA)
    return {
        "status": "SCORED",
        "n": n,
        "coverage": round(float(np.mean(covered)), 6),
        "mean_width": round(float(np.mean(width)), 6),
        "interval_score": round(float(score), 6),
    }


def _interval_block(
    outcome: np.ndarray, low: np.ndarray, high: np.ndarray
) -> dict[str, Any]:
    return _one_interval(outcome.ravel(), low.ravel(), high.ravel())


def _duration(origins: np.ndarray) -> dict[str, Any]:
    times = np.unique(np.asarray(origins, dtype=np.int64))
    times.sort()
    if times.size == 0:
        return {"span_seconds": 0, "n_independent_blocks": 0}
    gaps = np.diff(times)
    blocks = 1 + int(np.sum(gaps > _SIX_HOURS))
    return {
        "span_seconds": int(times[-1] - times[0]),
        "n_independent_blocks": blocks,
        "gap_seconds": _SIX_HOURS,
    }


def _time_ci(path: np.ndarray, origins: np.ndarray) -> dict[str, Any]:
    return time_block_ci(
        path, origins, _SIX_HOURS, n_boot=400, seed=42
    )


def _paired(
    outcome: np.ndarray,
    point: np.ndarray,
    reference: np.ndarray,
    origins: np.ndarray,
) -> dict[str, Any]:
    left = row_path_mae(outcome, reference)
    right = row_path_mae(outcome, point)
    delta = left - right
    summary = error_summary(outcome, point)
    reference_summary = error_summary(outcome, reference)
    stored_mae = summary["mae"]
    reference_mae = reference_summary["mae"]
    improvement = None
    if stored_mae is not None and reference_mae is not None:
        improvement = round(float(reference_mae) - float(stored_mae), 6)
    return {
        "status": "SCORED",
        "reference_mae": reference_mae,
        "stored_mae": stored_mae,
        "paired_improvement": improvement,
        "time_aware_ci": _time_ci(delta, origins),
    }


def evaluate_frozen(
    epoch_dir: str | Path,
    archive: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read one sealed epoch and score an optional local archive."""
    root = Path(epoch_dir)
    manifest_path = root / "freeze_manifest.json"
    if not manifest_path.is_file():
        raise FutureEvalError("Frozen epoch manifest is missing.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("epoch_id") != "phase19_baseline_epoch":
        raise FutureEvalError("This evaluator only loads the baseline epoch.")
    if manifest.get("retained_portfolio") is not True:
        raise FutureEvalError("The epoch is not the retained portfolio.")
    boundary = int(manifest["last_inspected_boundary"]["last_origin_utc"])
    freeze_utc = _parse_freeze_utc(str(manifest["freeze_created_utc"]))
    result = evaluate_archive(
        archive,
        last_inspected_origin_utc=boundary,
        freeze_utc=freeze_utc,
    )
    result["epoch_id"] = "phase19_baseline_epoch"
    result["weight_class"] = manifest.get("weight_class")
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
