"""Phase 1.10 evidence integrity. Synthetic rows only."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ml_research.phase19.future_eval import (
    PENDING,
    FutureEvalError,
    classify_record,
    evaluate_archive,
)
from ml_research.phase110.archive_contract import (
    GENERATION_DELAY_POLICY,
    SCHEMA_VERSION,
    epoch_identity_sha256,
    evaluate,
    forecast_identity_sha256,
    infer_record_class,
)
from ml_research.phase110.duration import (
    evidence_duration,
    prospective_analysis_protocol,
)
from ml_research.phase110.intervals import MalformedInterval, interval_report
from ml_research.phase110.paired_match import (
    UnequalPathComparison,
    matched_paired_comparison,
    refuse_unequal_path,
)

BOUNDARY = 1_700_000_000
FREEZE = 1_700_100_000
FREEZE_UTC = "2024-06-01T00:00:00Z"
LAST_INSPECTED = "2024-05-15T00:00:00Z"
HORIZON = (5, 10)


def _stamp(text: str) -> datetime:
    parsed = datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=timezone.utc
    )
    return parsed


def _plus(text: str, minutes: int) -> str:
    parsed = _stamp(text) + timedelta(minutes=minutes)
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")


def _epoch() -> dict:
    return {
        "architecture": "lstm_typed_step_v1",
        "channels": 19,
        "context_steps": 288,
        "epoch_id": "phase2g-synthetic-lstm",
        "horizon_steps": 48,
        "observation_masks": 19,
        "packed_width": 38,
        "parameters": 31177,
        "step_minutes": 5,
        "weights": "synthetic",
    }


def _record(canonical: str, epoch_sha: str, **overrides: object) -> dict:
    origin = "2024-07-01T12:00:00Z"
    point = [100, 110]
    body: dict = {
        "canonical_id": canonical,
        "record_class": "genuine_prospective",
        "origin_utc": origin,
        "forecast_generated_utc": origin,
        "input_cutoff_utc": origin,
        "recording_utc": origin,
        "target_utc": [_plus(origin, 5), _plus(origin, 10)],
        "availability": "available",
        "outcome_status": "mature",
        "outcome_available_utc": _plus(origin, 10),
        "outcome_mg_dl": [102, 114],
        "point_mg_dl": point,
        "q05_mg_dl": [90, 100],
        "q95_mg_dl": [110, 120],
        "abstain": [False, False],
        "artifact_sha256": epoch_sha,
    }
    body.update(overrides)
    body["forecast_sha256"] = forecast_identity_sha256(body)
    return body


def _archive(records: list[dict], **overrides: object) -> dict:
    epoch = _epoch()
    body: dict = {
        "schema_version": SCHEMA_VERSION,
        "contract_version": "phase2g.shared_evidence.v1",
        "synthetic": True,
        "not_personal_health_data": True,
        "contains_phi": False,
        "study_started": False,
        "collect_from_phone": False,
        "live_observer_connected": False,
        "research_consent": "granted_for_observational_research_only",
        "units": "mg/dL",
        "generation_delay_policy": GENERATION_DELAY_POLICY,
        "freeze_utc": FREEZE_UTC,
        "last_inspected_origin_utc": LAST_INSPECTED,
        "horizon_minutes": list(HORIZON),
        "max_records": 32,
        "max_archive_bytes": 1_000_000,
        "epoch": epoch,
        "epoch_sha256": epoch_identity_sha256(epoch),
        "records": records,
    }
    body.update(overrides)
    return body


def test_generation_before_maturity_is_not_prospective() -> None:
    record = {
        "origin_utc": BOUNDARY + 900,
        "forecast_generated_utc": FREEZE + 10,
        "outcome_matured_utc": FREEZE + 400,
        "outcome": [120.0],
        "stored_forecast": {"point": [100.0]},
    }
    kwargs = {
        "last_inspected_origin_utc": BOUNDARY,
        "freeze_utc": FREEZE,
    }
    assert classify_record(record, **kwargs) == "unverifiable"
    scored = evaluate_archive(
        {"records": [record]},
        last_inspected_origin_utc=BOUNDARY,
        freeze_utc=FREEZE,
    )
    report = scored["reports_by_class"]["unverifiable"]
    assert report["scored_outcomes"] is False
    assert scored["n_eligible_future_observations"] == 0
    assert scored["gate_1c"] == PENDING
    assert scored["gate_1c_pass"] is False


def test_finite_glucose_is_not_maturity() -> None:
    record = {
        "origin_utc": BOUNDARY - 300,
        "outcome": [90.0],
        "outcome_matured": False,
        "stored_forecast": {"point": [100.0]},
    }
    result = evaluate_archive(
        {"records": [record]},
        last_inspected_origin_utc=BOUNDARY,
        freeze_utc=FREEZE,
    )
    report = result["reports_by_class"][
        "previously_inspected_historical_replay"
    ]
    assert report["n_matured_outcomes"] == 0
    assert report["trajectory"]["n"] == 0


def test_archive_scores_a_complete_synthetic_forecast() -> None:
    epoch_sha = epoch_identity_sha256(_epoch())
    result = evaluate(_archive([_record("prospective-1", epoch_sha)]), 4096)
    assert result["accepted"] is True
    assert result["gate_1c_pass"] is False
    assert result["scored_cells"] == 2
    assert result["absolute_error_sum"] == 6
    assert result["phone_export"] == "NOT_PERFORMED"
    assert result["synthetic_is_personal_evidence"] is False
    assert result["content_addressed_prediction_hit"] is False


def test_forecast_hash_ignores_the_appended_outcome() -> None:
    epoch_sha = epoch_identity_sha256(_epoch())
    first = _record("prospective-1", epoch_sha)
    second = _record("prospective-1", epoch_sha, outcome_mg_dl=[140, 150])
    second["forecast_sha256"] = forecast_identity_sha256(
        {**second, "forecast_sha256": first["forecast_sha256"]}
    )
    assert first["forecast_sha256"] == forecast_identity_sha256(second)


def test_conflicting_duplicates_are_quarantined() -> None:
    epoch_sha = epoch_identity_sha256(_epoch())
    left = _record("same-id", epoch_sha)
    right = _record("same-id", epoch_sha, point_mg_dl=[80, 80])
    right["q05_mg_dl"] = [70, 70]
    right["q95_mg_dl"] = [90, 90]
    right["forecast_sha256"] = forecast_identity_sha256(right)
    result = evaluate(_archive([left, right]), 4096)
    assert result["accepted"] is True
    assert result["conflicts_quarantined"] == 2
    assert result["scored_cells"] == 0
    assert result["quarantined_ids"] == ["same-id"]
    assert result["absolute_error_sum"] == 0


def test_identical_duplicates_keep_one_copy() -> None:
    epoch_sha = epoch_identity_sha256(_epoch())
    record = _record("same-id", epoch_sha)
    result = evaluate(_archive([record, dict(record)]), 4096)
    assert result["duplicates_deduped"] == 1
    assert result["conflicts_quarantined"] == 0
    assert result["scored_cells"] == 2
    assert result["absolute_error_sum"] == 6


def test_hash_is_not_a_timestamp_and_phone_is_refused() -> None:
    epoch_sha = epoch_identity_sha256(_epoch())
    hashed = _record(
        "bad-time",
        epoch_sha,
        forecast_generated_utc="a" * 64,
    )
    hashed["forecast_sha256"] = forecast_identity_sha256(hashed)
    refused = evaluate(_archive([hashed]), 4096)
    assert refused["accepted"] is False
    assert refused["scored_cells"] == 0
    phone = evaluate(
        _archive([_record("phone", epoch_sha)], collect_from_phone=True),
        4096,
    )
    assert phone["stop_reason"] == "phone_collection_refused"
    observer = evaluate(
        _archive(
            [_record("observer", epoch_sha)], live_observer_connected=True
        ),
        4096,
    )
    assert observer["stop_reason"] == "live_observer_connected"


def test_epoch_is_checked_before_scoring() -> None:
    epoch_sha = epoch_identity_sha256(_epoch())
    result = evaluate(
        _archive([_record("prospective-1", epoch_sha)], epoch_sha256="0" * 64),
        4096,
    )
    assert result["stop_reason"] == "artifact_identity_mismatch"
    assert result["scored_cells"] == 0


def test_abstention_is_outside_the_score_and_reversed_bounds_fail() -> None:
    epoch_sha = epoch_identity_sha256(_epoch())
    record = _record(
        "abstain-1",
        epoch_sha,
        abstain=[True, False],
        q05_mg_dl=[None, 100],
        q95_mg_dl=[None, 120],
        point_mg_dl=[150, 110],
        outcome_mg_dl=[100, 108],
    )
    result = evaluate(_archive([record]), 4096)
    assert result["accepted"] is True
    assert result["abstained_cells"] == 1
    assert result["scored_cells"] == 1
    assert result["absolute_error_sum"] == 2
    reversed_bounds = _record(
        "reversed",
        epoch_sha,
        q05_mg_dl=[130, 100],
        q95_mg_dl=[120, 130],
    )
    rejected = evaluate(_archive([reversed_bounds]), 4096)
    assert rejected["stop_reason"] == "corrupted_intervals"
    with pytest.raises(MalformedInterval):
        interval_report(
            np.array([1.0]),
            np.array([1.0]),
            np.array([2.0]),
            np.array([0.0]),
            np.array([False]),
        )


def test_incomplete_proof_is_unverifiable_even_with_a_later_outcome() -> None:
    later = _stamp("2024-07-01T12:10:00Z")
    label = infer_record_class(
        origin=_stamp("2024-07-01T12:00:00Z"),
        generated=_stamp("2024-07-01T12:00:00Z"),
        outcome_available=later,
        last_inspected=_stamp(LAST_INSPECTED),
        freeze=_stamp(FREEZE_UTC),
        proof_complete=False,
    )
    assert label == "unverifiable"


def test_unequal_paths_are_not_subtracted() -> None:
    rows = 30
    truth = np.zeros((rows, 48), dtype=np.float64)
    baseline = np.full((rows, 48), 10.0, dtype=np.float64)
    baseline[:, 5] = 0.0
    baseline[:, 11] = 0.0
    model = np.full((rows, 48), np.nan, dtype=np.float64)
    model[:, 5] = 0.0
    model[:, 11] = 0.0
    origins = np.arange(rows, dtype=np.int64) * 3600
    with pytest.raises(UnequalPathComparison):
        refuse_unequal_path(model, baseline)
    compared = matched_paired_comparison(truth, model, baseline, origins)
    assert compared["unequal_paths_not_compared"] is True
    assert compared["full_path_compared"] is False
    assert compared["shared_steps"] == [5, 11]
    assert compared["paired_improvement"] == 0.0
    assert compared["cell_weighted"]["improvement_mgdl"] == 0.0


def test_cell_and_origin_weights_stay_separate() -> None:
    truth = np.zeros((2, 2), dtype=np.float64)
    model = np.zeros((2, 2), dtype=np.float64)
    baseline = np.zeros((2, 2), dtype=np.float64)
    baseline[1, 0] = 6.0
    model[1, 1] = np.nan
    baseline[1, 1] = np.nan
    origins = np.array([0, 3600], dtype=np.int64)
    compared = matched_paired_comparison(
        truth, model, baseline, origins, n_boot=20
    )
    assert compared["cell_weighted"]["n_cells"] == 3
    assert compared["cell_weighted"]["improvement_mgdl"] == 2.0
    assert compared["origin_weighted"]["improvement_mgdl"] == 3.0


def test_six_hour_segments_are_not_independent_samples() -> None:
    origins = np.arange(24, dtype=np.int64) * 7 * 3600
    report = evidence_duration(origins, matured_targets=24)
    assert report["n_origins"] == 24
    assert report["n_contiguous_runs"] == 24
    assert report["six_hour_segments_are_independent_samples"] is False
    assert report["effective_sample_size_claimed"] is False
    assert report["effective_sample_size"] is None
    protocol = prospective_analysis_protocol()
    assert protocol["automatic_promotion"] is False
    assert protocol["gate_1c_pass"] is False
    assert protocol["calibration_retuned_on_holdout"] is False


def test_abstained_cells_drop_out_of_interval_coverage() -> None:
    outcome = np.array([[0.0, 0.0]])
    point = np.array([[5.0, 1.0]])
    low = np.array([[-1.0, -1.0]])
    high = np.array([[1.0, 1.0]])
    abstain = np.array([[True, False]])
    report = interval_report(outcome, point, low, high, abstain)
    assert report["marginal"]["n"] == 1
    assert report["marginal"]["coverage"] == 1.0
    assert report["abstained_cells"] == 1
    assert report["selective"]["selective_mae"] == 1.0
    assert report["calibration_refit"] is False


def test_versioned_archive_is_not_scored_by_the_legacy_classifier() -> None:
    with pytest.raises(FutureEvalError):
        evaluate_archive(
            {"schema_version": SCHEMA_VERSION, "records": [{"origin_utc": 1}]},
            last_inspected_origin_utc=BOUNDARY,
            freeze_utc=FREEZE,
        )
