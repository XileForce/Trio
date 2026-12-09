"""Phase 1.9 future evaluation, epochs, and empty portability set."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml_research.phase18.freeze import tree_digest
from ml_research.phase19.epochs import (
    BASELINE_EPOCH,
    EpochContractError,
    assert_challenger_not_selected,
    challenger_label,
    seal_synthetic_epoch,
    verify_prior_epochs,
)
from ml_research.phase19.future_eval import (
    PENDING,
    FutureEvalError,
    classify_record,
    evaluate_archive,
)
from ml_research.phase19.portability import (
    CONTEXT_288_BASELINE,
    PortabilityError,
    disposition,
    refuse_ported_names,
)
from ml_research.phase19.restoration import synthetic_fixture_restoration
from ml_research.phase110.archive_contract import GENERATION_DELAY_POLICY

ROOT = Path(__file__).resolve().parents[1]
BOUNDARY = 1_700_000_000
FREEZE = 1_700_100_000


def _record(
    origin: int,
    point: list[float],
    outcome: list[float] | None,
    **extra: object,
) -> dict:
    body = {
        "origin_utc": origin,
        "stored_forecast": {"point": point},
        "outcome": outcome,
        "outcome_matured": True,
    }
    body.update(extra)
    return body


def _prospective(origin: int, point: list[float], outcome: list[float]) -> dict:
    generated = FREEZE + 10
    return _record(
        origin,
        point,
        outcome,
        forecast_generated_utc=generated,
        recording_utc=generated + 1,
        input_cutoff_utc=min(origin, generated),
        target_utc=[origin + 300],
        artifact_sha256="synthetic-artifact",
        generation_delay_policy=GENERATION_DELAY_POLICY,
        outcome_matured_utc=generated + 300,
    )


def test_record_classification_is_per_record() -> None:
    historical = _record(BOUNDARY - 300, [1.0], [1.0])
    replay = _record(BOUNDARY + 900, [1.0], [1.0])
    genuine = _record(
        BOUNDARY + 900,
        [1.0],
        [1.0],
        forecast_generated_utc=FREEZE + 10,
        outcome_matured_utc=FREEZE + 400,
    )
    early = _record(
        BOUNDARY + 900,
        [1.0],
        [1.0],
        forecast_generated_utc=FREEZE - 10,
        outcome_matured_utc=FREEZE + 400,
    )
    synthetic = _record(
        BOUNDARY + 900,
        [1.0],
        [1.0],
        synthetic=True,
    )
    kwargs = {
        "last_inspected_origin_utc": BOUNDARY,
        "freeze_utc": FREEZE,
    }
    assert classify_record(historical, **kwargs) == (
        "previously_inspected_historical_replay"
    )
    assert classify_record(replay, **kwargs) == "post_freeze_replay"
    assert classify_record(genuine, **kwargs) == "unverifiable"
    assert classify_record(early, **kwargs) == "post_freeze_replay"
    assert classify_record(synthetic, **kwargs) == "synthetic_engineering"
    with pytest.raises(FutureEvalError):
        classify_record(
            {**historical, "record_class": "genuine_prospective"},
            **kwargs,
        )


def test_duplicate_origins_do_not_inflate_the_error_sum() -> None:
    first = _record(BOUNDARY - 300, [10.0], [0.0])
    duplicate = _record(BOUNDARY - 300, [100.0], [0.0])
    result = evaluate_archive(
        {"records": [first, duplicate]},
        last_inspected_origin_utc=BOUNDARY,
        freeze_utc=FREEZE,
    )
    assert result["n_duplicates_excluded"] == 0
    assert result["n_conflicting_duplicates"] == 1
    assert result["n_quarantined_records"] == 2
    assert "previously_inspected_historical_replay" not in (
        result["reports_by_class"]
    )
    assert result["status"] == PENDING


def test_scoring_uses_the_stored_forecast_only() -> None:
    original = _record(BOUNDARY - 300, [100.0], [90.0])
    original["recomputed_point"] = [0.0]
    stored = list(original["stored_forecast"]["point"])
    result = evaluate_archive(
        {"records": [original]},
        last_inspected_origin_utc=BOUNDARY,
        freeze_utc=FREEZE,
    )
    report = result["reports_by_class"][
        "previously_inspected_historical_replay"
    ]
    assert report["trajectory"]["mae"] == 10.0
    assert result["replaced_stored_forecast"] is False
    assert original["stored_forecast"]["point"] == stored
    with pytest.raises(FutureEvalError):
        evaluate_archive(
            {"collect_from_phone": True, "records": [original]},
            last_inspected_origin_utc=BOUNDARY,
            freeze_utc=FREEZE,
        )
    with pytest.raises(FutureEvalError):
        evaluate_archive(
            {"replace_stored_forecast": True, "records": [original]},
            last_inspected_origin_utc=BOUNDARY,
            freeze_utc=FREEZE,
        )


def test_mixed_archive_keeps_separate_reports() -> None:
    synthetic = _record(1, [1.0], [0.0], synthetic=True)
    historical = _record(BOUNDARY - 300, [5.0], [0.0])
    genuine = _prospective(BOUNDARY + 900, [8.0], [0.0])
    incomplete = _record(
        BOUNDARY + 1200,
        [4.0],
        [0.0],
        forecast_generated_utc=FREEZE + 5,
        outcome_matured_utc=FREEZE + 50,
    )
    result = evaluate_archive(
        {"records": [synthetic, historical, genuine, incomplete]},
        last_inspected_origin_utc=BOUNDARY,
        freeze_utc=FREEZE,
    )
    reports = result["reports_by_class"]
    assert set(reports) == {
        "synthetic_engineering",
        "previously_inspected_historical_replay",
        "genuine_prospective",
        "unverifiable",
    }
    assert reports["unverifiable"]["scored_outcomes"] is False
    assert reports["synthetic_engineering"]["trajectory"]["mae"] == 1.0
    assert (
        reports["previously_inspected_historical_replay"]["trajectory"]["mae"]
        == 5.0
    )
    assert reports["genuine_prospective"]["trajectory"]["mae"] == 8.0
    assert "mae" not in result
    assert result["n_eligible_future_observations"] == 1
    assert result["gate_1c"] == PENDING
    assert result["gate_1c_pass"] is False
    empty = evaluate_archive(
        None, last_inspected_origin_utc=BOUNDARY, freeze_utc=FREEZE
    )
    assert empty["status"] == PENDING
    assert empty["scored"] is False


def test_time_aware_interval_needs_enough_blocks() -> None:
    records = []
    for index in range(24):
        records.append(
            _record(
                BOUNDARY - 300 - index * 7 * 3600,
                [float(index)],
                [0.0],
            )
        )
    result = evaluate_archive(
        {"records": records},
        last_inspected_origin_utc=BOUNDARY,
        freeze_utc=FREEZE,
    )
    report = result["reports_by_class"][
        "previously_inspected_historical_replay"
    ]
    assert report["time_aware_ci"]["status"] == "SCORED"
    duration = report["evidence_duration"]
    assert duration["n_origins"] == 24
    assert duration["six_hour_segments_are_independent_samples"] is False
    assert duration["effective_sample_size"] is None
    assert "n_independent_blocks" not in duration
    assert report["horizons"]["min_30"]["status"] == "NOT_PROVIDED"


def test_synthetic_epoch_is_not_the_personalized_portfolio(
    tmp_path: Path,
) -> None:
    prior = tmp_path / "phase18_epoch"
    prior.mkdir()
    (prior / "marker.txt").write_text("sealed", encoding="utf-8")
    before = tree_digest(prior)
    sealed = seal_synthetic_epoch(tmp_path / "fixture")
    assert sealed["weight_class"] == "synthetic_engineering"
    assert sealed["distinguished_from_personalized"] is True
    assert sealed["retained_portfolio"] is False
    assert tree_digest(prior) == before
    with pytest.raises(EpochContractError):
        seal_synthetic_epoch(tmp_path / "phase18_epoch")
    label = challenger_label()
    assert_challenger_not_selected(label)
    with pytest.raises(EpochContractError):
        assert_challenger_not_selected({**label, "adopted": True})
    with pytest.raises(EpochContractError):
        assert_challenger_not_selected(
            {**label, "epoch_id": BASELINE_EPOCH}
        )


def test_public_fixture_restoration_uses_no_personalized_weights(
    tmp_path: Path,
) -> None:
    result = synthetic_fixture_restoration(tmp_path / "fixture")
    assert result["weight_class"] == "synthetic_engineering"
    assert result["max_abs_mgdl"] == 0.0
    assert result["refit"] is False
    assert result["distinguished_from_personalized"] is True


def test_mobile_candidate_list_is_empty() -> None:
    report = disposition()
    assert report["retained_mobile_candidate_features"] == []
    assert report["n_features_ported"] == 0
    assert report["rejected_families_ported"] is False
    assert report["new_feature_fixtures"] is False
    assert CONTEXT_288_BASELINE["context_length"] == 288
    assert CONTEXT_288_BASELINE["packed_width"] == 38
    refuse_ported_names([])
    with pytest.raises(PortabilityError):
        refuse_ported_names(["b_sma_15m"])
    with pytest.raises(PortabilityError):
        refuse_ported_names(["circadian"])


def test_prior_epochs_match_when_the_local_tree_is_present() -> None:
    if not (ROOT / "models_local" / "phase18_epoch").is_dir():
        pytest.skip("local epochs are not in this checkout")
    report = verify_prior_epochs(ROOT)
    assert report["passed"] is True
    assert report["failed"] == []


def test_actual_restoration_when_the_baseline_epoch_is_published() -> None:
    manifest = ROOT / "models_local" / BASELINE_EPOCH / "freeze_manifest.json"
    if not manifest.is_file():
        pytest.skip("personalized baseline epoch is local-only")
    body = json.loads(manifest.read_text(encoding="utf-8"))
    assert body["retained_portfolio"] is True
    assert body["decision"] == "RETAIN_EXISTING_FEATURE_SET"
    assert body["rejected_challengers"]["adopted"] is False
    from ml_research.phase19.restoration import verify_actual_restoration

    epoch = ROOT / "models_local" / BASELINE_EPOCH
    before = tree_digest(epoch)
    result = verify_actual_restoration(ROOT)
    assert tree_digest(epoch) == before
    assert result["weight_class"] == "actual_personalized"
    assert result["refit"] is False
    assert result["replacement_weights"] is False
    assert result["max_abs_mgdl"] == 0.0
    expected = {
        "morning",
        "afternoon",
        "overnight",
        "sensor_gap",
        "timezone_shift",
        "insulin_gap",
        "workouts_absent",
        "wearables_absent",
        "meals_absent",
        "insulin_absent",
        "manual_context_absent",
        "short_cgm_context",
    }
    found = {row["name"] for row in result["scenarios"]}
    assert found == expected
    assert result["n_origins"] == len(expected)
    assert all(row["refit"] is False for row in result["scenarios"])
    assert all(row["n_origins"] == 1 for row in result["scenarios"])
    assert all(row["max_abs_mgdl"] == 0.0 for row in result["scenarios"])
