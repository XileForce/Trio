"""Wave 2 & Wave 6 tests: real pipeline and hardened complementarity."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml_research.phase111.trio_complementarity import (
    NOT_MEASURED_STATUS,
    ComparativeForecastRecord,
    compute_archive_sha256,
    evaluate_complementarity,
    validate_record_provenance,
)
from ml_research.phase112.real_pipeline import build_personalized_graph


def test_real_pipeline_fails_closed_without_silently_using_synthetic(
    tmp_path: Path,
) -> None:
    missing_proc = tmp_path / "missing_processed"
    missing_epoch = tmp_path / "missing_epoch"
    with pytest.raises(
        FileNotFoundError, match="Real processed dataset missing"
    ):
        build_personalized_graph(
            tmp_path / "run",
            {},
            processed_dir=missing_proc,
            epoch_dir=missing_epoch,
        )


def _comp_rec(**overrides: object) -> ComparativeForecastRecord:
    t0 = 1_720_000_000
    base = dict(
        origin_utc=t0,
        forecast_generated_utc=t0 + 10,
        forecast_available_utc=t0 + 15,
        native_software_id="trio_v1",
        native_scenario="IOB",
        native_available=(True, True),
        aegis_model_id="aegis_v1",
        target_utc=(t0 + 300, t0 + 600),
        native_target_utc=(t0 + 300, t0 + 600),
        aegis_point=(110.0, 115.0),
        aegis_q05=(95.0, 100.0),
        aegis_q95=(125.0, 130.0),
        native_point=(112.0, 118.0),
        observed_outcome=(111.0, 116.0),
        matured_mask=(True, True),
        evidence_class="genuine_prospective",
        aegis_abstain=(False, False),
        synthetic=False,
        artifact_sha256="a" * 64,
        native_forecast_generated_utc=t0 + 5,
        native_forecast_available_utc=t0 + 10,
        outcome_available_utc=(t0 + 305, t0 + 605),
    )
    base.update(overrides)
    return ComparativeForecastRecord(**base)  # type: ignore[arg-type]


def test_hardened_complementarity_rejects_unverified_auth_and_bad_records() -> (
    None
):
    rec = _comp_rec()
    # Caller boolean alone without authorization_manifest must fail closed
    no_auth = evaluate_complementarity([rec], is_real_authorized_archive=True)
    assert no_auth["status"] == NOT_MEASURED_STATUS

    # Missing model identity & inconsistent intervals rejected at record level
    ok_id, reason_id = validate_record_provenance(_comp_rec(aegis_model_id=""))
    assert not ok_id and reason_id == "missing_model_or_software_id"

    ok_iv, reason_iv = validate_record_provenance(
        _comp_rec(aegis_q05=(150.0, 100.0))
    )
    assert not ok_iv and reason_iv == "inconsistent_interval_bounds"

    # Conflicting duplicates quarantined
    conflict = _comp_rec(observed_outcome=(199.0, 199.0))
    from ml_research.phase111.trio_complementarity import (
        _expected_review_receipt_sha256,
    )

    arch_sha = compute_archive_sha256([rec, conflict])
    auth = {
        "study_id": "obs_1",
        "consent": "granted_for_observational_research_only",
        "independent_review_signoff": "verified",
        "reviewer_id": "ind_rev_1",
        "review_timestamp_utc": 1700000100,
        "independent_review_receipt_sha256": _expected_review_receipt_sha256(
            "obs_1", arch_sha, "ind_rev_1", 1700000100
        ),
        "archive_sha256": arch_sha,
    }
    res = evaluate_complementarity(
        [rec, conflict],
        is_real_authorized_archive=True,
        authorization_manifest=auth,
    )
    assert res["status"] == NOT_MEASURED_STATUS
    assert res["n_conflicts_quarantined"] == 1
