"""Wave 4 tests: Trio complementarity contract, metrics, and synthetic demos."""

from __future__ import annotations

from ml_research.phase111.trio_complementarity import (
    NOT_MEASURED_STATUS,
    build_synthetic_complementarity_suite,
    evaluate_complementarity,
)


def test_real_archive_absent_reports_not_measured() -> None:
    report = evaluate_complementarity([], is_real_authorized_archive=False)
    assert report["status"] == NOT_MEASURED_STATUS
    assert report["scenarios"] == {}


def test_synthetic_complementarity_suite_covers_all_cases() -> None:
    report = build_synthetic_complementarity_suite()
    assert report["status"] == "SYNTHETIC_DEMONSTRATION"
    assert report["real_trio_complementarity"] == NOT_MEASURED_STATUS
    assert report["scenarios_averaged"] is False

    # Case 7 (ts disagreement) + Case 8 (generated before origin) excluded
    assert report["n_excluded_records"] == 2
    reasons = {row["reason"] for row in report["excluded_reasons"]}
    assert reasons == {"timestamp_disagreement", "generated_before_origin"}

    # Scenarios remain strictly separate
    assert set(report["scenarios"].keys()) == {"IOB", "COB", "UAM", "ZT"}

    # IOB: Aegis adds independent info (lower MAE) & tracks horizon diff
    iob = report["scenarios"]["IOB"]
    assert iob["aegis_mae"] < iob["native_mae"]
    assert iob["horizon_mismatch_records"] == 1

    # COB: Aegis makes same mistakes as native (high positive error correlation)
    cob = report["scenarios"]["COB"]
    assert cob["error_correlation"] is not None
    assert cob["error_correlation"] > 0.9

    # UAM: Native more accurate
    uam = report["scenarios"]["UAM"]
    assert uam["native_mae"] < uam["aegis_mae"]

    # ZT: conditional scenario interpretation + missingness tracked
    zt = report["scenarios"]["ZT"]
    assert (
        zt["scientific_interpretation"]
        == "conditional_zero_temp_scenario_descriptive_only"
    )
    assert zt["aegis_missing_rate"] > 0.0
    assert zt["native_missing_rate"] > 0.0
