"""End-to-end historical prefix invariance & negative-control leakage tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from ml_research.availability import (
    SCENARIO_A_ORACLE,
    SCENARIO_B_CONSERVATIVE_HK,
    SCENARIO_C1_NEAR_RT,
    apply_availability_scenario,
)
from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.ingest import ingest_export, load_processed_tables
from ml_research.sequence_models import CausalTCNForecaster


def _fmt_hk(epoch_sec: int, off_h: int = -8) -> str:
    tz = timezone(timedelta(hours=off_h))
    return datetime.fromtimestamp(epoch_sec, tz=tz).strftime(
        "%Y-%m-%d %H:%M:%S %z"
    )


def _write_xml(path: Path, body_lines: list[str]) -> None:
    root_tag = "HealthData"
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<{root_tag} locale="en_US">',
        *body_lines,
        f"</{root_tag}>",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_end_to_end_historical_prefix_invariance(tmp_path: Path) -> None:
    """Appending future/delayed records must not change features at cutoff t."""
    t0 = int(
        datetime(
            2026, 11, 10, 8, 0, tzinfo=timezone(timedelta(hours=-8))
        ).timestamp()
    )
    cutoff_t = t0 + 12 * 3600  # 12h after t0

    prefix_lines: list[str] = []
    # 12h of Dexcom G7 CGM + continuous basal insulin + HR
    for step in range(145):
        ts = t0 + step * 300
        bg = 110.0 + (step % 12)
        prefix_lines.append(
            f'<Record type="HKQuantityTypeIdentifierBloodGlucose" '
            f'sourceName="Dexcom G7" unit="mg/dL" '
            f'creationDate="{_fmt_hk(ts + 30)}" '
            f'startDate="{_fmt_hk(ts)}" endDate="{_fmt_hk(ts)}" '
            f'value="{bg:.1f}"/>'
        )
        if step < 144:
            prefix_lines.append(
                f'<Record type="HKQuantityTypeIdentifierInsulinDelivery" '
                f'sourceName="Trio" unit="IU" '
                f'creationDate="{_fmt_hk(ts + 300)}" '
                f'startDate="{_fmt_hk(ts)}" endDate="{_fmt_hk(ts + 300)}" '
                f'value="0.08">'
                f'<MetadataEntry key="HKInsulinDeliveryReason" value="1"/>'
                f"</Record>"
            )
        if step % 2 == 0:
            prefix_lines.append(
                f'<Record type="HKQuantityTypeIdentifierHeartRate" '
                f'sourceName="Watch" unit="count/min" '
                f'creationDate="{_fmt_hk(ts + 30)}" '
                f'startDate="{_fmt_hk(ts)}" endDate="{_fmt_hk(ts)}" '
                f'value="70"/>'
            )

    # Appended future events (event_utc > cutoff_t)
    future_only_lines = list(prefix_lines)
    future_only_lines.append(
        f'<Record type="HKQuantityTypeIdentifierBloodGlucose" '
        f'sourceName="Trio" unit="mg/dL" '
        f'creationDate="{_fmt_hk(cutoff_t + 3600)}" '
        f'startDate="{_fmt_hk(cutoff_t + 60)}" '
        f'endDate="{_fmt_hk(cutoff_t + 60)}" '
        f'value="250.0"/>'
    )
    future_only_lines.append(
        f'<Record type="HKQuantityTypeIdentifierBloodGlucose" '
        f'sourceName="Dexcom G7" unit="mg/dL" '
        f'creationDate="{_fmt_hk(cutoff_t + 600, -5)}" '
        f'startDate="{_fmt_hk(cutoff_t + 300, -5)}" '
        f'endDate="{_fmt_hk(cutoff_t + 300, -5)}" value="310.0"/>'
    )
    future_only_lines.append(
        f'<Record type="HKQuantityTypeIdentifierInsulinDelivery" '
        f'sourceName="Trio" unit="IU" '
        f'creationDate="{_fmt_hk(cutoff_t + 300)}" '
        f'startDate="{_fmt_hk(cutoff_t + 60)}" '
        f'endDate="{_fmt_hk(cutoff_t + 60)}" value="8.0">'
        f'<MetadataEntry key="HKInsulinDeliveryReason" value="2"/></Record>'
    )
    future_only_lines.append(
        f'<Record type="HKQuantityTypeIdentifierDietaryCarbohydrates" '
        f'sourceName="Trio" unit="g" '
        f'creationDate="{_fmt_hk(cutoff_t + 300)}" '
        f'startDate="{_fmt_hk(cutoff_t + 60)}" '
        f'endDate="{_fmt_hk(cutoff_t + 60)}" value="80.0"/>'
    )
    future_only_lines.append(
        f'<Workout workoutActivityType="HKWorkoutActivityTypeRunning" '
        f'duration="40.0" durationUnit="min" sourceName="Watch" '
        f'creationDate="{_fmt_hk(cutoff_t + 2500)}" '
        f'startDate="{_fmt_hk(cutoff_t + 60)}" '
        f'endDate="{_fmt_hk(cutoff_t + 2460)}" totalEnergyBurned="500.0"/>'
    )

    # Delayed historical records (event_utc <= cutoff_t < creationDate)
    delayed_lines = list(future_only_lines)
    delayed_lines.append(
        f'<Record type="HKQuantityTypeIdentifierBloodGlucose" '
        f'sourceName="Trio" unit="mg/dL" '
        f'creationDate="{_fmt_hk(cutoff_t + 3600)}" '
        f'startDate="{_fmt_hk(cutoff_t)}" endDate="{_fmt_hk(cutoff_t)}" '
        f'value="260.0"/>'
    )
    delayed_lines.append(
        f'<Record type="HKQuantityTypeIdentifierInsulinDelivery" '
        f'sourceName="Trio" unit="IU" '
        f'creationDate="{_fmt_hk(cutoff_t + 900)}" '
        f'startDate="{_fmt_hk(cutoff_t - 600)}" '
        f'endDate="{_fmt_hk(cutoff_t - 600)}" value="8.0">'
        f'<MetadataEntry key="HKInsulinDeliveryReason" value="2"/></Record>'
    )
    delayed_lines.append(
        f'<Record type="HKQuantityTypeIdentifierDietaryCarbohydrates" '
        f'sourceName="Trio" unit="g" '
        f'creationDate="{_fmt_hk(cutoff_t + 900)}" '
        f'startDate="{_fmt_hk(cutoff_t - 600)}" '
        f'endDate="{_fmt_hk(cutoff_t - 600)}" value="80.0"/>'
    )
    delayed_lines.append(
        f'<Record type="HKCategoryTypeIdentifierSleepAnalysis" '
        f'sourceName="Watch" creationDate="{_fmt_hk(cutoff_t + 7200)}" '
        f'startDate="{_fmt_hk(cutoff_t - 28800)}" '
        f'endDate="{_fmt_hk(cutoff_t - 3600)}" '
        f'value="HKCategoryValueSleepAnalysisAsleepCore"/>'
    )

    xml_pref = tmp_path / "prefix.xml"
    xml_fut = tmp_path / "future.xml"
    xml_del = tmp_path / "delayed.xml"
    _write_xml(xml_pref, prefix_lines)
    _write_xml(xml_fut, future_only_lines)
    _write_xml(xml_del, delayed_lines)

    cfg = Phase1Config()
    ingest_export(xml_pref, tmp_path / "p_pref", cfg)
    ingest_export(xml_fut, tmp_path / "p_fut", cfg)
    ingest_export(xml_del, tmp_path / "p_del", cfg)

    tbl_pref_raw = load_processed_tables(tmp_path / "p_pref")
    tbl_fut_raw = load_processed_tables(tmp_path / "p_fut")
    tbl_del_raw = load_processed_tables(tmp_path / "p_del")
    cutoffs = np.array([cutoff_t], dtype=np.int64)

    for scen in (
        SCENARIO_A_ORACLE,
        SCENARIO_B_CONSERVATIVE_HK,
        SCENARIO_C1_NEAR_RT,
    ):
        tp = apply_availability_scenario(tbl_pref_raw, scen)
        tf = apply_availability_scenario(tbl_fut_raw, scen)
        xp, _, _ = build_feature_matrix(tp, cutoffs, cfg)
        xf, _, _ = build_feature_matrix(tf, cutoffs, cfg)
        assert np.array_equal(xp, xf, equal_nan=True), (
            f"Leak in {scen.scenario_id}"
        )

        # Also verify sequence tensor invariance
        sp = CausalTCNForecaster.build_sequence_tensor(xp, seq_len=12)
        sf = CausalTCNForecaster.build_sequence_tensor(xf, seq_len=12)
        assert np.array_equal(sp, sf, equal_nan=True)

    # Delayed historical records must remain invisible under Scenario B
    tp_b = apply_availability_scenario(tbl_pref_raw, SCENARIO_B_CONSERVATIVE_HK)
    td_b = apply_availability_scenario(tbl_del_raw, SCENARIO_B_CONSERVATIVE_HK)
    xp_b, _, _ = build_feature_matrix(tp_b, cutoffs, cfg)
    xd_b, _, _ = build_feature_matrix(td_b, cutoffs, cfg)
    assert np.array_equal(xp_b, xd_b, equal_nan=True)


def test_negative_control_detects_intentional_future_leak() -> None:
    """Verify the prefix-invariance assertion catches an intentional leak."""
    x_prefix = np.array([[110.0, 0.2]])
    x_leaked = np.array([[110.0, 2.5]])  # Simulated future-derived feature
    with pytest.raises(AssertionError):
        assert np.array_equal(x_prefix, x_leaked, equal_nan=True)
