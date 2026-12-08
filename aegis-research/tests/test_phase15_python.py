"""Phase 1.5 Python regressions for methodology and restoration."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from ml_research.config import Phase1Config
from ml_research.foundation.calibration import (
    ChronosPersonalCalibrator,
    ChronosResidualForecaster,
)
from ml_research.foundation.chronos3 import (
    compute_chronos_cache_key,
    verify_cache_identity_contract,
)
from ml_research.foundation.chronos_limits import (
    AGGREGATION_MODES,
    checkpoint_limits,
    describe_context_consumption,
)
from ml_research.foundation.context import (
    CONTEXT_EXPERIMENT_MODES,
    build_chronos_batch,
    build_chronos_input_window,
    groups_passed_for_mode,
)
from ml_research.foundation.ensembles import (
    ENSEMBLE_COMPONENTS,
    ENSEMBLE_OBJECTIVE,
    LIGHTGBM_ONLY_ENSEMBLE,
    apply_conformalized_residual_interval,
    apply_empirical_residual_interval,
    equal_weight_control,
    fit_conformalized_residual_interval,
    fit_convex_weights,
    fit_empirical_residual_interval,
    lightgbm_only_keys,
)
from ml_research.foundation.performance import PeakResourceTracker
from ml_research.foundation.restoration import (
    prediction_parity,
    probe_record,
    restore_point_forecast,
    validate_restored_probe,
)
from ml_research.foundation.schedule import (
    account_prediction_opportunities,
    build_prespecified_prediction_schedule,
    split_selection_and_calibration,
)
from ml_research.ingest import ingest_export
from ml_research.prospective import (
    evaluate_frozen_future_export,
    freeze_champion_models,
)
from ml_research.synthetic import generate_synthetic_export_xml

_LOCAL_CHRONOS = (
    Path(__file__).resolve().parents[1] / "models_local" / "chronos-3-mini"
)


def _cache_kwargs() -> dict:
    return dict(
        checkpoint_sha256="a" * 64,
        config_sha256="b" * 64,
        prediction_length=4,
        quantile_levels=[0.05, 0.5, 0.95],
        aggregation=None,
        aggregation_indices=None,
        context_length=8,
        dtype_name="float32",
        cross_learning=False,
        batch_size=4,
        versions={"chronos-forecasting": "test"},
        preprocess_version="test",
    )


def _window(mode: str, **extra: object) -> dict:
    t0 = 1_700_000_000
    cutoff = t0 + 12 * 300
    tables = {
        "cgm": {
            "event_utc": [t0 + k * 300 for k in range(13)],
            "available_utc": [t0 + k * 300 for k in range(13)],
            "glucose_mgdl": [110.0 + k for k in range(13)],
            "utc_offset_min": [-480] * 13,
        },
        "wearables": {
            "record_type": [],
            "start_utc": [],
            "end_utc": [],
            "available_utc": [],
            "value": [],
        },
        "workouts": {
            "start_utc": [],
            "end_utc": [],
            "available_utc": [],
            "total_kcal": [],
        },
    }
    return build_chronos_input_window(
        tables,
        cutoff,
        context_len=8,
        prediction_steps=4,
        covariate_mode=mode,
        **extra,
    )


def test_future_covariate_changes_cache_identity_and_corruption_is_rejected(
    tmp_path: Path,
) -> None:
    target = np.arange(8, dtype=np.float32)
    past = {"tod_sin": np.zeros(8, dtype=np.float32)}
    first = {
        "target": target,
        "past_covariates": past,
        "future_covariates": {"tod_sin": np.zeros(4, dtype=np.float32)},
    }
    second = {
        "target": target.copy(),
        "past_covariates": {"tod_sin": past["tod_sin"].copy()},
        "future_covariates": {"tod_sin": np.ones(4, dtype=np.float32)},
    }
    kwargs = _cache_kwargs()
    key_a = compute_chronos_cache_key([first], **kwargs)
    key_b = compute_chronos_cache_key([second], **kwargs)
    assert key_a != key_b
    isolated = compute_chronos_cache_key(
        [first], **{**kwargs, "cross_learning": True}
    )
    assert isolated != compute_chronos_cache_key([first], **kwargs)
    evidence = verify_cache_identity_contract(tmp_path / "cache")
    assert evidence["passed"] is True
    assert evidence["status"] == "PASS"
    assert evidence["code_commit"]


def test_context_length_truncation_is_explicit() -> None:
    short = describe_context_consumption(8640, 32768)
    assert short["truncated"] is False
    assert short["consumed_length"] == 8640
    assert short["reportable_as_requested_context"] is True
    long = describe_context_consumption(40000, 32768)
    assert long["truncated"] is True
    assert long["consumed_length"] == 32768
    assert long["dropped_leading_steps"] == 40000 - 32768
    assert long["reportable_as_requested_context"] is False
    if (_LOCAL_CHRONOS / "config.json").exists():
        limits = checkpoint_limits(_LOCAL_CHRONOS)
        assert limits["context_length"] == 32768
        assert limits["use_aggregation_head"] is True
        assert "min" in limits["aggregation_modes"]
        assert list(AGGREGATION_MODES) == ["sum", "max", "min"]
        assert limits["model_prediction_length"] == 1024


def test_timezone_dst_and_uncertain_future_travel() -> None:
    zone = ZoneInfo("America/Los_Angeles")
    spring = datetime(2026, 3, 8, 12, 0, tzinfo=zone)
    base = int(spring.timestamp()) - 18 * 3600
    times = [base + k * 300 for k in range(18 * 12)]
    offsets = []
    for ts in times:
        delta = datetime.fromtimestamp(ts, tz=zone).utcoffset()
        assert delta is not None
        offsets.append(int(delta.total_seconds() // 60))
    assert -480 in offsets and -420 in offsets
    cutoff = times[-1]
    tables = {
        "cgm": {
            "event_utc": times,
            "available_utc": times,
            "glucose_mgdl": [120.0] * len(times),
            "utc_offset_min": offsets,
        },
        "timezone_context": {"iana": "America/Los_Angeles"},
        "wearables": {},
        "workouts": {},
    }
    verified = build_chronos_input_window(
        tables,
        cutoff,
        context_len=24,
        prediction_steps=6,
        covariate_mode="circadian",
    )
    past = verified["past_covariates"]["tod_sin"]
    assert np.isfinite(past).any()
    assert np.isfinite(verified["future_covariates"]["tod_sin"]).all()

    shifted = dict(tables)
    shifted["cgm"] = dict(tables["cgm"])
    bad_offsets = list(offsets)
    bad_offsets[-1] = -300
    shifted["cgm"]["utc_offset_min"] = bad_offsets
    uncertain = build_chronos_input_window(
        shifted,
        cutoff,
        context_len=24,
        prediction_steps=6,
        covariate_mode="circadian",
    )
    assert np.isnan(uncertain["future_covariates"]["tod_sin"]).all()

    no_zone = dict(tables)
    no_zone.pop("timezone_context")
    missing_zone = build_chronos_input_window(
        no_zone,
        cutoff,
        context_len=24,
        prediction_steps=6,
        covariate_mode="circadian",
    )
    assert np.isnan(missing_zone["future_covariates"]["tod_cos"]).all()
    pst = datetime.fromtimestamp(times[0], tz=timezone(timedelta(minutes=-480)))
    pdt = datetime.fromtimestamp(times[0], tz=timezone(timedelta(minutes=-420)))
    assert pst.hour != pdt.hour


def test_delayed_availability_uses_the_same_calendar_as_a_full_scan() -> None:
    """A constant CGM delay must not change the visible offset prefix."""
    zone = ZoneInfo("America/Los_Angeles")
    summer = datetime(2026, 6, 2, 18, 0, tzinfo=zone)
    base = int(summer.timestamp()) - 40 * 300
    times = [base + k * 300 for k in range(48)]
    offsets = []
    for ts in times:
        delta = datetime.fromtimestamp(ts, tz=zone).utcoffset()
        assert delta is not None
        offsets.append(int(delta.total_seconds() // 60))
    delay = 60
    tables = {
        "cgm": {
            "event_utc": times,
            "available_utc": [t + delay for t in times],
            "glucose_mgdl": [100.0 + (k % 5) for k in range(len(times))],
            "utc_offset_min": offsets,
        },
        "wearables": {},
        "workouts": {},
    }
    cutoff = times[-2]
    direct = build_chronos_input_window(
        tables,
        cutoff,
        context_len=12,
        prediction_steps=4,
        covariate_mode="circadian",
        iana_zone="America/Los_Angeles",
    )
    batched = build_chronos_batch(
        tables,
        np.array([cutoff], dtype=np.int64),
        context_len=12,
        prediction_steps=4,
        covariate_mode="circadian",
        iana_zone="America/Los_Angeles",
    )[0]
    for key in ("tod_sin", "tod_cos", "dow_sin", "dow_cos"):
        np.testing.assert_allclose(
            direct["past_covariates"][key],
            batched["past_covariates"][key],
            equal_nan=True,
        )
        np.testing.assert_allclose(
            direct["future_covariates"][key],
            batched["future_covariates"][key],
            equal_nan=True,
        )
    assert np.isfinite(batched["future_covariates"]["tod_sin"]).all()

    bad = dict(tables)
    bad["cgm"] = dict(tables["cgm"])
    bad_offsets = list(offsets)
    bad_offsets[20] = -300
    bad["cgm"]["utc_offset_min"] = bad_offsets
    direct_bad = build_chronos_input_window(
        bad,
        times[-1],
        context_len=12,
        prediction_steps=4,
        covariate_mode="circadian",
        iana_zone="America/Los_Angeles",
    )
    batched_bad = build_chronos_batch(
        bad,
        np.array([times[-1]], dtype=np.int64),
        context_len=12,
        prediction_steps=4,
        covariate_mode="circadian",
        iana_zone="America/Los_Angeles",
    )[0]
    assert np.isnan(direct_bad["future_covariates"]["tod_sin"]).all()
    assert np.isnan(batched_bad["future_covariates"]["tod_sin"]).all()


def test_prediction_schedule_is_stable_and_accounts_for_every_cutoff() -> None:
    start = 1_700_000_100
    end = start + 3600
    grid = build_prespecified_prediction_schedule(start, end)
    again = build_prespecified_prediction_schedule(start, end)
    assert np.array_equal(grid, again)
    assert np.all(grid % 300 == 0)
    assert grid[0] >= start and grid[-1] <= end
    y = np.array([100.0, np.nan, 110.0, np.nan], dtype=np.float64)
    cut = grid[:4]
    counts = account_prediction_opportunities(
        cut,
        input_ok=np.array([True, False, True, True]),
        y_true=y,
        horizon_min=30,
        data_end_utc=int(cut[-1]) + 3600,
        abstained=np.array([False, False, True, False]),
        failed=np.array([False, False, False, True]),
    )
    assert counts["total_scheduled"] == 4
    assert sum(v for k, v in counts.items() if k != "total_scheduled") == 4
    assert counts["missing_input"] == 1
    assert counts["abstention"] == 1
    assert counts["prediction_failure"] == 1
    long = np.arange(0, 20 * 24 * 3600, 300, dtype=np.int64)
    cal = (long > 10 * 24 * 3600) & (long < 15 * 24 * 3600)
    sel, interval = split_selection_and_calibration(long, cal, purge_sec=7200)
    assert not np.any(sel & interval)
    assert int(long[sel][-1]) < int(long[interval][0])
    context_rows, weight_rows = split_selection_and_calibration(
        long, sel, purge_sec=7200
    )
    assert not np.any(context_rows & weight_rows)
    assert not np.any(context_rows & interval)
    assert not np.any(weight_rows & interval)


def test_ensemble_calibration_and_lightgbm_only_control() -> None:
    rng = np.random.default_rng(7)
    n = 240
    y = rng.normal(130.0, 12.0, n)
    direct = y + rng.normal(0.0, 4.0, n)
    hybrid = y + rng.normal(0.0, 6.0, n)
    chronos = y + rng.normal(2.0, 8.0, n)
    sel, cal, ho = slice(0, 80), slice(80, 160), slice(160, 240)
    lgb = fit_convex_weights(
        y[sel],
        {"LightGBM_Direct": direct[sel], "LightGBM_Hybrid": hybrid[sel]},
    )
    assert lgb["objective"] == ENSEMBLE_OBJECTIVE
    assert lightgbm_only_keys(lgb)
    assert abs(sum(lgb["weights"]) - 1.0) < 1e-6
    assert set(lgb["keys"]) == set(ENSEMBLE_COMPONENTS[LIGHTGBM_ONLY_ENSEMBLE])
    full = fit_convex_weights(
        y[sel],
        {
            "LightGBM_Direct": direct[sel],
            "LightGBM_Hybrid": hybrid[sel],
            "Chronos3_Contextual": chronos[sel],
        },
    )
    assert not lightgbm_only_keys(full)
    equal = equal_weight_control(full["keys"])
    assert equal["weight_source"] == "equal_weight_control"
    pt_sel = 0.5 * direct[sel] + 0.5 * hybrid[sel]
    pt_cal = 0.5 * direct[cal] + 0.5 * hybrid[cal]
    pt_ho = 0.5 * direct[ho] + 0.5 * hybrid[ho]
    empirical = fit_empirical_residual_interval(y[cal], pt_cal)
    conformal = fit_conformalized_residual_interval(
        y[sel], pt_sel, y[cal], pt_cal
    )
    lo_e, hi_e = apply_empirical_residual_interval(pt_ho, empirical)
    lo_c, hi_c = apply_conformalized_residual_interval(pt_ho, conformal)
    assert not np.allclose(lo_e, direct[ho] - 25)
    covered = np.mean((y[ho] >= lo_c) & (y[ho] <= hi_c))
    assert 0.70 <= covered <= 1.0
    assert np.all(lo_e <= hi_e)
    state = {
        "weights": lgb,
        "interval_method": "empirical_residual",
        "interval_params": empirical,
        "prohibited_for_treatment": True,
    }
    state["probe"] = probe_record(lgb, "empirical_residual", empirical)
    checked = validate_restored_probe(state)
    assert checked["passed"] is True
    restored = restore_point_forecast(
        lgb,
        {"LightGBM_Direct": direct[ho], "LightGBM_Hybrid": hybrid[ho]},
    )
    assert restored.shape == (80,)
    assert prediction_parity(restored, restored) == 0.0


def test_context_groups_dst_isolation_and_interval_totals() -> None:
    for mode in CONTEXT_EXPERIMENT_MODES:
        window = _window(mode)
        expected = groups_passed_for_mode(mode)
        past = window.get("past_covariates", {})
        future = window.get("future_covariates", {})
        assert tuple(past) == expected
        assert set(future).isdisjoint(
            {"hr", "steps", "active_kcal", "sleep_min", "workout_kcal"}
        )
    t0 = 1_700_000_000
    cutoff = t0 + 20 * 300
    steps_end = t0 + 900
    tables = {
        "cgm": {
            "event_utc": [t0 + k * 300 for k in range(21)],
            "available_utc": [t0 + k * 300 for k in range(21)],
            "glucose_mgdl": [100.0] * 21,
            "utc_offset_min": [-480] * 21,
        },
        "wearables": {
            "record_type": ["HKQuantityTypeIdentifierStepCount"],
            "start_utc": [t0],
            "end_utc": [steps_end],
            "available_utc": [steps_end],
            "value": [300.0],
        },
        "workouts": {
            "start_utc": [t0],
            "end_utc": [t0 + 600],
            "available_utc": [t0 + 600],
            "total_kcal": [90.0],
        },
    }
    window = build_chronos_input_window(
        tables,
        cutoff,
        context_len=24,
        prediction_steps=4,
        covariate_mode="activity_steps",
    )
    total = np.nansum(window["past_covariates"]["steps"])
    assert total == pytest.approx(300.0, abs=1.0)
    assert np.nanmax(window["past_covariates"]["steps"]) < 300.0

    raw_events = [cutoff - 300, cutoff - 240]
    raw = {
        "event_utc": raw_events,
        "available_utc": raw_events,
        "glucose_mgdl": [80.0, 150.0],
        "source_name": ["Dexcom G7", "Trio"],
        "source_priority": [2, 1],
        "local_hour": [8.0, 8.0],
        "day_of_week": [1, 1],
        "is_tz_shift": [False, False],
        "utc_offset_min": [-480, -480],
    }
    chosen = build_chronos_input_window(
        {"cgm": raw, "cgm_raw": raw, "wearables": {}, "workouts": {}},
        cutoff,
        context_len=4,
        prediction_steps=2,
        covariate_mode="cgm_only",
    )
    assert float(np.nanmax(chosen["target"])) == pytest.approx(150.0)
    observed = chosen["target"][~np.isnan(chosen["target"])]
    assert 80.0 not in set(np.round(observed, 3))

    batch = build_chronos_batch(
        tables,
        np.array([cutoff - 300, cutoff]),
        context_len=12,
        prediction_steps=4,
        covariate_mode="wearables",
    )
    fresh = build_chronos_input_window(
        tables,
        cutoff,
        context_len=12,
        prediction_steps=4,
        covariate_mode="wearables",
    )
    assert np.array_equal(batch[1]["target"], fresh["target"], equal_nan=True)
    for key in fresh["past_covariates"]:
        assert np.array_equal(
            batch[1]["past_covariates"][key],
            fresh["past_covariates"][key],
            equal_nan=True,
        )
    mutated = dict(batch[0])
    assert np.array_equal(batch[1]["target"], fresh["target"], equal_nan=True)
    del mutated


def test_model_restoration_and_frozen_future_evaluation(tmp_path: Path) -> None:
    xml_p = tmp_path / "dev.xml"
    proc_p = tmp_path / "proc"
    frz_p = tmp_path / "epochs"
    cfg = Phase1Config()
    generate_synthetic_export_xml(xml_p, days=12, seed=5)
    ingest_export(xml_p, proc_p, cfg)
    weights = equal_weight_control(("LightGBM_Direct", "LightGBM_Hybrid"))
    params = {"lo_add": -8.0, "hi_add": 9.0, "n_cal": 50.0}
    state = {
        "weights": weights,
        "interval_method": "empirical_residual",
        "interval_params": params,
    }
    freeze_champion_models(
        proc_p,
        frz_p,
        cfg,
        horizons=(30,),
        epoch_id="phase15_synthetic",
        research_state=state,
        allow_public_synthetic=True,
    )
    with pytest.raises(FileExistsError):
        freeze_champion_models(
            proc_p,
            frz_p,
            cfg,
            horizons=(30,),
            epoch_id="phase15_synthetic",
            research_state=state,
            allow_public_synthetic=True,
        )
    untouched = frz_p / "phase1_3_incumbents"
    assert not untouched.exists()
    report = tmp_path / "future.md"
    evaluated = evaluate_frozen_future_export(
        frz_p / "phase15_synthetic",
        proc_p,
        report,
        cfg,
        allow_public_synthetic=True,
    )
    assert evaluated["n_post_freeze_cutoffs"] == 0
    assert evaluated["chronos_restoration"]["passed"] is True
    assert evaluated["chronos_restoration"]["status"] == "PASS"


def test_intervals_are_not_invented_and_restore_without_refit() -> None:
    y = np.linspace(100.0, 110.0, 10)
    pt = y + 1.0
    thin = fit_empirical_residual_interval(y, pt)
    assert thin["status"] == "insufficient_calibration"
    assert np.isnan(thin["lo_add"]) and np.isnan(thin["hi_add"])

    rng = np.random.default_rng(3)
    n = 90
    y_full = rng.normal(130.0, 8.0, n)
    direct = y_full + rng.normal(0.0, 2.0, n)
    other = direct + 12.0
    cal = slice(40, 90)
    own = fit_empirical_residual_interval(y_full[cal], direct[cal])
    shifted = fit_empirical_residual_interval(y_full[cal], other[cal])
    assert shifted["lo_add"] < own["lo_add"] - 5.0

    pt_in = rng.normal(120.0, 4.0, 40)
    lo = pt_in - 10.0
    hi = pt_in + 10.0
    y_cal = pt_in + rng.normal(1.5, 3.0, 40)
    personal = ChronosPersonalCalibrator(0.10).fit(y_cal, pt_in, lo, hi)
    replay = ChronosPersonalCalibrator.from_snapshot(personal.snapshot())
    original = personal.transform(pt_in, lo, hi)
    restored = replay.transform(pt_in, lo, hi)
    for left, right in zip(original, restored):
        assert prediction_parity(left, right) == 0.0

    x = rng.normal(size=(80, 5)).astype(np.float32)
    chronos_pt = rng.normal(120.0, 4.0, 80).astype(np.float32)
    target = chronos_pt + rng.normal(0.0, 2.0, 80).astype(np.float32)
    residual = ChronosResidualForecaster(n_estimators=30).fit(
        x[:60], chronos_pt[:60], target[:60]
    )
    expected = residual.predict_quantiles(x[60:], chronos_pt[60:])
    artifact = residual.artifact()
    got = ChronosResidualForecaster.predict_artifact(
        artifact, x[60:], chronos_pt[60:]
    )
    for left, right in zip(expected, got):
        assert prediction_parity(left, right) < 1e-4


def test_peak_rss_is_sampled_during_the_block() -> None:
    with PeakResourceTracker(poll_sec=0.01) as tracker:
        held = bytearray(8 * 1024 * 1024)
        peak_inside = tracker.peak_rss_bytes
        del held
    snap = tracker.snapshot()
    assert snap["peak_rss_mb"] >= snap["end_rss_mb"] - 1.0
    assert peak_inside > 0
