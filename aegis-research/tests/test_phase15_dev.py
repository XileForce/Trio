"""Unit tests for Phase 1.5B-E development metrics. No private data."""

from __future__ import annotations

import numpy as np

from ml_research.foundation.phase15_dev import (
    apply_regime_ensemble,
    audit_model_window,
    circadian_bin,
    event_pass_plan,
    event_quantile_stem,
    event_report,
    fit_regime_ensemble,
    holdout_operating_point,
    interval_outcomes,
    matched_interval_jobs,
    missingness_sensitivity,
    path_minimum,
    probabilistic_scores,
    residual_adaptation_conclusion,
    residual_correlations,
    roc_mgdl_per_min,
    select_context_finalists,
    select_event_batch,
    slice_mae,
    trim_future_covariates,
    window_regime_flags,
)


def _row(
    mode: str,
    length: int,
    mae: float,
    vram: float,
    latency: float,
    truncated: bool = False,
) -> dict:
    return {
        "mode": mode,
        "context_len": length,
        "mae_30m": mae,
        "peak_vram_mb": vram,
        "single_window_latency_sec": latency,
        "truncated": truncated,
    }


def test_truncated_context_cannot_become_a_finalist() -> None:
    rows = [
        _row("cgm_only", 72, 13.0, 100, 0.2),
        _row("cgm_only", 288, 9.0, 180, 0.08),
        _row("cgm_only", 8640, 7.0, 50, 0.01, truncated=True),
        _row("wearables", 72, 11.0, 100, 0.2),
        _row("wearables", 576, 9.4, 120, 0.05),
        _row("wearables", 2016, 9.0, 400, 0.2),
    ]
    picked = select_context_finalists(rows)
    cgm = picked["modes"]["cgm_only"]
    assert cgm["performance_context_len"] == 288
    assert cgm["resource_context_len"] == 288
    wear = picked["modes"]["wearables"]
    assert wear["performance_context_len"] == 2016
    # 9.0 + 0.5 = 9.5, so 9.4 at 576 is inside the band and cheaper.
    assert wear["resource_context_len"] == 576
    assert picked["longer_context"]["benefits_equally"] is False


def test_equal_long_context_benefit_uses_the_prespecified_band() -> None:
    rows = [
        _row("cgm_only", 72, 12.0, 10, 0.1),
        _row("cgm_only", 288, 11.2, 10, 0.1),
        _row("cgm_only", 576, 10.0, 10, 0.1),
        _row("wearables", 72, 13.0, 10, 0.1),
        _row("wearables", 288, 12.0, 10, 0.1),
        _row("wearables", 576, 11.2, 10, 0.1),
    ]
    picked = select_context_finalists(rows)
    benefit = picked["longer_context"]
    assert benefit["benefits_equally"] is True
    assert benefit["gain_gap_mgdl"] <= 1.0
    assert picked["modes"]["cgm_only"]["mae_vs_length_spearman"] == -1.0


def test_resource_finalist_breaks_ties_by_latency_then_length() -> None:
    rows = [
        _row("cgm_only", 72, 10.0, 100, 0.30),
        _row("cgm_only", 288, 10.2, 100, 0.10),
        _row("cgm_only", 576, 10.1, 100, 0.20),
        _row("cgm_only", 864, 10.4, 90, 0.50),
    ]
    picked = select_context_finalists(rows)["modes"]["cgm_only"]
    assert picked["performance_context_len"] == 72
    assert picked["resource_context_len"] == 864


def test_holdout_operating_point_is_the_resource_finalist() -> None:
    point = holdout_operating_point()
    assert point["context_len"] == 2016
    assert point["dtype_name"] == "float16"
    assert point["batch_size"] == 64
    assert point["cross_learning"] is False


def test_event_batch_prefers_the_small_tie_under_the_vram_cap() -> None:
    chosen = select_event_batch()
    assert chosen["batch_size"] == 64
    assert chosen["peak_reserved_mb"] < 4096
    faster = [
        {
            "batch_size": 64,
            "windows_per_sec": 40.0,
            "peak_reserved_mb": 400.0,
            "max_abs_vs_batch1": 1.0,
            "median_mae_delta_vs_batch1": 0.01,
            "cross_learning": False,
        },
        {
            "batch_size": 256,
            "windows_per_sec": 50.0,
            "peak_reserved_mb": 1200.0,
            "max_abs_vs_batch1": 1.0,
            "median_mae_delta_vs_batch1": 0.01,
            "cross_learning": False,
        },
    ]
    assert select_event_batch(faster)["batch_size"] == 256
    over = [faster[0], dict(faster[1], peak_reserved_mb=5000.0)]
    assert select_event_batch(over)["batch_size"] == 64
    leaked = [dict(faster[0], max_abs_vs_batch1=2.0), faster[1]]
    assert select_event_batch(leaked)["batch_size"] == 256


def test_wearables_event_pass_uses_the_resource_finalist() -> None:
    finalists = {
        "modes": {
            "cgm_only": {
                "performance_context_len": 8640,
                "resource_context_len": 2016,
            },
            "wearables": {
                "performance_context_len": 8640,
                "resource_context_len": 2016,
            },
        }
    }
    jobs = {job["mode"]: job for job in event_pass_plan(finalists)}
    assert jobs["cgm_only"]["context_len"] == 8640
    assert jobs["cgm_only"]["dtype_name"] == "float32"
    assert jobs["wearables"]["context_len"] == 2016
    assert jobs["wearables"]["dtype_name"] == "float16"
    assert jobs["wearables"]["batch_size"] == 64
    assert jobs["wearables"]["cross_learning"] is False
    assert event_pass_plan(finalists)[0]["mode"] == "cgm_only"
    assert event_quantile_stem("cgm_only", 8640, 43649, "float32") == (
        "cgm_only_8640_43649_phase15_exact_v2"
    )
    assert event_quantile_stem("wearables", 2016, 43649, "float16") == (
        "wearables_2016_float16_43649_phase15_exact_v2"
    )


def test_matched_interval_jobs_use_the_holdout_finalist() -> None:
    jobs = matched_interval_jobs()
    assert [job["mode"] for job in jobs] == ["cgm_only", "wearables"]
    for job in jobs:
        assert job["context_len"] == 2016
        assert job["dtype_name"] == "float16"
        assert job["batch_size"] == 64
        assert job["cross_learning"] is False
        assert job["context_role"] == "matched_holdout_finalist"


def test_residual_correlation_is_one_on_the_diagonal() -> None:
    left = np.array([1.0, -1.0, 0.5, 0.2] * 10)
    right = -left
    rows = residual_correlations({"a": left, "b": right})
    by_pair = {(row["left"], row["right"]): row["pearson"] for row in rows}
    assert by_pair[("a", "a")] == 1.0
    assert by_pair[("b", "b")] == 1.0
    assert by_pair[("a", "b")] == -1.0


def test_regime_weights_are_fit_without_the_evaluation_labels() -> None:
    y = np.full(80, 100.0)
    model_a = np.concatenate([np.full(40, 100.0), np.full(40, 160.0)])
    model_b = np.concatenate([np.full(40, 160.0), np.full(40, 100.0)])
    regime = np.array([True] * 40 + [False] * 40)
    columns = {"a": model_a, "b": model_b}
    fitted = fit_regime_ensemble(y, columns, regime)
    weights_a = dict(zip(fitted["regime"]["keys"], fitted["regime"]["weights"]))
    weights_b = dict(
        zip(fitted["complement"]["keys"], fitted["complement"]["weights"])
    )
    assert weights_a["a"] > 0.8
    assert weights_b["b"] > 0.8
    y_eval = np.full(80, 40.0)
    predicted = apply_regime_ensemble(fitted, columns, regime)
    assert np.allclose(predicted[:40], 100.0)
    assert np.allclose(predicted[40:], 100.0)
    refit = fit_regime_ensemble(y, columns, regime)
    assert refit["regime"]["weights"] == fitted["regime"]["weights"]
    del y_eval


def test_small_regime_keeps_the_pooled_weights() -> None:
    y = np.linspace(80, 160, 80)
    columns = {"a": y + 1.0, "b": y + 8.0}
    regime = np.zeros(80, dtype=bool)
    regime[:10] = True
    fitted = fit_regime_ensemble(y, columns, regime)
    assert fitted["regime"] is None
    assert fitted["n_regime"] == 10
    predicted = apply_regime_ensemble(fitted, columns, regime)
    pooled = apply_regime_ensemble(
        {**fitted, "regime": None, "complement": None}, columns, regime
    )
    assert np.allclose(predicted[regime], pooled[regime])


def test_interval_minimum_is_not_the_endpoint() -> None:
    events = [k * 300 for k in range(13)]
    values = [120.0] * 13
    values[3] = 58.0
    values[6] = 99.0
    cutoffs = np.array([0], dtype=np.int64)
    out = interval_outcomes(events, values, cutoffs, 30)
    assert out["endpoint"][0] == 99.0
    assert out["interval_min"][0] == 58.0
    assert out["hypo70"][0] == 1.0
    assert out["hypo54"][0] == 0.0
    # The reading at the cutoff itself is outside (t, t+h].
    values[0] = 40.0
    out_edge = interval_outcomes(events, values, cutoffs, 30)
    assert out_edge["interval_min"][0] == 58.0
    assert out_edge["bg_now"][0] == 40.0


def test_sparse_interval_has_no_minimum() -> None:
    events = [0, 1800]
    values = [100.0, 90.0]
    out = interval_outcomes(events, values, np.array([0]), 30)
    assert np.isnan(out["interval_min"][0])
    assert np.isnan(out["hypo70"][0])


def test_path_minimum_uses_only_steps_inside_the_horizon() -> None:
    medians = np.array([[9.0, 4.0, 8.0], [7.0, 6.0, 1.0]])
    assert np.allclose(path_minimum(medians, 10), [4.0, 6.0])


def test_event_report_does_not_tune_a_small_episode_count() -> None:
    n = 48
    cutoffs = np.arange(n, dtype=np.int64) * 300 + 1_700_000_000
    bg = np.full(n, 130.0)
    labels = np.zeros(n)
    point = np.full(n, 128.0)
    report = event_report(
        cutoffs,
        bg,
        labels,
        point,
        point - 15.0,
        point + 15.0,
        60,
        70.0,
        "interval_minimum",
    )
    assert report["status"] == "INSUFFICIENT_DATA_RARE_EVENTS"
    assert report["n_episodes"] < 10
    assert report["estimand"] == "interval_minimum"
    assert report["threshold_policy"] == "prespecified_0.20_not_tuned"


def test_shorter_horizon_trims_future_covariates_only() -> None:
    window = {
        "target": np.zeros(8),
        "future_covariates": {"tod_sin": np.arange(24, dtype=np.float32)},
    }
    trimmed = trim_future_covariates([window], 6)
    assert trimmed[0]["future_covariates"]["tod_sin"].shape == (6,)
    assert np.array_equal(
        trimmed[0]["future_covariates"]["tod_sin"], np.arange(6)
    )
    assert len(window["future_covariates"]["tod_sin"]) == 24
    plain = trim_future_covariates([{"target": np.zeros(4)}], 6)
    assert "future_covariates" not in plain[0]


def test_future_physiology_fails_the_window_audit() -> None:
    leaked = {
        "past_covariates": {},
        "future_covariates": {"hr": np.zeros(4)},
    }
    audit = audit_model_window(leaked, "cgm_only")
    assert audit["passed"] is False
    assert "hr" in audit["future_leak_keys"]
    clean = {"past_covariates": {"hr": np.zeros(4)}}
    assert audit_model_window(clean, "heart_rate")["passed"] is True


def test_missingness_sensitivity_requires_both_slices() -> None:
    observed = np.array([1.0] * 40 + [0.5] * 10)
    y = np.full(50, 100.0)
    pred = np.array([100.0] * 40 + [110.0] * 10)
    stats = missingness_sensitivity(observed, y, pred)
    assert stats["high_observed"]["status"] == "OK"
    assert stats["low_observed"]["status"] == "INSUFFICIENT_DATA"
    assert stats["mae_increase_when_sparse"] is None


def test_regime_flags_and_clock_bins_are_prespecified() -> None:
    target = np.full(8, 100.0)
    target[-1] = 140.0
    roc = roc_mgdl_per_min(target)
    assert roc is not None and roc >= 2.0
    window = {
        "past_covariates": {
            "workout_elapsed_min": np.array([np.nan, 12.0]),
            "mins_since_workout_end": np.array([np.nan, np.nan]),
            "hr": np.array([np.nan] * 6),
        }
    }
    flags = window_regime_flags(window, roc, 3)
    assert flags["rapidly_rising"] is True
    assert flags["exercise"] is True
    assert flags["post_exercise"] is False
    assert flags["overnight"] is True
    assert flags["missing_recent_hr"] is True
    assert flags["active_context"] is True
    assert circadian_bin(3) == "night_00_05"
    assert circadian_bin(18.5) == "evening_18_23"
    assert circadian_bin(None) is None


def test_probabilistic_scores_count_coverage() -> None:
    y = np.array([100.0, 130.0, 96.0, 104.0])
    mid = np.full(4, 100.0)
    lo = mid - 5.0
    hi = mid + 5.0
    scores = probabilistic_scores(y, lo, mid, hi)
    assert scores["n"] == 4
    assert scores["coverage_90"] == 0.75


def test_slice_below_thirty_rows_is_not_a_finding() -> None:
    y = np.arange(10, dtype=np.float64)
    stats = slice_mae(y, y + 2.0, np.ones(10, dtype=bool))
    assert stats["status"] == "INSUFFICIENT_DATA"
    assert stats["n"] == 10


def test_residual_conclusion_does_not_invent_a_mechanism() -> None:
    better = residual_adaptation_conclusion(12.0, 10.0, 11.0, 40, 200)
    assert better["broad_materially_better"] is True
    unchanged = residual_adaptation_conclusion(10.2, 10.0, 11.0, 40, 200)
    assert unchanged["broad_materially_better"] is False
    assert "not, by themselves" in unchanged["interpretation"]
    short = residual_adaptation_conclusion(12.0, 10.0, 11.0, 10, 200)
    assert short["status"] == "INSUFFICIENT_DATA"
