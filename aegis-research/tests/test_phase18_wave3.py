"""Wave 3 matching, calibration, and rare-event contracts.

Synthetic arrays only. These tests do not read a personal history.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np

from ml_research.phase18.calibration48 import (
    apply_symmetric_interval,
    fit_residual_offsets,
    fit_symmetric_pads,
    missing_context_floor,
    pads_are_horizon_specific,
    selection_calibration_split,
    simultaneous_coverage,
)
from ml_research.phase18.ensemble_select import select_portfolio
from ml_research.phase18.frozen_replay import split_residual_blob
from ml_research.phase18.paired import (
    block_sensitivity,
    matched_rows,
    observation_block_ci,
    time_block_ci,
)
from ml_research.phase18.rare_holdout import episode_detection


def test_matched_rows_are_the_intersection() -> None:
    truth = np.ones((4, 48))
    left = np.ones((4, 48))
    right = np.ones((4, 48))
    right[1, 5] = np.nan
    mask = matched_rows(truth, {"left": left, "right": right}, (5, 11))
    assert mask.tolist() == [True, False, True, True]
    own = np.isfinite(right[:, 11])
    assert int(np.sum(own)) == 4
    assert int(np.sum(mask)) == 3


def test_block_intervals_report_time_and_count() -> None:
    values = np.full(120, 2.0)
    origins = np.arange(120, dtype=np.int64) * 300
    counted = observation_block_ci(values, 12, n_boot=40, seed=1)
    elapsed = time_block_ci(values, origins, 3600, n_boot=40, seed=1)
    assert counted["status"] == "SCORED"
    assert counted["block_observations"] == 12
    assert counted["block_elapsed_seconds"] == 3600
    assert counted["ci95_lo"] == 2.0
    assert elapsed["status"] == "SCORED"
    assert elapsed["block_elapsed_seconds"] == 3600
    assert elapsed["block_observations_nominal"] == 12
    sensitivity = block_sensitivity(values, origins, n_boot=20, seed=1)
    widths = [
        row["block_observations"]
        for row in sensitivity["observation_blocks"]
    ]
    clocks = [
        row["block_elapsed_seconds"] for row in sensitivity["elapsed_blocks"]
    ]
    assert widths == [12, 24, 48, 72, 120]
    assert clocks == [3600, 21600, 86400]


def test_horizon_pads_are_not_copied_from_60_minutes() -> None:
    pred = np.zeros((80, 48))
    truth = np.zeros((80, 48))
    truth[:, 0] = 1.0
    truth[:, 11] = 9.0
    rows = np.arange(40, 80)
    corrupted = truth.copy()
    corrupted[:40] = 1000.0
    offsets = fit_residual_offsets(corrupted, pred, rows)
    untouched = fit_residual_offsets(truth, pred, rows)
    assert np.allclose(offsets, untouched)
    assert abs(offsets[11] - 9.0) < 1e-8
    assert abs(offsets[0] - 1.0) < 1e-8
    pads = fit_symmetric_pads(truth, pred, rows)
    assert pads_are_horizon_specific(pads)
    assert abs(float(pads[11]) - float(pads[0])) > 1.0
    low, high = apply_symmetric_interval(pred, pads)
    assert abs(float(high[0, 11] - high[0, 0])) > 1.0
    assert low.shape == (80, 48)


def test_calibration_split_does_not_overlap() -> None:
    selection, calibration = selection_calibration_split(200, 48)
    assert selection[-1] < calibration[0]
    assert int(calibration[0] - selection[-1]) >= 48


def test_simultaneous_coverage_is_stricter_than_marginal() -> None:
    truth = np.zeros((30, 48))
    low = np.full((30, 48), -1.0)
    high = np.full((30, 48), 1.0)
    low[:, 1] = 2.0
    high[:, 1] = 3.0
    scored = simultaneous_coverage(truth, low, high, np.arange(30))
    assert scored["simultaneous_coverage"] == 0.0
    assert scored["mean_marginal_coverage"] > 0.9


def test_missing_context_floor_does_not_shrink() -> None:
    full = np.array([1.0, 4.0, 2.0])
    hidden = np.array([3.0, 1.0, 2.0])
    floor = missing_context_floor(full, hidden)
    assert np.allclose(floor, [3.0, 4.0, 2.0])
    assert np.all(floor >= full)
    assert np.all(floor >= hidden)


def test_ensemble_weights_ignore_holdout_labels() -> None:
    rng = np.random.default_rng(3)
    truth = rng.normal(120.0, 8.0, size=(90, 48))
    light = truth + 1.0
    neural = truth + 4.0
    rows = np.arange(40)
    first = select_portfolio(
        truth, {"light": light, "neural": neural}, rows
    )
    mutated = truth.copy()
    mutated[40:] = 1.0e6
    second = select_portfolio(
        mutated, {"light": light, "neural": neural}, rows
    )
    assert first["fixed_weights"] == second["fixed_weights"]
    assert first["selected_weighting"] == second["selected_weighting"]
    assert first["holdout_used_for_weights"] is False


def test_residual_trailer_round_trip() -> None:
    features = np.linspace(0.0, 1.0, 40, dtype=np.float32).reshape(20, 2)
    target = features[:, 0] * 3.0 + 1.0
    model = lgb.LGBMRegressor(
        n_estimators=3, num_leaves=2, verbose=-1
    ).fit(features, target)
    text = model.booster_.model_to_string().encode("utf-8")
    coef = np.array([0.25, -0.5], dtype=np.float64)
    intercept = np.float64(1.25)
    raw = text + coef.tobytes() + np.asarray([intercept]).tobytes()
    parsed, restored, bias = split_residual_blob(raw, 2)
    booster = lgb.Booster(model_str=parsed)
    assert booster.num_feature() == 2
    assert np.allclose(restored, coef)
    assert bias == 1.25


def test_fewer_than_ten_episodes_stays_insufficient() -> None:
    times = np.arange(0, 30, dtype=np.int64) * 300
    values = np.full(times.shape, 140.0)
    values[4] = 55.0
    origins = times[:12]
    labels = np.full((12, 48), 140.0)
    labels[0, :12] = 60.0
    point = labels.copy()
    scored = episode_detection(origins, labels, point, times, values)
    assert scored["status"] == "INSUFFICIENT_EVIDENCE"
    assert scored["thresholds_tuned"] is False
    assert scored["live_alerts"] is False
    assert scored["episode_sensitivity"] is None


def test_twelve_episodes_are_scored_at_the_fixed_threshold() -> None:
    times = np.arange(0, 12 * 8000, 300, dtype=np.int64)
    values = np.full(times.shape, 140.0)
    lows = []
    for index in range(12):
        stamp = 8000 * index + 4000
        slot = int(np.argmin(np.abs(times - stamp)))
        values[slot] = 55.0
        lows.append(int(times[slot]))
    origins = np.asarray(lows, dtype=np.int64) - 600
    labels = np.full((12, 48), 140.0)
    labels[:, :12] = 60.0
    scored = episode_detection(origins, labels, labels, times, values)
    assert scored["status"] == "SCORED"
    assert scored["n_independent_episodes"] >= 10
    assert scored["threshold_mgdl"] == 70.0
    assert scored["thresholds_tuned"] is False
    assert scored["episode_sensitivity"] == 1.0
