"""Tests for uncertainty metrics, selective prediction, and rolling folds."""

from __future__ import annotations

import numpy as np

from ml_research.uncertainty import (
    compute_uncertainty_diagnostics,
    expected_calibration_error,
    gaussian_crps,
    pinball_loss,
    selective_prediction_curve,
    winkler_interval_score,
)
from ml_research.validation import (
    block_length_sensitivity,
    holm_bonferroni_adjust,
    make_rolling_origin_folds,
)


def test_uncertainty_metrics_and_selective_prediction() -> None:
    """Verify Winkler, pinball, CRPS, ECE, and risk-coverage curve."""
    rng = np.random.default_rng(42)
    n = 200
    y = rng.normal(120.0, 20.0, size=n)
    yp = y + rng.normal(0.0, 5.0, size=n)
    width = rng.uniform(15.0, 60.0, size=n)
    # Make wider intervals correspond to higher error so selective curve drops
    yp = y + rng.normal(0.0, 1.0, size=n) * (width / 10.0)
    lo = yp - 0.5 * width
    hi = yp + 0.5 * width
    yb = y + rng.normal(0.0, 15.0, size=n)
    ab = np.zeros(n, dtype=bool)

    diag = compute_uncertainty_diagnostics(y, yp, lo, hi, ab, alpha=0.10)
    assert diag["n_eval"] == n
    assert diag["winkler_90"] == round(
        winkler_interval_score(y, lo, hi, 0.10), 3
    )
    assert diag["pinball_q50"] == round(pinball_loss(y, yp, 0.50), 3)
    assert gaussian_crps(y, yp, width / 3.29) > 0.0

    curve = selective_prediction_curve(y, yp, yb, lo, hi, ab)
    assert len(curve) == 5
    assert curve[-1]["model_mae"] <= curve[0]["model_mae"]

    ece = expected_calibration_error(
        np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])
    )
    assert 0.0 <= ece <= 0.2


def test_rolling_origin_folds_block_sensitivity_and_holm() -> None:
    """Verify purge gaps on rolling folds, block sensitivity, and Holm."""
    cutoffs = np.arange(0, 30 * 288 * 300, 300, dtype=np.int64)
    folds = make_rolling_origin_folds(
        cutoffs, n_folds=3, max_lookback_hours=24.0, max_horizon_hours=4.0
    )
    assert len(folds) >= 2
    for f in folds:
        tr_end = int(cutoffs[f.train_mask][-1])
        ca_st = int(cutoffs[f.cal_mask][0])
        ca_en = int(cutoffs[f.cal_mask][-1])
        ho_st = int(cutoffs[f.holdout_mask][0])
        assert (ca_st - tr_end) >= 30 * 3600
        assert (ho_st - ca_en) >= 30 * 3600

    y = np.zeros(200)
    pm = np.ones(200) * 5.0
    pb = np.ones(200) * 10.0
    sens = block_length_sensitivity(
        y, pm, pb, np.ones(200, dtype=bool), block_sizes=(36, 72, 144)
    )
    assert set(sens.keys()) == {36, 72, 144}
    adj = holm_bonferroni_adjust([0.005, 0.02, 0.04])
    assert adj == [0.015, 0.04, 0.04]
