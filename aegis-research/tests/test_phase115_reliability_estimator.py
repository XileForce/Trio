"""Tests for Phase 1.15 Reliability Estimator and dependence-aware metrics."""

from __future__ import annotations

import numpy as np

from ml_research.phase115.reliability_estimator import (
    dependence_aware_disagreement,
    fit_and_evaluate_reliability_experiment,
)


def _synth_split(n: int, seed: int, horizon: int = 48) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    origins = np.arange(n, dtype=np.int64) * 300 + 1_700_000_000
    c0 = 120.0 + rng.normal(0.0, 20.0, size=n)
    vol = rng.uniform(3.0, 25.0, size=n)
    sl = rng.normal(0.0, 1.0, size=n)
    ctx = rng.uniform(0.3, 1.0, size=n)
    hrs = (origins // 3600) % 24
    lg = np.repeat(c0[:, None], horizon, axis=1) + rng.normal(
        0.0, 8.0, size=(n, horizon)
    )
    dis_scale = rng.uniform(2.0, 30.0, size=(n, horizon))
    ls = lg + rng.choice([-1.0, 1.0], size=(n, horizon)) * dis_scale
    yp = 0.5 * (lg + ls)
    # True error scales with model disagreement
    yt = yp + rng.normal(0.0, 1.0, size=(n, horizon)) * (6.0 + 0.8 * dis_scale)
    return {
        "origins_utc": origins,
        "y_true": yt,
        "y_pred": yp,
        "lgbm_pred": lg,
        "lstm_pred": ls,
        "volatility_60m": vol,
        "slope_15m": sl,
        "origin_cgm": c0,
        "context_avail_frac": ctx,
        "local_hours": hrs.astype(np.float64),
    }


def test_reliability_experiment_and_dependence_aware_blocks() -> None:
    fit_d = _synth_split(400, seed=1)
    cal_d = _synth_split(400, seed=2)
    eval_d = _synth_split(500, seed=3)

    res = fit_and_evaluate_reliability_experiment(
        fit_data=fit_d,
        cal_data=cal_d,
        eval_datasets={"synth_eval": eval_d},
        frozen_offsets=np.zeros(48),
        frozen_pads=np.full(48, 35.0),
    )
    methods = res["evaluations"]["synth_eval"]["methods"]
    assert set(methods.keys()) == {
        "A_frozen_intervals",
        "B_horizon_empirical",
        "C_disagreement_conformal",
        "D_multivariable_conformal",
    }
    # Disagreement-aware methods must show positive rank correlation with |err|
    assert (
        methods["C_disagreement_conformal"]["secondary"][
            "error_estimator_spearman"
        ]
        > 0.2
    )
    assert (
        methods["D_multivariable_conformal"]["secondary"][
            "error_estimator_spearman"
        ]
        > 0.2
    )
    # Disagreement-aware interval score should beat horizon-only empirical
    assert (
        methods["C_disagreement_conformal"]["calibration"][
            "marginal_interval_score"
        ]
        < methods["B_horizon_empirical"]["calibration"][
            "marginal_interval_score"
        ]
    )

    dep = dependence_aware_disagreement(
        eval_d["origins_utc"],
        eval_d["y_true"],
        eval_d["y_pred"],
        eval_d["lgbm_pred"],
        eval_d["lstm_pred"],
        eval_d["volatility_60m"],
        np.abs(eval_d["slope_15m"]),
        block_hours=(6, 12),
        n_boot=60,
    )
    assert dep["horizons"]["120m"]["disagreement_corr"] > 0.2
    assert dep["horizons"]["120m"]["blocks"]["6h"]["n_blocks"] >= 5
