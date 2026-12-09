"""Tests for Phase 1.15/1.16 Reliability Estimator, partitions, and artifact."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml_research.phase115.reliability_estimator import (
    DisagreementReliabilityArtifact,
    _conformal_quantile,
    _spearman_corr,
    dependence_aware_disagreement,
    extract_causal_origin_context,
    fit_and_evaluate_reliability_experiment,
    validate_chronological_partitions,
)


def _synth_split(
    n: int, seed: int, start_utc: int, horizon: int = 48
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    origins = np.arange(n, dtype=np.int64) * 300 + start_utc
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


def test_reliability_experiment_matched_point_and_dependence() -> None:
    t0 = 1_700_000_000
    fit_d = _synth_split(300, seed=1, start_utc=t0)
    cal_d = _synth_split(300, seed=2, start_utc=t0 + 300 * 300 + 20_000)
    eval_d = _synth_split(400, seed=3, start_utc=t0 + 600 * 300 + 40_000)

    res = fit_and_evaluate_reliability_experiment(
        fit_data=fit_d,
        cal_data=cal_d,
        eval_datasets={"synth_eval": eval_d},
        frozen_offsets=np.zeros(48),
        frozen_pads=np.full(48, 35.0),
        matched_point_mode=True,
    )
    assert res["matched_point_mode"] is True
    methods = res["evaluations"]["synth_eval"]["methods"]
    assert (
        methods["C_disagreement_conformal"]["secondary"][
            "error_estimator_spearman"
        ]
        > 0.2
    )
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


def test_partition_leakage_tied_spearman_and_fail_closed_conformal() -> None:
    t0 = 1_700_000_000
    fit_d = _synth_split(50, seed=1, start_utc=t0)
    # Violate purge gap
    bad_cal = _synth_split(
        50, seed=2, start_utc=int(fit_d["origins_utc"][-1]) + 300
    )
    with pytest.raises(ValueError, match="purge"):
        validate_chronological_partitions(fit_d, bad_cal, {})

    # Overlapping eval origin
    good_cal = _synth_split(
        50, seed=2, start_utc=int(fit_d["origins_utc"][-1]) + 20_000
    )
    with pytest.raises(ValueError, match="leakage"):
        validate_chronological_partitions(fit_d, good_cal, {"overlap": fit_d})

    # Tied-rank Spearman
    x = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5], dtype=np.float64)
    y = np.array([10, 10, 20, 20, 30, 30, 40, 40, 50, 50], dtype=np.float64)
    assert _spearman_corr(x, y) == 1.0

    # Fail-closed conformal quantile on insufficient evidence
    with pytest.raises(ValueError, match="INSUFFICIENT_CALIBRATION_EVIDENCE"):
        _conformal_quantile(np.array([1.0, 2.0]), 0.10, min_samples=20)


def test_method_c_artifact_roundtrip_and_guards(tmp_path: Path) -> None:
    t0 = 1_700_000_000
    fit_d = _synth_split(100, seed=1, start_utc=t0)
    cal_d = _synth_split(100, seed=2, start_utc=t0 + 100 * 300 + 20_000)
    art = DisagreementReliabilityArtifact.fit_and_calibrate(fit_d, cal_d)
    art_dir = tmp_path / "rel_c"
    art.save(art_dir)
    restored = DisagreementReliabilityArtifact.load(art_dir)

    lg = fit_d["lgbm_pred"][:5].copy()
    ls = fit_d["lstm_pred"][:5].copy()
    lg[0, 3] = np.nan  # nonfinite input -> masked
    out1 = art.predict_uncertainty(lg, ls)
    out2 = restored.predict_uncertainty(lg, ls)
    assert np.allclose(out1["half_width"], out2["half_width"], equal_nan=True)
    assert np.isnan(out2["half_width"][0, 3])

    with pytest.raises(ValueError, match="component identity"):
        restored.predict_uncertainty(
            lg, ls, forecast_component_ids={"lgbm": "wrong", "lstm": "x"}
        )
    with pytest.raises(ValueError, match="Normalization"):
        restored.predict_uncertainty(lg, ls, normalization_id="wrong_norm")
    with pytest.raises(ValueError, match="Expected shape"):
        restored.predict_uncertainty(lg[:, :12], ls[:, :12])

    # Corrupt artifact -> checksum fail
    (art_dir / "reliability_method_c.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        DisagreementReliabilityArtifact.load(art_dir)


def test_extract_causal_origin_context_respects_causality_and_local_tz() -> (
    None
):
    # 2025-07-01 12:00 UTC = 05:00 PDT (utc_offset_min = -420)
    t_base = 1_751_371_200
    ev = np.array(
        [t_base - 900, t_base - 600, t_base - 300, t_base, t_base + 300],
        dtype=np.int64,
    )
    av = np.array(
        [t_base - 900, t_base - 600, t_base - 300, t_base, t_base + 300],
        dtype=np.int64,
    )
    val = np.array([100.0, 105.0, 110.0, 115.0, 999.0])
    # Delayed record at t_base-300 that arrives after t_base must be ignored
    av_delayed = av.copy()
    av_delayed[2] = t_base + 600
    tbl = {
        "event_utc": ev,
        "available_utc": av_delayed,
        "glucose_mgdl": val,
        "utc_offset_min": np.full(5, -420.0),
    }
    ctx = extract_causal_origin_context(tbl, np.array([t_base], dtype=np.int64))
    assert ctx["origin_cgm"][0] == 115.0
    assert abs(ctx["slope_15m"][0] - 1.0) < 1e-6  # (115 - 100) / 15 min
    assert ctx["local_hours"][0] == 5.0  # local PDT hour, not 12.0 UTC
    # Future 999.0 and delayed 110.0 excluded from volatility
    expected_std = float(np.std([100.0, 105.0, 115.0]))
    assert abs(ctx["volatility_60m"][0] - expected_std) < 1e-6
