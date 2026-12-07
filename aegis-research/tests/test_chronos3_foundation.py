"""Tests for Phase 1.4 provenance, immutable epochs & Chronos-3 Mini."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml_research.config import Phase1Config
from ml_research.foundation.calibration import (
    ChronosPersonalCalibrator,
    ChronosResidualForecaster,
)
from ml_research.foundation.chronos3 import (
    CHRONOS3_MINI_WEIGHTS_SHA256,
    Chronos3MiniForecaster,
)
from ml_research.foundation.context import build_chronos_input_window
from ml_research.foundation.manifest import (
    load_chronos_research_manifest,
    save_chronos_research_manifest,
)
from ml_research.ingest import ingest_export
from ml_research.prospective import freeze_champion_models
from ml_research.provenance import compute_dataset_fingerprint
from ml_research.synthetic import generate_synthetic_export_xml

_LOCAL_CHRONOS = (
    Path(__file__).resolve().parents[1] / "models_local" / "chronos-3-mini"
)


def test_unified_dataset_fingerprint_typed_and_sensitive() -> None:
    """Typed fingerprint must distinguish delimiter collisions and NaNs."""
    t1 = {"cgm": {"a": ["x|y"], "b": [1.0, float("nan")]}}
    t2 = {"cgm": {"a": ["x", "y"], "b": [1.0, float("nan")]}}
    t3 = {"cgm": {"a": ["x|y"], "b": [1.0, 0.0]}}
    f1 = compute_dataset_fingerprint(t1)
    f2 = compute_dataset_fingerprint(t2)
    f3 = compute_dataset_fingerprint(t3)
    assert f1 != f2
    assert f1 != f3
    assert f1 == compute_dataset_fingerprint(t1)


def test_immutable_freeze_epoch_refuses_overwrite(tmp_path: Path) -> None:
    """Freezing the same epoch_id twice must raise FileExistsError."""
    xml_p = tmp_path / "dev.xml"
    proc_p = tmp_path / "proc"
    frz_p = tmp_path / "epochs"
    cfg = Phase1Config()
    generate_synthetic_export_xml(xml_p, days=10, seed=31)
    ingest_export(xml_p, proc_p, cfg)

    freeze_champion_models(
        proc_p,
        frz_p,
        cfg,
        horizons=(30,),
        epoch_id="phase1_3_incumbents",
        allow_public_synthetic=True,
    )
    with pytest.raises(FileExistsError):
        freeze_champion_models(
            proc_p,
            frz_p,
            cfg,
            horizons=(30,),
            epoch_id="phase1_3_incumbents",
            allow_public_synthetic=True,
        )


def test_chronos_causal_context_prefix_invariance_and_future_rejection() -> (
    None
):
    """Appending future records or delayed CGM must preserve past sequence."""
    t0 = 1_700_000_000
    cutoff = t0 + 10 * 300
    base_tbl = {
        "cgm": {
            "event_utc": [t0 + k * 300 for k in range(9)],  # ends at cutoff-600
            "available_utc": [t0 + k * 300 for k in range(9)],
            "glucose_mgdl": [110.0 + k for k in range(9)],
        },
        "wearables": {
            "record_type": ["HKQuantityTypeIdentifierHeartRate"],
            "start_utc": [cutoff - 300],
            "available_utc": [cutoff - 300],
            "value": [75.0],
        },
    }
    w_base = build_chronos_input_window(
        base_tbl,
        cutoff,
        context_len=12,
        prediction_steps=6,
        covariate_mode="wearables",
    )
    # Trailing 2 slots (cutoff-300, cutoff) MUST be NaN (aligned to cutoff!)
    assert np.isnan(w_base["target"][-1])
    assert np.isnan(w_base["target"][-2])

    # Append future CGM & delayed HR -> must be bit-for-bit identical
    fut_tbl = {
        "cgm": {
            "event_utc": base_tbl["cgm"]["event_utc"] + [cutoff + 300],
            "available_utc": base_tbl["cgm"]["available_utc"] + [cutoff + 300],
            "glucose_mgdl": base_tbl["cgm"]["glucose_mgdl"] + [299.0],
        },
        "wearables": {
            "record_type": base_tbl["wearables"]["record_type"] * 2,
            "start_utc": [cutoff - 300, cutoff],
            "available_utc": [cutoff - 300, cutoff + 600],
            "value": [75.0, 180.0],
        },
    }
    w_fut = build_chronos_input_window(
        fut_tbl,
        cutoff,
        context_len=12,
        prediction_steps=6,
        covariate_mode="wearables",
    )
    assert np.array_equal(w_base["target"], w_fut["target"], equal_nan=True)
    assert np.array_equal(
        w_base["past_covariates"]["hr"],
        w_fut["past_covariates"]["hr"],
        equal_nan=True,
    )

    with pytest.raises(ValueError):
        build_chronos_input_window(
            base_tbl,
            cutoff,
            context_len=12,
            prediction_steps=6,
            future_covariates_override={"future_glucose": np.zeros(6)},
        )


def test_chronos_calibration_residual_and_manifest(tmp_path: Path) -> None:
    """Personal calibrator, residual model & manifest tamper checks."""
    rng = np.random.default_rng(5)
    y = rng.normal(130.0, 15.0, 100)
    pt = y - 5.0 + rng.normal(0.0, 3.0, 100)
    lo = pt - 15.0
    hi = pt + 15.0
    cal = ChronosPersonalCalibrator(0.10).fit(y[:50], pt[:50], lo[:50], hi[:50])
    pt_c, lo_c, hi_c = cal.transform(pt[50:], lo[50:], hi[50:])
    assert np.all(lo_c <= pt_c) and np.all(pt_c <= hi_c)

    x_tab = rng.normal(0.0, 1.0, (100, 4))
    res_m = ChronosResidualForecaster(n_estimators=20).fit(
        x_tab[:60], pt[:60], y[:60]
    )
    pr, lr, hr = res_m.predict_quantiles(x_tab[60:], pt[60:])
    assert pr.shape == (40,) and np.all(lr <= pr) and np.all(pr <= hr)

    man_p = save_chronos_research_manifest(
        tmp_path,
        "c3_test",
        288,
        "wearables",
        [15, 30, 60],
        [0.05, 0.1, 0.5, 0.9, 0.95],
        "float32",
        calibrator=cal,
        allow_public_synthetic=True,
    )
    loaded = load_chronos_research_manifest(man_p)
    assert loaded["prohibited_for_treatment"] is True

    bad = json.loads(man_p.read_text(encoding="utf-8"))
    bad["cross_learning"] = True
    man_p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        load_chronos_research_manifest(man_p)


@pytest.mark.skipif(
    not (_LOCAL_CHRONOS / "model.safetensors").exists(),
    reason="Local Chronos-3 Mini checkpoint not present",
)
def test_chronos3_offline_inference_and_batch_isolation() -> None:
    """Offline Chronos-3 Mini single-window vs batched parity (<1e-4)."""
    f = Chronos3MiniForecaster(model_dir=_LOCAL_CHRONOS, dtype_name="float32")
    rng = np.random.default_rng(19)
    w1 = {"target": rng.normal(125.0, 15.0, 72).astype(np.float32)}
    w2 = {"target": rng.normal(180.0, 25.0, 72).astype(np.float32)}
    q_s, _ = f.predict_quantiles_batched([w1], prediction_length=6)
    q_b, _ = f.predict_quantiles_batched([w1, w2], prediction_length=6)
    assert q_s.shape == (1, 5, 6)
    assert np.all(np.diff(q_s, axis=1) >= -1e-6)
    assert float(np.max(np.abs(q_s[0] - q_b[0]))) < 1e-4
    _ = CHRONOS3_MINI_WEIGHTS_SHA256
