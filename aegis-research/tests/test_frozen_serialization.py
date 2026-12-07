"""Tests for complete frozen champion serialization & tamper detection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml_research.artifacts import (
    load_frozen_bundle,
    save_lightgbm_bundle,
    save_residual_over_ridge_bundle,
    save_ridge_ar_bundle,
)
from ml_research.calibration import AbstentionGate, SplitConformalCalibrator
from ml_research.config import Phase1Config
from ml_research.models import (
    LightGBMForecaster,
    ResidualOverStatisticalModel,
    RidgeARModel,
)


def test_all_three_champions_roundtrip_and_tamper_rejection(
    tmp_path: Path,
) -> None:
    """RidgeAR, LightGBM, and LightGBM_Over_RidgeAR must roundtrip <1e-5."""
    rng = np.random.default_rng(123)
    names = ["bg_now", "cgm_age_sec", "bg_delta_15m", "bg_roc_15m"]
    x_tr = np.column_stack(
        [
            rng.normal(130.0, 20.0, 160),
            np.zeros(160),
            rng.normal(0.0, 6.0, 160),
            rng.normal(0.0, 0.4, 160),
        ]
    )
    y_tr = x_tr[:, 0] + 15.0 * x_tr[:, 3] + rng.normal(0.0, 2.0, 160)
    x_probe = x_tr[120:150]

    cfg = Phase1Config()
    gate = AbstentionGate(cfg, requires_insulin=False, max_width_mgdl=160.0)
    gate.fit_ood_reference(x_tr, names)

    for fam, mdl, saver in (
        ("RidgeAR", RidgeARModel().fit(x_tr, y_tr), save_ridge_ar_bundle),
        (
            "LightGBM",
            LightGBMForecaster(n_estimators=30).fit(x_tr, y_tr),
            save_lightgbm_bundle,
        ),
        (
            "LightGBM_Over_RidgeAR",
            ResidualOverStatisticalModel(n_estimators=30).fit(x_tr, y_tr),
            save_residual_over_ridge_bundle,
        ),
    ):
        _, lo_c, hi_c = mdl.predict_quantiles(x_tr[:40])
        cal = SplitConformalCalibrator(0.10).fit(y_tr[:40], lo_c, hi_c)
        meta = {
            "model_id": f"freeze_{fam}",
            "forecast_horizon": 30,
            "config_hash": "cfg_abc",
            "training_cutoff_utc": "2026-11-01T00:00:00Z",
            "calibration_cutoff_utc": "2026-11-15T00:00:00Z",
            "dev_holdout_end_utc": "2026-11-30T00:00:00Z",
        }
        art_p, man_p = saver(tmp_path / fam, mdl, names, cal, gate, meta)
        loaded = load_frozen_bundle(
            art_p,
            man_p,
            cfg,
            expected_config_hash="cfg_abc",
            expected_feature_names=names,
        )

        pt_o, lo_o, hi_o = mdl.predict_quantiles(x_probe)
        lo_oc, hi_oc = cal.transform(lo_o, hi_o)
        ab_o, _ = gate.evaluate(x_probe, names, lo=lo_oc, hi=hi_oc)

        pt_r, lo_rc, hi_rc, ab_r, _ = loaded.predict(x_probe)
        assert np.max(np.abs(pt_o - pt_r)) < 1e-5
        assert np.max(np.abs(lo_oc - lo_rc)) < 1e-5
        assert np.max(np.abs(hi_oc - hi_rc)) < 1e-5
        assert np.array_equal(ab_o, ab_r)

        # Config mismatch must fail
        with pytest.raises(ValueError):
            load_frozen_bundle(
                art_p, man_p, cfg, expected_config_hash="wrong_cfg"
            )
        # Feature schema mismatch must fail
        with pytest.raises(ValueError):
            load_frozen_bundle(
                art_p, man_p, cfg, expected_feature_names=list(reversed(names))
            )
        # Tampered manifest prohibited_for_treatment must fail
        man_obj = json.loads(man_p.read_text(encoding="utf-8"))
        man_obj["prohibited_for_treatment"] = False
        man_p.write_text(json.dumps(man_obj), encoding="utf-8")
        with pytest.raises(ValueError):
            load_frozen_bundle(art_p, man_p, cfg)
