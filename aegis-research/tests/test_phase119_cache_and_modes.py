"""Phase 1.19 Wave 6 tests: training-input model cache and evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml_research.phase119.run_phase119 import (
    _evaluate_horizon_models,
    _load_verified_pred,
    _save_or_load_arm_model_v2,
    _save_pred,
)


def test_model_cache_invalidates_on_any_training_input_change(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(7)
    x_tr = rng.normal(size=(120, 6)).astype(np.float32)
    y_tr = (2.0 * x_tr[:, 0] + rng.normal(scale=0.1, size=120)).astype(
        np.float64
    )
    o_tr = np.arange(
        1_700_000_000, 1_700_000_000 + 120 * 300, 300, dtype=np.int64
    )
    x_va = rng.normal(size=(40, 6)).astype(np.float32)
    y_va = (2.0 * x_va[:, 0]).astype(np.float64)
    o_va = np.arange(
        1_700_100_000, 1_700_100_000 + 40 * 300, 300, dtype=np.int64
    )
    fnames = [f"f{i}" for i in range(6)]
    mdir = tmp_path / "models"

    m1, _, hit1 = _save_or_load_arm_model_v2(
        mdir,
        "Arm_B",
        "60m",
        fnames,
        x_tr,
        y_tr,
        o_tr,
        x_va,
        y_va,
        o_va,
        "mat_sha_1",
        "sem_1",
        {"fb": "1"},
        fit_if_missing=True,
    )
    assert hit1 is False

    # Same inputs -> cache hit & restoration parity
    m2, _, hit2 = _save_or_load_arm_model_v2(
        mdir,
        "Arm_B",
        "60m",
        fnames,
        x_tr,
        y_tr,
        o_tr,
        x_va,
        y_va,
        o_va,
        "mat_sha_1",
        "sem_1",
        {"fb": "1"},
        fit_if_missing=False,
    )
    assert hit2 is True
    assert np.allclose(m1.predict(x_va), m2.predict(x_va), atol=1e-6)

    # Mutate x_tr, y_tr, o_tr, or mat_sha -> must miss/refit (or raise)
    x_tr_mod = x_tr.copy()
    x_tr_mod[0, 0] += 1.0
    for kwargs in (
        {"x_tr": x_tr_mod},
        {"y_tr": y_tr + 0.5},
        {"o_tr": o_tr + 300},
        {"mat_sha": "mat_sha_2"},
    ):
        call = {
            "x_tr": x_tr,
            "y_tr": y_tr,
            "o_tr": o_tr,
            "mat_sha": "mat_sha_1",
            **kwargs,
        }
        with pytest.raises(FileNotFoundError):
            _save_or_load_arm_model_v2(
                mdir,
                "Arm_B",
                "60m",
                fnames,
                call["x_tr"],
                call["y_tr"],
                call["o_tr"],
                x_va,
                y_va,
                o_va,
                call["mat_sha"],
                "sem_1",
                {"fb": "1"},
                fit_if_missing=False,
            )


def test_prediction_bundle_checksum_and_matched_portfolio_eval(
    tmp_path: Path,
) -> None:
    origins = np.array([1000, 1300, 1600, 1900], dtype=np.int64)
    p1 = np.array([110.0, 120.0, np.nan, 140.0], dtype=np.float32)
    p2 = np.array([112.0, 118.0, 132.0, 138.0], dtype=np.float32)
    y = np.array([111.0, 121.0, 130.0, 139.0], dtype=np.float64)
    bg = np.array([105.0, 125.0, 128.0, 135.0], dtype=np.float64)

    _save_pred(tmp_path, "m1", "holdout", "60m", p1, origins, "sha_m1")
    loaded = _load_verified_pred(tmp_path, "m1", "holdout", "60m", origins)
    assert np.allclose(loaded, p1, equal_nan=True)

    # Wrong origins must raise
    with pytest.raises(ValueError, match="Origin mismatch"):
        _load_verified_pred(tmp_path, "m1", "holdout", "60m", origins + 1)

    res = _evaluate_horizon_models({"m1": p1, "m2": p2}, y, bg)
    assert res["n_common_matched"] == 3
    assert res["native"]["m1"]["n_predicted"] == 3
    assert res["native"]["m1"]["abstention_pct"] == 25.0
    assert res["native"]["m2"]["n_predicted"] == 4
    assert res["common_matched"]["m2"]["n_matched"] == 3
    assert "med_ae" in res["common_matched"]["m1"]
    assert "directional_accuracy_pct" in res["common_matched"]["m1"]
