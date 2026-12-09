"""Phase 1.9A–1.9E contracts. Personal records are not loaded."""

from __future__ import annotations

import numpy as np
import pytest

from ml_research.config import Phase1Config
from ml_research.evaluation import make_chronological_splits
from ml_research.features import _build_cgm_fast_path
from ml_research.foundation.context import _prorate_interval_totals
from ml_research.phase18.cohorts import PURGE_SECONDS
from ml_research.phase18.masking import mask_unobserved_treatments
from ml_research.phase19.baseline import (
    apply_abstention,
    common_emitted_report,
    fit_executable_calibration,
)
from ml_research.phase19.export_gate import (
    ExportBeforeEvaluationError,
    seal_exported_graph,
)
from ml_research.phase19.feature_audit import (
    LIGHTGBM_NAMES,
    lightgbm_catalog,
    lstm_catalog,
)
from ml_research.phase19.graph import predict_executable
from ml_research.phase19.independence import (
    evidence_mode,
    observation_overlap,
    outcome_overlap,
)
from ml_research.phase19.parity import (
    MATERIAL_MODEL_ATOL_MGDL,
    RELOAD_ATOL_MGDL,
    hide_columns,
    numerical_parity,
    require_feature_width,
)
from ml_research.phase19.report import assert_public_text, render_public_report
from ml_research.phase19.reproduce import assert_disjoint, fit_parent_graph
from ml_research.phase19.sleep_audit import (
    diagnose_sleep_stream,
    sequence_sleep_from_numeric_value,
    tabular_asleep_minutes,
)


def test_reload_parity_rejects_a_prediction_array(tmp_path) -> None:
    rng = np.random.default_rng(42)
    n = 180
    width = 6
    features = rng.normal(size=(n, width))
    targets = 100.0 + rng.normal(size=(n, 48))
    fit = np.arange(0, 120)
    inner = np.arange(140, 170)
    names = [f"f{i}" for i in range(width)]
    fitted = fit_parent_graph(features, targets, fit, inner, names)
    probe = features[:16]
    sealed = seal_exported_graph(fitted["graph"], tmp_path, probe)
    restored = predict_executable(sealed, probe)
    assert restored.shape == (16, 48)
    assert sealed["export_parity"]["ensemble"]["equivalent"]
    assert sealed["export_parity"]["residual"]["equivalent"]
    assert sealed["export_parity"]["independent"]["equivalent"]
    again = predict_executable(sealed, probe)
    report = numerical_parity(restored, again, atol=RELOAD_ATOL_MGDL)
    assert report["equivalent"]
    with pytest.raises(TypeError):
        predict_executable(np.zeros((4, 48)), probe)
    with pytest.raises(RuntimeError):
        predict_executable(fitted["graph"], probe)


def test_export_refuses_to_seal_an_array(tmp_path) -> None:
    with pytest.raises(ExportBeforeEvaluationError):
        seal_exported_graph(np.zeros((4, 48)), tmp_path, np.zeros((2, 6)))


def test_weight_rows_cannot_overlap_the_fit() -> None:
    with pytest.raises(ValueError):
        assert_disjoint(np.array([1, 2, 3]), np.array([3, 4]), "weights")


def test_parity_catches_a_finite_mask_mismatch() -> None:
    left = np.array([1.0, np.nan])
    right = np.array([1.0, 2.0])
    report = numerical_parity(left, right, atol=MATERIAL_MODEL_ATOL_MGDL)
    assert report["equivalent"] is False
    assert report["n_mask_mismatch"] == 1


def test_invalid_width_and_missing_context_stay_nan() -> None:
    with pytest.raises(ValueError):
        require_feature_width(np.zeros((3, 2)), 72)
    hidden = hide_columns(np.ones((2, 4)), np.array([1, 3]))
    assert np.all(np.isnan(hidden[:, [1, 3]]))
    assert np.all(hidden[:, 0] == 1.0)


def test_insulin_missing_is_not_zero() -> None:
    names = [
        "bg_now",
        "basal_u_30m",
        "carbs_g_1h",
        "mins_since_last_carb",
        "insulin_coverage_code",
    ]
    matrix = np.array([[120.0, 0.0, 0.0, 999.0, 0.0]])
    masked = mask_unobserved_treatments(matrix, names)
    assert np.isnan(masked[0, 1])
    assert np.isnan(masked[0, 2])
    assert masked[0, 0] == 120.0
    complete = np.array([[120.0, 0.0, 1.0, 10.0, 2.0]])
    kept = mask_unobserved_treatments(complete, names)
    assert kept[0, 1] == 0.0
    assert kept[0, 2] == 1.0


def test_purge_blocks_outcome_overlap() -> None:
    origins = np.arange(0, 20 * 86400, 300, dtype=np.int64)
    splits = make_chronological_splits(origins)
    train = np.flatnonzero(splits.train_mask)
    hold = np.flatnonzero(splits.holdout_mask)
    assert observation_overlap(train, hold) == 0
    reached = outcome_overlap(origins, train, hold)
    assert reached["left_origins_reaching_right"] == 0
    assert PURGE_SECONDS > 48 * 300
    assert (
        evidence_mode(
            in_training=True,
            in_dev=False,
            in_prior_holdout=True,
            after_freeze=True,
            forecast_recorded_before_outcome=True,
        )
        == "in_sample_replay"
    )


def test_glucose_definitions_match_the_fast_path() -> None:
    step = 300
    events = np.arange(0, 7200 + step, step, dtype=np.int64)
    values = 100.0 + np.arange(events.size, dtype=np.float64)
    cutoff = np.array([7200], dtype=np.int64)
    names = (
        "bg_now",
        "cgm_age_sec",
        "bg_delta_5m",
        "bg_roc_5m",
        "bg_delta_15m",
        "bg_roc_15m",
        "bg_accel_15m",
        "bg_mean_30m",
        "bg_std_30m",
        "bg_min_60m",
        "bg_max_60m",
        "bg_mean_3h",
        "bg_std_3h",
        "bg_mean_24h",
        "bg_std_24h",
        "cgm_count_1h",
        "cgm_count_6h",
        "is_post_gap_warmup",
        "is_anomalous_jump",
        "local_hour_sin",
        "local_hour_cos",
        "dow_sin",
        "dow_cos",
        "is_overnight_00_06",
        "is_tz_shift_recent_24h",
    )
    cols = {name: np.full(1, np.nan) for name in names}
    _build_cgm_fast_path(
        cutoff,
        events,
        values,
        np.zeros(events.size),
        np.zeros(events.size, dtype=np.int64),
        np.zeros(events.size, dtype=bool),
        np.array([0]),
        np.array([events.size]),
        np.array([0]),
        Phase1Config(),
        cols,
    )
    assert cols["bg_now"][0] == pytest.approx(124.0)
    assert cols["bg_delta_5m"][0] == pytest.approx(1.0)
    assert cols["bg_roc_5m"][0] == pytest.approx(1.0 / 5.0)
    assert cols["bg_delta_15m"][0] == pytest.approx(3.0)
    assert cols["bg_roc_15m"][0] == pytest.approx(3.0 / 15.0)
    assert cols["bg_accel_15m"][0] == pytest.approx(0.0)
    window = values[-7:]
    assert cols["bg_mean_30m"][0] == pytest.approx(float(np.mean(window)))
    assert cols["bg_std_30m"][0] == pytest.approx(float(np.std(window)))


def test_sleep_category_is_dropped_by_numeric_prorate() -> None:
    start = 0
    end = 3600
    cutoff = 7200
    grid = np.arange(cutoff - 3600, cutoff + 1, 300, dtype=np.int64)
    minutes = tabular_asleep_minutes(
        [start],
        [end],
        [end],
        ["HKCategoryValueSleepAnalysisAsleepCore"],
        cutoff,
    )
    assert minutes == pytest.approx(60.0)
    awake = tabular_asleep_minutes(
        [start], [end], [end], ["HKCategoryValueSleepAnalysisAwake"], cutoff
    )
    assert awake == 0.0
    channel = sequence_sleep_from_numeric_value(
        [start],
        [end],
        [end],
        [float("nan")],
        grid,
        cutoff,
    )
    assert not np.any(np.isfinite(channel))
    direct = _prorate_interval_totals(
        [start],
        [end],
        [end],
        [float("nan")],
        grid,
        cutoff,
        require_complete=True,
        max_lookback_sec=end - start,
    )
    assert np.array_equal(np.isnan(direct), np.isnan(channel))
    diagnosis = diagnose_sleep_stream(
        n_records=10,
        n_asleep_category=6,
        n_awake_category=2,
        n_in_bed_category=2,
        n_numeric_value_missing=10,
        sequence_observed_fraction=0.0,
        tabular_finite_fraction=0.4,
    )
    assert diagnosis["root_cause"] == "category_not_converted_to_minutes"
    assert diagnosis["clean_fix_in_wave2"] is True
    assert diagnosis["unobserved_stream"] is True
    absent = diagnose_sleep_stream(
        n_records=0,
        n_asleep_category=0,
        n_awake_category=0,
        n_in_bed_category=0,
        n_numeric_value_missing=0,
        sequence_observed_fraction=0.0,
        tabular_finite_fraction=0.0,
    )
    assert absent["root_cause"] == "source_absent"
    assert absent["clean_fix_in_wave2"] is False


def test_catalog_covers_both_contracts() -> None:
    catalog = lightgbm_catalog()
    assert [row["name"] for row in catalog] == list(LIGHTGBM_NAMES)
    assert len(catalog) == 72
    assert len(lstm_catalog()) == 19
    assert lstm_catalog()[0]["name"] == "glucose"


def test_calibration_does_not_read_a_holdout_argument() -> None:
    rng = np.random.default_rng(7)
    truth = np.full((160, 48), 120.0)
    pred = truth + rng.normal(scale=5.0, size=truth.shape)
    fitted = fit_executable_calibration(truth, pred)
    assert fitted["holdout_used_for_fit"] is False
    low = pred - fitted["pads"]
    high = pred + fitted["pads"]
    emitted = apply_abstention(pred, low, high)
    common = common_emitted_report(truth, pred, emitted["point"])
    assert common["n_common_cells"] > 0


def test_public_report_rejects_a_user_path() -> None:
    with pytest.raises(ValueError):
        assert_public_text("cache C:\\Users\\owner")
    public = {
        "identity": {
            "name": "phase19_reproduced_contextual_lightgbm_v1",
            "matches_stored_blend": False,
            "stored_parents_regenerate_blend": True,
        },
        "parity": {
            "full_vs_stored_max_abs_mgdl": 1.0,
            "recent_vs_stored_max_abs_mgdl": 1.0,
            "blend_vs_stored_holdout_max_abs_mgdl": 1.0,
            "reload_max_abs_mgdl": 0.0,
            "reload_atol_mgdl": 0.0001,
            "material_atol_mgdl": 0.05,
        },
        "controls": [
            {
                "control": "phase18_equal_ensemble",
                "metrics": {
                    "path": {"mae": 27.0, "rmse": 36.0, "bias": -1.0},
                    "30": {"mae": 14.0},
                    "60": {"mae": 22.0},
                },
            }
        ],
        "baseline": {
            "path_mae": 27.0,
            "raw_common_path_mae": 27.0,
            "calibrated_common_path_mae": 26.5,
            "holdout_used_for_fit": False,
            "trio_path_mae": 25.0,
            "missing_context_path_mae": 28.0,
            "paired_vs_incumbent_48": "0.1 [0.0, 0.2]",
            "paired_vs_incumbent_6h": "0.1 [0.0, 0.2]",
        },
        "independence_note": "Training does not intersect the holdout.",
        "sleep": {
            "root_cause": "category_not_converted_to_minutes",
            "clean_fix_in_wave2": True,
            "wave2_fix": "Map asleep categories to minutes.",
        },
        "feature_note": "72 columns.",
    }
    text = render_public_report(public)
    assert "phase19_reproduced_contextual_lightgbm_v1" in text
    assert "C:\\Users" not in text
