"""Phase 1.9F–1.9I feature math, causality, and cache identity.

These tests use synthetic series. They do not read personal records
or the historical holdout.
"""

from __future__ import annotations

import numpy as np
import pytest

from ml_research.phase19.cache_identity import feature_cache_key
from ml_research.phase19.causality import (
    CausalFeatureError,
    assert_causal_transform,
)
from ml_research.phase19.context_math import (
    CONTEXT_NAMES,
    fit_hour_baseline,
    meal_elevation_minutes,
)
from ml_research.phase19.glucose_math import (
    compute_glucose_features,
    features_from_visible_series,
    glucose_names,
    stack_glucose_features,
)
from ml_research.phase19.glucose_reference import reference_glucose
from ml_research.phase19.registry import build_registry
from ml_research.phase19.screen import benjamini_hochberg, decide_family
from ml_research.phase19.sleep_fix import prorate_asleep_minutes

_ASLEEP = "HKCategoryValueSleepAnalysisAsleepCore"
_AWAKE = "HKCategoryValueSleepAnalysisAwake"
_IN_BED = "HKCategoryValueSleepAnalysisInBed"


def _key(**overrides: object) -> str:
    payload = {
        "registry_version": "phase19_wave2_feature_registry_v1",
        "feature_names": ["a_change_5m", "a_roc_5m"],
        "parameters": {"span": 1},
        "input_schema": "synthetic",
        "availability_scenario": "causal_cutoff",
        "source_fingerprint": "a" * 64,
        "origin_identity": "b" * 64,
        "preprocessing_code": "c" * 64,
        "numerical_precision": "float64",
    }
    payload.update(overrides)
    return feature_cache_key(**payload)  # type: ignore[arg-type]


def _asleep(
    starts: list[int],
    ends: list[int],
    avails: list[int],
    categories: list[str],
    *,
    cutoff: int = 3600,
) -> np.ndarray:
    grid = np.arange(300, cutoff + 300, 300, dtype=np.int64)
    order = np.argsort(np.asarray(starts), kind="mergesort")
    return prorate_asleep_minutes(
        [starts[i] for i in order],
        [ends[i] for i in order],
        [avails[i] for i in order],
        [categories[i] for i in order],
        grid,
        cutoff,
        require_complete=True,
        max_lookback_sec=86400,
    )


def test_asleep_minutes_ignore_stored_quantity_and_other_categories() -> None:
    asleep = _asleep([0], [1800], [1800], [_ASLEEP])
    assert float(np.nansum(asleep)) == pytest.approx(30.0)
    awake = _asleep([0], [1800], [1800], [_AWAKE])
    in_bed = _asleep([0], [1800], [1800], [_IN_BED])
    assert not np.any(np.isfinite(awake))
    assert not np.any(np.isfinite(in_bed))
    future = _asleep([0], [4000], [1800], [_ASLEEP], cutoff=3600)
    assert not np.any(np.isfinite(future))
    late = _asleep([0], [1800], [4000], [_ASLEEP], cutoff=3600)
    assert not np.any(np.isfinite(late))
    doubled = _asleep([0, 0], [1800, 1800], [1800, 1800], [_ASLEEP, _ASLEEP])
    assert float(np.nansum(doubled)) == pytest.approx(30.0)
    missing = _asleep([0], [1800], [1800], [""])
    assert not np.any(np.isfinite(missing))


def test_causal_transform_guards_reject_future_uses() -> None:
    with pytest.raises(CausalFeatureError):
        assert_causal_transform(centered=True)
    with pytest.raises(CausalFeatureError):
        assert_causal_transform(interpolation="forward")
    with pytest.raises(CausalFeatureError):
        assert_causal_transform(normalization="holdout")
    with pytest.raises(CausalFeatureError):
        assert_causal_transform(peak="future_confirmed")
    with pytest.raises(CausalFeatureError):
        assert_causal_transform(wavelet="centered_full_series")
    assert_causal_transform()


def test_hour_baseline_refuses_holdout_rows() -> None:
    hour = np.zeros(60, dtype=np.int64)
    hour[50:] = 1
    values = np.full(60, 100.0)
    values[:50] = 105.0
    with pytest.raises(CausalFeatureError):
        fit_hour_baseline(hour, values, np.array([0, 49]), np.array([49, 50]))
    means, _stds = fit_hour_baseline(
        hour, values, np.arange(50), np.arange(50, 60)
    )
    assert means[0] == pytest.approx(105.0)
    assert np.isnan(means[1])


def test_cache_key_changes_when_identity_changes() -> None:
    base = _key()
    assert _key(feature_names=["a_roc_5m", "a_change_5m"]) != base
    assert _key(parameters={"span": 2}) != base
    assert _key(numerical_precision="float32") != base
    assert _key(preprocessing_code="d" * 64) != base
    assert _key(availability_scenario="other") != base
    assert _key() == base


def test_glucose_matches_reference_under_missingness() -> None:
    rng = np.random.default_rng(7)
    window = rng.normal(130.0, 25.0, size=(5, 288))
    window[rng.random(window.shape) < 0.2] = np.nan
    window[1] = np.nan
    stacked, names = stack_glucose_features(window)
    assert names == glucose_names()
    assert len(names) == 95
    for row in range(window.shape[0]):
        ref = reference_glucose(window[row])
        for index, name in enumerate(names):
            left = float(stacked[row, index])
            right = float(ref[name])
            assert left == left or right != right
            if left == left and right == right:
                assert left == pytest.approx(right, abs=1e-5)


def test_future_samples_do_not_change_the_cutoff_row() -> None:
    rng = np.random.default_rng(11)
    series = rng.normal(120.0, 15.0, size=400)
    series[::7] = np.nan
    visible = np.ones(series.shape[0], dtype=bool)
    cutoff = 300
    before = features_from_visible_series(series, visible, cutoff)
    leaked = series.copy()
    leaked[cutoff + 1 :] += 80.0
    after = features_from_visible_series(leaked, visible, cutoff)
    for name in glucose_names():
        left = float(before[name][0])
        right = float(after[name][0])
        if left == left and right == right:
            assert left == pytest.approx(right, abs=1e-8)
        else:
            assert left != left and right != right
    hidden = visible.copy()
    hidden[cutoff - 5] = False
    changed = features_from_visible_series(series, hidden, cutoff)
    delta = 0.0
    for name in glucose_names():
        left = float(before[name][0])
        right = float(changed[name][0])
        if left == left and right == right:
            delta = max(delta, abs(left - right))
    assert delta > 0.0


def test_chunk_order_and_prefix_match_the_full_window() -> None:
    rng = np.random.default_rng(3)
    window = rng.normal(110.0, 20.0, size=(6, 288))
    window[0, ::4] = np.nan
    full, _names = stack_glucose_features(window)
    parts = [
        stack_glucose_features(window[start : start + 2])[0]
        for start in range(0, 6, 2)
    ]
    assert np.allclose(full, np.vstack(parts), equal_nan=True)
    order = rng.permutation(6)
    undo = np.empty(6, dtype=np.int64)
    undo[order] = np.arange(6)
    shuffled = stack_glucose_features(window[order])[0]
    assert np.allclose(shuffled[undo], full, equal_nan=True)
    series = window[2]
    direct = compute_glucose_features(series.reshape(1, -1))
    longer = np.concatenate([series, np.full(40, 250.0)])
    visible = np.ones(longer.shape[0], dtype=bool)
    prefix = features_from_visible_series(
        longer, visible, series.shape[0] - 1, length=288
    )
    for name in glucose_names():
        left = float(direct[name][0])
        right = float(prefix[name][0])
        if left == left and right == right:
            assert left == pytest.approx(right, abs=1e-8)


def test_meal_elevation_stays_missing_without_a_meal() -> None:
    window = np.full((3, 12), 100.0)
    window[2, -1] = 140.0
    minutes = np.array([np.nan, 30.0, 30.0])
    out = meal_elevation_minutes(window, minutes)
    assert np.isnan(out[0])
    assert out[1] == pytest.approx(0.0)
    assert out[2] == pytest.approx(30.0)


def test_registry_covers_every_column_without_treatment_reconstruction() -> (
    None
):
    families = build_registry()
    specs = [spec for family in families for spec in family.specs]
    names = [spec.name for spec in specs]
    assert names == list(glucose_names()) + list(CONTEXT_NAMES)
    for spec in specs:
        assert spec.definition
        assert spec.units
        assert spec.lookback_minutes >= 0
        assert spec.min_observations >= 1
        assert spec.precision
        assert spec.preprocessing_version
        assert spec.availability
        assert spec.missingness
        lowered = spec.name.lower()
        assert "iob" not in lowered
        assert "cob" not in lowered


def test_family_decisions_and_false_discovery_control() -> None:
    raw = np.array([0.01, 0.04, 0.20, np.nan])
    adjusted = benjamini_hochberg(raw)
    assert adjusted[0] <= adjusted[1] <= adjusted[2]
    assert np.isnan(adjusted[3])
    assert adjusted[0] >= raw[0] - 1e-12
    assert (
        decide_family(
            skill=-0.2,
            adjusted_p=0.01,
            missing=0.1,
            redundancy=0.2,
            stable=True,
            n_rows=1000,
            family_id="A",
        )
        == "reject"
    )
    assert (
        decide_family(
            skill=0.4,
            adjusted_p=0.50,
            missing=0.1,
            redundancy=0.2,
            stable=True,
            n_rows=1000,
            family_id="A",
        )
        == "inconclusive"
    )
    assert (
        decide_family(
            skill=0.4,
            adjusted_p=0.01,
            missing=0.1,
            redundancy=0.2,
            stable=True,
            n_rows=1000,
            family_id="B",
        )
        == "retain"
    )
    assert (
        decide_family(
            skill=0.0,
            adjusted_p=0.01,
            missing=0.0,
            redundancy=0.1,
            stable=True,
            n_rows=1000,
            family_id="F",
        )
        == "reject"
    )
    assert (
        decide_family(
            skill=1.0,
            adjusted_p=0.01,
            missing=0.99,
            redundancy=0.0,
            stable=True,
            n_rows=1000,
            family_id="G",
        )
        == "inconclusive"
    )
