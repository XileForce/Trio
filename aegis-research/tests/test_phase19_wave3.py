"""Phase 1.9J–1.9N contracts. Synthetic inputs only."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ml_research.phase18.artifacts import load_checkpoint, save_checkpoint
from ml_research.phase18.calibration48 import selection_calibration_split
from ml_research.phase18.ensemble_select import (
    apply_fixed_scheme,
    fit_fixed_schemes,
)
from ml_research.phase19.events import assert_partition_isolated, match_onsets
from ml_research.phase19.hybrid import (
    HybridLSTM,
    architecture_card,
    build_feature_enhanced,
    control_parameter_count,
)
from ml_research.phase19.sequence_channels import (
    ContemporaneousWindows,
    assert_tabular_rank,
    gather_contemporaneous,
)
from ml_research.phase19.wave3_metrics import feature_intelligence_gate


def test_contemporaneous_features_do_not_broadcast() -> None:
    n_rows = 300
    origins = np.arange(n_rows, dtype=np.int64) * 300
    series = np.zeros((n_rows, 2), dtype=np.float32)
    series[:, 0] = np.arange(n_rows, dtype=np.float32)
    base = np.zeros((n_rows, 288, 1), dtype=np.float32)
    windows = ContemporaneousWindows(base, series, origins)
    row = windows[np.array([299])]
    assert row.shape == (1, 288, 3)
    assert row[0, -1, 1] == pytest.approx(299.0)
    assert row[0, 0, 1] == pytest.approx(299 - 287)
    series[299, 0] = 999.0
    updated = windows[np.array([299])]
    assert updated[0, 0, 1] == pytest.approx(299 - 287)
    assert updated[0, -1, 1] == pytest.approx(999.0)


def test_a_gap_stays_missing() -> None:
    origins = np.arange(20, dtype=np.int64) * 300
    origins[10] += 50
    series = np.ones((20, 1), dtype=np.float32)
    gathered = gather_contemporaneous(
        series, origins, np.array([15]), context=8
    )
    assert np.isnan(gathered[0]).any()


def test_architecture_contracts() -> None:
    assert control_parameter_count() == 31177
    card = architecture_card("contextual", 125)
    assert card["architecture_b_parameters"] > 31177
    assert card["architecture_b_parameters"] < 200_000
    assert card["architecture_c_parameters"] < 200_000
    assert card["architecture_c_packed_width"] == 38
    assert card["architecture_c_context"] == 288
    with pytest.raises(ValueError):
        assert_tabular_rank(np.zeros((2, 3, 4)))
    assert assert_tabular_rank(np.zeros((2, 3))).shape == (2, 3)


def test_hybrid_missing_mask_changes_the_forecast() -> None:
    torch.manual_seed(0)
    model = HybridLSTM(4)
    model.eval()
    sequence = torch.randn(2, 288, 38)
    tabular = torch.randn(2, 8)
    first = model(sequence, tabular)
    assert first.shape == (2, 48, 3)
    hidden = tabular.clone()
    hidden[:, 4:] = 0.0
    second = model(sequence, hidden)
    assert not torch.allclose(first, second)


def test_onset_matching_does_not_count_recognition_as_advance() -> None:
    episode = [{"start_utc": 10_000, "end_utc": 13_000}]
    during = match_onsets(
        np.array([11_000]), np.array([True]), episode
    )
    assert during["pre_onset"] == 0
    assert during["during_episode"] == 1
    assert during["advance_matches"] == 0
    assert during["post_onset_counted_as_advance"] is False
    both = match_onsets(
        np.array([7_000, 11_000]),
        np.array([True, True]),
        episode,
    )
    assert both["pre_onset"] == 1
    assert both["during_episode"] == 0
    unused = both["n_positive_origins"] - both["pre_onset"]
    assert unused == both["false_alarms"]
    shared = match_onsets(
        np.array([9_000]),
        np.array([True]),
        [
            {"start_utc": 10_000, "end_utc": 11_000},
            {"start_utc": 10_500, "end_utc": 12_000},
        ],
    )
    claimed = shared["pre_onset"] + shared["at_onset"]
    claimed += shared["during_episode"]
    assert claimed == 1
    assert shared["missed"] == 1
    assert shared["double_count"] == 0


def test_equal_weights_match_the_mean() -> None:
    rng = np.random.default_rng(0)
    target = rng.normal(size=(40, 48))
    left = target + 1.0
    right = target - 1.0
    rows = np.arange(30, dtype=np.int64)
    paths = {"left": left, "right": right}
    fixed = fit_fixed_schemes(target, paths, rows)
    mixed = apply_fixed_scheme(fixed, "equal", paths)
    assert np.allclose(mixed, 0.5 * (left + right))


def test_calibration_partition_is_isolated() -> None:
    selection, calibration = selection_calibration_split(400, 48)
    assert np.intersect1d(selection, calibration).size == 0
    assert_partition_isolated(selection, calibration, "weights")
    with pytest.raises(ValueError):
        assert_partition_isolated(
            np.array([1, 2]), np.array([2, 3]), "overlap"
        )


def test_feature_gate_does_not_adopt_a_tied_interval() -> None:
    rejected = feature_intelligence_gate(
        baseline_mae=10.0,
        candidate_mae=10.2,
        improvement_low=0.1,
        improvement_high=0.2,
        baseline_p99=20.0,
        candidate_p99=20.0,
        baseline_missing=11.0,
        candidate_missing=11.0,
        baseline_rapid=12.0,
        candidate_rapid=12.0,
    )
    assert rejected["verdict"] == "REJECT"
    assert rejected["adopted"] is False
    inconclusive = feature_intelligence_gate(
        baseline_mae=10.0,
        candidate_mae=9.5,
        improvement_low=-0.2,
        improvement_high=0.8,
        baseline_p99=20.0,
        candidate_p99=20.0,
        baseline_missing=11.0,
        candidate_missing=11.0,
        baseline_rapid=12.0,
        candidate_rapid=12.0,
    )
    assert inconclusive["verdict"] == "INCONCLUSIVE"
    adopted = feature_intelligence_gate(
        baseline_mae=10.0,
        candidate_mae=9.0,
        improvement_low=0.2,
        improvement_high=1.0,
        baseline_p99=20.0,
        candidate_p99=21.0,
        baseline_missing=11.0,
        candidate_missing=11.5,
        baseline_rapid=12.0,
        candidate_rapid=12.5,
    )
    assert adopted["verdict"] == "ADOPT"
    assert adopted["adopted"] is True


def test_reloaded_graphs_match(tmp_path) -> None:
    torch.manual_seed(1)
    model = build_feature_enhanced("cgm_only")
    model.eval()
    features = torch.randn(2, 288, model.n_channels * 2)
    original = model(features)
    path = tmp_path / "b.pt"
    save_checkpoint(path, model, {"architecture": "B"})
    restored = build_feature_enhanced("cgm_only")
    load_checkpoint(path, restored)
    restored.eval()
    assert torch.allclose(original, restored(features), atol=1e-5)
    hybrid = HybridLSTM(3)
    hybrid.eval()
    sequence = torch.randn(2, 288, 38)
    tabular = torch.randn(2, 6)
    hybrid_out = hybrid(sequence, tabular)
    hybrid_path = tmp_path / "c.pt"
    save_checkpoint(hybrid_path, hybrid, {"architecture": "C"})
    hybrid_restored = HybridLSTM(3)
    load_checkpoint(hybrid_path, hybrid_restored)
    hybrid_restored.eval()
    assert torch.allclose(
        hybrid_out, hybrid_restored(sequence, tabular), atol=1e-5
    )
