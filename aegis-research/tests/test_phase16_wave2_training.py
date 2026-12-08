"""Causal Chronos-2 lock, compact sequence models, and registry slots."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ml_research.phase16.challengers import (
    register_wave2_challengers,
    small_shows_scaling_gain,
)
from ml_research.phase16.chronos2_causal import (
    build_task_from_grid,
    chronos2_fit_audit,
    legal_train_indices,
    predict_call_kwargs,
    training_group_ids,
    visible_training_slices,
)
from ml_research.phase16.incumbents import build_incumbent_registry
from ml_research.phase16.screen_data import (
    history_mask,
    recency_weights,
    sufficiency,
)
from ml_research.phase16.sequence_challengers import (
    CompactLSTMForecaster,
    CompactPatchTSTForecaster,
    ExplicitPatchTST,
    SequenceFitConfig,
    pack_channels,
)


def _grid() -> tuple[np.ndarray, np.ndarray]:
    series = np.linspace(80.0, 160.0, 80, dtype=np.float32)
    available = np.arange(80, dtype=np.int64)
    series[8] = 400.0
    available[8] = 40
    return series, available


def test_chronos_audit_matches_installed_package() -> None:
    audit = chronos2_fit_audit()
    assert audit["version"] == "3.0.0"
    assert "min_past" in audit["lock"]
    assert (
        predict_call_kwargs(
            prediction_length=48, batch_size=4, context_length=32
        )["cross_learning"]
        is False
    )


def test_locked_slice_hides_delayed_points_and_future_labels() -> None:
    series, available = _grid()
    task = build_task_from_grid(
        series,
        origin_index=20,
        partition="train",
        partition_end=70,
        context_length=16,
        prediction_length=8,
        available=available,
    )
    assert not np.any(np.isclose(task.history, 400.0))
    views = visible_training_slices([task])
    context = views[0]["context"][0]
    future = views[0]["future_target"][0]
    assert context.shape[0] == 16
    assert future.shape[0] == 8
    assert np.allclose(context, task.history, equal_nan=True)
    assert np.allclose(future, task.labels, equal_nan=True)
    assert not np.any(np.isclose(context, 400.0))
    assert legal_train_indices(24, 16, 8) == [16]


def test_unlocked_slicer_can_see_a_delayed_point() -> None:
    from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode

    series = np.zeros(48, dtype=np.float32)
    series[8] = 400.0
    dataset = Chronos2Dataset(
        inputs=[series],
        context_length=16,
        prediction_length=4,
        batch_size=1,
        output_patch_size=16,
        min_past=4,
        mode=DatasetMode.TRAIN,
    )
    seen = False
    for seed in range(40):
        np.random.seed(seed)
        context, _future, _cov, _n = dataset._construct_slice(0)
        if np.any(np.isclose(context[0].numpy(), 400.0)):
            seen = True
            break
    assert seen


def test_future_physiology_and_partition_crossings_are_refused() -> None:
    series, available = _grid()
    try:
        build_task_from_grid(
            series,
            origin_index=20,
            partition="train",
            partition_end=70,
            context_length=8,
            prediction_length=4,
            available=available,
            known_future={"hr": series},
        )
        raised = False
    except ValueError:
        raised = True
    assert raised
    try:
        build_task_from_grid(
            series,
            origin_index=60,
            partition="train",
            partition_end=64,
            context_length=8,
            prediction_length=8,
            available=available,
        )
        crossed = False
    except ValueError:
        crossed = True
    assert crossed


def test_overlapping_windows_and_group_ids_stay_isolated() -> None:
    series = np.arange(80, dtype=np.float32)
    series[30] = 500.0
    early = build_task_from_grid(
        series,
        origin_index=28,
        partition="train",
        partition_end=70,
        context_length=12,
        prediction_length=8,
        known_future={"tod_sin": np.linspace(-1.0, 1.0, 80, dtype=np.float32)},
    )
    later = build_task_from_grid(
        series,
        origin_index=36,
        partition="dev",
        partition_end=70,
        context_length=12,
        prediction_length=8,
        known_future={"tod_sin": np.linspace(-1.0, 1.0, 80, dtype=np.float32)},
    )
    assert not np.any(np.isclose(early.history, 500.0))
    assert np.any(np.isclose(early.labels, 500.0))
    assert np.any(np.isclose(later.history, 500.0))
    views = visible_training_slices([early])
    assert not np.any(np.isclose(views[0]["context"], 500.0))
    ids = training_group_ids([early, later])
    assert len(np.unique(ids)) >= 2
    assert not np.all(ids == 0)


def test_label_spike_does_not_change_locked_context() -> None:
    series = np.arange(80, dtype=np.float32)
    base = build_task_from_grid(
        series,
        origin_index=28,
        partition="train",
        partition_end=70,
        context_length=12,
        prediction_length=8,
    )
    spiked_series = series.copy()
    spiked_series[29:] = 999.0
    spiked = build_task_from_grid(
        spiked_series,
        origin_index=28,
        partition="train",
        partition_end=70,
        context_length=12,
        prediction_length=8,
    )
    assert np.allclose(base.history, spiked.history)
    assert not np.allclose(base.labels, spiked.labels, equal_nan=True)


def test_patchtst_uses_explicit_matmul_attention() -> None:
    net = ExplicitPatchTST(
        n_channels=2,
        context_length=16,
        patch_size=4,
        d_model=16,
        n_heads=4,
        n_layers=1,
        horizon=4,
        channel_independent=False,
    )
    names = {type(module).__name__ for module in net.modules()}
    assert "TransformerEncoder" not in names
    assert "MultiheadAttention" not in names
    assert net.n_patches == 4
    batch = torch.zeros(3, 16, 2)
    out = net(batch)
    assert out.shape == (3, 4, 3)
    assert torch.all(out[:, :, 0] <= out[:, :, 1] + 1e-5)
    assert torch.all(out[:, :, 1] <= out[:, :, 2] + 1e-5)
    independent = ExplicitPatchTST(
        n_channels=2,
        context_length=16,
        patch_size=4,
        d_model=16,
        n_heads=4,
        n_layers=2,
        horizon=4,
        channel_independent=True,
    )
    assert independent(batch).shape == (3, 4, 3)


def test_missingness_is_not_an_observed_zero() -> None:
    packed = pack_channels(
        np.array([[0.0, 5.0]], dtype=np.float32),
        np.array([[1.0, 0.0]], dtype=np.float32),
    )
    assert packed.shape == (1, 2, 2)
    assert packed[0, 0, 0] == 0.0 and packed[0, 0, 1] == 1.0
    assert packed[0, 1, 0] == 0.0 and packed[0, 1, 1] == 0.0


def test_compact_models_fit_a_direct_horizon_on_cpu() -> None:
    rng = np.random.default_rng(0)
    history = rng.normal(120.0, 10.0, size=(24, 16)).astype(np.float32)
    observed = np.ones_like(history)
    observed[:, 3] = 0.0
    labels = np.repeat(history[:, -1:], 8, axis=1)
    features = pack_channels(history, observed)
    cfg = SequenceFitConfig(
        max_epochs=8,
        patience=8,
        batch_size=8,
        context_length=16,
        horizon=8,
        hidden=8,
        n_layers=1,
        d_model=16,
        n_heads=4,
        patch_size=4,
        use_bf16=False,
    )
    for cls in (CompactLSTMForecaster, CompactPatchTSTForecaster):
        model = cls(cfg)
        model.fit(features, labels)
        point, low, high, quantiles = model.predict_quantiles(features[:4])
        assert point.shape == (4, 8)
        assert quantiles.shape == (4, 8, 3)
        assert np.all(low <= point + 1e-6)
        assert np.all(point <= high + 1e-6)
        assert abs(float(point.mean()) - float(labels.mean())) < 40.0
        assert model.net is not None
        assert not any(
            isinstance(module, nn.TransformerEncoder)
            for module in model.net.modules()
        )


def test_wave2_registry_keeps_base_and_blocked_models() -> None:
    registry = build_incumbent_registry()
    register_wave2_challengers(registry)
    for model_id in (
        "lstm_compact",
        "patchtst_compact",
        "chronos_3_tiny",
        "chronos_3_small",
        "chronos_2_small",
        "chronos_2_base_120m",
    ):
        assert registry.spec(model_id).trainable
    assert 120 in registry.spec("chronos_2_base_120m").horizon
    assert registry.spec("chronos_3_base").availability_status == "DEFERRED"
    assert registry.spec("cgm_lsm").availability_status == "BLOCKED"
    built = registry.build("lstm_compact")
    assert built.name == "lstm_compact"
    assert not small_shows_scaling_gain(
        {
            "min_30": {"status": "SCORED", "mae": 20.0},
            "min_60": {"status": "SCORED", "mae": 25.0},
        },
        {
            "min_30": {"status": "SCORED", "mae": 19.5},
            "min_60": {"status": "SCORED", "mae": 24.5},
        },
    )
    assert small_shows_scaling_gain(
        {
            "min_30": {"status": "SCORED", "mae": 20.0},
            "min_60": {"status": "SCORED", "mae": 25.0},
        },
        {
            "min_30": {"status": "SCORED", "mae": 18.0},
            "min_60": {"status": "SCORED", "mae": 23.0},
        },
    )


def test_history_strategies_do_not_select_dev_rows() -> None:
    age = np.array([400.0, 200.0, 80.0, 10.0, 0.0])
    split = np.array([0, 0, 0, 0, 1])
    regime = np.array(["OLD", "OLD", "TRIO_ERA", "TRIO_ERA", "TRIO_ERA"])
    recent = history_mask(age, split, "recent_3m")
    assert recent.tolist() == [False, False, True, True, False]
    weighted = recency_weights(age)
    assert weighted[0] < weighted[3]
    stats = sufficiency(
        np.ones((5, 4), dtype=np.float32), age, regime, split == 0
    )
    assert stats["n_windows"] == 4
    assert stats["independent_days"] >= 2
