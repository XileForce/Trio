"""Wave 2B architecture, objective, and selection tests. No personal data."""

from __future__ import annotations

import numpy as np
import torch

from ml_research.phase17.neural_data import (
    delta_targets,
    observation_mask,
)
from ml_research.phase17.neural_objectives import (
    endpoint_weights,
    inner_fit_val_indices,
    larger_tier_warranted,
    objective_indices,
    select_best,
)
from ml_research.phase17.neural_trainer import (
    TrainConfig,
    fit_model,
    predict_path,
)
from ml_research.phase17.sequence_contract import channel_names_for
from ml_research.phase17.typed_channels import (
    TypedChannelPatchTST,
    TypedStepEncoder,
    build_model,
    capacity_specs,
    parameter_count,
    plain_lstm_control,
    plain_patch_control,
    roles_for,
    value_flags,
)
from ml_research.phase17.wave2b import hpo_search_space


def test_plain_lstm_matches_the_published_parameter_count() -> None:
    assert parameter_count(plain_lstm_control()) == 60048
    patch = parameter_count(plain_patch_control())
    assert 90_000 <= patch <= 130_000


def test_capacity_tiers_land_in_the_requested_bands() -> None:
    flags = value_flags(roles_for(channel_names_for("contextual")))
    assert len(flags) == 19
    expected = {
        "lstm": {
            "k60": (50_000, 90_000),
            "k100": (70_000, 150_000),
            "k500": (250_000, 500_000),
            "m1": (900_000, 1_500_000),
            "m4": (2_000_000, 5_200_000),
        },
        "patchtst": {
            "k130": (70_000, 180_000),
            "k340": (250_000, 500_000),
            "m1": (900_000, 1_500_000),
            "m3": (2_000_000, 5_200_000),
        },
    }
    for family, bands in expected.items():
        specs = capacity_specs(family, 19, flags, include_large=True)
        found = {spec.tier: parameter_count(spec) for spec in specs}
        for tier, (low, high) in bands.items():
            assert low <= found[tier] <= high, (family, tier, found[tier])


def test_schema_keeps_missing_treatment_distinct_from_a_dose() -> None:
    for contract in ("cgm_only", "contextual", "contextual_treatment"):
        roles = roles_for(channel_names_for(contract))
        assert roles[0].name == "glucose"
        assert roles[0].kind == "value"
        assert "iob_u" not in channel_names_for(contract)
    names = channel_names_for("contextual_treatment")
    roles = {role.name: role for role in roles_for(names)}
    assert roles["insulin_units"].kind == "value"
    assert roles["insulin_units"].observation == "insulin_observed"
    assert roles["meal_carbs"].kind == "value"
    assert roles["meal_observed"].kind == "indicator"
    raw = np.array(
        [[[0.0, 1.0], [0.0, 0.0], [np.nan, 0.0], [5.0, 1.0]]],
        dtype=np.float32,
    )
    mask = observation_mask(
        raw, roles_for(("insulin_units", "insulin_observed"))
    )
    assert mask[0, :, 0].tolist() == [1.0, 0.0, 0.0, 1.0]


def test_missing_value_uses_the_learned_embedding() -> None:
    encoder = TypedStepEncoder(2, torch.tensor([1.0, 0.0]))
    with torch.no_grad():
        encoder.missing.copy_(torch.tensor([5.0, 0.0]))
        encoder.scale.copy_(torch.ones(2))
        encoder.shift.zero_()
    values = torch.zeros(1, 2, 2)
    observed = torch.tensor([[[1.0, 1.0], [0.0, 1.0]]])
    encoded = encoder(values, observed)
    assert float(encoded[0, 0, 0].detach()) == 0.0
    assert float(encoded[0, 1, 0].detach()) == 5.0
    assert float(encoded[0, 1, 1].detach()) == 0.0


def test_typed_patch_channels_are_not_interchangeable() -> None:
    flags = torch.tensor([1.0, 0.0, 1.0, 1.0])
    torch.manual_seed(0)
    net = TypedChannelPatchTST(
        n_channels=4,
        context_length=16,
        patch_size=4,
        d_model=8,
        n_heads=4,
        n_layers=1,
        horizon=4,
        dropout=0.0,
        is_value=flags,
    )
    net.eval()
    names = {type(module).__name__ for module in net.modules()}
    assert "MultiheadAttention" not in names
    assert "TransformerEncoder" not in names
    assert net.channel_block.n_patches == 4
    values = torch.zeros(2, 16, 4)
    values[:, :, 2] = 1.0
    observed = torch.ones(2, 16, 4)
    features = torch.cat([values, observed], dim=-1)
    swapped_values = values.clone()
    swapped_values[:, :, [2, 3]] = swapped_values[:, :, [3, 2]]
    swapped = torch.cat([swapped_values, observed], dim=-1)
    with torch.no_grad():
        left = net(features)
        right = net(swapped)
    assert left.shape == (2, 4, 3)
    assert torch.all(left[:, :, 0] <= left[:, :, 1] + 1e-5)
    assert torch.all(left[:, :, 1] <= left[:, :, 2] + 1e-5)
    assert not torch.allclose(left, right)
    traced = torch.jit.trace(net, features)
    graph = str(traced.inlined_graph)
    assert "aten::Int" not in graph
    assert "MultiheadAttention" not in graph


def test_objective_weights_and_delta_reconstruction() -> None:
    weights = endpoint_weights()
    assert float(weights[11]) == 3.0
    assert float(weights[0]) == 1.0
    assert objective_indices("short") == (2, 5, 11)
    assert objective_indices("extended") == (23, 35, 47)
    assert objective_indices("weighted") == tuple(range(48))
    absolute = np.array([[110.0, 130.0]])
    delta = delta_targets(absolute, np.array([100.0]))
    assert np.allclose(delta, [[10.0, 30.0]])
    missing = delta_targets(absolute, np.array([np.nan]))
    assert np.isnan(missing).all()


def test_large_tier_requires_a_clear_development_gain() -> None:
    rows = [
        {"tier": "k60", "params": 60_000, "dev_path_mae": 30.0},
        {"tier": "m1", "params": 1_000_000, "dev_path_mae": 29.5},
    ]
    closed = larger_tier_warranted(rows)
    assert closed["allowed"] is False
    rows[1]["dev_path_mae"] = 28.0
    opened = larger_tier_warranted(rows)
    assert opened["allowed"] is True
    assert opened["gain_mgdl"] >= 1.0


def test_selection_ignores_holdout() -> None:
    chosen = select_best(
        [
            {
                "id": "dev",
                "dev_path_mae": 10.0,
                "holdout_path_mae": 40.0,
            },
            {
                "id": "holdout",
                "dev_path_mae": 12.0,
                "holdout_path_mae": 1.0,
            },
        ]
    )
    assert chosen["id"] == "dev"


def test_inner_validation_is_purged_from_the_fit_rows() -> None:
    origins = np.arange(0, 30 * 24, dtype=np.int64) * 3600
    mask = np.ones(len(origins), dtype=bool)
    fit, val = inner_fit_val_indices(
        origins, mask, purge_hours=30.0, val_hours=72.0
    )
    assert int(fit[-1]) < int(val[0])
    gap = int(origins[val[0]] - origins[fit[-1]])
    assert gap >= 30 * 3600


def test_hpo_keeps_loss_and_normalization_out_of_the_pruner() -> None:
    space = hpo_search_space()
    assert space["loss"] == "pinball_fixed"
    assert space["normalization"] == "zscore_fixed"
    assert 20 <= space["trials_per_family"] <= 30
    assert "context" in space["shared"]
    assert "learning_rate" in space["shared"]
    assert "weight_decay" in space["shared"]
    assert "batch_size" in space["shared"]
    assert "dropout" in space["shared"]
    assert "hidden" in space["lstm"]
    assert "patch_size" in space["patchtst"]
    assert "d_model" in space["patchtst"]


def test_typed_models_fit_a_short_path_on_cpu() -> None:
    generator = np.random.default_rng(0)
    features = generator.normal(0.0, 1.0, size=(24, 16, 8)).astype(np.float32)
    targets = generator.normal(120.0, 5.0, size=(24, 4)).astype(np.float32)
    flags = (1.0, 0.0, 1.0, 0.0)
    config = TrainConfig(
        seed=0,
        max_epochs=2,
        patience=2,
        batch_size=8,
        use_bf16=False,
    )
    specs = (
        {
            "family": "lstm",
            "encoder": "typed",
            "n_channels": 4,
            "context_length": 16,
            "horizon": 4,
            "hidden": 8,
            "n_layers": 1,
            "dropout": 0.0,
            "is_value": flags,
        },
        {
            "family": "patchtst",
            "encoder": "typed",
            "n_channels": 4,
            "context_length": 16,
            "horizon": 4,
            "d_model": 8,
            "n_heads": 4,
            "n_layers": 1,
            "patch_size": 4,
            "dropout": 0.0,
            "is_value": flags,
        },
    )
    from ml_research.phase17.typed_channels import ModelSpec

    for payload in specs:
        spec = ModelSpec(**payload)
        net = build_model(spec)
        net, info = fit_model(
            net,
            features,
            targets,
            np.arange(16),
            np.arange(16, 24),
            config,
            np.ones(4, dtype=np.float32),
            device=torch.device("cpu"),
            amp="fp32",
        )
        pred = predict_path(
            net,
            features,
            info,
            (0, 1, 2, 3),
            device=torch.device("cpu"),
        )
        assert pred.shape == (24, 48)
        assert np.isfinite(pred[:, :4]).all()
        assert np.isnan(pred[:, 4:]).all()
        assert info["epochs_ran"] >= 1
