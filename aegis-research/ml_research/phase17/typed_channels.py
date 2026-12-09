"""Typed multivariate LSTM and PatchTST heads.

PatchTST channel-independent mode shares one patch projection and then
averages the covariate channels. Those channels are interchangeable.
``TypedChannelPatchTST`` gives every channel its own patch projection and
a type embedding, then mixes channels with the same explicit matmul
attention used by the Phase 1.6 export graph. ``nn.MultiheadAttention``
and ``nn.TransformerEncoder`` are not used. Patch count, head count, and
channel count are Python ints.

A missing value uses that channel's learned missing embedding. It is not
passed through the value projection as a numeric zero. An observed zero
still is. Indicator channels (observation masks and withheld flags) keep
a real zero, because that zero is the flag.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml_research.phase16.sequence_challengers import (
    CompactLSTM,
    ExplicitPatchTST,
    _ExplicitAttentionBlock,
)
from ml_research.phase17.sequence_contract import (
    assert_no_reconstructed_native,
    channel_names_for,
)

QUANTILE_LEVELS: tuple[float, ...] = (0.05, 0.5, 0.95)

# Partner channel is the observation flag. None means "finite on this
# channel itself". Insulin and meals stay in this map so an ineligible
# NaN cannot be read as a delivered zero.
VALUE_OBSERVATION: dict[str, str | None] = {
    "glucose": "glucose_observed",
    "glucose_trend": None,
    "minutes_since_last_glucose": None,
    "hr": "hr_observed",
    "active_energy": "active_energy_observed",
    "steps": "steps_observed",
    "sleep": "sleep_observed",
    "workout_elapsed_min": "workout_observed",
    "tod_sin": None,
    "tod_cos": None,
    "dow_sin": None,
    "dow_cos": None,
    "insulin_units": "insulin_observed",
    "meal_carbs": "meal_observed",
}


@dataclass(frozen=True)
class ChannelRole:
    """One input column and how a missing step is recognized."""

    name: str
    kind: str
    observation: str | None


def roles_for(names: tuple[str, ...]) -> tuple[ChannelRole, ...]:
    """Classify every contract channel. Unknown names are indicators."""
    assert_no_reconstructed_native(names)
    roles: list[ChannelRole] = []
    for name in names:
        if name in VALUE_OBSERVATION:
            roles.append(
                ChannelRole(name, "value", VALUE_OBSERVATION[name])
            )
        else:
            roles.append(ChannelRole(name, "indicator", None))
    return tuple(roles)


def value_flags(roles: tuple[ChannelRole, ...]) -> tuple[float, ...]:
    """1 for channels that use the missing embedding."""
    return tuple(1.0 if role.kind == "value" else 0.0 for role in roles)


def roles_for_contract(contract: str) -> tuple[ChannelRole, ...]:
    return roles_for(channel_names_for(contract))


def _quantile_view(raw: torch.Tensor, horizon: int) -> torch.Tensor:
    raw = raw.reshape(-1, horizon, 3)
    median = raw[:, :, 1:2]
    low = median - F.softplus(raw[:, :, 0:1])
    high = median + F.softplus(raw[:, :, 2:3])
    return torch.cat([low, median, high], dim=-1)


class TypedStepEncoder(nn.Module):
    """Per-step affine. Unobserved values become a learned embedding.

    The numeric placeholder in an unobserved slot is not read. Indicator
    channels always pass through the affine, so a mask of 0 stays a mask.
    """

    def __init__(self, n_channels: int, is_value: torch.Tensor) -> None:
        super().__init__()
        if int(is_value.numel()) != int(n_channels):
            raise ValueError("is_value length must match the channel count.")
        self.n_channels = int(n_channels)
        self.scale = nn.Parameter(torch.ones(n_channels))
        self.shift = nn.Parameter(torch.zeros(n_channels))
        self.missing = nn.Parameter(torch.zeros(n_channels))
        self.register_buffer("is_value", is_value.to(dtype=torch.float32))

    def forward(
        self, values: torch.Tensor, observed: torch.Tensor
    ) -> torch.Tensor:
        projected = values * self.scale + self.shift
        use_missing = (self.is_value.view(1, 1, -1) > 0.5) & (
            observed < 0.5
        )
        missing = self.missing.view(1, 1, -1)
        return torch.where(use_missing, missing, projected)


class TypedLSTM(nn.Module):
    """Typed step encoder in front of the compact LSTM head.

    ``features`` is ``(batch, context, 2 * channels)``: standardized
    values, then the observation mask in the same channel order. The
    recurrent state is the last timestep. The index is ``context - 1``,
    not a hardcoded export index.
    """

    architecture_id = "lstm_typed_step_v1"
    input_layout = "packed_values_observed"

    def __init__(
        self,
        n_channels: int,
        hidden: int,
        n_layers: int,
        horizon: int,
        dropout: float,
        is_value: torch.Tensor,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.hidden = int(hidden)
        self.n_layers = int(n_layers)
        self.horizon = int(horizon)
        self.encoder = TypedStepEncoder(n_channels, is_value)
        self.backbone = CompactLSTM(
            n_channels=n_channels,
            hidden=hidden,
            n_layers=n_layers,
            horizon=horizon,
            dropout=dropout,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        values = features[:, :, : self.n_channels]
        observed = features[:, :, self.n_channels :]
        return self.backbone(self.encoder(values, observed))


class TypedChannelPatchTST(nn.Module):
    """PatchTST with a distinct projection and type id per channel.

    Temporal blocks run on each channel. Channel fusion is one explicit
    matmul block whose sequence length is the Python channel count. The
    glucose channel (index 0) is the fused token. Covariates are not
    averaged.
    """

    architecture_id = "patchtst_typed_channel_mha_v1"
    input_layout = "packed_values_observed"

    def __init__(
        self,
        n_channels: int,
        context_length: int,
        patch_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        horizon: int,
        dropout: float,
        is_value: torch.Tensor,
    ) -> None:
        super().__init__()
        if context_length % patch_size != 0:
            raise ValueError(
                "Context length must be a multiple of patch size."
            )
        if d_model % n_heads != 0:
            raise ValueError("d_model must divide evenly across heads.")
        if n_layers < 1:
            raise ValueError("PatchTST depth must be at least 1.")
        if int(is_value.numel()) != int(n_channels):
            raise ValueError("is_value length must match the channel count.")
        self.n_channels = int(n_channels)
        self.context_length = int(context_length)
        self.patch_size = int(patch_size)
        self.n_patches = int(context_length // patch_size)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.horizon = int(horizon)
        self.patch_weight = nn.Parameter(
            torch.empty(n_channels, d_model, patch_size)
        )
        self.patch_bias = nn.Parameter(torch.zeros(n_channels, d_model))
        self.missing_embed = nn.Parameter(torch.zeros(n_channels, d_model))
        self.type_embed = nn.Parameter(torch.empty(n_channels, d_model))
        self.register_buffer("is_value", is_value.to(dtype=torch.float32))
        self.temporal = nn.ModuleList(
            [
                _ExplicitAttentionBlock(
                    d_model, n_heads, self.n_patches, dropout
                )
                for _ in range(n_layers)
            ]
        )
        self.channel_block = _ExplicitAttentionBlock(
            d_model, n_heads, self.n_channels, dropout
        )
        self.head = nn.Linear(self.n_patches * d_model, horizon * 3)
        nn.init.xavier_uniform_(self.patch_weight)
        nn.init.normal_(self.type_embed, std=0.02)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        values = features[:, :, : self.n_channels]
        observed = features[:, :, self.n_channels :]
        values = values.permute(0, 2, 1).reshape(
            -1, self.n_channels, self.n_patches, self.patch_size
        )
        observed = observed.permute(0, 2, 1).reshape(
            -1, self.n_channels, self.n_patches, self.patch_size
        )
        contrib = torch.einsum(
            "bcpt,cdt->bcpd", values * observed, self.patch_weight
        )
        contrib = contrib + self.patch_bias.view(1, -1, 1, self.d_model)
        covered = observed.sum(dim=-1) > 0
        use_missing = (self.is_value.view(1, -1, 1) > 0.5) & (~covered)
        tokens = torch.where(
            use_missing.unsqueeze(-1),
            self.missing_embed.view(1, -1, 1, self.d_model),
            contrib,
        )
        tokens = tokens + self.type_embed.view(1, -1, 1, self.d_model)
        mixed = tokens.reshape(-1, self.n_patches, self.d_model)
        for block in self.temporal:
            mixed = block(mixed)
        mixed = mixed.reshape(
            -1, self.n_channels, self.n_patches, self.d_model
        )
        channel_tokens = mixed.permute(0, 2, 1, 3).reshape(
            -1, self.n_channels, self.d_model
        )
        fused = self.channel_block(channel_tokens)
        glucose = fused[:, 0, :].reshape(-1, self.n_patches, self.d_model)
        flat = glucose.reshape(-1, self.n_patches * self.d_model)
        return _quantile_view(self.head(flat), self.horizon)


@dataclass(frozen=True)
class ModelSpec:
    """One trainable graph. ``horizon`` is the head width, not always 48."""

    family: str
    encoder: str
    n_channels: int
    context_length: int
    horizon: int
    hidden: int = 64
    n_layers: int = 1
    dropout: float = 0.0
    d_model: int = 32
    n_heads: int = 4
    patch_size: int = 16
    channel_independent: bool = False
    is_value: tuple[float, ...] = ()
    tier: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "encoder": self.encoder,
            "n_channels": self.n_channels,
            "context_length": self.context_length,
            "horizon": self.horizon,
            "hidden": self.hidden,
            "n_layers": self.n_layers,
            "dropout": self.dropout,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "patch_size": self.patch_size,
            "channel_independent": self.channel_independent,
            "is_value": list(self.is_value),
            "tier": self.tier,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ModelSpec:
        data = dict(payload)
        data["is_value"] = tuple(float(v) for v in data.get("is_value", ()))
        return cls(**data)


def _flags_tensor(spec: ModelSpec) -> torch.Tensor:
    if len(spec.is_value) != spec.n_channels:
        raise ValueError("ModelSpec.is_value must cover every channel.")
    return torch.tensor(spec.is_value, dtype=torch.float32)


def build_model(spec: ModelSpec) -> nn.Module:
    """Build the graph in ``spec``. Weights are freshly initialized."""
    if spec.family == "lstm" and spec.encoder == "plain":
        return CompactLSTM(
            n_channels=spec.n_channels,
            hidden=spec.hidden,
            n_layers=spec.n_layers,
            horizon=spec.horizon,
            dropout=spec.dropout,
        )
    if spec.family == "lstm" and spec.encoder == "typed":
        return TypedLSTM(
            n_channels=spec.n_channels,
            hidden=spec.hidden,
            n_layers=spec.n_layers,
            horizon=spec.horizon,
            dropout=spec.dropout,
            is_value=_flags_tensor(spec),
        )
    if spec.family == "patchtst" and spec.encoder == "explicit_concat":
        return ExplicitPatchTST(
            n_channels=spec.n_channels,
            context_length=spec.context_length,
            patch_size=spec.patch_size,
            d_model=spec.d_model,
            n_heads=spec.n_heads,
            n_layers=spec.n_layers,
            horizon=spec.horizon,
            channel_independent=spec.channel_independent,
            dropout=spec.dropout,
        )
    if spec.family == "patchtst" and spec.encoder == "typed":
        return TypedChannelPatchTST(
            n_channels=spec.n_channels,
            context_length=spec.context_length,
            patch_size=spec.patch_size,
            d_model=spec.d_model,
            n_heads=spec.n_heads,
            n_layers=spec.n_layers,
            horizon=spec.horizon,
            dropout=spec.dropout,
            is_value=_flags_tensor(spec),
        )
    raise ValueError(
        f"Unknown model {spec.family} / {spec.encoder}."
    )


def parameter_count(spec: ModelSpec) -> int:
    model = build_model(spec)
    return int(sum(param.numel() for param in model.parameters()))


def plain_lstm_control(horizon: int = 48) -> ModelSpec:
    """Published compact LSTM: 2 channels, hidden 64, 2 layers."""
    return ModelSpec(
        family="lstm",
        encoder="plain",
        n_channels=2,
        context_length=96,
        horizon=horizon,
        hidden=64,
        n_layers=2,
        dropout=0.0,
        tier="export_60k",
    )


def plain_patch_control(horizon: int = 48) -> ModelSpec:
    """Existing explicit-matmul PatchTST at the Phase 1.6 width."""
    return ModelSpec(
        family="patchtst",
        encoder="explicit_concat",
        n_channels=2,
        context_length=288,
        horizon=horizon,
        d_model=32,
        n_heads=4,
        n_layers=2,
        patch_size=16,
        dropout=0.0,
        channel_independent=False,
        tier="export_102k",
    )


def _typed(
    family: str,
    n_channels: int,
    flags: tuple[float, ...],
    tier: str,
    *,
    hidden: int = 64,
    n_layers: int = 2,
    d_model: int = 32,
    patch_size: int = 16,
    context_length: int = 288,
    horizon: int = 48,
    dropout: float = 0.1,
) -> ModelSpec:
    return ModelSpec(
        family=family,
        encoder="typed",
        n_channels=n_channels,
        context_length=context_length,
        horizon=horizon,
        hidden=hidden,
        n_layers=n_layers,
        dropout=dropout,
        d_model=d_model,
        n_heads=4,
        patch_size=patch_size,
        is_value=flags,
        tier=tier,
    )


def capacity_specs(
    family: str,
    n_channels: int,
    flags: tuple[float, ...],
    *,
    horizon: int = 48,
    include_large: bool = False,
) -> list[ModelSpec]:
    """Lightweight control plus the screened widths.

    The 2M-5M tier is included only when the caller opens the gate.
    """
    if family == "lstm":
        specs = [
            _typed(
                "lstm",
                n_channels,
                flags,
                "k60",
                hidden=64,
                n_layers=2,
                horizon=horizon,
            ),
            _typed(
                "lstm",
                n_channels,
                flags,
                "k100",
                hidden=128,
                n_layers=1,
                horizon=horizon,
            ),
            _typed(
                "lstm",
                n_channels,
                flags,
                "k500",
                hidden=192,
                n_layers=2,
                horizon=horizon,
            ),
            _typed(
                "lstm",
                n_channels,
                flags,
                "m1",
                hidden=288,
                n_layers=2,
                horizon=horizon,
            ),
        ]
        if include_large:
            specs.append(
                _typed(
                    "lstm",
                    n_channels,
                    flags,
                    "m4",
                    hidden=576,
                    n_layers=2,
                    horizon=horizon,
                )
            )
        return specs
    if family == "patchtst":
        specs = [
            _typed(
                "patchtst",
                n_channels,
                flags,
                "k130",
                d_model=32,
                n_layers=2,
                horizon=horizon,
            ),
            _typed(
                "patchtst",
                n_channels,
                flags,
                "k340",
                d_model=64,
                n_layers=2,
                horizon=horizon,
            ),
            _typed(
                "patchtst",
                n_channels,
                flags,
                "m1",
                d_model=128,
                n_layers=3,
                horizon=horizon,
            ),
        ]
        if include_large:
            specs.append(
                _typed(
                    "patchtst",
                    n_channels,
                    flags,
                    "m3",
                    d_model=192,
                    n_layers=4,
                    horizon=horizon,
                )
            )
        return specs
    raise ValueError(f"Unknown family {family}.")


def architecture_contract(
    spec: ModelSpec,
    roles: tuple[ChannelRole, ...],
    emitted_indices: tuple[int, ...],
) -> dict[str, Any]:
    """Export contract. Scale statistics are added by the trainer sidecar."""
    layout = (
        "packed_values_observed"
        if spec.encoder == "typed"
        else "historical_glucose_and_mask"
    )
    width = spec.n_channels * (2 if spec.encoder == "typed" else 1)
    names = tuple(role.name for role in roles)
    if spec.encoder == "typed" and names and len(names) != spec.n_channels:
        raise ValueError("Channel roles do not match the model width.")
    patch = spec.patch_size if spec.family == "patchtst" else None
    n_patches = None
    if patch is not None:
        n_patches = spec.context_length // spec.patch_size
    return {
        "architecture_id": _architecture_id(spec),
        "family": spec.family,
        "encoder": spec.encoder,
        "tier": spec.tier,
        "input_layout": layout,
        "context_length": spec.context_length,
        "n_channels": spec.n_channels,
        "feature_width": width,
        "channel_names": list(names) if spec.encoder == "typed" else [
            "glucose",
            "glucose_observed",
        ],
        "channel_kinds": [role.kind for role in roles]
        if spec.encoder == "typed"
        else ["value", "indicator"],
        "observation_partners": [role.observation for role in roles]
        if spec.encoder == "typed"
        else ["glucose_observed", None],
        "is_value": (
            list(spec.is_value) if spec.encoder == "typed" else [1.0, 0.0]
        ),
        "horizon_steps_full": 48,
        "emitted_step_indices": list(emitted_indices),
        "emitted_minutes": [5 * (index + 1) for index in emitted_indices],
        "quantile_levels": list(QUANTILE_LEVELS),
        "quantile_order": "softplus_gap_around_median",
        "missing_value_policy": (
            "learned_missing_embedding"
            if spec.encoder == "typed"
            else "explicit_mask_with_zero_placeholder"
        ),
        "attention": (
            "explicit_matmul"
            if spec.family == "patchtst"
            else "lstm_final_state"
        ),
        "forbidden_modules": ["MultiheadAttention", "TransformerEncoder"],
        "hidden": spec.hidden,
        "n_layers": spec.n_layers,
        "dropout": spec.dropout,
        "d_model": spec.d_model if spec.family == "patchtst" else None,
        "n_heads": spec.n_heads if spec.family == "patchtst" else None,
        "d_head": (
            spec.d_model // spec.n_heads if spec.family == "patchtst" else None
        ),
        "patch_size": patch,
        "n_patches": n_patches,
        "channel_independent": spec.channel_independent,
        "channel_fusion": (
            "explicit_attention_then_glucose_token"
            if spec.encoder == "typed" and spec.family == "patchtst"
            else "none"
        ),
        "lstm_last_index": spec.context_length - 1,
        "tensor_shapes": {
            "features": ["batch", spec.context_length, width],
            "forecast": ["batch", spec.horizon, 3],
        },
        "forecast_dim_order": "batch, horizon, quantile",
        "standardization_keys": [
            "channel_center",
            "channel_scale",
            "target_center",
            "target_scale",
            "target_mode",
        ],
    }


def _architecture_id(spec: ModelSpec) -> str:
    if spec.encoder == "typed" and spec.family == "lstm":
        return TypedLSTM.architecture_id
    if spec.encoder == "typed" and spec.family == "patchtst":
        return TypedChannelPatchTST.architecture_id
    if spec.encoder == "plain":
        return "lstm_compact_v1"
    return "patchtst_explicit_mha_v1"
