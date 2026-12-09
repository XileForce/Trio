"""Feature-enhanced LSTM and the lightweight hybrid head.

Architecture B is the typed one-layer LSTM with extra contemporaneous
channels. Architecture C keeps the 19-channel recurrent encoder
(packed width 38, context 288) and reads the origin feature vector
through a small projection. Neither graph replaces the 31,177-parameter
control, and neither is allowed to reach a million parameters.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml_research.phase17.typed_channels import (
    ModelSpec,
    TypedLSTM,
    TypedStepEncoder,
    parameter_count,
)
from ml_research.phase18.specs import (
    CONTROL_HIDDEN,
    CONTROL_LAYERS,
    CONTROL_PARAMETERS,
    contextual_lstm_spec,
)
from ml_research.phase19.sequence_channels import (
    CONTEXT_STEPS,
    sequence_names,
    sequence_roles,
)

MAX_NEW_PARAMETERS = 200_000
TABULAR_WIDTH = 32
HYBRID_SEQUENCE_CHANNELS = 19
HYBRID_PACKED_WIDTH = HYBRID_SEQUENCE_CHANNELS * 2
QUANTILES = (0.05, 0.5, 0.95)


def _flags(contract: str) -> tuple[float, ...]:
    roles = sequence_roles(contract)
    return tuple(1.0 if role.kind == "value" else 0.0 for role in roles)


def feature_enhanced_spec(contract: str) -> ModelSpec:
    """Architecture B. Hidden size and depth stay at the control."""
    names = sequence_names(contract)
    spec = ModelSpec(
        family="lstm",
        encoder="typed",
        n_channels=len(names),
        context_length=CONTEXT_STEPS,
        horizon=48,
        hidden=CONTROL_HIDDEN,
        n_layers=CONTROL_LAYERS,
        dropout=0.0,
        is_value=_flags(contract),
        tier="phase19_architecture_b",
    )
    count = parameter_count(spec)
    if spec.hidden != CONTROL_HIDDEN or spec.n_layers != CONTROL_LAYERS:
        raise ValueError("Architecture B keeps the control width and depth.")
    if count >= 1_000_000 or count > MAX_NEW_PARAMETERS:
        raise ValueError("Architecture B exceeds the modest parameter cap.")
    if count <= CONTROL_PARAMETERS:
        raise ValueError("Architecture B did not receive the new channels.")
    return spec


def build_feature_enhanced(contract: str) -> TypedLSTM:
    spec = feature_enhanced_spec(contract)
    model = TypedLSTM(
        n_channels=spec.n_channels,
        hidden=spec.hidden,
        n_layers=spec.n_layers,
        horizon=spec.horizon,
        dropout=spec.dropout,
        is_value=torch.tensor(spec.is_value, dtype=torch.float32),
    )
    model.context_length = CONTEXT_STEPS  # type: ignore[attr-defined]
    return model


def _quantile_head(raw: torch.Tensor, horizon: int) -> torch.Tensor:
    view = raw.reshape(-1, horizon, len(QUANTILES))
    median = view[:, :, 1:2]
    low = median - F.softplus(view[:, :, 0:1])
    high = median + F.softplus(view[:, :, 2:3])
    return torch.cat([low, median, high], dim=-1)


class HybridLSTM(nn.Module):
    """Architecture C. Sequence state and origin tabular state meet at the head.

    ``sequence`` is the packed 19-channel window, shape
    ``(batch, 288, 38)``. ``tabular`` is ``(batch, 2 * n_features)``:
    standardized origin values, then the explicit missingness mask.
    The tabular tensor has no time axis.
    """

    architecture_id = "lstm_hybrid_sequence_tabular_v1"
    context_length = CONTEXT_STEPS
    sequence_channels = HYBRID_SEQUENCE_CHANNELS
    packed_width = HYBRID_PACKED_WIDTH

    def __init__(self, n_tabular: int) -> None:
        super().__init__()
        if n_tabular < 1:
            raise ValueError("The tabular contract is empty.")
        self.n_tabular = int(n_tabular)
        self.horizon = 48
        self.hidden = CONTROL_HIDDEN
        flags = torch.ones(HYBRID_SEQUENCE_CHANNELS)
        self.encoder = TypedStepEncoder(HYBRID_SEQUENCE_CHANNELS, flags)
        self.lstm = nn.LSTM(
            input_size=HYBRID_SEQUENCE_CHANNELS,
            hidden_size=CONTROL_HIDDEN,
            num_layers=CONTROL_LAYERS,
            batch_first=True,
        )
        self.tabular = nn.Sequential(
            nn.Linear(self.n_tabular * 2, TABULAR_WIDTH),
            nn.ReLU(),
        )
        self.head = nn.Linear(
            CONTROL_HIDDEN + TABULAR_WIDTH, self.horizon * len(QUANTILES)
        )
        count = sum(param.numel() for param in self.parameters())
        if count >= 1_000_000 or count > MAX_NEW_PARAMETERS:
            raise ValueError("Architecture C exceeds the modest parameter cap.")
        if self.lstm.input_size != HYBRID_SEQUENCE_CHANNELS:
            raise ValueError("The hybrid encoder must read 19 channels.")

    def forward(
        self, sequence: torch.Tensor, tabular: torch.Tensor
    ) -> torch.Tensor:
        if sequence.ndim != 3 or sequence.shape[-1] != self.packed_width:
            raise ValueError(
                "Hybrid sequence input must be (batch, 288, 38)."
            )
        if tabular.ndim != 2 or tabular.shape[-1] != self.n_tabular * 2:
            raise ValueError(
                "Hybrid tabular input must be (batch, values + mask)."
            )
        if sequence.shape[1] != CONTEXT_STEPS:
            raise ValueError("Refusing a context other than 288.")
        values = sequence[:, :, : self.sequence_channels]
        observed = sequence[:, :, self.sequence_channels :]
        encoded = self.encoder(values, observed)
        _outputs, (hidden, _cell) = self.lstm(encoded)
        projected = self.tabular(tabular)
        fused = torch.cat([hidden[-1], projected], dim=-1)
        return _quantile_head(self.head(fused), self.horizon)


def hybrid_parameter_count(n_tabular: int) -> int:
    model = HybridLSTM(n_tabular)
    return int(sum(param.numel() for param in model.parameters()))


def control_parameter_count() -> int:
    """The published contextual LSTM. This wave does not rebuild it."""
    return parameter_count(contextual_lstm_spec(CONTEXT_STEPS))


def architecture_card(contract: str, n_tabular: int) -> dict[str, Any]:
    enhanced = feature_enhanced_spec(contract)
    return {
        "control_parameters": control_parameter_count(),
        "control_identity": CONTROL_PARAMETERS,
        "architecture_b_contract": contract,
        "architecture_b_channels": enhanced.n_channels,
        "architecture_b_parameters": parameter_count(enhanced),
        "architecture_c_sequence_channels": HYBRID_SEQUENCE_CHANNELS,
        "architecture_c_packed_width": HYBRID_PACKED_WIDTH,
        "architecture_c_context": CONTEXT_STEPS,
        "architecture_c_tabular": int(n_tabular),
        "architecture_c_parameters": hybrid_parameter_count(n_tabular),
        "parameter_cap": MAX_NEW_PARAMETERS,
    }
