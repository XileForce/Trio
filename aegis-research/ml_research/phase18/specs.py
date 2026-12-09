"""Retained graphs. Width and depth stay at the published controls.

The contextual LSTM is ``lstm_typed_step_v1``: hidden 64, one layer,
31,177 parameters. Context length does not add LSTM parameters, so the
same graph reads the materialized 288-step windows. The short-delta
head emits three steps and is smaller. The PatchTST challenger is the
published 323,024-parameter model at context 96. Nothing here opens the
2M–5M tier.
"""

from __future__ import annotations

from ml_research.phase17.sequence_contract import (
    CGM_CHANNELS,
    CONTEXTUAL_CHANNELS,
)
from ml_research.phase17.typed_channels import (
    ModelSpec,
    parameter_count,
    roles_for,
    value_flags,
)

CONTROL_HIDDEN = 64
CONTROL_LAYERS = 1
CONTROL_PARAMETERS = 31177
PATCH_PARAMETERS = 323024
PATCH_CONTEXT = 96
PATCH_WIDTH = 64
PATCH_LAYERS = 3
PATCH_HEADS = 4
PATCH_SIZE = 8
SHORT_INDICES: tuple[int, ...] = (2, 5, 11)


def _flags(names: tuple[str, ...]) -> tuple[float, ...]:
    return value_flags(roles_for(names))


def lstm_control_spec(
    *,
    context_length: int,
    n_channels: int,
    horizon: int = 48,
    names: tuple[str, ...] | None = None,
) -> ModelSpec:
    """One-layer typed LSTM. Hidden size stays 64."""
    if names is None:
        names = (
            CONTEXTUAL_CHANNELS if n_channels == 19 else CGM_CHANNELS
        )
    if len(names) != n_channels:
        raise ValueError("Channel count does not match the names.")
    if horizon > 48 or horizon < 1:
        raise ValueError("Head width must be between 1 and 48.")
    if context_length < 1:
        raise ValueError("Context length must be positive.")
    spec = ModelSpec(
        family="lstm",
        encoder="typed",
        n_channels=n_channels,
        context_length=int(context_length),
        horizon=int(horizon),
        hidden=CONTROL_HIDDEN,
        n_layers=CONTROL_LAYERS,
        dropout=0.0,
        is_value=_flags(names),
        tier="phase18_control",
    )
    assert_retained(spec)
    return spec


def contextual_lstm_spec(context_length: int = 288) -> ModelSpec:
    return lstm_control_spec(
        context_length=context_length,
        n_channels=19,
        names=CONTEXTUAL_CHANNELS,
    )


def cgm_lstm_spec(context_length: int = 288) -> ModelSpec:
    return lstm_control_spec(
        context_length=context_length,
        n_channels=4,
        names=CGM_CHANNELS,
    )


def short_delta_spec(context_length: int = 288) -> ModelSpec:
    """Same recurrent core. The head is the 15/30/60-minute delta."""
    return lstm_control_spec(
        context_length=context_length,
        n_channels=19,
        horizon=len(SHORT_INDICES),
        names=CONTEXTUAL_CHANNELS,
    )


def patchtst_challenger_spec() -> ModelSpec:
    """Published contextual PatchTST. Context 96 is not a sliced window."""
    spec = ModelSpec(
        family="patchtst",
        encoder="typed",
        n_channels=19,
        context_length=PATCH_CONTEXT,
        horizon=48,
        hidden=CONTROL_HIDDEN,
        n_layers=PATCH_LAYERS,
        dropout=0.2,
        d_model=PATCH_WIDTH,
        n_heads=PATCH_HEADS,
        patch_size=PATCH_SIZE,
        is_value=_flags(CONTEXTUAL_CHANNELS),
        tier="phase18_challenger",
    )
    assert_retained(spec)
    return spec


def assert_retained(spec: ModelSpec) -> None:
    """Reject a wider or deeper graph than the published control."""
    count = parameter_count(spec)
    if spec.family == "lstm":
        if spec.hidden != CONTROL_HIDDEN or spec.n_layers != CONTROL_LAYERS:
            raise ValueError(
                "Refusing to widen or deepen the LSTM control."
            )
        if count > CONTROL_PARAMETERS:
            raise ValueError(
                "LSTM parameter count exceeds the 31,177 control."
            )
        return
    if spec.family == "patchtst":
        if spec.d_model != PATCH_WIDTH or spec.n_layers != PATCH_LAYERS:
            raise ValueError(
                "Refusing to change the published PatchTST challenger."
            )
        published = (
            spec.context_length == PATCH_CONTEXT
            and spec.patch_size == PATCH_SIZE
        )
        if not published:
            raise ValueError(
                "PatchTST context and patch size stay at the published pair."
            )
        if count != PATCH_PARAMETERS:
            raise ValueError(
                "PatchTST parameter count is not the published 323,024."
            )
        return
    raise ValueError(f"Unknown family {spec.family}.")


def spec_for(architecture: str, context_length: int) -> ModelSpec:
    if architecture == "lstm_contextual":
        return contextual_lstm_spec(context_length)
    if architecture == "lstm_cgm":
        return cgm_lstm_spec(context_length)
    if architecture == "lstm_short_delta":
        return short_delta_spec(context_length)
    if architecture == "patchtst_contextual":
        if context_length != PATCH_CONTEXT:
            raise ValueError("PatchTST challenger uses context 96.")
        return patchtst_challenger_spec()
    raise ValueError(f"Unknown architecture {architecture}.")
