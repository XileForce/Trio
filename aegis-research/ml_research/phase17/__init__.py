"""Phase 1.7 research contracts.

Wave 1: protocol identity, content-addressed caches, causal sequences,
and complete LightGBM trajectories. Wave 2A: Chronos-2 personalization
screens. Wave 2B: typed multivariate LSTM and PatchTST training.
Prior freeze epochs stay read-only.
"""

from ml_research.phase17.protocol import (
    GENUINE_FUTURE_OBSERVATIONS,
    PHASE15_EXHAUSTIVE_HISTORICAL,
    PHASE16_STRIDE6_HISTORICAL,
    PREVIOUSLY_INSPECTED_DEVELOPMENT,
    LabeledAbsoluteError,
    ProtocolMismatch,
)

__all__ = [
    "GENUINE_FUTURE_OBSERVATIONS",
    "PHASE15_EXHAUSTIVE_HISTORICAL",
    "PHASE16_STRIDE6_HISTORICAL",
    "PREVIOUSLY_INSPECTED_DEVELOPMENT",
    "LabeledAbsoluteError",
    "ProtocolMismatch",
]
