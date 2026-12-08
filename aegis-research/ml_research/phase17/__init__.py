"""Phase 1.7 Wave 1 research contracts.

Protocol identity, content-addressed caches, causal sequence channels,
and complete LightGBM trajectories. Prior freeze epochs stay read-only.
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
