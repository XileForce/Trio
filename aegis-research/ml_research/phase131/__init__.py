"""Phase 1.31 & 2AB: Frozen representation verification & handoff."""

from __future__ import annotations

from typing import Any

__all__ = [
    "LIGHTWEIGHT_LIMITS",
    "audit_integrated_masking_boundary",
    "audit_short_horizon_contracts",
    "verify_206_booster_bounds",
    "verify_exact_schema_equality",
    "run_phase131_verification",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from ml_research.phase131 import frozen_verification

        return getattr(frozen_verification, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
