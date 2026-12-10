"""Phase 1.29 & 2Z: Frozen model compatibility & sanitized native kit."""

from __future__ import annotations

from typing import Any

__all__ = [
    "KIT_SCHEMA_VERSION",
    "PUBLIC_FEATURE_72_METADATA",
    "build_compatibility_matrix",
    "build_sanitized_reference_kit",
    "inspect_retained_boosters",
    "run_wave5_audits",
    "validate_sanitized_kit",
]


def __getattr__(name: str) -> Any:
    if name in (
        "PUBLIC_FEATURE_72_METADATA",
        "build_compatibility_matrix",
        "inspect_retained_boosters",
        "run_wave5_audits",
    ):
        from ml_research.phase129 import structural_audit

        return getattr(structural_audit, name)
    if name in (
        "KIT_SCHEMA_VERSION",
        "build_sanitized_reference_kit",
        "validate_sanitized_kit",
    ):
        from ml_research.phase129 import reference_kit_builder

        return getattr(reference_kit_builder, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
