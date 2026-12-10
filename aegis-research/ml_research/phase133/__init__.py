"""Phase 1.33 & 2AD: Owner-side offline numerical parity & audits."""

from __future__ import annotations

from typing import Any

__all__ = [
    "NIST_SHA256_VECTORS",
    "benchmark_sha256_wsl_vs_python",
    "evaluate_synthetic_identity_binding_cases",
    "run_phase133_parity_audit",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from ml_research.phase133 import offline_parity_audit

        return getattr(offline_parity_audit, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
