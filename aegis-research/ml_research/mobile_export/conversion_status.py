"""Status for optional ONNX and Core ML packages.

A missing converter is ``BLOCKED``. It is not a successful export and it
is not a passing parity check.
"""

from __future__ import annotations

import importlib.util
from typing import Any

CONVERSION_PACKAGES: tuple[str, ...] = (
    "coremltools",
    "onnx",
    "onnxruntime",
    "onnxmltools",
    "skl2onnx",
)

OUTCOMES: tuple[str, ...] = (
    "NATIVE_EXPORT_CANDIDATE",
    "NATIVE_VALIDATION_REQUIRED",
    "DESKTOP_RESEARCH_ONLY",
    "MOBILE_EXPORT_BLOCKED",
)


def missing_conversion_packages() -> list[str]:
    """Return conversion packages that cannot be imported."""
    missing: list[str] = []
    for name in CONVERSION_PACKAGES:
        if importlib.util.find_spec(name) is None:
            missing.append(name)
    return missing


def blocked_report(missing: list[str], *, kind: str) -> dict[str, Any]:
    """Build a failed report that must not be read as a pass.

    Args:
        missing: Distribution names that are not installed.
        kind: Which export pathway was not run.

    Returns:
        JSON-serializable ``BLOCKED`` report.
    """
    return {
        "status": "BLOCKED",
        "ok": False,
        "kind": kind,
        "missing_packages": list(missing),
        "iphone_compatibility_claimed": False,
        "reason": (
            "BLOCKED: optional mobile conversion packages are not "
            f"installed ({', '.join(missing)}). This is not a pass."
        ),
    }
