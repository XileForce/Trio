"""Section 19 disposition for mobile-candidate features.

The feature-intelligence gate rejected the screened families. Nothing
from those families is added to the portable contract. The existing
context-288 synthetic fixtures remain the cross-language baseline.
"""

from __future__ import annotations

from typing import Any

RETAINED_MOBILE_CANDIDATE_FEATURES: tuple[str, ...] = ()
REJECTED_PORT_FAMILIES: tuple[str, ...] = (
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "circadian",
    "wearable_sleep",
)
CONTEXT_288_BASELINE: dict[str, Any] = {
    "architecture": "lstm_typed_step_v1",
    "context_length": 288,
    "channels": 19,
    "masks": 19,
    "packed_width": 38,
    "horizon": 48,
    "parameters": 31177,
    "new_features_ported": False,
}


class PortabilityError(ValueError):
    """A rejected or unadopted feature was offered for porting."""


def disposition() -> dict[str, Any]:
    """The portable set is empty. Context 288 stays the baseline."""
    return {
        "retained_mobile_candidate_features": [],
        "n_features_ported": 0,
        "rejected_families": list(REJECTED_PORT_FAMILIES),
        "rejected_families_ported": False,
        "portability_baseline": "existing_context_288_fixtures",
        "new_feature_fixtures": False,
        "context_288": dict(CONTEXT_288_BASELINE),
    }


def refuse_ported_names(names: list[str] | tuple[str, ...]) -> None:
    """The retained list accepts no names, including rejected families."""
    if list(names):
        raise PortabilityError(
            "The retained mobile-candidate feature list is empty."
        )
