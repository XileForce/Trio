"""Bounded Chronos mobile-conversion recheck for the Phase 1.7 portfolio.

Chronos-2 Small and Chronos-3 Mini are not selected ensemble members.
This probe does not download checkpoints and does not treat a micro-op
conversion as an iPhone model.
"""

from __future__ import annotations

from typing import Any

from ml_research.mobile_export.conversion_status import (
    missing_conversion_packages,
)

NOT_SELECTED = (
    "patchtst_typed_channel_mha_v1",
    "lstm_cgm_only",
    "patchtst_cgm_only",
    "chronos2_small_lora",
    "chronos3_mini",
)
SELECTED = (
    "lightgbm_multi_horizon_ensemble",
    "lstm_typed_step_v1",
)


def recheck_chronos_mobile_conversion() -> dict[str, Any]:
    """Re-run the known micro-op probe and keep the portfolio blocked.

    Returns:
        A report whose Chronos outcome stays ``MOBILE_EXPORT_BLOCKED``
        unless a full checkpoint was actually converted. This function
        does not convert one.
    """
    from ml_research.mobile_export.chronos_conversion import (
        run_chronos_conversion_probe,
    )

    probe = run_chronos_conversion_probe()
    dynamic = probe.get("micro_ops", {}).get("dynamic_rank2_pad", {})
    dynamic_failed = dynamic.get("ok") is not True
    full = bool(probe.get("full_checkpoint_converted"))
    measured = probe.get("status") == "MEASURED"
    unchanged = (not full) and (not measured or dynamic_failed)
    return {
        "chronos2_small": "MOBILE_EXPORT_BLOCKED",
        "chronos3_mini": "MOBILE_EXPORT_BLOCKED",
        "outcome": "MOBILE_EXPORT_BLOCKED"
        if not full
        else probe.get("outcome"),
        "selected_ensemble_members": list(SELECTED),
        "not_exported": list(NOT_SELECTED),
        "full_checkpoint_converted": full,
        "weights_present": False,
        "blocker_unchanged": unchanged,
        "dynamic_rank2_pad_ok": dynamic.get("ok"),
        "probe_status": probe.get("status"),
        "missing_packages": missing_conversion_packages(),
        "why_blocked": probe.get("why_blocked"),
        "micro_ops": probe.get("micro_ops"),
        "iphone_compatibility_claimed": False,
        "note": (
            "Phase 1.5H still describes the full Chronos-3 Mini graph. "
            "This recheck does not reload that checkpoint and does not "
            "export Chronos-2 Small. A micro-op that converts does not "
            "clear either model."
        ),
    }
