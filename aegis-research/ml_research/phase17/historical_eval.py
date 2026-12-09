"""Matched historical cohorts and explicit sampling coverage.

Stride 6 is never described as exhaustive. A model that was not scored
on every eligible 5-minute origin is marked sampled, with the exact
counts. CGM-only is an input contract and must be non-empty. It is not
the Phase 1.6 complement of wearable and insulin rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.phase16.tier4_metrics import endpoint_table, skill_against

COHORTS = (
    "historical",
    "trio_era",
    "contextual_inputs",
    "cgm_only_inputs",
    "insulin_observed",
    "missing_context",
    "delayed_input",
)
INSULIN_REGIMES = (
    "TRIO_ERA",
    "LOOP_ERA",
    "MIXED_CONTROLLER_INSULIN",
)


def coverage_record(
    *,
    n_eligible_stride1: int,
    n_scored: int,
    stride_steps: int,
    protocol_id: str,
) -> dict[str, Any]:
    """Exact coverage. Exhaustive means every eligible stride-1 origin."""
    eligible = int(n_eligible_stride1)
    scored = int(n_scored)
    exhaustive = (
        stride_steps == 1 and eligible > 0 and scored == eligible
    )
    fraction = None if eligible <= 0 else round(scored / eligible, 6)
    return {
        "protocol_id": protocol_id,
        "sampling": "exhaustive_stride_1" if exhaustive else "sampled",
        "stride_steps": int(stride_steps),
        "n_eligible_stride1": eligible,
        "n_scored": scored,
        "coverage": fraction,
        "described_as_exhaustive": bool(exhaustive),
    }


def cohort_masks(
    regime: np.ndarray,
    *,
    contextual: np.ndarray,
    cgm_only_inputs: np.ndarray,
    missing_context: np.ndarray,
    delayed_input: np.ndarray,
) -> dict[str, np.ndarray]:
    """Required cohorts. CGM-only inputs are a model configuration."""
    labels = np.asarray(regime)
    n = labels.shape[0]
    if contextual.shape[0] != n or cgm_only_inputs.shape[0] != n:
        raise ValueError("Cohort masks must share the origin count.")
    insulin = np.isin(labels, INSULIN_REGIMES)
    return {
        "historical": np.ones(n, dtype=bool),
        "trio_era": labels == "TRIO_ERA",
        "contextual_inputs": np.asarray(contextual, dtype=bool),
        "cgm_only_inputs": np.asarray(cgm_only_inputs, dtype=bool),
        "insulin_observed": insulin,
        "missing_context": np.asarray(missing_context, dtype=bool),
        "delayed_input": np.asarray(delayed_input, dtype=bool),
    }


def assert_cgm_only_nonempty(masks: dict[str, np.ndarray]) -> None:
    n = int(np.sum(masks["cgm_only_inputs"]))
    if n <= 0:
        raise RuntimeError("CGM-only input cohort is empty.")


def common_matched_mask(row_masks: list[np.ndarray]) -> np.ndarray:
    """Rows every listed model actually scored."""
    if not row_masks:
        raise ValueError("Need at least one model mask.")
    matched = np.asarray(row_masks[0], dtype=bool).copy()
    for mask in row_masks[1:]:
        matched &= np.asarray(mask, dtype=bool)
    return matched


def score_cohorts(
    labels: np.ndarray,
    point: np.ndarray,
    baseline: np.ndarray,
    masks: dict[str, np.ndarray],
    *,
    model_eligibility: np.ndarray | None = None,
    n_boot: int = 200,
) -> dict[str, Any]:
    """Identical targets and paired block-bootstrap intervals per cohort."""
    eligible = (
        np.ones(labels.shape[0], dtype=bool)
        if model_eligibility is None
        else np.asarray(model_eligibility, dtype=bool)
    )
    out: dict[str, Any] = {}
    for name, mask in masks.items():
        use = np.asarray(mask, dtype=bool) & eligible
        out[name] = {
            "n_cohort": int(np.sum(mask)),
            "n_model_eligible": int(np.sum(use)),
            "endpoints": endpoint_table(labels, point, use),
            "skill_vs_baseline": skill_against(
                labels,
                point,
                baseline,
                use,
                n_boot=n_boot,
            ),
        }
    return out


def shift_delayed_context(
    values: np.ndarray,
    channel_names: tuple[str, ...],
    delay_steps: int = 6,
) -> np.ndarray:
    """Delay non-glucose channels. Recent steps become missing.

    Glucose and its observation flag stay put. A 6-step delay is 30
    minutes. The shifted values are older observations, not future ones.
    """
    if delay_steps < 1:
        raise ValueError("Delay must be at least one step.")
    out = np.array(values, dtype=np.float32, copy=True)
    protected = {"glucose", "glucose_observed"}
    for index, name in enumerate(channel_names):
        if name in protected:
            continue
        column = out[:, :, index]
        delayed = np.full(column.shape, np.nan, dtype=np.float32)
        delayed[:, delay_steps:] = column[:, :-delay_steps]
        out[:, :, index] = delayed
    return out


def mask_context_channels(
    values: np.ndarray,
    channel_names: tuple[str, ...],
) -> np.ndarray:
    """Drop wearable and circadian channels. Glucose history remains."""
    out = np.array(values, dtype=np.float32, copy=True)
    keep = {
        "glucose",
        "glucose_observed",
        "glucose_trend",
        "minutes_since_last_glucose",
    }
    for index, name in enumerate(channel_names):
        if name in keep:
            continue
        out[:, :, index] = np.nan
    return out
