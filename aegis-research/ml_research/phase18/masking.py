"""Offline missingness masks. Observation flags change. Values do not.

A missing wearable step is an observation flag of 0. The value slot is
left as it was, including an observed zero. Insulin and carbohydrate
columns are never filled with zero by these transforms. Context dropout
is a training augmentation, not a live model switch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

CGM_KEEP: tuple[str, ...] = (
    "glucose",
    "glucose_observed",
    "glucose_trend",
    "minutes_since_last_glucose",
)
WEARABLE_GROUPS: dict[str, tuple[str, ...]] = {
    "heart_rate": ("hr", "hr_observed"),
    "active_energy": ("active_energy", "active_energy_observed"),
    "steps": ("steps", "steps_observed"),
    "sleep": ("sleep", "sleep_observed"),
    "workout": ("workout_elapsed_min", "workout_observed"),
}
CIRCADIAN: tuple[str, ...] = (
    "tod_sin",
    "tod_cos",
    "dow_sin",
    "dow_cos",
    "circadian_observed",
)
TREATMENT_VALUES: tuple[str, ...] = (
    "insulin_units",
    "meal_carbs",
    "carbs_g_1h",
    "carbs_g_3h",
    "carbs_g_6h",
    "fat_g_3h",
    "protein_g_3h",
    "cob_g",
    "carb_activity_g_min",
    "basal_u_30m",
    "basal_u_2h",
    "basal_u_6h",
    "bolus_u_30m",
    "bolus_u_2h",
    "bolus_u_6h",
    "iob_u",
    "insulin_activity_u_min",
)
MEAL_GRAMS: tuple[str, ...] = (
    "carbs_g_1h",
    "carbs_g_3h",
    "carbs_g_6h",
    "fat_g_3h",
    "protein_g_3h",
    "cob_g",
    "carb_activity_g_min",
)
INSULIN_COLUMNS: tuple[str, ...] = (
    "basal_u_30m",
    "basal_u_2h",
    "basal_u_6h",
    "bolus_u_30m",
    "bolus_u_2h",
    "bolus_u_6h",
    "mins_since_last_bolus",
    "iob_u",
    "insulin_activity_u_min",
    "est_bgi_5m",
    "est_bgi_15m",
    "est_bgi_30m",
    "est_bgi_60m",
    "est_pkpd_delta_15m",
    "est_pkpd_delta_30m",
    "est_pkpd_delta_60m",
)
SCENARIOS: tuple[str, ...] = (
    "full",
    "cgm_only_input",
    "missing_heart_rate",
    "missing_active_energy",
    "missing_steps",
    "missing_sleep",
    "missing_workout",
    "missing_all_wearables",
    "delayed_wearables_30min",
    "delayed_wearables_2h",
    "intermittent_50",
    "extended_gap_6h",
    "extended_gap_12h",
    "mixed_rows",
    "mixed_time",
)


def _index(names: Sequence[str]) -> dict[str, int]:
    return {name: pos for pos, name in enumerate(names)}


def _wearable_names() -> tuple[str, ...]:
    names: list[str] = []
    for group in WEARABLE_GROUPS.values():
        names.extend(group)
    return tuple(names)


def hide_names(
    packed: np.ndarray,
    names: Sequence[str],
    channels: Sequence[str],
    *,
    steps: slice | None = None,
    rows: np.ndarray | None = None,
) -> np.ndarray:
    """Clear observation flags for ``channels``. Value slots stay put.

    Indicator channels (``*_observed``) are set to 0 because that 0 is
    the flag. Value channels only lose the mask half of the packed
    tensor. An observed numeric zero is not rewritten.
    """
    out = np.array(packed, dtype=np.float32, copy=True)
    if out.ndim != 3 or out.shape[-1] != 2 * len(names):
        raise ValueError("Packed tensor must be values followed by masks.")
    width = len(names)
    lookup = _index(names)
    step_slice = slice(None) if steps is None else steps
    row_slice: slice | np.ndarray = slice(None) if rows is None else rows
    for name in channels:
        if name not in lookup:
            continue
        column = lookup[name]
        if name in TREATMENT_VALUES or name in {
            "insulin_units",
            "meal_carbs",
        }:
            raise ValueError(
                f"Refusing to hide {name} by writing a mask over a dose."
            )
        if name.endswith("_observed") or name == "circadian_observed":
            out[row_slice, step_slice, column] = 0.0
        out[row_slice, step_slice, width + column] = 0.0
    return out


def apply_scenario(
    packed: np.ndarray,
    names: Sequence[str],
    scenario: str,
    *,
    seed: int = 18,
) -> np.ndarray:
    """One prespecified offline missingness pattern. ``full`` copies."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown missingness scenario: {scenario}")
    if scenario == "full":
        return np.array(packed, dtype=np.float32, copy=True)
    wearable = _wearable_names()
    if scenario == "cgm_only_input":
        extra = [
            name
            for name in names
            if name not in CGM_KEEP
        ]
        return hide_names(packed, names, extra)
    group_key = {
        "missing_heart_rate": "heart_rate",
        "missing_active_energy": "active_energy",
        "missing_steps": "steps",
        "missing_sleep": "sleep",
        "missing_workout": "workout",
    }.get(scenario)
    if group_key is not None:
        return hide_names(packed, names, WEARABLE_GROUPS[group_key])
    if scenario == "missing_all_wearables":
        return hide_names(packed, names, wearable)
    if scenario == "delayed_wearables_30min":
        return hide_names(packed, names, wearable, steps=slice(-6, None))
    if scenario == "delayed_wearables_2h":
        return hide_names(packed, names, wearable, steps=slice(-24, None))
    if scenario == "extended_gap_6h":
        return hide_names(packed, names, wearable, steps=slice(-72, None))
    if scenario == "extended_gap_12h":
        return hide_names(packed, names, wearable, steps=slice(-144, None))
    if scenario == "mixed_time":
        midpoint = packed.shape[1] // 2
        return hide_names(
            packed, names, wearable, steps=slice(midpoint, None)
        )
    if scenario == "mixed_rows":
        rows = np.arange(0, packed.shape[0], 2, dtype=np.int64)
        return hide_names(packed, names, wearable, rows=rows)
    if scenario == "intermittent_50":
        return _intermittent(packed, names, wearable, seed)
    raise ValueError(f"Unhandled scenario: {scenario}")


def _intermittent(
    packed: np.ndarray,
    names: Sequence[str],
    channels: Sequence[str],
    seed: int,
) -> np.ndarray:
    out = np.array(packed, dtype=np.float32, copy=True)
    width = len(names)
    lookup = _index(names)
    rng = np.random.default_rng(seed)
    keep = rng.random(out.shape[:2]) >= 0.5
    for name in channels:
        if name not in lookup:
            continue
        column = lookup[name]
        if name.endswith("_observed"):
            out[:, :, column] = np.where(keep, out[:, :, column], 0.0)
        out[:, :, width + column] = np.where(
            keep, out[:, :, width + column], 0.0
        )
    return out


def context_dropout(
    packed: np.ndarray,
    names: Sequence[str],
    rng: np.random.Generator,
    *,
    p_window: float = 0.5,
    p_group: float = 0.3,
) -> np.ndarray:
    """Drop wearable groups on training rows. Validation must not call this."""
    out = np.array(packed, dtype=np.float32, copy=True)
    n_rows = out.shape[0]
    drop_all = rng.random(n_rows) < p_window
    if np.any(drop_all):
        dropped = hide_names(
            out, names, _wearable_names(), rows=np.flatnonzero(drop_all)
        )
        out = dropped
    for group in WEARABLE_GROUPS.values():
        drop_group = (~drop_all) & (rng.random(n_rows) < p_group)
        if np.any(drop_group):
            out = hide_names(
                out, names, group, rows=np.flatnonzero(drop_group)
            )
    return out


def mask_unobserved_treatments(
    matrix: np.ndarray, names: Sequence[str]
) -> np.ndarray:
    """Turn logged-absence sentinels into NaN. Observed zeros stay zero.

    Meal grams that were initialized to 0 because nothing was logged
    become missing. A complete insulin stream may still contain a real
    zero delivery. An incomplete stream is not stored as zero delivery.
    """
    out = np.array(matrix, dtype=np.float64, copy=True)
    lookup = _index(names)
    if "mins_since_last_carb" in lookup:
        sentinel = out[:, lookup["mins_since_last_carb"]]
        missing_meal = ~np.isfinite(sentinel) | (sentinel >= 998.0)
        for name in MEAL_GRAMS:
            if name in lookup:
                out[missing_meal, lookup[name]] = np.nan
    if "insulin_coverage_code" in lookup:
        coverage = out[:, lookup["insulin_coverage_code"]]
        incomplete = ~np.isfinite(coverage) | (coverage < 2.0)
        for name in INSULIN_COLUMNS:
            if name in lookup:
                out[incomplete, lookup[name]] = np.nan
    return out


def value_half_unchanged(
    before: np.ndarray, after: np.ndarray, names: Sequence[str]
) -> bool:
    """True when value slots, including treatment columns, were not edited."""
    width = len(names)
    lookup = _index(names)
    value_columns = [
        lookup[name]
        for name in names
        if not name.endswith("_observed") and name != "circadian_observed"
    ]
    if not value_columns:
        return True
    left = before[:, :, value_columns]
    right = after[:, :, :width][:, :, value_columns]
    return bool(np.array_equal(left, right, equal_nan=True))


def scenario_channel_plan() -> Mapping[str, str]:
    """Short description of each scenario for the public report."""
    return {
        "full": "All contextual channels keep their observation flags.",
        "cgm_only_input": "Only the four CGM channels stay observed.",
        "missing_heart_rate": "Heart-rate group flags cleared.",
        "missing_active_energy": "Active-energy flags cleared.",
        "missing_steps": "Step-count flags cleared.",
        "missing_sleep": "Sleep flags cleared.",
        "missing_workout": "Workout flags cleared.",
        "missing_all_wearables": "Every wearable group flag cleared.",
        "delayed_wearables_30min": "Last 30 minutes of wearables unobserved.",
        "delayed_wearables_2h": "Last 2 hours of wearables unobserved.",
        "intermittent_50": "Half of wearable steps unobserved, fixed seed.",
        "extended_gap_6h": "Last 6 hours of wearables unobserved.",
        "extended_gap_12h": "Last 12 hours of wearables unobserved.",
        "mixed_rows": "Even rows drop every wearable group.",
        "mixed_time": "The newer half of the window drops wearables.",
    }
