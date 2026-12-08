"""Causal multivariate sequences for LSTM and PatchTST.

Channels are historical glucose, an observation mask, glucose trend, heart
rate, activity energy, steps, sleep, workout context, circadian features,
and time since the last glucose observation. Insulin and meals are added
only for origins whose insulin history is sufficiently complete. A missing
treatment value stays NaN. It is never stored as 0, and native Trio
variables that were not recorded are not reconstructed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ml_research.foundation.context import (
    _preindex_wearables,
    _preindex_workouts,
    build_chronos_input_window,
)
from ml_research.insulin_quality import (
    InsulinHistoryState,
    assess_insulin_history_at_cutoff,
)
from ml_research.phase17.provenance_cache import (
    ProvenanceCache,
    ProvenanceRecord,
    hash_ordered_origins,
)
from ml_research.provenance import compute_dataset_fingerprint

SEQUENCE_PREPROCESSING_VERSION = "phase17_sequence_v1"
STEP_MINUTES = 5

CGM_CHANNELS: tuple[str, ...] = (
    "glucose",
    "glucose_observed",
    "glucose_trend",
    "minutes_since_last_glucose",
)
CONTEXT_EXTRA: tuple[str, ...] = (
    "hr",
    "hr_observed",
    "active_energy",
    "active_energy_observed",
    "steps",
    "steps_observed",
    "sleep",
    "sleep_observed",
    "workout_elapsed_min",
    "workout_observed",
    "tod_sin",
    "tod_cos",
    "dow_sin",
    "dow_cos",
    "circadian_observed",
)
TREATMENT_CHANNELS: tuple[str, ...] = (
    "insulin_units",
    "insulin_observed",
    "insulin_missing",
    "insulin_withheld",
    "meal_carbs",
    "meal_observed",
    "meal_missing",
    "meal_withheld",
)
CONTEXTUAL_CHANNELS: tuple[str, ...] = CGM_CHANNELS + CONTEXT_EXTRA
PHYSIOLOGICAL_OBSERVED: tuple[str, ...] = (
    "hr_observed",
    "active_energy_observed",
    "steps_observed",
    "sleep_observed",
    "workout_observed",
)
_COMPLETE_INSULIN = {
    InsulinHistoryState.VERIFIED_COMPLETE,
    InsulinHistoryState.HIGH_ESTIMATED_COVERAGE,
    InsulinHistoryState.CONFIRMED_SUSPENSION,
}
_RECONSTRUCTED_NATIVE = (
    "iob_u",
    "cob_g",
    "est_bgi",
    "est_pkpd",
    "insulin_activity",
    "carb_activity",
)


@dataclass(frozen=True)
class CausalSequenceBatch:
    """One contract's tensor. Channel 0 is always glucose."""

    contract: str
    channel_names: tuple[str, ...]
    values: np.ndarray
    origins: np.ndarray
    cgm_only_mask: np.ndarray
    contextual_mask: np.ndarray
    treatment_eligible_mask: np.ndarray

    def channel(self, name: str) -> np.ndarray:
        return self.values[:, :, self.channel_names.index(name)]


def channel_names_for(contract: str) -> tuple[str, ...]:
    if contract == "cgm_only":
        return CGM_CHANNELS
    if contract == "contextual":
        return CONTEXTUAL_CHANNELS
    if contract == "contextual_treatment":
        return CONTEXTUAL_CHANNELS + TREATMENT_CHANNELS
    raise ValueError(f"Unknown sequence contract: {contract}")


def _trend(glucose: np.ndarray, observed: np.ndarray) -> np.ndarray:
    out = np.full(glucose.shape, np.nan, dtype=np.float32)
    last_value = np.nan
    last_index = -1
    for index, flag in enumerate(observed):
        if flag > 0.0 and np.isfinite(glucose[index]):
            if last_index >= 0 and np.isfinite(last_value):
                minutes = (index - last_index) * STEP_MINUTES
                out[index] = (glucose[index] - last_value) / minutes
            last_value = float(glucose[index])
            last_index = index
    return out


def _minutes_since(observed: np.ndarray) -> np.ndarray:
    """Age in minutes of the latest glucose at or before each bin."""
    out = np.full(observed.shape, np.nan, dtype=np.float32)
    last_index: int | None = None
    for index, flag in enumerate(observed):
        if flag > 0.0:
            last_index = index
            out[index] = 0.0
        elif last_index is not None:
            out[index] = (index - last_index) * STEP_MINUTES
    return out


def _mask_from(values: np.ndarray) -> np.ndarray:
    return np.isfinite(values).astype(np.float32)


def _pair(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    series = np.asarray(values, dtype=np.float32)
    return series, _mask_from(series)


def _grid(cutoff_t: int, context_len: int) -> np.ndarray:
    return np.arange(
        cutoff_t - (context_len - 1) * 300,
        cutoff_t + 1,
        300,
        dtype=np.int64,
    )


def _bin_index(grid: np.ndarray, event_t: int) -> int | None:
    if event_t > int(grid[-1]) or event_t <= int(grid[0]) - 300:
        return None
    pos = int(np.searchsorted(grid, event_t, side="left"))
    if pos >= len(grid) or event_t <= int(grid[pos]) - 300:
        return None
    return pos


def _treatment_block(
    tables: dict[str, dict[str, list[Any]]],
    grid: np.ndarray,
    cutoff_t: int,
) -> tuple[dict[str, np.ndarray], bool]:
    """Insulin is a closed stream only when history is complete.

    Meal logging is not a closed stream: a bin without a carb record stays
    missing. Neither channel uses 0 as a stand-in for missing.
    """
    n = len(grid)
    insulin_values = np.full(n, np.nan, dtype=np.float32)
    insulin_observed = np.zeros(n, dtype=np.float32)
    insulin_missing = np.ones(n, dtype=np.float32)
    insulin_withheld = np.ones(n, dtype=np.float32)
    meal_values = np.full(n, np.nan, dtype=np.float32)
    meal_observed = np.zeros(n, dtype=np.float32)
    meal_missing = np.ones(n, dtype=np.float32)
    meal_withheld = np.ones(n, dtype=np.float32)
    quality = assess_insulin_history_at_cutoff(
        cutoff_t, tables.get("insulin", {}), required_lookback_min=360.0
    )
    eligible = quality.state in _COMPLETE_INSULIN
    if not eligible:
        return _pack_treatment(
            insulin_values,
            insulin_observed,
            insulin_missing,
            insulin_withheld,
            meal_values,
            meal_observed,
            meal_missing,
            meal_withheld,
        ), False
    insulin_withheld[:] = 0.0
    meal_withheld[:] = 0.0
    insulin_values[:] = 0.0
    insulin_observed[:] = 1.0
    insulin_missing[:] = 0.0
    insulin = tables.get("insulin", {})
    starts = insulin.get("start_utc", [])
    ends = insulin.get("end_utc", [])
    avails = insulin.get("available_utc", [])
    units = insulin.get("units", [])
    reasons = insulin.get("delivery_reason", [])
    for start, end, avail, unit, reason in zip(
        starts, ends, avails, units, reasons
    ):
        if int(avail) < 0 or int(avail) > cutoff_t or int(start) > cutoff_t:
            continue
        if reason == "bolus":
            pos = _bin_index(grid, int(start))
            if pos is None:
                continue
            insulin_values[pos] += np.float32(unit)
            continue
        if reason != "basal" or int(end) <= int(start):
            continue
        visible_end = min(int(end), cutoff_t)
        if visible_end <= int(start):
            continue
        rate = float(unit) / (int(end) - int(start))
        for index, edge in enumerate(grid):
            right = int(edge)
            left = right - 300
            overlap = max(0, min(visible_end, right) - max(int(start), left))
            if overlap > 0:
                insulin_values[index] += np.float32(rate * overlap)
    meals = tables.get("meals", {})
    events = meals.get("event_utc", [])
    meal_avails = meals.get("available_utc", [])
    kinds = meals.get("nutrient_type", [])
    grams = meals.get("grams", [])
    for event, avail, kind, gram in zip(events, meal_avails, kinds, grams):
        if kind != "carbs_g":
            continue
        if int(avail) < 0 or int(avail) > cutoff_t or int(event) > cutoff_t:
            continue
        pos = _bin_index(grid, int(event))
        if pos is None:
            continue
        if not np.isfinite(meal_values[pos]):
            meal_values[pos] = 0.0
        meal_values[pos] += np.float32(gram)
        meal_observed[pos] = 1.0
        meal_missing[pos] = 0.0
    return _pack_treatment(
        insulin_values,
        insulin_observed,
        insulin_missing,
        insulin_withheld,
        meal_values,
        meal_observed,
        meal_missing,
        meal_withheld,
    ), True


def _pack_treatment(
    insulin_values: np.ndarray,
    insulin_observed: np.ndarray,
    insulin_missing: np.ndarray,
    insulin_withheld: np.ndarray,
    meal_values: np.ndarray,
    meal_observed: np.ndarray,
    meal_missing: np.ndarray,
    meal_withheld: np.ndarray,
) -> dict[str, np.ndarray]:
    return {
        "insulin_units": insulin_values,
        "insulin_observed": insulin_observed,
        "insulin_missing": insulin_missing,
        "insulin_withheld": insulin_withheld,
        "meal_carbs": meal_values,
        "meal_observed": meal_observed,
        "meal_missing": meal_missing,
        "meal_withheld": meal_withheld,
    }


def _window_channels(
    window: dict[str, Any],
    tables: dict[str, dict[str, list[Any]]],
    cutoff_t: int,
    context_len: int,
    contract: str,
) -> tuple[np.ndarray, bool]:
    past = window.get("past_covariates") or {}
    glucose = np.asarray(window["target"], dtype=np.float32)
    if "cgm_observed" in past:
        observed = np.asarray(past["cgm_observed"], dtype=np.float32)
    else:
        observed = _mask_from(glucose)
    named: dict[str, np.ndarray] = {
        "glucose": glucose,
        "glucose_observed": observed,
        "glucose_trend": _trend(glucose, observed),
        "minutes_since_last_glucose": _minutes_since(observed),
    }
    if contract != "cgm_only":
        hr, hr_obs = _pair(past.get("hr", np.full(context_len, np.nan)))
        energy, energy_obs = _pair(
            past.get("active_kcal", np.full(context_len, np.nan))
        )
        steps, steps_obs = _pair(
            past.get("steps", np.full(context_len, np.nan))
        )
        sleep, sleep_obs = _pair(
            past.get("sleep_min", np.full(context_len, np.nan))
        )
        elapsed = np.asarray(
            past.get("workout_elapsed_min", np.full(context_len, np.nan)),
            dtype=np.float32,
        )
        since = np.asarray(
            past.get(
                "mins_since_workout_end", np.full(context_len, np.nan)
            ),
            dtype=np.float32,
        )
        tod_sin, _ = _pair(past.get("tod_sin", np.full(context_len, np.nan)))
        tod_cos, _ = _pair(past.get("tod_cos", np.full(context_len, np.nan)))
        dow_sin, _ = _pair(past.get("dow_sin", np.full(context_len, np.nan)))
        dow_cos, _ = _pair(past.get("dow_cos", np.full(context_len, np.nan)))
        named.update(
            {
                "hr": hr,
                "hr_observed": hr_obs,
                "active_energy": energy,
                "active_energy_observed": energy_obs,
                "steps": steps,
                "steps_observed": steps_obs,
                "sleep": sleep,
                "sleep_observed": sleep_obs,
                "workout_elapsed_min": elapsed,
                "workout_observed": (
                    (_mask_from(elapsed) + _mask_from(since)) > 0
                ).astype(np.float32),
                "tod_sin": tod_sin,
                "tod_cos": tod_cos,
                "dow_sin": dow_sin,
                "dow_cos": dow_cos,
                "circadian_observed": _mask_from(tod_sin),
            }
        )
    eligible = False
    if contract == "contextual_treatment":
        treatment, eligible = _treatment_block(
            tables, _grid(cutoff_t, context_len), cutoff_t
        )
        named.update(treatment)
    ordered = channel_names_for(contract)
    stacked = np.stack([named[name] for name in ordered], axis=-1)
    return stacked.astype(np.float32), eligible


def assert_no_reconstructed_native(names: tuple[str, ...]) -> None:
    joined = " ".join(names)
    found = [token for token in _RECONSTRUCTED_NATIVE if token in joined]
    if found:
        raise ValueError(
            f"Sequence contract reconstructed native fields: {found}"
        )


def build_causal_sequences(
    tables: dict[str, dict[str, list[Any]]],
    cutoffs_utc: np.ndarray,
    *,
    contract: str = "contextual_treatment",
    context_len: int = 32,
    iana_zone: str | None = None,
) -> CausalSequenceBatch:
    """Build strictly causal sequences. Future rows cannot enter the tensor."""
    names = channel_names_for(contract)
    assert_no_reconstructed_native(names)
    origins = np.asarray(cutoffs_utc, dtype=np.int64)
    if origins.size == 0:
        empty = np.zeros((0, context_len, len(names)), dtype=np.float32)
        blank = np.zeros(0, dtype=bool)
        return CausalSequenceBatch(
            contract=contract,
            channel_names=names,
            values=empty,
            origins=origins,
            cgm_only_mask=blank,
            contextual_mask=blank,
            treatment_eligible_mask=blank,
        )
    zone = iana_zone
    tz_ctx = tables.get("timezone_context") or {}
    if zone is None and tz_ctx.get("iana"):
        zone = str(tz_ctx["iana"])
    wear = _preindex_wearables(tables.get("wearables", {}))
    work = _preindex_workouts(tables.get("workouts", {}))
    rows: list[np.ndarray] = []
    eligible = np.zeros(len(origins), dtype=bool)
    mode = "cgm_only" if contract == "cgm_only" else "wearables"
    for index, cutoff in enumerate(origins):
        window = build_chronos_input_window(
            tables,
            int(cutoff),
            context_len=context_len,
            prediction_steps=1,
            covariate_mode=mode,
            preindexed_wear=wear,
            preindexed_workouts=work,
            iana_zone=zone,
        )
        values, is_eligible = _window_channels(
            window, tables, int(cutoff), context_len, contract
        )
        if values.shape != (context_len, len(names)):
            raise RuntimeError("Sequence window changed shape.")
        rows.append(values)
        eligible[index] = is_eligible
    stacked = np.stack(rows, axis=0)
    batch = CausalSequenceBatch(
        contract=contract,
        channel_names=names,
        values=stacked,
        origins=origins,
        cgm_only_mask=np.zeros(len(origins), dtype=bool),
        contextual_mask=np.zeros(len(origins), dtype=bool),
        treatment_eligible_mask=eligible,
    )
    return _with_cohorts(batch)


def _with_cohorts(batch: CausalSequenceBatch) -> CausalSequenceBatch:
    glucose = batch.channel("glucose_observed")
    cgm_only = np.max(glucose, axis=1) > 0.0
    if "hr_observed" not in batch.channel_names:
        contextual = np.zeros(len(batch.origins), dtype=bool)
    else:
        flags = [
            np.max(batch.channel(name), axis=1) > 0.0
            for name in PHYSIOLOGICAL_OBSERVED
        ]
        contextual = np.logical_or.reduce(flags)
    if "insulin_withheld" in batch.channel_names:
        withheld = batch.channel("insulin_withheld")
        eligible = np.max(withheld, axis=1) < 0.5
    else:
        eligible = batch.treatment_eligible_mask
    return CausalSequenceBatch(
        contract=batch.contract,
        channel_names=batch.channel_names,
        values=batch.values,
        origins=batch.origins,
        cgm_only_mask=cgm_only,
        contextual_mask=contextual,
        treatment_eligible_mask=eligible,
    )


def verify_cohorts(
    tables: dict[str, dict[str, list[Any]]],
    cutoffs_utc: np.ndarray,
    *,
    context_len: int = 32,
) -> dict[str, Any]:
    """Both the CGM-only and contextual cohorts have to be non-empty."""
    cgm = build_causal_sequences(
        tables, cutoffs_utc, contract="cgm_only", context_len=context_len
    )
    contextual = build_causal_sequences(
        tables, cutoffs_utc, contract="contextual", context_len=context_len
    )
    cgm_n = int(np.sum(cgm.cgm_only_mask))
    contextual_n = int(np.sum(contextual.contextual_mask))
    if cgm_n <= 0 or contextual_n <= 0:
        raise RuntimeError(
            "CGM-only and contextual cohorts must both be non-empty: "
            f"cgm_only={cgm_n}, contextual={contextual_n}."
        )
    if "hr" in cgm.channel_names or "hr" not in contextual.channel_names:
        raise RuntimeError("Channel contracts were not kept distinct.")
    return {
        "n_origins": int(len(cutoffs_utc)),
        "cgm_only_n": cgm_n,
        "contextual_n": contextual_n,
        "cgm_only_channels": list(cgm.channel_names),
        "contextual_channels": list(contextual.channel_names),
        "overlap_n": int(
            np.sum(cgm.cgm_only_mask & contextual.contextual_mask)
        ),
    }


def sequence_provenance(
    tables: dict[str, dict[str, list[Any]]],
    origins: np.ndarray,
    *,
    contract: str,
    context_len: int,
    availability_scenario: str,
    dependency_versions: dict[str, str],
    config_hashes: dict[str, str],
    preprocessing_version: str = SEQUENCE_PREPROCESSING_VERSION,
) -> ProvenanceRecord:
    return ProvenanceRecord(
        source_data_fingerprint=compute_dataset_fingerprint(tables),
        ordered_origins_sha256=hash_ordered_origins(origins),
        ordered_origins_count=int(len(origins)),
        preprocessing_version=preprocessing_version,
        availability_scenario=availability_scenario,
        input_feature_contract=contract,
        model_artifact_hash="feature_cache_independent_of_weights",
        checkpoint_revision="none",
        context_length=int(context_len),
        forecast_horizon_steps=48,
        forecast_horizon_minutes=240,
        numerical_precision="float32",
        dependency_versions=dependency_versions,
        config_hashes=config_hashes,
        artifact_role="sequence_features",
    )


def build_or_load_shared_sequence_cache(
    cache: ProvenanceCache,
    tables: dict[str, dict[str, list[Any]]],
    cutoffs_utc: np.ndarray,
    *,
    contract: str,
    context_len: int,
    availability_scenario: str,
    dependency_versions: dict[str, str],
    config_hashes: dict[str, str],
    preprocessing_version: str = SEQUENCE_PREPROCESSING_VERSION,
) -> tuple[CausalSequenceBatch, bool]:
    """Shared by LSTM and PatchTST. A checksum failure rebuilds the tensor."""
    origins = np.asarray(cutoffs_utc, dtype=np.int64)
    record = sequence_provenance(
        tables,
        origins,
        contract=contract,
        context_len=context_len,
        availability_scenario=availability_scenario,
        dependency_versions=dependency_versions,
        config_hashes=config_hashes,
        preprocessing_version=preprocessing_version,
    )
    cached = cache.get_array(record)
    names = channel_names_for(contract)
    if cached is not None and cached.shape[-1] == len(names):
        batch = _with_cohorts(
            CausalSequenceBatch(
                contract=contract,
                channel_names=names,
                values=np.asarray(cached, dtype=np.float32),
                origins=origins,
                cgm_only_mask=np.zeros(len(origins), dtype=bool),
                contextual_mask=np.zeros(len(origins), dtype=bool),
                treatment_eligible_mask=np.zeros(len(origins), dtype=bool),
            )
        )
        return batch, True
    built = build_causal_sequences(
        tables, origins, contract=contract, context_len=context_len
    )
    cache.put_array(
        record, built.values, channel_names=built.channel_names
    )
    return built, False
