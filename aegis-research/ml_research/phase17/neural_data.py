"""Finite model inputs for the Phase 1.7 sequence contract.

Standardization uses the fit rows only. A missing value channel is stored
as 0 in the value slot and 0 in the observation slot. Typed models replace
that slot with a learned embedding, so the 0 is not a delivered dose.
Indicator channels keep their real 0/1 values.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.phase17.typed_channels import ChannelRole, roles_for


def slice_context(values: np.ndarray, context: int) -> np.ndarray:
    if context > values.shape[1]:
        raise ValueError("Context is longer than the cached window.")
    return np.ascontiguousarray(values[:, -context:, :])


def observation_mask(
    values: np.ndarray, roles: tuple[ChannelRole, ...]
) -> np.ndarray:
    """1 where a value channel is a real observation."""
    if values.shape[-1] != len(roles):
        raise ValueError("Values and channel roles disagree.")
    index = {role.name: pos for pos, role in enumerate(roles)}
    mask = np.ones(values.shape, dtype=np.float32)
    for role in roles:
        col = index[role.name]
        if role.kind != "value":
            continue
        finite = np.isfinite(values[:, :, col])
        if role.observation is None:
            mask[:, :, col] = finite.astype(np.float32)
            continue
        partner = values[:, :, index[role.observation]] > 0.5
        mask[:, :, col] = (partner & finite).astype(np.float32)
    return mask


def _center_scale(sample: np.ndarray, method: str) -> tuple[float, float]:
    if sample.size == 0:
        return 0.0, 1.0
    if method == "robust":
        center = float(np.median(sample))
        q75, q25 = np.percentile(sample, [75, 25])
        scale = float(q75 - q25)
    elif method == "zscore":
        center = float(np.mean(sample))
        scale = float(np.std(sample))
    else:
        raise ValueError(f"Unknown normalization {method}.")
    if scale < 1e-6:
        scale = 1.0
    return center, scale


def channel_stats(
    values: np.ndarray,
    observed: np.ndarray,
    fit_index: np.ndarray,
    roles: tuple[ChannelRole, ...],
    method: str,
) -> list[dict[str, float | str]]:
    stats: list[dict[str, float | str]] = []
    fit = values[fit_index]
    fit_obs = observed[fit_index] > 0.5
    for col, role in enumerate(roles):
        if role.kind != "value":
            stats.append({"center": 0.0, "scale": 1.0, "method": "identity"})
            continue
        sample = fit[:, :, col][fit_obs[:, :, col]]
        sample = sample[np.isfinite(sample)]
        center, scale = _center_scale(sample, method)
        stats.append(
            {"center": center, "scale": scale, "method": method}
        )
    return stats


def apply_channel_stats(
    values: np.ndarray,
    observed: np.ndarray,
    roles: tuple[ChannelRole, ...],
    stats: list[dict[str, Any]],
) -> np.ndarray:
    out = np.zeros(values.shape, dtype=np.float32)
    for col, role in enumerate(roles):
        column = np.asarray(values[:, :, col], dtype=np.float32)
        if role.kind != "value":
            out[:, :, col] = np.nan_to_num(column, nan=0.0)
            continue
        center = float(stats[col]["center"])
        scale = float(stats[col]["scale"])
        scaled = (column - np.float32(center)) / np.float32(scale)
        keep = observed[:, :, col] > 0.5
        out[:, :, col] = np.where(keep, scaled, np.float32(0.0))
    return np.nan_to_num(out, nan=0.0)


def pack_typed(values: np.ndarray, observed: np.ndarray) -> np.ndarray:
    return np.concatenate([values, observed], axis=-1).astype(np.float32)


def prepare_typed_features(
    raw: np.ndarray,
    names: tuple[str, ...],
    fit_index: np.ndarray,
    context: int,
    method: str,
) -> tuple[np.ndarray, list[dict[str, Any]], tuple[ChannelRole, ...]]:
    """Slice, scale on the fit rows, and pack values with the mask."""
    roles = roles_for(names)
    window = slice_context(raw, context)
    observed = observation_mask(window, roles)
    stats = channel_stats(window, observed, fit_index, roles, method)
    scaled = apply_channel_stats(window, observed, roles, stats)
    return pack_typed(scaled, observed), stats, roles


def last_observed_glucose(
    raw: np.ndarray, names: tuple[str, ...], context: int
) -> np.ndarray:
    """Last real glucose in the sliced window, in mg/dL."""
    roles = roles_for(names)
    window = slice_context(raw, context)
    glucose_at = names.index("glucose")
    observed = observation_mask(window, roles)[:, :, glucose_at] > 0.5
    glucose = window[:, :, glucose_at]
    out = np.full(glucose.shape[0], np.nan, dtype=np.float64)
    for row in range(glucose.shape[0]):
        hits = np.flatnonzero(observed[row])
        if hits.size:
            out[row] = float(glucose[row, hits[-1]])
    return out


def prepare_plain_glucose(
    raw: np.ndarray,
    fit_index: np.ndarray,
    context: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """Historical 2-channel control: glucose plus its observation mask.

    This is the Phase 1.6 layout. It has no insulin channel. A missing
    glucose step is 0 next to a mask of 0, which the published graph
    multiplies apart from an observed glucose of 0.
    """
    window = slice_context(raw, context)
    glucose = np.asarray(window[:, :, 0], dtype=np.float32)
    mask = np.asarray(window[:, :, 1], dtype=np.float32)
    observed = mask[fit_index] > 0.5
    sample = glucose[fit_index][observed]
    sample = sample[np.isfinite(sample)]
    center, scale = _center_scale(sample, "zscore")
    scaled = (glucose - np.float32(center)) / np.float32(scale)
    scaled = np.where(mask > 0.5, scaled, np.float32(0.0))
    scaled = np.nan_to_num(scaled, nan=0.0)
    packed = np.stack(
        [scaled, np.nan_to_num(mask, nan=0.0)], axis=-1
    ).astype(np.float32)
    return packed, {"center": center, "scale": scale, "method": "zscore"}


def delta_targets(
    absolute: np.ndarray, origin: np.ndarray
) -> np.ndarray:
    """Glucose change from the observed origin. Missing origin stays missing."""
    out = np.asarray(absolute, dtype=np.float64) - origin[:, None]
    missing = ~np.isfinite(origin)
    out[missing] = np.nan
    return out
