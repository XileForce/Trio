"""Research-only robust normalization and causal workout semantics contracts.

Preserves frozen incumbent preprocessing untouched under its original version
while providing a new versioned contract (``phase111_robust_norm_v1`` and
``phase111_workout_semantics_v1``) for research challengers.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

ROBUST_NORM_VERSION = "phase111_robust_norm_v1"
WORKOUT_SEMANTICS_VERSION = "phase111_workout_semantics_v1"

DEFAULT_SENTINELS: dict[str, tuple[float, ...]] = {
    "mins_since_last_carb": (999.0, -1.0, 9999.0),
    "mins_since_last_bolus": (999.0, -1.0, 9999.0),
    "mins_since_last_workout": (999.0, -1.0, 9999.0),
    "hours_since_last_sleep": (999.0, -1.0, 9999.0),
}


@dataclass(frozen=True)
class FeatureNormSpec:
    name: str
    center: float
    scale: float
    n_observed: int
    eligible: bool
    is_constant: bool
    sentinels: tuple[float, ...]
    policy: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "center": self.center,
            "scale": self.scale,
            "n_observed": self.n_observed,
            "eligible": self.eligible,
            "is_constant": self.is_constant,
            "sentinels": list(self.sentinels),
            "policy": self.policy,
        }


@dataclass
class RobustNormalizationContract:
    """Training-only normalization with sentinel/constant/missingness."""

    feature_names: tuple[str, ...]
    specs: tuple[FeatureNormSpec, ...]
    clip_z: float = 8.0
    version: str = ROBUST_NORM_VERSION

    @classmethod
    def fit(
        cls,
        x_train: np.ndarray,
        feature_names: Sequence[str],
        *,
        sentinels: dict[str, tuple[float, ...]] | None = None,
        clip_z: float = 8.0,
    ) -> RobustNormalizationContract:
        arr = np.asarray(x_train, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(feature_names):
            raise ValueError("x_train shape must match feature_names length.")
        sentinel_map = dict(DEFAULT_SENTINELS)
        if sentinels:
            sentinel_map.update(sentinels)
        specs: list[FeatureNormSpec] = []
        for idx, raw_name in enumerate(feature_names):
            name = str(raw_name)
            col = arr[:, idx]
            col_sentinels = tuple(float(s) for s in sentinel_map.get(name, ()))
            valid = np.isfinite(col)
            for s_val in col_sentinels:
                valid &= np.abs(col - s_val) > 1e-6
            obs = col[valid]
            if obs.size == 0:
                specs.append(
                    FeatureNormSpec(
                        name=name,
                        center=0.0,
                        scale=1.0,
                        n_observed=0,
                        eligible=False,
                        is_constant=True,
                        sentinels=col_sentinels,
                        policy="masked_ineligible_all_missing",
                    )
                )
                continue
            center = float(np.mean(obs))
            std = float(np.std(obs))
            is_const = std < 1e-6
            scale = 1.0 if is_const else std
            policy = "constant_clipped" if is_const else "zscore_clipped"
            specs.append(
                FeatureNormSpec(
                    name=name,
                    center=center,
                    scale=scale,
                    n_observed=int(obs.size),
                    eligible=True,
                    is_constant=is_const,
                    sentinels=col_sentinels,
                    policy=policy,
                )
            )
        return cls(
            feature_names=tuple(str(n) for n in feature_names),
            specs=tuple(specs),
            clip_z=float(clip_z),
        )

    def transform(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
        """Return packed [scaled_values, observation_masks] and diagnostics."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(self.specs):
            raise ValueError("Input shape does not match fitted contract.")
        n_rows, n_cols = arr.shape
        scaled = np.zeros((n_rows, n_cols), dtype=np.float32)
        mask = np.zeros((n_rows, n_cols), dtype=np.float32)
        diag = {
            "nonfinite_masked": 0,
            "sentinel_masked": 0,
            "ineligible_masked": 0,
            "ood_clipped": 0,
        }
        for idx, spec in enumerate(self.specs):
            col = arr[:, idx]
            finite = np.isfinite(col)
            diag["nonfinite_masked"] += int(np.sum(~finite))
            if not spec.eligible:
                diag["ineligible_masked"] += int(n_rows)
                continue
            valid = finite.copy()
            for s_val in spec.sentinels:
                is_sent = finite & (np.abs(col - s_val) <= 1e-6)
                diag["sentinel_masked"] += int(np.sum(is_sent))
                valid &= ~is_sent
            if not np.any(valid):
                continue
            z = (col[valid] - spec.center) / spec.scale
            over = np.abs(z) > self.clip_z
            diag["ood_clipped"] += int(np.sum(over))
            z = np.clip(z, -self.clip_z, self.clip_z)
            scaled[valid, idx] = z.astype(np.float32)
            mask[valid, idx] = 1.0
        return np.concatenate([scaled, mask], axis=1), diag

    def contract_sha256(self) -> str:
        payload = {
            "version": self.version,
            "clip_z": self.clip_z,
            "specs": [s.as_dict() for s in self.specs],
        }
        raw = json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "clip_z": self.clip_z,
            "contract_sha256": self.contract_sha256(),
            "specs": [s.as_dict() for s in self.specs],
        }


@dataclass(frozen=True)
class WorkoutRecord:
    start_utc: int
    end_utc: int
    available_utc: int


def compute_workout_semantics(
    cutoffs_utc: Sequence[int] | np.ndarray,
    workouts: Sequence[WorkoutRecord],
    *,
    history_available: bool = True,
    recent_window_sec: int = 4 * 3600,
    stale_after_sec: int = 7 * 86400,
) -> dict[str, np.ndarray]:
    """Compute strictly causal workout features at each cutoff t.

    Distinguishes:
    - workout_history_available (stream exists, not whether a workout occurred)
    - workout_history_missing
    - workout_active_causal (available_utc <= t and start_utc <= t < end_utc)
    - mins_since_last_workout (NaN if no completed causal workout or stale)
    - recent_exercise_duration_min (merged intervals, no overlap double-count)
    """
    cuts = np.asarray(cutoffs_utc, dtype=np.int64)
    n = int(cuts.size)
    avail_arr = np.full(n, 1.0 if history_available else 0.0, dtype=np.float32)
    missing_arr = np.full(
        n, 0.0 if history_available else 1.0, dtype=np.float32
    )
    active_arr = np.zeros(n, dtype=np.float32)
    mins_since = np.full(n, np.nan, dtype=np.float32)
    recent_dur = np.zeros(n, dtype=np.float32)
    if not history_available:
        recent_dur[:] = np.nan
        return {
            "workout_history_available": avail_arr,
            "workout_history_missing": missing_arr,
            "workout_active_causal": active_arr,
            "mins_since_last_workout": mins_since,
            "recent_exercise_duration_min": recent_dur,
        }

    for i, t_raw in enumerate(cuts):
        t = int(t_raw)
        causal = [
            w
            for w in workouts
            if w.available_utc <= t
            and w.start_utc <= t
            and w.end_utc >= w.start_utc
        ]
        if any(w.start_utc <= t < w.end_utc for w in causal):
            active_arr[i] = 1.0
        completed = [w for w in causal if w.end_utc <= t]
        if completed:
            last_end = max(w.end_utc for w in completed)
            elapsed = t - last_end
            if 0 <= elapsed <= stale_after_sec:
                mins_since[i] = float(elapsed / 60.0)
        win_start = t - recent_window_sec
        intervals: list[tuple[int, int]] = []
        for w in causal:
            s = max(w.start_utc, win_start)
            e = min(w.end_utc, t)
            if e > s:
                intervals.append((s, e))
        if intervals:
            intervals.sort()
            merged: list[list[int]] = [[intervals[0][0], intervals[0][1]]]
            for s, e in intervals[1:]:
                if s <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], e)
                else:
                    merged.append([s, e])
            total_sec = sum(e - s for s, e in merged)
            recent_dur[i] = float(total_sec / 60.0)

    return {
        "workout_history_available": avail_arr,
        "workout_history_missing": missing_arr,
        "workout_active_causal": active_arr,
        "mins_since_last_workout": mins_since,
        "recent_exercise_duration_min": recent_dur,
    }
