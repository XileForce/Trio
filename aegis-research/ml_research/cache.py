"""Fingerprinted causal feature cache stored strictly under data_local/."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.availability import AvailabilityScenario
from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix


def compute_feature_cache_key(
    data_fingerprint: str,
    config: Phase1Config,
    scenario: AvailabilityScenario,
    enabled_groups: tuple[str, ...] | None,
    cutoffs_utc: np.ndarray,
    code_version: str = "phase1.2",
) -> str:
    """Build deterministic SHA-256 cache key across all causal inputs."""
    payload = {
        "data_fingerprint": data_fingerprint,
        "pkpd": {
            "peak": config.pkpd.insulin_peak_min,
            "dia": config.pkpd.insulin_dia_min,
            "c_peak": config.pkpd.carb_peak_min,
            "c_dur": config.pkpd.carb_duration_min,
        },
        "scenario": {
            "id": scenario.scenario_id,
            "label": scenario.label,
            "delays": [
                scenario.cgm_delay_sec,
                scenario.bolus_delay_sec,
                scenario.basal_end_delay_sec,
                scenario.meal_delay_sec,
                scenario.wearable_delay_sec,
                scenario.workout_end_delay_sec,
                scenario.sleep_end_delay_sec,
                scenario.use_recorded_creation_only,
                scenario.context_dropout_frac,
            ],
        },
        "groups": list(enabled_groups) if enabled_groups else "ALL",
        "n_cutoffs": int(len(cutoffs_utc)),
        "t0": int(cutoffs_utc[0]) if len(cutoffs_utc) else 0,
        "t1": int(cutoffs_utc[-1]) if len(cutoffs_utc) else 0,
        "code_version": code_version,
    }
    raw = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def build_or_load_cached_features(
    cache_dir: str | Path,
    data_fingerprint: str,
    tables: dict[str, dict[str, list[Any]]],
    cutoffs_utc: np.ndarray,
    config: Phase1Config,
    scenario: AvailabilityScenario,
    enabled_groups: tuple[str, ...] | None = None,
    baseline_basal_u_hr: float = 0.80,
    isf: float = 50.0,
    csf: float = 4.0,
) -> tuple[np.ndarray, list[str], dict[str, list[int]], bool]:
    """Return (X, feature_names, group_map, cache_hit) using .npz cache."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    key = compute_feature_cache_key(
        data_fingerprint, config, scenario, enabled_groups, cutoffs_utc
    )
    npz_path = cdir / f"features_{key}.npz"
    meta_path = cdir / f"features_{key}.meta.json"

    if npz_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(npz_path) as data:
            x_mat = data["x_mat"]
        return x_mat, meta["feature_names"], meta["group_map"], True

    x_mat, names, grp_map = build_feature_matrix(
        tables,
        cutoffs_utc,
        config,
        baseline_basal_u_hr=baseline_basal_u_hr,
        isf=isf,
        csf=csf,
        enabled_groups=enabled_groups,
    )
    np.savez_compressed(npz_path, x_mat=x_mat)
    meta_path.write_text(
        json.dumps({"feature_names": names, "group_map": grp_map}),
        encoding="utf-8",
    )
    return x_mat, names, grp_map, False
