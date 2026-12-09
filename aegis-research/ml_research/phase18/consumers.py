"""Cache loads that name the full provenance contract.

Wave 3 no longer globs manifests and keeps the first partial match.
A model file hash, a recomputed ensemble-weight hash, or a sealed
checksum is the only way an existing artifact is opened.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.manifest import sha256_file
from ml_research.phase16.tier4_data import CONTEXT as PHASE16_CONTEXT
from ml_research.phase16.tier4_data import HORIZON as PHASE16_HORIZON
from ml_research.phase17.chronos_personalization import (
    forecast_provenance_fields,
)
from ml_research.phase17.lightgbm_trajectories import (
    HORIZON_STEPS,
    KIND_CONDITIONED,
    KIND_ENSEMBLE,
    KIND_INDEPENDENT,
    KIND_RESIDUAL,
    PREPROCESSING_VERSION,
    _ensemble_weights,
    trajectory_config_hash,
    wave1_bounded_config,
)
from ml_research.phase17.provenance_cache import (
    ProvenanceRecord,
    current_dependency_versions,
    hash_ordered_origins,
)
from ml_research.phase18.cache_contract import (
    StaleCacheError,
    hash_checkpoint_files,
    hash_lightgbm_directory,
    hash_weight_matrix,
    load_exact_array,
    load_sealed_history,
    seal_historical_incumbent,
)
from ml_research.provenance import compute_dataset_fingerprint

_WAVE1_COMPONENTS: tuple[str, ...] = (
    KIND_INDEPENDENT,
    KIND_CONDITIONED,
    KIND_RESIDUAL,
)
_CHRONOS_QUANTILES: tuple[float, ...] = (0.05, 0.5, 0.95)


def wave1_record(
    *,
    fingerprint: str,
    origins: np.ndarray,
    contract: str,
    model_hash: str,
    role: str,
    versions: dict[str, str] | None = None,
) -> ProvenanceRecord:
    """Provenance of one sealed Wave 1 LightGBM prediction array."""
    vector = np.asarray(origins, dtype=np.int64)
    config_hash = trajectory_config_hash(wave1_bounded_config())
    return ProvenanceRecord(
        source_data_fingerprint=fingerprint,
        ordered_origins_sha256=hash_ordered_origins(vector),
        ordered_origins_count=int(vector.shape[0]),
        preprocessing_version=PREPROCESSING_VERSION,
        availability_scenario="A_ORACLE",
        input_feature_contract=contract,
        model_artifact_hash=model_hash,
        checkpoint_revision="phase17_wave1",
        context_length=0,
        forecast_horizon_steps=HORIZON_STEPS,
        forecast_horizon_minutes=240,
        numerical_precision="float64",
        dependency_versions=versions or current_dependency_versions(),
        config_hashes={"trajectory_train": config_hash},
        artifact_role=role,
    )


def load_wave1_ensemble(
    root: str | Path,
    tables: dict[str, dict[str, list[Any]]],
    origins: np.ndarray,
    targets: np.ndarray,
    dev_mask: np.ndarray,
    contract: str,
) -> np.ndarray:
    """Load the ensemble whose weight hash matches the saved models.

    Component caches are addressed by the hash of the model files.
    The ensemble cache is addressed by the development-only NNLS weight
    matrix. A second manifest with a different hash is not considered.
    """
    research = Path(root)
    cache_dir = research / "data_local" / "cache" / "phase17_wave1"
    model_root = research / "models_local" / "phase17_wave1" / contract
    fingerprint = compute_dataset_fingerprint(tables)
    versions = current_dependency_versions()
    parts: list[np.ndarray] = []
    for kind in _WAVE1_COMPONENTS:
        model_hash = hash_lightgbm_directory(model_root / kind)
        record = wave1_record(
            fingerprint=fingerprint,
            origins=origins,
            contract=contract,
            model_hash=model_hash,
            role=f"lightgbm_{kind}",
            versions=versions,
        )
        loaded = load_exact_array(cache_dir, record, required=True)
        parts.append(np.asarray(loaded, dtype=np.float64))
    weights, _source = _ensemble_weights(parts, targets, dev_mask)
    ensemble = wave1_record(
        fingerprint=fingerprint,
        origins=origins,
        contract=contract,
        model_hash=hash_weight_matrix(weights),
        role=f"lightgbm_{KIND_ENSEMBLE}",
        versions=versions,
    )
    loaded = load_exact_array(cache_dir, ensemble, required=True)
    return np.asarray(loaded, dtype=np.float64)


def promoted_chronos_identity(root: str | Path) -> tuple[str, str]:
    """Name and checkpoint hash of the promoted 14-day Chronos run.

    The hash is recomputed from the checkpoint files. A summary that
    disagrees with those files is corruption, not a cache hit.
    """
    research = Path(root)
    summary_path = (
        research / "data_local" / "reports" / "phase17_wave2a" / "summary.json"
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    promotion = summary["context_promotion"]
    name = str(promotion["name"])
    recorded = str(promotion["model_artifact_hash"])
    artifact = (
        research
        / "models_local"
        / "phase17_wave2a"
        / "runs"
        / "context_promotion_4032"
        / "finetuned-ckpt"
    )
    actual = hash_checkpoint_files(artifact)
    if actual != recorded:
        from ml_research.phase18.cache_contract import CorruptArtifactError

        raise CorruptArtifactError(
            "Chronos checkpoint hash does not match the promotion record."
        )
    return name, actual


def chronos_prediction_record(
    tables: dict[str, dict[str, list[Any]]],
    origins: np.ndarray,
    *,
    name: str,
    split: str,
    model_hash: str,
    revision: str,
    context_length: int,
    role: str = "predictions",
) -> ProvenanceRecord:
    """Full contract of one Chronos forecast cache entry."""
    fields = forecast_provenance_fields(
        source_fingerprint=compute_dataset_fingerprint(tables),
        origins=np.asarray(origins, dtype=np.int64),
        model_hash=model_hash,
        revision=revision,
        context_length=context_length,
        config={
            "name": name,
            "split": split,
            "quantiles": list(_CHRONOS_QUANTILES),
        },
    )
    return ProvenanceRecord(**fields, artifact_role=role)


def load_chronos_median(
    cache_dir: str | Path, record: ProvenanceRecord
) -> np.ndarray:
    """Median column of one exact Chronos cache key."""
    array = load_exact_array(cache_dir, record, required=True)
    loaded = np.asarray(array)
    if loaded.ndim != 3 or loaded.shape[-1] < 2:
        from ml_research.phase18.cache_contract import CorruptArtifactError

        raise CorruptArtifactError(
            "Chronos cache is not a quantile tensor."
        )
    return np.asarray(loaded[:, :, 1], dtype=np.float64)


def seal_existing_file(
    root: str | Path,
    source: str | Path,
    record: ProvenanceRecord,
    origins: np.ndarray,
) -> None:
    """Bind ``source`` to ``record`` without rewriting the file."""
    path = Path(source)
    if not path.is_file():
        raise StaleCacheError("Sealed artifact file is missing.")
    dest = Path(root) / "data_local" / "cache" / "phase18_incumbent"
    seal_historical_incumbent(dest, path, record, origins)
    load_sealed_history(dest, path, record)


def seal_existing_array(
    root: str | Path,
    source: str | Path,
    record: ProvenanceRecord,
    origins: np.ndarray,
) -> np.ndarray:
    """Bind a single ndarray file to ``record`` and return it."""
    path = Path(source)
    vector = np.asarray(origins, dtype=np.int64)
    array = np.load(path)
    if int(np.asarray(array).shape[0]) != int(vector.shape[0]):
        raise StaleCacheError(
            "Artifact rows do not match the requested origins."
        )
    seal_existing_file(root, path, record, vector)
    return array


def load_phase16_holdout(
    root: str | Path, tables: dict[str, dict[str, list[Any]]]
) -> dict[str, Any]:
    """Seal and reload the Phase 1.6 holdout windows and point forecasts.

    The source files stay in their original directory. The seal records
    the checksum and the full contract under a Phase 1.8 cache.
    """
    research = Path(root)
    windows_path = (
        research
        / "data_local"
        / "cache"
        / "phase16_tier4"
        / "holdout_windows.npz"
    )
    pred_path = (
        research / "data_local" / "cache" / "phase16_tier4" / "predictions.npz"
    )
    with np.load(windows_path) as windows:
        origins = np.asarray(windows["origins"], dtype=np.int64)
    fingerprint = compute_dataset_fingerprint(tables)
    versions = current_dependency_versions()
    shared = dict(
        fingerprint=fingerprint,
        origins=origins,
        versions=versions,
        context_length=PHASE16_CONTEXT,
        horizon_steps=PHASE16_HORIZON,
    )
    window_record = incumbent_record(
        role="phase16_holdout_windows",
        contract="phase16_holdout_windows",
        model_hash=sha256_file(windows_path),
        revision="phase16_tier4",
        preprocessing="phase16_tier4_v1",
        availability="causal_cutoff",
        precision="float64",
        config_hashes={"artifact": "holdout_windows"},
        **shared,
    )
    prediction_record = incumbent_record(
        role="phase16_holdout_predictions",
        contract="phase16_holdout_predictions",
        model_hash=sha256_file(pred_path),
        revision="phase16_tier4",
        preprocessing="phase16_tier4_v1",
        availability="causal_cutoff",
        precision="float64",
        config_hashes={"artifact": "predictions"},
        **shared,
    )
    seal_existing_file(research, windows_path, window_record, origins)
    seal_existing_file(research, pred_path, prediction_record, origins)
    with np.load(windows_path) as windows:
        labels = np.asarray(windows["labels"], dtype=np.float64)
        regime = np.asarray(windows["regime"])
        wear = np.asarray(windows["wearable_hit"]).astype(bool)
    with np.load(pred_path) as preds:
        points = {
            key: np.asarray(preds[key], dtype=np.float64)
            for key in preds.files
            if key.endswith("__point")
        }
    return {
        "origins": origins,
        "labels": labels,
        "regime": regime,
        "wearable_hit": wear,
        "points": points,
    }


def incumbent_record(
    *,
    fingerprint: str,
    origins: np.ndarray,
    role: str,
    contract: str,
    model_hash: str,
    revision: str,
    preprocessing: str,
    availability: str,
    context_length: int,
    horizon_steps: int,
    precision: str,
    versions: dict[str, str],
    config_hashes: dict[str, str],
) -> ProvenanceRecord:
    """Full contract for a historical file that predates provenance keys."""
    vector = np.asarray(origins, dtype=np.int64)
    return ProvenanceRecord(
        source_data_fingerprint=fingerprint,
        ordered_origins_sha256=hash_ordered_origins(vector),
        ordered_origins_count=int(vector.shape[0]),
        preprocessing_version=preprocessing,
        availability_scenario=availability,
        input_feature_contract=contract,
        model_artifact_hash=model_hash,
        checkpoint_revision=revision,
        context_length=int(context_length),
        forecast_horizon_steps=int(horizon_steps),
        forecast_horizon_minutes=int(horizon_steps) * 5,
        numerical_precision=precision,
        dependency_versions=versions,
        config_hashes=config_hashes,
        artifact_role=role,
    )
