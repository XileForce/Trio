"""Cache consumers reject corrupt, stale, ambiguous, and changed runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import optuna
import pytest
import torch

from ml_research.phase17.provenance_cache import (
    ProvenanceCache,
    ProvenanceRecord,
    hash_ordered_origins,
)
from ml_research.phase18.cache_contract import (
    AmbiguousCacheError,
    CheckpointExpectation,
    CheckpointMismatch,
    CorruptArtifactError,
    IncompleteProvenanceError,
    StaleCacheError,
    hash_lightgbm_directory,
    hash_torch_state,
    load_exact_array,
    load_sealed_history,
    open_versioned_study,
    reject_partial_or_ambiguous,
    resume_checkpoint,
    seal_historical_incumbent,
    study_identity,
)
from ml_research.phase18.consumers import load_wave1_ensemble


def _record(**changes: object) -> ProvenanceRecord:
    payload = dict(
        source_data_fingerprint="finger-a",
        ordered_origins_sha256="origins-a",
        ordered_origins_count=4,
        preprocessing_version="phase18_test_v1",
        availability_scenario="causal_cutoff",
        input_feature_contract="contextual",
        model_artifact_hash="model-a",
        checkpoint_revision="rev-a",
        context_length=32,
        forecast_horizon_steps=48,
        forecast_horizon_minutes=240,
        numerical_precision="float32",
        dependency_versions={"numpy": "test"},
        config_hashes={"run": "cfg-a"},
        artifact_role="predictions",
    )
    payload.update(changes)
    return ProvenanceRecord(**payload)


def test_partial_query_and_duplicate_manifests_are_rejected(
    tmp_path: Path,
) -> None:
    cache = ProvenanceCache(tmp_path / "cache")
    left = _record(model_artifact_hash="model-a")
    right = _record(model_artifact_hash="model-b")
    cache.put_array(left, np.arange(4, dtype=np.float32))
    cache.put_array(right, np.arange(4, dtype=np.float32) + 1)
    query = left.as_dict()
    query.pop("model_artifact_hash")
    with pytest.raises(IncompleteProvenanceError):
        reject_partial_or_ambiguous(cache.root, query)
    exact = load_exact_array(cache.root, left, required=True)
    assert exact is not None
    assert float(exact[0]) == 0.0
    other = load_exact_array(cache.root, right, required=True)
    assert other is not None
    assert float(other[0]) == 1.0
    manifest = cache.root / f"{left.cache_key()}.manifest.json"
    duplicate = cache.root / "duplicate.manifest.json"
    duplicate.write_bytes(manifest.read_bytes())
    with pytest.raises(AmbiguousCacheError):
        reject_partial_or_ambiguous(cache.root, left.as_dict())


def test_checksum_and_contract_changes_are_not_hits(tmp_path: Path) -> None:
    cache = ProvenanceCache(tmp_path / "cache")
    record = _record()
    cache.put_array(record, np.ones(3, dtype=np.float32))
    array_path = cache.root / f"{record.cache_key()}.npy"
    blob = bytearray(array_path.read_bytes())
    blob[-1] ^= 0x01
    array_path.write_bytes(blob)
    with pytest.raises(CorruptArtifactError):
        load_exact_array(cache.root, record, required=True)
    with pytest.raises(StaleCacheError):
        load_exact_array(
            cache.root,
            record.replace(source_data_fingerprint="finger-b"),
            required=True,
        )


def test_checkpoint_resume_checks_weights_and_configuration(
    tmp_path: Path,
) -> None:
    state = {"weight": torch.ones(2, 3)}
    digest = hash_torch_state(state)
    relative = "models_local/unit/run"
    dest = tmp_path / relative
    dest.mkdir(parents=True)
    torch.save({"state_dict": state}, dest / "model.pt")
    record = {
        "status": "ok",
        "weight_sha256": digest,
        "wave_version": "phase18_test",
        "contract": "contextual",
        "objective": "dev_path_mae",
        "target_mode": "absolute",
        "normalization": "zscore",
        "spec": {"family": "lstm"},
        "train": {"seed": 42},
        "source_data_fingerprint": "finger-a",
    }
    (dest / "record.json").write_text(json.dumps(record), encoding="utf-8")
    expected = CheckpointExpectation(
        wave_version="phase18_test",
        contract="contextual",
        objective="dev_path_mae",
        target_mode="absolute",
        normalization="zscore",
        spec={"family": "lstm"},
        train={"seed": 42},
        source_data_fingerprint="finger-a",
    )
    loaded = resume_checkpoint(
        tmp_path, relative, expected, loader=torch.load
    )
    assert loaded is not None
    assert loaded["weight_sha256"] == digest
    changed = CheckpointExpectation(
        wave_version="phase18_test",
        contract="contextual",
        objective="other_objective",
        target_mode="absolute",
        normalization="zscore",
        spec={"family": "lstm"},
        train={"seed": 42},
        source_data_fingerprint="finger-a",
    )
    with pytest.raises(CheckpointMismatch):
        resume_checkpoint(tmp_path, relative, changed, loader=torch.load)
    torch.save(
        {"state_dict": {"weight": torch.zeros(2, 3)}}, dest / "model.pt"
    )
    with pytest.raises(CorruptArtifactError):
        resume_checkpoint(tmp_path, relative, expected, loader=torch.load)
    assert (
        resume_checkpoint(
            tmp_path, "models_local/missing", expected, loader=torch.load
        )
        is None
    )


def test_optuna_trials_follow_the_experiment_identity(tmp_path: Path) -> None:
    storage = "sqlite:///" + (tmp_path / "studies.db").resolve().as_posix()
    space = {"context": [32, 64], "lr": "log"}
    identity = study_identity(
        data_fingerprint="finger-a",
        objective="dev_path_mae",
        search_space=space,
        family="lstm",
    )
    study = open_versioned_study(
        optuna,
        storage=storage,
        family="lstm",
        identity=identity,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=1),
        pruner=optuna.pruners.MedianPruner(),
    )

    def objective(trial: optuna.Trial) -> float:
        trial.suggest_int("context", 32, 64)
        return 0.5

    study.optimize(objective, n_trials=1)
    again = open_versioned_study(
        optuna,
        storage=storage,
        family="lstm",
        identity=identity,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=1),
        pruner=optuna.pruners.MedianPruner(),
    )
    assert len(again.trials) == 1
    changed = study_identity(
        data_fingerprint="finger-b",
        objective="dev_path_mae",
        search_space=space,
        family="lstm",
    )
    fresh = open_versioned_study(
        optuna,
        storage=storage,
        family="lstm",
        identity=changed,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=1),
        pruner=optuna.pruners.MedianPruner(),
    )
    assert fresh.study_name != study.study_name
    assert len(fresh.trials) == 0
    bare_storage = "sqlite:///" + (tmp_path / "bare.db").resolve().as_posix()
    bare_name = f"aegis_lstm_{identity[:24]}"
    bare = optuna.create_study(
        study_name=bare_name,
        storage=bare_storage,
        direction="minimize",
    )
    bare.optimize(objective, n_trials=1)
    with pytest.raises(StaleCacheError):
        open_versioned_study(
            optuna,
            storage=bare_storage,
            family="lstm",
            identity=identity,
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=1),
            pruner=optuna.pruners.MedianPruner(),
        )


def test_historical_seal_rejects_a_changed_byte_or_contract(
    tmp_path: Path,
) -> None:
    source = tmp_path / "incumbent.npy"
    values = np.arange(6, dtype=np.float32).reshape(3, 2)
    np.save(source, values)
    origins = np.array([10, 20, 30], dtype=np.int64)
    record = _record(
        ordered_origins_sha256=hash_ordered_origins(origins),
        ordered_origins_count=3,
        artifact_role="historical",
    )
    seal_historical_incumbent(tmp_path / "seal", source, record, origins)
    loaded, _manifest = load_sealed_history(tmp_path / "seal", source, record)
    assert np.array_equal(loaded, origins)
    other = record.replace(source_data_fingerprint="finger-b")
    with pytest.raises(AmbiguousCacheError):
        seal_historical_incumbent(tmp_path / "seal", source, other, origins)
    blob = bytearray(source.read_bytes())
    blob[-1] ^= 0x01
    source.write_bytes(blob)
    with pytest.raises(CorruptArtifactError):
        load_sealed_history(tmp_path / "seal", source, record)


def test_wave1_loader_uses_the_recomputed_weight_hash(tmp_path: Path) -> None:
    from ml_research.phase17.lightgbm_trajectories import (
        KIND_CONDITIONED,
        KIND_ENSEMBLE,
        KIND_INDEPENDENT,
        KIND_RESIDUAL,
    )
    from ml_research.phase17.provenance_cache import current_dependency_versions
    from ml_research.phase18.cache_contract import hash_weight_matrix
    from ml_research.phase18.consumers import wave1_record
    from ml_research.provenance import compute_dataset_fingerprint

    root = tmp_path / "research"
    contract = "contextual"
    model_root = root / "models_local" / "phase17_wave1" / contract
    for kind in (KIND_INDEPENDENT, KIND_CONDITIONED, KIND_RESIDUAL):
        folder = model_root / kind
        folder.mkdir(parents=True)
        (folder / f"{kind}.txt").write_bytes(kind.encode("utf-8"))
    tables = {
        "cgm": {"event_utc": [1, 2], "glucose_mgdl": [100.0, 110.0]},
    }
    origins = np.array([1, 2], dtype=np.int64)
    targets = np.array([[120.0, 121.0], [130.0, 131.0]], dtype=np.float64)
    targets = np.pad(targets, ((0, 0), (0, 46)))
    dev = np.array([True, False])
    versions = current_dependency_versions()
    fingerprint = compute_dataset_fingerprint(tables)
    cache = ProvenanceCache(root / "data_local" / "cache" / "phase17_wave1")
    parts = []
    for kind, shift in (
        (KIND_INDEPENDENT, 0.0),
        (KIND_CONDITIONED, 1.0),
        (KIND_RESIDUAL, 2.0),
    ):
        values = np.full((2, 48), shift, dtype=np.float32)
        parts.append(values)
        cache.put_array(
            wave1_record(
                fingerprint=fingerprint,
                origins=origins,
                contract=contract,
                model_hash=hash_lightgbm_directory(model_root / kind),
                role=f"lightgbm_{kind}",
                versions=versions,
            ),
            values,
        )
    from ml_research.phase17.lightgbm_trajectories import _ensemble_weights

    weights, _source = _ensemble_weights(
        [part.astype(np.float64) for part in parts], targets, dev
    )
    ensemble = np.full((2, 48), 9.0, dtype=np.float32)
    decoy = np.full((2, 48), 3.0, dtype=np.float32)
    cache.put_array(
        wave1_record(
            fingerprint=fingerprint,
            origins=origins,
            contract=contract,
            model_hash=hash_weight_matrix(weights),
            role=f"lightgbm_{KIND_ENSEMBLE}",
            versions=versions,
        ),
        ensemble,
    )
    cache.put_array(
        wave1_record(
            fingerprint=fingerprint,
            origins=origins,
            contract=contract,
            model_hash="different-weight-hash",
            role=f"lightgbm_{KIND_ENSEMBLE}",
            versions=versions,
        ),
        decoy,
    )
    loaded = load_wave1_ensemble(
        root, tables, origins, targets, dev, contract
    )
    assert np.array_equal(loaded, ensemble.astype(np.float64))
