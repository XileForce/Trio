"""Wave 2B multivariate LSTM / PatchTST screen.

Capacity, Optuna, and objective runs are sequential. Development path MAE
selects shared absolute models. Holdout is scored and is not a selection
input. Personal arrays stay under data_local and models_local.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from ml_research.evaluation import make_chronological_splits
from ml_research.ingest import load_processed_tables
from ml_research.phase17.lightgbm_trajectories import (
    select_bounded_origins,
    trajectory_targets,
)
from ml_research.phase17.neural_data import (
    delta_targets,
    last_observed_glucose,
    prepare_plain_glucose,
    prepare_typed_features,
)
from ml_research.phase17.neural_objectives import (
    ALL_INDICES,
    CLEAR_DEV_GAIN_MGDL,
    EXTENDED_MINUTES,
    HORIZON_STEPS,
    SHORT_MINUTES,
    WINDOW_ID,
    capacity_contrast,
    context_contrast,
    curve_diagnosis,
    endpoint_maes,
    finite_mae,
    inner_fit_val_indices,
    larger_tier_warranted,
    macro_mae,
    objective_indices,
    objective_loss_weights,
    score_prediction,
    select_best,
)
from ml_research.phase17.neural_trainer import (
    TrainConfig,
    amp_status,
    fit_model,
    predict_path,
    release_gpu,
)
from ml_research.phase17.provenance_cache import (
    ProvenanceCache,
    ProvenanceRecord,
    current_dependency_versions,
    hash_ordered_origins,
)
from ml_research.phase17.sequence_contract import (
    SEQUENCE_PREPROCESSING_VERSION,
    build_or_load_shared_sequence_cache,
)
from ml_research.phase17.typed_channels import (
    ModelSpec,
    architecture_contract,
    build_model,
    capacity_specs,
    plain_lstm_control,
    plain_patch_control,
    roles_for,
    value_flags,
)
from ml_research.privacy import assert_private_output_path
from ml_research.provenance import compute_dataset_fingerprint

WAVE_VERSION = "phase17_wave2b_v1"
TRIALS_PER_FAMILY = 24
MIN_COMPLETE_TRIALS = 8
MAX_FINISHED_TRIALS = 40
HPO_CONTEXTS = (96, 144, 288)
HPO_PATCHES = (8, 12, 16)
HPO_D_MODELS = (32, 48, 64, 96, 128)
HPO_LSTM_HIDDEN = (64, 128, 192, 256, 320)
HPO_LAYERS = (1, 2, 3)
HPO_DROPOUT = (0.0, 0.1, 0.2)
HPO_BATCH = (32, 64, 128)
SCREEN_EPOCHS = 30
SCREEN_PATIENCE = 5
LONG_EPOCHS = 50
LONG_PATIENCE = 8
SEED_ROBUSTNESS = (42, 7, 99)

Log = Callable[[str], None]


def hpo_search_space() -> dict[str, Any]:
    """Factors the staged study is allowed to change.

    Loss and normalization stay fixed here so the pruner compares one
    validation loss. Those two are paired probes after the study.
    """
    return {
        "shared": {
            "context": list(HPO_CONTEXTS),
            "dropout": list(HPO_DROPOUT),
            "learning_rate": "log_uniform_1e-4_3e-3",
            "weight_decay": "log_uniform_1e-6_1e-3",
            "batch_size": list(HPO_BATCH),
        },
        "lstm": {
            "hidden": list(HPO_LSTM_HIDDEN),
            "layers": list(HPO_LAYERS),
        },
        "patchtst": {
            "d_model": list(HPO_D_MODELS),
            "layers": list(HPO_LAYERS),
            "patch_size": list(HPO_PATCHES),
            "n_heads": [4],
        },
        "loss": "pinball_fixed",
        "normalization": "zscore_fixed",
        "trials_per_family": TRIALS_PER_FAMILY,
        "max_epochs": SCREEN_EPOCHS,
        "patience": SCREEN_PATIENCE,
        "pruner": "median",
    }


def _log(message: str) -> None:
    print(message, flush=True)


def _finite_endpoints(scored: dict[str, Any]) -> dict[str, float]:
    clean: dict[str, float] = {}
    for key, value in endpoint_maes(scored).items():
        if value is not None and math.isfinite(value):
            clean[key] = float(value)
    return clean


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, np.integer):
        value = int(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    dest = assert_private_output_path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _state_sha256(state: dict[str, torch.Tensor]) -> str:
    from ml_research.phase18.cache_contract import hash_torch_state

    return hash_torch_state(state)


def _config_sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class SequenceData:
    """In-memory slice. Timestamps stay here and out of the summary."""

    origins: np.ndarray
    targets: np.ndarray
    raw: dict[str, np.ndarray]
    names: dict[str, tuple[str, ...]]
    train: np.ndarray
    dev: np.ndarray
    hold: np.ndarray
    fit_index: np.ndarray
    val_index: np.ndarray
    fingerprint: str
    dependencies: dict[str, str]
    cache_hits: dict[str, bool] = field(default_factory=dict)
    cohort: dict[str, Any] = field(default_factory=dict)


def screen_config(**overrides: Any) -> TrainConfig:
    base = dict(
        seed=42,
        max_epochs=SCREEN_EPOCHS,
        patience=SCREEN_PATIENCE,
        batch_size=64,
        learning_rate=1e-3,
        weight_decay=1e-4,
        loss="pinball",
        use_bf16=True,
    )
    base.update(overrides)
    return TrainConfig(**base)


def transfer_spec(
    spec: ModelSpec,
    *,
    n_channels: int,
    flags: tuple[float, ...],
    horizon: int,
) -> ModelSpec:
    payload = spec.as_dict()
    payload["n_channels"] = int(n_channels)
    payload["is_value"] = list(flags)
    payload["horizon"] = int(horizon)
    return ModelSpec.from_dict(payload)


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def _peak_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)


def prepare_sequences(
    root: Path, log: Log = _log
) -> SequenceData:
    """Load the bounded slice and the cached context-288 tensors."""
    log("loading tables")
    tables = load_processed_tables(root / "data_local" / "processed")
    origins = select_bounded_origins(tables["cgm"]["event_utc"])
    targets = trajectory_targets(
        tables["cgm"]["event_utc"],
        tables["cgm"]["glucose_mgdl"],
        origins,
    )
    splits = make_chronological_splits(origins)
    finite = np.any(np.isfinite(targets), axis=1)
    train = splits.train_mask & finite
    dev = splits.cal_mask & finite
    hold = splits.holdout_mask & finite
    fit_index, val_index = inner_fit_val_indices(origins, train)
    cache = ProvenanceCache(root / "data_local" / "cache" / "phase17_wave2b")
    versions = current_dependency_versions()
    fingerprint = compute_dataset_fingerprint(tables)
    raw: dict[str, np.ndarray] = {}
    names: dict[str, tuple[str, ...]] = {}
    hits: dict[str, bool] = {}
    cohort: dict[str, Any] = {
        "n_origins": int(len(origins)),
        "n_train": int(np.sum(train)),
        "n_fit": int(len(fit_index)),
        "n_inner_val": int(len(val_index)),
        "n_dev": int(np.sum(dev)),
        "n_holdout": int(np.sum(hold)),
        "unique_days": int(len(np.unique(origins // 86400))),
        "span_days": round(float(origins[-1] - origins[0]) / 86400.0, 3),
        "window_id": WINDOW_ID,
        "context_cached": 288,
    }
    for contract in ("cgm_only", "contextual"):
        log(f"sequence cache {contract}")
        batch, hit = build_or_load_shared_sequence_cache(
            cache,
            tables,
            origins,
            contract=contract,
            context_len=288,
            availability_scenario="causal_cutoff",
            dependency_versions=versions,
            config_hashes={
                "wave": WAVE_VERSION,
                "context": "288",
                "role": "sequence_features",
            },
        )
        raw[contract] = np.asarray(batch.values, dtype=np.float32)
        names[contract] = tuple(batch.channel_names)
        hits[contract] = bool(hit)
        cohort[f"{contract}_n"] = int(
            np.sum(
                batch.cgm_only_mask
                if contract == "cgm_only"
                else batch.contextual_mask
            )
        )
        cohort[f"{contract}_channels"] = list(batch.channel_names)
        if contract == "cgm_only" and int(np.sum(batch.cgm_only_mask)) <= 0:
            raise RuntimeError("CGM-only cohort is empty.")
        if contract == "contextual" and int(np.sum(batch.contextual_mask)) <= 0:
            raise RuntimeError("Contextual cohort is empty.")
    return SequenceData(
        origins=origins,
        targets=np.asarray(targets, dtype=np.float64),
        raw=raw,
        names=names,
        train=train,
        dev=dev,
        hold=hold,
        fit_index=fit_index,
        val_index=val_index,
        fingerprint=fingerprint,
        dependencies=versions,
        cache_hits=hits,
        cohort=cohort,
    )


def _features_for(
    data: SequenceData,
    spec: ModelSpec,
    contract: str,
    method: str,
) -> tuple[np.ndarray, list[dict[str, Any]], Any]:
    raw = data.raw[contract]
    names = data.names[contract]
    if spec.encoder == "typed":
        features, stats, roles = prepare_typed_features(
            raw, names, data.fit_index, spec.context_length, method
        )
        return features, stats, roles
    if contract != "cgm_only":
        raw = data.raw["cgm_only"]
        names = data.names["cgm_only"]
    features, plain = prepare_plain_glucose(
        raw, data.fit_index, spec.context_length
    )
    roles = roles_for(("glucose", "glucose_observed"))
    return features, [plain], roles


def _head_targets(
    data: SequenceData,
    spec: ModelSpec,
    contract: str,
    indices: tuple[int, ...],
    target_mode: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    names = data.names[contract]
    raw = data.raw[contract]
    if spec.encoder != "typed":
        names = data.names["cgm_only"]
        raw = data.raw["cgm_only"]
    if target_mode == "absolute":
        return data.targets[:, list(indices)], None
    origin = last_observed_glucose(raw, names, spec.context_length)
    deltas = delta_targets(data.targets, origin)
    return deltas[:, list(indices)], origin


def train_spec(
    data: SequenceData,
    spec: ModelSpec,
    config: TrainConfig,
    *,
    contract: str,
    objective: str,
    target_mode: str,
    normalization: str,
    amp: str,
    run_id: str,
    log: Log = _log,
) -> tuple[dict[str, Any], torch.nn.Module, dict[str, Any], np.ndarray]:
    """Fit one graph and score development and holdout in mg/dL."""
    indices = objective_indices(objective)
    if spec.horizon != len(indices):
        raise ValueError(
            f"{run_id} head width {spec.horizon} != {len(indices)} outputs."
        )
    features, stats, roles = _features_for(
        data, spec, contract, normalization
    )
    head_y, origin = _head_targets(
        data, spec, contract, indices, target_mode
    )
    weights = objective_loss_weights(objective)
    net = build_model(spec)
    params = int(sum(item.numel() for item in net.parameters()))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    log(f"fit {run_id} params={params} context={spec.context_length}")
    net, info = fit_model(
        net,
        features,
        head_y,
        data.fit_index,
        data.val_index,
        config,
        weights,
        device=_device(),
        amp=amp,
    )
    pred = predict_path(
        net,
        features,
        info,
        indices,
        origin=origin,
        batch_size=config.batch_size,
        device=_device(),
    )
    runtime = time.perf_counter() - started
    dev_mae, dev_n = finite_mae(data.targets[data.dev], pred[data.dev])
    hold_mae, hold_n = finite_mae(data.targets[data.hold], pred[data.hold])
    train_mae, _train_n = finite_mae(
        data.targets[data.fit_index], pred[data.fit_index]
    )
    dev_scored = score_prediction(
        data.targets, pred, data.dev, contract, "dev_cal", indices
    )
    hold_scored = score_prediction(
        data.targets, pred, data.hold, contract, "holdout", indices
    )
    dev_ep = endpoint_maes(dev_scored)
    hold_ep = endpoint_maes(hold_scored)
    diagnosis = curve_diagnosis(
        info["curve"],
        train_mae,
        dev_mae,
        bool(info["stopped_early"]),
        int(info["epochs_ran"]),
        int(config.max_epochs),
    )
    contract_doc = architecture_contract(spec, roles, indices)
    contract_doc["standardization"] = stats
    contract_doc["target_center"] = info["target_center"]
    contract_doc["target_scale"] = info["target_scale"]
    contract_doc["target_mode"] = target_mode
    contract_doc["objective"] = objective
    contract_doc["normalization"] = normalization
    contract_doc["loss"] = config.loss
    contract_doc["parameter_count"] = params
    contract_doc["train"] = config.as_dict()
    record: dict[str, Any] = {
        "id": run_id,
        "status": "ok",
        "family": spec.family,
        "encoder": spec.encoder,
        "contract": contract,
        "tier": spec.tier,
        "objective": objective,
        "target_mode": target_mode,
        "normalization": normalization,
        "params": params,
        "spec": spec.as_dict(),
        "train": config.as_dict(),
        "seed": config.seed,
        "dev_path_mae": dev_mae,
        "holdout_path_mae": hold_mae,
        "holdout_used_for_selection": False,
        "selection_metric": "dev_path_mae",
        "source_data_fingerprint": data.fingerprint,
        "dev_n_points": dev_n,
        "holdout_n_points": hold_n,
        "dev_endpoints": dev_ep,
        "holdout_endpoints": hold_ep,
        "dev_macro_reported": macro_mae(dev_ep, (15, 30, 60, 120, 180, 240)),
        "dev_macro_short": macro_mae(dev_ep, SHORT_MINUTES),
        "dev_macro_extended": macro_mae(dev_ep, EXTENDED_MINUTES),
        "epochs_ran": info["epochs_ran"],
        "stopped_early": info["stopped_early"],
        "amp": info["amp"],
        "runtime_sec": round(runtime, 3),
        "peak_allocated_mb": round(_peak_mb(), 2),
        "diagnosis": diagnosis,
        "curve": info["curve"],
        "protocol_id": dev_scored["trajectory"].get("protocol_id"),
        "holdout_protocol_split": "holdout",
        "path_complete": len(indices) == HORIZON_STEPS,
        "wave_version": WAVE_VERSION,
    }
    info["channel_stats"] = stats
    info["roles"] = roles
    info["contract_doc"] = contract_doc
    info["prediction"] = pred
    log(
        f"done {run_id} dev_path={dev_mae:.3f} holdout_path={hold_mae:.3f} "
        f"epochs={info['epochs_ran']}"
    )
    return record, net, info, pred


def _save_run(
    root: Path,
    relative: str,
    net: torch.nn.Module,
    info: dict[str, Any],
    record: dict[str, Any],
) -> str:
    dest = assert_private_output_path(root / relative)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    state = net.state_dict()
    weight_hash = _state_sha256(state)
    doc = dict(info["contract_doc"])
    doc["weight_sha256"] = weight_hash
    torch.save(
        {
            "state_dict": {
                key: value.detach().cpu() for key, value in state.items()
            },
            "spec": record["spec"],
            "contract": doc,
        },
        dest / "model.pt",
    )
    (dest / "contract.json").write_text(
        json.dumps(_jsonable(doc), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    record["checkpoint"] = relative.replace("\\", "/")
    record["weight_sha256"] = weight_hash
    record["config_sha256"] = _config_sha256(doc)
    record["wave_version"] = WAVE_VERSION
    (dest / "record.json").write_text(
        json.dumps(_jsonable(record), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return weight_hash


def _saved_record(
    root: Path, relative: str, expected: Any
) -> dict[str, Any] | None:
    """Resume a finished run only when weights and configuration match."""
    from ml_research.phase18.cache_contract import resume_checkpoint

    return resume_checkpoint(
        root, relative, expected, loader=torch.load
    )


def _cache_split(
    cache: ProvenanceCache,
    data: SequenceData,
    record: dict[str, Any],
    prediction: np.ndarray,
    mask: np.ndarray,
    split_id: str,
) -> None:
    spec = ModelSpec.from_dict(record["spec"])
    origins = data.origins[mask]
    provenance = ProvenanceRecord(
        source_data_fingerprint=data.fingerprint,
        ordered_origins_sha256=hash_ordered_origins(origins),
        ordered_origins_count=int(len(origins)),
        preprocessing_version=SEQUENCE_PREPROCESSING_VERSION,
        availability_scenario="causal_cutoff",
        input_feature_contract=f"sequence_{record['contract']}",
        model_artifact_hash=str(record["weight_sha256"]),
        checkpoint_revision=WAVE_VERSION,
        context_length=int(spec.context_length),
        forecast_horizon_steps=48,
        forecast_horizon_minutes=240,
        numerical_precision="float32",
        dependency_versions=data.dependencies,
        config_hashes={
            "config": str(record["config_sha256"]),
            "split": split_id,
            "run": str(record["id"]),
        },
        artifact_role="predictions",
    )
    cache.put_array(provenance, np.asarray(prediction[mask], dtype=np.float32))


def _store(
    root: Path,
    data: SequenceData,
    relative: str,
    bundle: tuple[dict[str, Any], torch.nn.Module, dict[str, Any], np.ndarray],
    *,
    cache_predictions: bool,
) -> dict[str, Any]:
    record, net, info, pred = bundle
    _save_run(root, relative, net, info, record)
    if cache_predictions:
        cache = ProvenanceCache(
            root / "data_local" / "cache" / "phase17_wave2b"
        )
        _cache_split(cache, data, record, pred, data.dev, "dev_cal")
        _cache_split(cache, data, record, pred, data.hold, "holdout")
    info.pop("prediction", None)
    del net
    release_gpu()
    return record


def _oom_record(spec: ModelSpec, run_id: str, contract: str) -> dict[str, Any]:
    release_gpu()
    return {
        "id": run_id,
        "status": "oom",
        "family": spec.family,
        "contract": contract,
        "tier": spec.tier,
        "spec": spec.as_dict(),
        "dev_path_mae": None,
        "holdout_used_for_selection": False,
    }


def _run_saved(
    root: Path,
    data: SequenceData,
    spec: ModelSpec,
    config: TrainConfig,
    *,
    contract: str,
    objective: str,
    target_mode: str,
    normalization: str,
    amp: str,
    run_id: str,
    relative: str,
    cache_predictions: bool,
    log: Log,
) -> dict[str, Any]:
    from ml_research.phase18.cache_contract import CheckpointExpectation

    expected = CheckpointExpectation(
        wave_version=WAVE_VERSION,
        contract=contract,
        objective=objective,
        target_mode=target_mode,
        normalization=normalization,
        spec=spec.as_dict(),
        train=config.as_dict(),
        source_data_fingerprint=data.fingerprint,
    )
    saved = _saved_record(root, relative, expected)
    if saved is not None:
        log(f"reuse {run_id} dev_path={float(saved['dev_path_mae']):.3f}")
        return saved
    try:
        bundle = train_spec(
            data,
            spec,
            config,
            contract=contract,
            objective=objective,
            target_mode=target_mode,
            normalization=normalization,
            amp=amp,
            run_id=run_id,
            log=log,
        )
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        log(f"oom {run_id}")
        return _oom_record(spec, run_id, contract)
    return _store(
        root,
        data,
        relative,
        bundle,
        cache_predictions=cache_predictions,
    )


def run_capacity(
    root: Path,
    data: SequenceData,
    amp: str,
    log: Log = _log,
) -> dict[str, Any]:
    """Screen widths on contextual inputs, then the matched CGM controls."""
    rows: list[dict[str, Any]] = []
    gates: dict[str, Any] = {}
    for family in ("lstm", "patchtst"):
        flags = value_flags(roles_for(data.names["contextual"]))
        specs = capacity_specs(
            family, len(flags), flags, include_large=False
        )
        family_rows: list[dict[str, Any]] = []
        for spec in specs:
            run_id = f"capacity_{family}_{spec.tier}_contextual"
            record = _run_saved(
                root,
                data,
                spec,
                screen_config(),
                contract="contextual",
                objective="shared",
                target_mode="absolute",
                normalization="zscore",
                amp=amp,
                run_id=run_id,
                relative=f"models_local/phase17_wave2b/capacity/{run_id}",
                cache_predictions=True,
                log=log,
            )
            family_rows.append(record)
            rows.append(record)
        gate = larger_tier_warranted(
            [row for row in family_rows if row.get("status") == "ok"]
        )
        gates[family] = gate
        if gate.get("allowed"):
            large = capacity_specs(
                family, len(flags), flags, include_large=True
            )[-1]
            run_id = f"capacity_{family}_{large.tier}_contextual"
            rows.append(
                _run_saved(
                    root,
                    data,
                    large,
                    screen_config(),
                    contract="contextual",
                    objective="shared",
                    target_mode="absolute",
                    normalization="zscore",
                    amp=amp,
                    run_id=run_id,
                    relative=(
                        "models_local/phase17_wave2b/capacity/" + run_id
                    ),
                    cache_predictions=True,
                    log=log,
                )
            )
        else:
            log(f"skip 2M-5M {family}: {gate.get('reason')}")
    cgm_flags = value_flags(roles_for(data.names["cgm_only"]))
    matched = (
        ("lstm", "k60"),
        ("patchtst", "k130"),
    )
    for family, tier in matched:
        spec = next(
            item
            for item in capacity_specs(
                family, len(cgm_flags), cgm_flags, include_large=False
            )
            if item.tier == tier
        )
        run_id = f"capacity_{family}_{tier}_cgm_only"
        rows.append(
            _run_saved(
                root,
                data,
                spec,
                screen_config(),
                contract="cgm_only",
                objective="shared",
                target_mode="absolute",
                normalization="zscore",
                amp=amp,
                run_id=run_id,
                relative=f"models_local/phase17_wave2b/capacity/{run_id}",
                cache_predictions=True,
                log=log,
            )
        )
    for spec, name in (
        (plain_lstm_control(), "export_lstm_60k"),
        (plain_patch_control(), "export_patch_control"),
    ):
        rows.append(
            _run_saved(
                root,
                data,
                spec,
                screen_config(max_epochs=SCREEN_EPOCHS),
                contract="cgm_only",
                objective="shared",
                target_mode="absolute",
                normalization="zscore",
                amp=amp,
                run_id=name,
                relative=f"models_local/phase17_wave2b/controls/{name}",
                cache_predictions=True,
                log=log,
            )
        )
    return {"rows": rows, "large_tier_gate": gates}


def _trial_spec(
    trial: Any, family: str, n_channels: int, flags: tuple[float, ...]
) -> tuple[ModelSpec, TrainConfig]:
    context = int(trial.suggest_categorical("context", list(HPO_CONTEXTS)))
    dropout = float(trial.suggest_categorical("dropout", list(HPO_DROPOUT)))
    lr = float(trial.suggest_float("lr", 1e-4, 3e-3, log=True))
    wd = float(trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True))
    batch = int(trial.suggest_categorical("batch_size", list(HPO_BATCH)))
    if family == "lstm":
        layers = int(trial.suggest_int("layers", 1, 3))
        hidden = int(
            trial.suggest_categorical("hidden", list(HPO_LSTM_HIDDEN))
        )
        used_dropout = 0.0 if layers == 1 else dropout
        spec = ModelSpec(
            family="lstm",
            encoder="typed",
            n_channels=n_channels,
            context_length=context,
            horizon=48,
            hidden=hidden,
            n_layers=layers,
            dropout=used_dropout,
            is_value=flags,
            tier="hpo",
        )
    else:
        layers = int(trial.suggest_int("depth", 1, 3))
        d_model = int(
            trial.suggest_categorical("d_model", list(HPO_D_MODELS))
        )
        patch = int(trial.suggest_categorical("patch", list(HPO_PATCHES)))
        spec = ModelSpec(
            family="patchtst",
            encoder="typed",
            n_channels=n_channels,
            context_length=context,
            horizon=48,
            d_model=d_model,
            n_heads=4,
            n_layers=layers,
            patch_size=patch,
            dropout=dropout,
            is_value=flags,
            tier="hpo",
        )
    config = TrainConfig(
        seed=42,
        max_epochs=SCREEN_EPOCHS,
        patience=SCREEN_PATIENCE,
        batch_size=batch,
        learning_rate=lr,
        weight_decay=wd,
        loss="pinball",
        use_bf16=True,
    )
    return spec, config


def run_hpo(
    root: Path,
    data: SequenceData,
    amp: str,
    allow_large: dict[str, bool],
    log: Log = _log,
) -> dict[str, Any]:
    """24-trial median-pruned study per family. Objective is dev path MAE."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    db = assert_private_output_path(
        root / "data_local" / "hpo" / "phase17_wave2b.db"
    )
    db.parent.mkdir(parents=True, exist_ok=True)
    storage = "sqlite:///" + db.resolve().as_posix()
    flags = value_flags(roles_for(data.names["contextual"]))
    n_channels = len(flags)
    families: dict[str, Any] = {}
    for family in ("lstm", "patchtst"):
        from ml_research.phase18.cache_contract import (
            open_versioned_study,
            study_identity,
        )

        identity = study_identity(
            data_fingerprint=data.fingerprint,
            objective="dev_path_mae",
            search_space=hpo_search_space(),
            family=family,
            extra={"n_channels": n_channels, "horizon_steps": 48},
        )
        study = open_versioned_study(
            optuna,
            storage=storage,
            family=family,
            identity=identity,
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=5, n_warmup_steps=4
            ),
        )
        best_box: dict[str, Any] = {"mae": float("inf"), "number": None}

        def objective(trial: Any, family: str = family) -> float:
            spec, config = _trial_spec(trial, family, n_channels, flags)
            if (
                family == "lstm"
                and not allow_large[family]
                and spec.n_layers >= 3
                and spec.hidden >= 320
            ):
                raise optuna.TrialPruned()
            trial.set_user_attr("spec", spec.as_dict())
            trial.set_user_attr("train", config.as_dict())

            def on_epoch(
                epoch: int, val_loss: float, train_loss: float
            ) -> None:
                del train_loss
                if not math.isfinite(val_loss):
                    return
                trial.report(float(val_loss), step=int(epoch))
                if trial.should_prune():
                    raise optuna.TrialPruned()

            try:
                net = build_model(spec)
                features, _stats, _roles = _features_for(
                    data, spec, "contextual", "zscore"
                )
                head_y, _origin = _head_targets(
                    data, spec, "contextual", ALL_INDICES, "absolute"
                )
                net, info = fit_model(
                    net,
                    features,
                    head_y,
                    data.fit_index,
                    data.val_index,
                    config,
                    objective_loss_weights("shared"),
                    device=_device(),
                    amp=amp,
                    on_epoch=on_epoch,
                )
                pred = predict_path(
                    net,
                    features,
                    info,
                    ALL_INDICES,
                    origin=None,
                    batch_size=config.batch_size,
                    device=_device(),
                )
                mae, _count = finite_mae(
                    data.targets[data.dev], pred[data.dev]
                )
                dev_scored = score_prediction(
                    data.targets,
                    pred,
                    data.dev,
                    "contextual",
                    "dev_cal",
                    ALL_INDICES,
                )
                hold_scored = score_prediction(
                    data.targets,
                    pred,
                    data.hold,
                    "contextual",
                    "holdout",
                    ALL_INDICES,
                )
                train_mae, _train_n = finite_mae(
                    data.targets[data.fit_index], pred[data.fit_index]
                )
            except optuna.TrialPruned:
                log(f"hpo {family} trial {trial.number} pruned")
                raise
            except RuntimeError as exc:
                release_gpu()
                if "out of memory" in str(exc).lower():
                    log(f"hpo {family} trial {trial.number} oom")
                    raise optuna.TrialPruned() from exc
                raise
            finally:
                release_gpu()
            if not math.isfinite(mae):
                raise optuna.TrialPruned()
            trial.set_user_attr("epochs_ran", int(info["epochs_ran"]))
            trial.set_user_attr(
                "params",
                int(sum(item.numel() for item in net.parameters())),
            )
            trial.set_user_attr(
                "dev_endpoints", _finite_endpoints(dev_scored)
            )
            trial.set_user_attr(
                "holdout_endpoints", _finite_endpoints(hold_scored)
            )
            trial.set_user_attr(
                "holdout_path_mae",
                _jsonable(
                    finite_mae(data.targets[data.hold], pred[data.hold])[0]
                ),
            )
            trial.set_user_attr("curve", _jsonable(info["curve"]))
            trial.set_user_attr(
                "diagnosis",
                _jsonable(
                    curve_diagnosis(
                        info["curve"],
                        train_mae,
                        float(mae),
                        bool(info["stopped_early"]),
                        int(info["epochs_ran"]),
                        int(config.max_epochs),
                    )
                ),
            )
            log(f"hpo {family} trial {trial.number} dev_path={mae:.3f}")
            if mae < float(best_box["mae"]):
                best_box["mae"] = float(mae)
                best_box["number"] = int(trial.number)
                bundle = (
                    {
                        "id": f"hpo_{family}",
                        "status": "ok",
                        "family": family,
                        "encoder": "typed",
                        "contract": "contextual",
                        "tier": "hpo",
                        "objective": "shared",
                        "target_mode": "absolute",
                        "normalization": "zscore",
                        "params": int(trial.user_attrs["params"]),
                        "spec": spec.as_dict(),
                        "train": config.as_dict(),
                        "seed": 42,
                        "dev_path_mae": float(mae),
                        "holdout_path_mae": finite_mae(
                            data.targets[data.hold], pred[data.hold]
                        )[0],
                        "holdout_used_for_selection": False,
                        "selection_metric": "dev_path_mae",
                        "source_data_fingerprint": data.fingerprint,
                        "epochs_ran": int(info["epochs_ran"]),
                        "stopped_early": bool(info["stopped_early"]),
                        "amp": info["amp"],
                        "curve": info["curve"],
                        "trial_number": int(trial.number),
                    },
                    net,
                    {
                        "contract_doc": architecture_contract(
                            spec,
                            roles_for(data.names["contextual"]),
                            ALL_INDICES,
                        ),
                        "target_center": info["target_center"],
                        "target_scale": info["target_scale"],
                    },
                    pred,
                )
                # Fill standardization on the contract before save.
                _features, stats, roles = _features_for(
                    data, spec, "contextual", "zscore"
                )
                doc = architecture_contract(spec, roles, ALL_INDICES)
                doc["standardization"] = stats
                doc["target_center"] = info["target_center"]
                doc["target_scale"] = info["target_scale"]
                doc["target_mode"] = "absolute"
                doc["objective"] = "shared"
                doc["normalization"] = "zscore"
                doc["loss"] = "pinball"
                doc["parameter_count"] = int(trial.user_attrs["params"])
                doc["train"] = config.as_dict()
                bundle[2]["contract_doc"] = doc
                bundle[2]["roles"] = roles
                _store(
                    root,
                    data,
                    f"models_local/phase17_wave2b/hpo/{family}",
                    bundle,
                    cache_predictions=False,
                )
            del net
            release_gpu()
            return float(mae)

        finished = [
            trial for trial in study.trials if trial.state.is_finished()
        ]
        remaining = max(0, TRIALS_PER_FAMILY - len(finished))
        if remaining:
            study.optimize(objective, n_trials=remaining)
        complete = [
            trial
            for trial in study.trials
            if trial.state == optuna.trial.TrialState.COMPLETE
            and trial.value is not None
        ]
        guard = 0
        while len(complete) < MIN_COMPLETE_TRIALS and guard < 16:
            if len([t for t in study.trials if t.state.is_finished()]) >= (
                MAX_FINISHED_TRIALS
            ):
                break
            study.optimize(objective, n_trials=1)
            complete = [
                trial
                for trial in study.trials
                if trial.state == optuna.trial.TrialState.COMPLETE
                and trial.value is not None
            ]
            guard += 1
        if not complete:
            raise RuntimeError(f"Optuna {family} produced no complete trial.")
        best = min(complete, key=lambda trial: float(trial.value))
        ckpt = (
            root
            / "models_local"
            / "phase17_wave2b"
            / "hpo"
            / family
            / "model.pt"
        )
        if not ckpt.exists():
            payload = best.user_attrs.get("spec")
            train_payload = best.user_attrs.get("train")
            if not payload or not train_payload:
                raise RuntimeError(f"HPO {family} best trial has no spec.")
            log(f"refit hpo {family} trial {int(best.number)}")
            _run_saved(
                root,
                data,
                ModelSpec.from_dict(payload),
                TrainConfig(**train_payload),
                contract="contextual",
                objective="shared",
                target_mode="absolute",
                normalization="zscore",
                amp=amp,
                run_id=f"hpo_{family}",
                relative=f"models_local/phase17_wave2b/hpo/{family}",
                cache_predictions=False,
                log=log,
            )
        families[family] = {
            "n_finished": sum(
                trial.state.is_finished() for trial in study.trials
            ),
            "n_complete": len(complete),
            "n_pruned": sum(
                trial.state == optuna.trial.TrialState.PRUNED
                for trial in study.trials
            ),
            "best_dev_path_mae": float(best.value),
            "best_trial": int(best.number),
            "best_params": best.params,
            "best_spec": best.user_attrs.get("spec"),
            "best_train": best.user_attrs.get("train"),
            "best_dev_endpoints": best.user_attrs.get("dev_endpoints"),
            "best_holdout_endpoints": best.user_attrs.get(
                "holdout_endpoints"
            ),
            "best_holdout_path_mae": best.user_attrs.get("holdout_path_mae"),
            "best_parameter_count": best.user_attrs.get("params"),
            "best_diagnosis": best.user_attrs.get("diagnosis"),
            "best_curve": best.user_attrs.get("curve"),
            "storage": "data_local/hpo/phase17_wave2b.db",
            "pruner": "median",
            "selection_metric": "dev_path_mae",
            "holdout_used_for_selection": False,
        }
        log(
            f"hpo {family} best dev_path={float(best.value):.3f} "
            f"complete={len(complete)}"
        )
    return families


def run_probes(
    root: Path,
    data: SequenceData,
    amp: str,
    winner_spec: ModelSpec,
    winner_train: TrainConfig,
    family: str,
    log: Log = _log,
) -> list[dict[str, Any]]:
    """Paired loss, normalization, and duration checks on one architecture."""
    rows: list[dict[str, Any]] = []
    shared = dict(
        learning_rate=winner_train.learning_rate,
        weight_decay=winner_train.weight_decay,
        batch_size=winner_train.batch_size,
    )
    probes = (
        ("loss_mse", "zscore", screen_config(loss="mse", **shared)),
        ("loss_huber", "zscore", screen_config(loss="huber", **shared)),
        ("norm_robust", "robust", screen_config(**shared)),
        (
            "duration_long",
            "zscore",
            screen_config(
                max_epochs=LONG_EPOCHS,
                patience=LONG_PATIENCE,
                **shared,
            ),
        ),
    )
    for name, method, config in probes:
        spec = ModelSpec.from_dict(winner_spec.as_dict())
        run_id = f"probe_{family}_{name}"
        rows.append(
            _run_saved(
                root,
                data,
                spec,
                config,
                contract="contextual",
                objective="shared",
                target_mode="absolute",
                normalization=method,
                amp=amp,
                run_id=run_id,
                relative=f"models_local/phase17_wave2b/probes/{run_id}",
                cache_predictions=False,
                log=log,
            )
        )
    return rows


def run_objectives(
    root: Path,
    data: SequenceData,
    amp: str,
    spec: ModelSpec,
    config: TrainConfig,
    family: str,
    normalization: str,
    log: Log = _log,
) -> list[dict[str, Any]]:
    """Section 5 grid. Pinball on the winning widths.

    Shared absolute is skipped when the finalist is already pinball.
    Delta versus absolute uses the same inputs and the same mg/dL outcomes.
    """
    rows: list[dict[str, Any]] = []
    jobs: list[tuple[str, str, str]] = []
    for mode in ("short", "extended", "shared", "weighted"):
        for target_mode in ("absolute", "delta"):
            already_shared = config.loss == "pinball"
            if (
                mode == "shared"
                and target_mode == "absolute"
                and already_shared
            ):
                continue
            jobs.append(("contextual", mode, target_mode))
    jobs.append(("cgm_only", "shared", "delta"))
    for contract, mode, target_mode in jobs:
        flags = value_flags(roles_for(data.names[contract]))
        indices = objective_indices(mode)
        moved = transfer_spec(
            spec,
            n_channels=len(flags),
            flags=flags,
            horizon=len(indices),
        )
        moved_payload = moved.as_dict()
        moved_payload["tier"] = f"objective_{mode}_{target_mode}"
        moved = ModelSpec.from_dict(moved_payload)
        pinned = TrainConfig(**config.as_dict())
        pinned.loss = "pinball"
        run_id = f"objective_{family}_{contract}_{mode}_{target_mode}"
        rows.append(
            _run_saved(
                root,
                data,
                moved,
                pinned,
                contract=contract,
                objective=mode,
                target_mode=target_mode,
                normalization=normalization,
                amp=amp,
                run_id=run_id,
                relative=f"models_local/phase17_wave2b/objectives/{run_id}",
                cache_predictions=True,
                log=log,
            )
        )
    return rows


def run_seed_checks(
    root: Path,
    data: SequenceData,
    amp: str,
    spec: ModelSpec,
    config: TrainConfig,
    family: str,
    normalization: str,
    log: Log = _log,
) -> list[dict[str, Any]]:
    """Two extra seeds. Seed 42 remains the saved finalist."""
    rows: list[dict[str, Any]] = []
    for contract in ("contextual", "cgm_only"):
        flags = value_flags(roles_for(data.names[contract]))
        moved = transfer_spec(
            spec, n_channels=len(flags), flags=flags, horizon=48
        )
        for seed in SEED_ROBUSTNESS:
            if seed == 42:
                continue
            pinned = TrainConfig(**config.as_dict())
            pinned.seed = int(seed)
            run_id = f"seed_{family}_{contract}_{seed}"
            rows.append(
                _run_saved(
                    root,
                    data,
                    moved,
                    pinned,
                    contract=contract,
                    objective="shared",
                    target_mode="absolute",
                    normalization=normalization,
                    amp=amp,
                    run_id=run_id,
                    relative=f"models_local/phase17_wave2b/seeds/{run_id}",
                    cache_predictions=False,
                    log=log,
                )
            )
    return rows


def _shared_absolute(
    rows: list[dict[str, Any]], family: str
) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row.get("status") == "ok"
        and row.get("family") == family
        and row.get("contract") == "contextual"
        and row.get("objective") == "shared"
        and row.get("target_mode") == "absolute"
        and row.get("dev_path_mae") is not None
    ]


def _copy_finalist(root: Path, source: str, dest_rel: str) -> None:
    src = root / source
    dest = assert_private_output_path(root / dest_rel)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)


def _lightgbm(root: Path) -> dict[str, Any]:
    path = root / "data_local" / "reports" / "phase17_wave1" / "summary.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("window_id") != WINDOW_ID:
        raise RuntimeError("Wave 1 LightGBM summary is a different window.")
    rows = []
    for contract, kinds in payload["metrics"].items():
        for kind, body in kinds.items():
            rows.append(
                {
                    "family": "lightgbm",
                    "contract": contract,
                    "kind": kind,
                    "dev_endpoints": body["dev_mae"],
                    "holdout_endpoints": body["holdout_mae"],
                    "dev_path_mae": body["dev_trajectory_mae"],
                    "holdout_path_mae": body["holdout_trajectory_mae"],
                    "holdout_n": body["holdout_n"],
                    "source": "phase17_wave1_summary",
                    "reused": True,
                    "holdout_used_for_selection": False,
                    "primary_reference": kind == "independent_horizon",
                }
            )
    return {
        "window_id": payload["window_id"],
        "protocol_id": payload["protocol_id"],
        "rows": rows,
        "note": (
            "Reused Wave 1 direct trajectories on the same bounded origins. "
            "Eligibility ids differ from the sequence models, so these MAEs "
            "are a matched-origin reference rather than a protocol subtraction."
        ),
    }


def _contrasts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Architecture versus context, using the matched compact typed widths."""
    out: dict[str, Any] = {}
    for family, tier in (("lstm", "k60"), ("patchtst", "k130")):
        pair = {}
        for contract in ("cgm_only", "contextual"):
            matches = [
                row
                for row in rows
                if row.get("family") == family
                and row.get("tier") == tier
                and row.get("contract") == contract
                and row.get("status") == "ok"
            ]
            if matches:
                pair[contract] = float(matches[0]["dev_path_mae"])
        if len(pair) == 2:
            out[f"{family}_{tier}"] = context_contrast(
                pair["cgm_only"], pair["contextual"]
            )
            out[f"{family}_{tier}"]["dev_path_mae"] = pair
    for family in ("lstm", "patchtst"):
        family_rows = [
            row
            for row in rows
            if row.get("family") == family
            and row.get("contract") == "contextual"
            and row.get("status") == "ok"
            and str(row.get("id", "")).startswith("capacity_")
        ]
        if len(family_rows) >= 2:
            ordered = sorted(family_rows, key=lambda row: int(row["params"]))
            out[f"{family}_capacity"] = capacity_contrast(
                float(ordered[0]["dev_path_mae"]),
                float(ordered[-1]["dev_path_mae"]),
            )
    return out


def _public_row(row: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "id",
        "status",
        "family",
        "encoder",
        "contract",
        "tier",
        "objective",
        "target_mode",
        "normalization",
        "params",
        "seed",
        "dev_path_mae",
        "holdout_path_mae",
        "holdout_used_for_selection",
        "dev_endpoints",
        "holdout_endpoints",
        "dev_macro_short",
        "dev_macro_extended",
        "dev_macro_reported",
        "path_complete",
        "epochs_ran",
        "stopped_early",
        "amp",
        "runtime_sec",
        "peak_allocated_mb",
        "diagnosis",
        "kind",
        "reused",
        "primary_reference",
        "checkpoint",
        "weight_sha256",
        "spec",
        "train",
    )
    return {key: row[key] for key in keep if key in row}


def run_wave2b(root: Path, log: Log = _log) -> dict[str, Any]:
    """Execute the full Wave 2B screen and write the private summary."""
    started = time.perf_counter()
    stages: dict[str, float] = {}
    summary_path = (
        root / "data_local" / "reports" / "phase17_wave2b" / "summary.json"
    )
    tick = time.perf_counter()
    device = _device()
    amp_info = amp_status(device)
    amp = str(amp_info["mode"])
    log(f"amp {amp_info}")
    data = prepare_sequences(root, log)
    stages["prepare"] = round(time.perf_counter() - tick, 3)
    tick = time.perf_counter()
    lightgbm = _lightgbm(root)
    stages["lightgbm_reuse"] = round(time.perf_counter() - tick, 3)
    tick = time.perf_counter()
    capacity = run_capacity(root, data, amp, log)
    stages["capacity"] = round(time.perf_counter() - tick, 3)
    tick = time.perf_counter()
    allow_large = {
        family: bool(capacity["large_tier_gate"][family].get("allowed"))
        for family in ("lstm", "patchtst")
    }
    hpo = run_hpo(root, data, amp, allow_large, log)
    stages["hpo"] = round(time.perf_counter() - tick, 3)

    probe_rows: list[dict[str, Any]] = []
    objective_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    finalists: dict[str, Any] = {}
    tick = time.perf_counter()
    for family in ("lstm", "patchtst"):
        pool = _shared_absolute(capacity["rows"], family)
        hpo_spec = ModelSpec.from_dict(hpo[family]["best_spec"])
        hpo_train = TrainConfig(**hpo[family]["best_train"])
        # The HPO checkpoint is the zscore pinball shared run.
        hpo_row = {
            "id": f"hpo_{family}",
            "status": "ok",
            "family": family,
            "encoder": "typed",
            "contract": "contextual",
            "tier": "hpo",
            "objective": "shared",
            "target_mode": "absolute",
            "normalization": "zscore",
            "params": int(hpo[family].get("best_parameter_count") or 0),
            "spec": hpo_spec.as_dict(),
            "train": hpo_train.as_dict(),
            "seed": 42,
            "dev_path_mae": float(hpo[family]["best_dev_path_mae"]),
            "holdout_path_mae": hpo[family].get("best_holdout_path_mae"),
            "dev_endpoints": hpo[family].get("best_dev_endpoints"),
            "holdout_endpoints": hpo[family].get("best_holdout_endpoints"),
            "diagnosis": hpo[family].get("best_diagnosis"),
            "curve": hpo[family].get("best_curve"),
            "holdout_used_for_selection": False,
            "checkpoint": f"models_local/phase17_wave2b/hpo/{family}",
        }
        release_gpu()
        pool.append(hpo_row)
        pre_probe = select_best(pool)
        probe_spec = ModelSpec.from_dict(pre_probe["spec"])
        probe_train = TrainConfig(**pre_probe["train"])
        family_probes = run_probes(
            root, data, amp, probe_spec, probe_train, family, log
        )
        probe_rows.extend(family_probes)
        pool.extend(family_probes)
        winner = select_best(pool)
        winner_spec = ModelSpec.from_dict(winner["spec"])
        winner_train = TrainConfig(**winner["train"])
        dest = f"models_local/phase17_wave2b/finalists/{family}/contextual"
        if winner.get("checkpoint"):
            _copy_finalist(root, str(winner["checkpoint"]), dest)
        else:
            raise RuntimeError(f"{family} winner has no checkpoint.")
        cgm_flags = value_flags(roles_for(data.names["cgm_only"]))
        cgm_spec = transfer_spec(
            winner_spec,
            n_channels=len(cgm_flags),
            flags=cgm_flags,
            horizon=48,
        )
        cgm_record = _run_saved(
            root,
            data,
            cgm_spec,
            winner_train,
            contract="cgm_only",
            objective="shared",
            target_mode="absolute",
            normalization=str(winner.get("normalization", "zscore")),
            amp=amp,
            run_id=f"finalist_{family}_cgm_only",
            relative=f"models_local/phase17_wave2b/finalists/{family}/cgm_only",
            cache_predictions=True,
            log=log,
        )
        finalists[family] = {
            "contextual_source": winner.get("id"),
            "contextual_checkpoint": dest,
            "contextual_dev_path_mae": winner.get("dev_path_mae"),
            "contextual_spec": winner_spec.as_dict(),
            "contextual_train": winner_train.as_dict(),
            "normalization": winner.get("normalization", "zscore"),
            "cgm_only": _public_row(cgm_record),
            "holdout_used_for_selection": False,
        }
        objective_rows.extend(
            run_objectives(
                root,
                data,
                amp,
                winner_spec,
                winner_train,
                family,
                str(winner.get("normalization", "zscore")),
                log,
            )
        )
        seed_rows.extend(
            run_seed_checks(
                root,
                data,
                amp,
                winner_spec,
                winner_train,
                family,
                str(winner.get("normalization", "zscore")),
                log,
            )
        )
    stages["probes_objectives_seeds_finalists"] = round(
        time.perf_counter() - tick, 3
    )
    contrasts = _contrasts(capacity["rows"])
    named = {key: value for key, value in stages.items()}
    bottleneck = max(named, key=lambda name: named[name])
    summary = {
        "version": WAVE_VERSION,
        "window_id": WINDOW_ID,
        "protocol_id": "previously_inspected_development",
        "not_comparable_with": [
            "phase15_exhaustive_historical",
            "phase16_stride6_historical",
            "genuine_future_observations",
        ],
        "selection_metric": "dev_path_mae",
        "holdout_used_for_selection": False,
        "clear_dev_gain_mgdl": CLEAR_DEV_GAIN_MGDL,
        "amp": amp_info,
        "cohort": data.cohort,
        "cache_hits": data.cache_hits,
        "lightgbm": lightgbm,
        "capacity": capacity,
        "hpo": hpo,
        "hpo_search_space": hpo_search_space(),
        "probes": probe_rows,
        "objectives": objective_rows,
        "seeds": seed_rows,
        "finalists": finalists,
        "contrasts": contrasts,
        "stage_seconds": stages,
        "bottleneck_stage": bottleneck,
        "wall_seconds": round(time.perf_counter() - started, 3),
        "device": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "cpu"
        ),
    }
    _write_json(summary_path, summary)
    log(f"wrote summary bottleneck={bottleneck}")
    return summary


def public_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Aggregate view safe to print. Curves and scale stats stay on disk."""
    def rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [_public_row(item) for item in items]

    return {
        "version": summary["version"],
        "window_id": summary["window_id"],
        "protocol_id": summary["protocol_id"],
        "not_comparable_with": summary["not_comparable_with"],
        "selection_metric": summary["selection_metric"],
        "holdout_used_for_selection": False,
        "amp": summary["amp"],
        "cohort": summary["cohort"],
        "lightgbm": summary["lightgbm"],
        "capacity_gate": summary["capacity"]["large_tier_gate"],
        "capacity_rows": rows(summary["capacity"]["rows"]),
        "hpo": {
            family: {
                key: value
                for key, value in body.items()
                if key != "best_curve"
            }
            for family, body in summary["hpo"].items()
        },
        "probes": rows(summary["probes"]),
        "objectives": rows(summary["objectives"]),
        "seeds": rows(summary["seeds"]),
        "finalists": summary["finalists"],
        "contrasts": summary["contrasts"],
        "stage_seconds": summary["stage_seconds"],
        "bottleneck_stage": summary["bottleneck_stage"],
        "wall_seconds": summary["wall_seconds"],
        "device": summary["device"],
    }
