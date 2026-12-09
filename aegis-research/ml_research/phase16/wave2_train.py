"""Wave 2 screens: compact sequence models, Chronos sizes, Chronos-2.

Jobs run one at a time. The frozen holdout is not built. Personal
timestamps are not written to the summary.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml_research.foundation.calibration import ChronosPersonalCalibrator
from ml_research.foundation.chronos3 import (
    CHRONOS3_MINI_REVISION,
    CHRONOS3_MINI_WEIGHTS_SHA256,
)
from ml_research.ingest import load_processed_tables
from ml_research.manifest import sha256_file
from ml_research.models import LightGBMForecaster
from ml_research.phase16.challengers import (
    CHRONOS2_120M_REVISION,
    CHRONOS2_SMALL_REVISION,
    CHRONOS3_BASE_REVISION,
    CHRONOS3_SMALL_REVISION,
    CHRONOS3_TINY_REVISION,
    register_chronos3_base,
    register_wave2_challengers,
    small_shows_scaling_gain,
)
from ml_research.phase16.chronos2_causal import (
    CausalChronos2Task,
    chronos2_fit_audit,
    predict_call_kwargs,
)
from ml_research.phase16.chronos2_fit import LoRAGuardError, fit_locked_chronos2
from ml_research.phase16.framework import ForecastTrajectory
from ml_research.phase16.gpu_run import GpuRun, release_cuda
from ml_research.phase16.incumbents import build_incumbent_registry
from ml_research.phase16.screen_data import (
    assert_no_personal_markers,
    build_cgm_windows,
    candidate_origins,
    damped_path,
    endpoint_scores,
    history_mask,
    last_observed,
    persistence_path,
    recency_weights,
    relative_age_days,
    split_origins,
    subsample,
    sufficiency,
    write_private_json,
)
from ml_research.phase16.sequence_challengers import (
    CompactLSTMForecaster,
    CompactPatchTSTForecaster,
    SequenceFitConfig,
    pack_channels,
)
from ml_research.phase16.trajectories import evaluate_forecast_trajectory
from ml_research.privacy import assert_private_output_path
from ml_research.regimes import classify_cutoffs_by_regime

CONTEXT = 288
HORIZON = 48
STEP = 5
PROTECTED = (
    "data_local/freeze/phase15_epoch",
    "models_local/frozen_phase1_3",
    "models_local/frozen_phase1_4",
    "data_local/cache/chronos3",
    "data_local/cache/phase15_dev",
)


def _root() -> Path:
    return Path(__file__).resolve().parents[2]


def _dirs() -> tuple[Path, Path, Path]:
    root = _root()
    report = assert_private_output_path(
        root / "data_local" / "reports" / "phase16_wave2"
    )
    models = assert_private_output_path(root / "models_local" / "phase16_wave2")
    cache = assert_private_output_path(
        root / "data_local" / "cache" / "phase16_wave2"
    )
    report.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    return report, models, cache


def _protected_counts(root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for rel in PROTECTED:
        path = root / rel
        if not path.exists():
            counts[rel] = -1
            continue
        counts[rel] = sum(1 for item in path.rglob("*") if item.is_file())
    return counts


def _save(path: Path, summary: dict[str, Any]) -> None:
    assert_no_personal_markers(summary)
    write_private_json(path, summary)


def _load_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"stages": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _suffix(
    history: np.ndarray, observed: np.ndarray, length: int
) -> tuple[np.ndarray, np.ndarray]:
    return history[:, -length:], observed[:, -length:]


def _rows_ok(observed: np.ndarray, labels: np.ndarray) -> np.ndarray:
    recent = observed[:, -12:].sum(axis=1) >= 6
    primary = np.isfinite(labels[:, 5]) & np.isfinite(labels[:, 11])
    return recent & primary


def build_bundle(cache: Path) -> dict[str, Any]:
    """Causal CGM windows. Holdout origins are counted and discarded."""
    pointer = cache / "bundle.npz"
    meta_path = cache / "bundle_meta.json"
    if pointer.exists() and meta_path.exists():
        stored = np.load(pointer, allow_pickle=True)
        if "origins" in stored.files:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return {
                "history": stored["history"],
                "observed": stored["observed"],
                "labels": stored["labels"],
                "split": stored["split"],
                "age_days": stored["age_days"],
                "regime": stored["regime"],
                "origins": stored["origins"],
                "meta": meta,
            }
        stored.close()
    tables = load_processed_tables(_root() / "data_local" / "processed")
    events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    origins = candidate_origins(
        events, context_length=CONTEXT, horizon=HORIZON, stride=6
    )
    parts = split_origins(
        origins,
        lookback_hours=CONTEXT * STEP / 60.0,
        horizon_hours=HORIZON * STEP / 60.0,
    )
    train = subsample(parts["train"], 2000)
    dev = subsample(parts["dev"], 600)
    chosen = np.concatenate([train, dev])
    split = np.concatenate(
        [
            np.zeros(train.shape[0], dtype=np.int8),
            np.ones(dev.shape[0], dtype=np.int8),
        ]
    )
    history, observed, labels = build_cgm_windows(
        tables, chosen, context_length=CONTEXT, horizon=HORIZON
    )
    age = relative_age_days(chosen, int(dev[0]))
    regime = classify_cutoffs_by_regime(chosen, tables)
    keep = _rows_ok(observed, labels)
    payload = {
        "history": history[keep],
        "observed": observed[keep],
        "labels": labels[keep],
        "split": split[keep],
        "age_days": age[keep].astype(np.float32),
        "regime": np.asarray(regime[keep], dtype=str),
        "origins": np.asarray(chosen[keep], dtype=np.int64),
    }
    np.savez(pointer, **payload)
    meta = {
        "context_length": CONTEXT,
        "horizon": HORIZON,
        "stride_steps": 6,
        "n_train": int(np.sum(payload["split"] == 0)),
        "n_dev": int(np.sum(payload["split"] == 1)),
        "n_holdout_excluded": int(parts["n_holdout_excluded"]),
        "n_purged": int(parts["n_purged"]),
        "holdout_built": False,
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    payload["meta"] = meta
    return payload


def _public_error(exc: BaseException) -> str:
    text = str(exc).replace("\\", "/")
    lowered = text.lower()
    if "c:/users/" in lowered or "/users/" in lowered:
        return type(exc).__name__
    return text[:500]


def _index(split: np.ndarray, value: int) -> np.ndarray:
    return np.flatnonzero(np.asarray(split) == value)


def _score_path(
    name: str,
    labels: np.ndarray,
    point: np.ndarray,
    low: np.ndarray | None,
    high: np.ndarray | None,
) -> dict[str, Any]:
    endpoints = endpoint_scores(labels, point)
    traj = ForecastTrajectory(
        model_id=name,
        step_minutes=5,
        kind="joint_sequence",
        point=point,
        lo=low,
        hi=high,
        validated_joint=True,
    )
    detail = evaluate_forecast_trajectory(labels, traj)
    for key in ("per_step_mae", "per_step_rmse"):
        values = detail.get(key)
        if isinstance(values, list):
            detail[key] = [round(float(item), 4) for item in values]
    horizons = {}
    for key, block in (detail.get("horizons") or {}).items():
        if not isinstance(block, dict):
            continue
        horizons[key] = {
            item: block.get(item)
            for item in (
                "status",
                "mae",
                "rmse",
                "horizon_bias",
                "integrated_trajectory_error",
                "turning_point_value_mae",
                "turning_point_time_error_min",
                "trend_accuracy",
                "interval_min_mae",
                "interval_max_mae",
                "interval_coverage",
                "trajectory_consistency",
            )
        }
    detail["horizons"] = horizons
    return {"endpoints": endpoints, "trajectory": detail}


def _fit_sequence(
    kind: str,
    config: SequenceFitConfig,
    history: np.ndarray,
    observed: np.ndarray,
    labels: np.ndarray,
    rows: np.ndarray,
    weights: np.ndarray | None = None,
    on_epoch: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    features = pack_channels(
        *_suffix(history[rows], observed[rows], config.context_length)
    )
    target = labels[rows, : config.horizon]
    model_cls = (
        CompactLSTMForecaster if kind == "lstm" else CompactPatchTSTForecaster
    )
    model = model_cls(config)
    w = None if weights is None else weights[rows]
    with GpuRun(int(rows.shape[0])) as run:
        model.fit(features, target, sample_weight=w, on_epoch=on_epoch)
    info = {
        "gpu": run.record,
        "epochs_ran": model.epochs_ran,
        "stopped_early": model.stopped_early,
        "best_val": None
        if model.best_val == float("inf")
        else round(model.best_val, 5),
        "config": {
            "context_length": config.context_length,
            "horizon": config.horizon,
            "hidden": config.hidden,
            "n_layers": config.n_layers,
            "patch_size": config.patch_size,
            "d_model": config.d_model,
            "n_heads": config.n_heads,
            "channel_independent": config.channel_independent,
            "learning_rate": config.learning_rate,
            "seed": config.seed,
        },
    }
    return model, info


def _predict_sequence(
    model: Any, history: np.ndarray, observed: np.ndarray, rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = pack_channels(
        *_suffix(history[rows], observed[rows], model.config.context_length)
    )
    with GpuRun(int(rows.shape[0])) as run:
        point, low, high, _quantiles = model.predict_quantiles(features)
    model.predict_gpu = run.record
    return point, low, high


def run_tier0(bundle: dict[str, Any]) -> dict[str, Any]:
    train = _index(bundle["split"], 0)[:32]
    dev = _index(bundle["split"], 1)[:16]
    out: dict[str, Any] = {}
    for kind in ("lstm", "patchtst"):
        cfg = SequenceFitConfig(
            max_epochs=1,
            patience=1,
            batch_size=16,
            context_length=36,
            horizon=12,
            hidden=8,
            n_layers=1,
            d_model=16,
            n_heads=4,
            patch_size=12,
            use_bf16=False,
        )
        model, info = _fit_sequence(
            kind,
            cfg,
            bundle["history"],
            bundle["observed"],
            bundle["labels"],
            train,
        )
        point, low, high = _predict_sequence(
            model, bundle["history"], bundle["observed"], dev
        )
        info["dev"] = _score_path(
            kind, bundle["labels"][dev, :12], point, low, high
        )
        info["predict_gpu"] = model.predict_gpu
        out[kind] = info
        del model
        release_cuda()
    out["status"] = "complete"
    return out


def _tier2_configs() -> list[tuple[str, SequenceFitConfig]]:
    common = dict(
        max_epochs=10, patience=4, batch_size=64, horizon=HORIZON, seed=42
    )
    return [
        (
            "lstm",
            SequenceFitConfig(
                n_layers=1, hidden=32, context_length=144, **common
            ),
        ),
        (
            "lstm",
            SequenceFitConfig(
                n_layers=2, hidden=32, context_length=144, **common
            ),
        ),
        (
            "lstm",
            SequenceFitConfig(
                n_layers=1, hidden=64, context_length=96, **common
            ),
        ),
        (
            "patchtst",
            SequenceFitConfig(
                context_length=144,
                patch_size=16,
                d_model=32,
                n_layers=2,
                n_heads=4,
                channel_independent=False,
                **common,
            ),
        ),
        (
            "patchtst",
            SequenceFitConfig(
                context_length=144,
                patch_size=8,
                d_model=32,
                n_layers=2,
                n_heads=4,
                channel_independent=True,
                **common,
            ),
        ),
        (
            "patchtst",
            SequenceFitConfig(
                context_length=288,
                patch_size=16,
                d_model=48,
                n_layers=1,
                n_heads=4,
                channel_independent=False,
                **common,
            ),
        ),
    ]


def _mae60(scored: dict[str, Any]) -> float:
    row = (scored.get("endpoints") or {}).get("min_60") or {}
    if row.get("status") != "SCORED":
        return 1e9
    return float(row["mae"])


def run_tier2(bundle: dict[str, Any], models: Path) -> dict[str, Any]:
    train = _index(bundle["split"], 0)
    dev = _index(bundle["split"], 1)
    rows: list[dict[str, Any]] = []
    best: dict[str, Any] = {"lstm": None, "patchtst": None}
    for kind, cfg in _tier2_configs():
        model, info = _fit_sequence(
            kind,
            cfg,
            bundle["history"],
            bundle["observed"],
            bundle["labels"],
            train,
        )
        point, low, high = _predict_sequence(
            model, bundle["history"], bundle["observed"], dev
        )
        scored = _score_path(kind, bundle["labels"][dev], point, low, high)
        record = {**info, "dev": scored, "predict_gpu": model.predict_gpu}
        rows.append(record)
        winner = best[kind]
        if winner is None or _mae60(scored) < _mae60(winner["dev"]):
            best[kind] = record
            torch.save(model.state_payload(), models / f"{kind}_tier2.pt")
        del model
        release_cuda()
    return {"runs": rows, "status": "complete"}


def run_tier3(bundle: dict[str, Any], models: Path) -> dict[str, Any]:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    db = assert_private_output_path(
        _root() / "data_local" / "hpo" / "phase16_wave2.db"
    )
    db.parent.mkdir(parents=True, exist_ok=True)
    storage = "sqlite:///" + db.resolve().as_posix()
    from ml_research.phase17.provenance_cache import hash_ordered_origins
    from ml_research.phase18.cache_contract import (
        open_versioned_study,
        study_identity,
    )

    train = _index(bundle["split"], 0)
    dev = _index(bundle["split"], 1)
    out: dict[str, Any] = {}
    for kind in ("lstm", "patchtst"):
        identity = study_identity(
            data_fingerprint=hash_ordered_origins(
                np.asarray(bundle["origins"], dtype=np.int64)
            ),
            objective="tier3_dev_min_60",
            search_space={
                "context": [96, 144, 288],
                "lr": "log_1e-4_3e-3",
                "lstm_hidden": [16, 32, 64],
                "lstm_layers": [1, 2],
                "dropout": [0.0, 0.1],
                "patch": [8, 16],
                "d_model": [32, 64],
                "depth": [1, 2],
                "channel_independent": [False, True],
                "pruner": "hyperband_4_8_3",
                "max_epochs": 8,
                "patience": 4,
            },
            family=kind,
        )
        study = open_versioned_study(
            optuna,
            storage=storage,
            family=kind,
            identity=identity,
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.HyperbandPruner(
                min_resource=4, max_resource=8, reduction_factor=3
            ),
        )

        def objective(trial: optuna.Trial, family: str = kind) -> float:
            context = trial.suggest_categorical("context", [96, 144, 288])
            lr = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
            if family == "lstm":
                cfg = SequenceFitConfig(
                    seed=42,
                    max_epochs=8,
                    patience=4,
                    batch_size=64,
                    context_length=context,
                    horizon=HORIZON,
                    hidden=trial.suggest_categorical("hidden", [16, 32, 64]),
                    n_layers=trial.suggest_int("layers", 1, 2),
                    dropout=trial.suggest_categorical("dropout", [0.0, 0.1]),
                    learning_rate=lr,
                )
            else:
                patch = trial.suggest_categorical("patch", [8, 16])
                if context % patch != 0:
                    raise optuna.TrialPruned()
                cfg = SequenceFitConfig(
                    seed=42,
                    max_epochs=8,
                    patience=4,
                    batch_size=64,
                    context_length=context,
                    horizon=HORIZON,
                    patch_size=patch,
                    d_model=trial.suggest_categorical("d_model", [32, 64]),
                    n_layers=trial.suggest_int("depth", 1, 2),
                    n_heads=4,
                    channel_independent=trial.suggest_categorical(
                        "channel_independent", [False, True]
                    ),
                    learning_rate=lr,
                )

            def on_epoch(epoch: int, value: float) -> None:
                trial.report(value, step=epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            model, _info = _fit_sequence(
                family,
                cfg,
                bundle["history"],
                bundle["observed"],
                bundle["labels"],
                train,
                on_epoch=on_epoch,
            )
            point, _low, _high = _predict_sequence(
                model, bundle["history"], bundle["observed"], dev
            )
            scored = endpoint_scores(bundle["labels"][dev], point)
            del model
            release_cuda()
            row = scored.get("min_60") or {}
            if row.get("status") != "SCORED":
                return 1e9
            return float(row["mae"])

        finished = [t for t in study.trials if t.state.is_finished()]
        remaining = max(0, 12 - len(finished))
        if remaining:
            study.optimize(objective, n_trials=remaining, catch=(RuntimeError,))
        complete = [
            t
            for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE
        ]
        best = min(complete, key=lambda t: t.value) if complete else None
        out[kind] = {
            "n_complete": len(complete),
            "n_pruned": sum(
                t.state == optuna.trial.TrialState.PRUNED for t in study.trials
            ),
            "best_mae_60": None
            if best is None
            else round(float(best.value), 4),
            "best_params": None if best is None else best.params,
            "storage": "data_local/hpo/phase16_wave2.db",
            "pruner": "hyperband",
            "seed": 42,
        }
        if best is not None:
            out[kind]["refit"] = _refit_best(kind, best.params, bundle, models)
    out["status"] = "complete"
    return out


def _config_from_params(kind: str, params: dict[str, Any]) -> SequenceFitConfig:
    context = int(params["context"])
    lr = float(params["lr"])
    if kind == "lstm":
        return SequenceFitConfig(
            seed=42,
            max_epochs=6,
            patience=2,
            batch_size=64,
            context_length=context,
            horizon=HORIZON,
            hidden=int(params["hidden"]),
            n_layers=int(params["layers"]),
            dropout=float(params["dropout"]),
            learning_rate=lr,
        )
    return SequenceFitConfig(
        seed=42,
        max_epochs=6,
        patience=2,
        batch_size=64,
        context_length=context,
        horizon=HORIZON,
        patch_size=int(params["patch"]),
        d_model=int(params["d_model"]),
        n_layers=int(params["depth"]),
        n_heads=4,
        channel_independent=bool(params["channel_independent"]),
        learning_rate=lr,
    )


def _refit_best(
    kind: str, params: dict[str, Any], bundle: dict[str, Any], models: Path
) -> dict[str, Any]:
    cfg = _config_from_params(kind, params)
    train = _index(bundle["split"], 0)
    dev = _index(bundle["split"], 1)
    model, info = _fit_sequence(
        kind,
        cfg,
        bundle["history"],
        bundle["observed"],
        bundle["labels"],
        train,
    )
    point, low, high = _predict_sequence(
        model, bundle["history"], bundle["observed"], dev
    )
    torch.save(model.state_payload(), models / f"{kind}_tier3.pt")
    scored = _score_path(kind, bundle["labels"][dev], point, low, high)
    payload = {
        **info,
        "dev": scored,
        "checkpoint": f"models_local/phase16_wave2/{kind}_tier3.pt",
    }
    del model
    release_cuda()
    return payload


def _tabular_features(history: np.ndarray, observed: np.ndarray) -> np.ndarray:
    window, mask = _suffix(history, observed, 144)
    last = last_observed(window, mask)
    tail = np.where(mask[:, -12:] > 0, window[:, -12:], np.nan)
    mean = np.nanmean(tail, axis=1)
    std = np.nanstd(tail, axis=1)
    roc = np.full(window.shape[0], np.nan)
    for i in range(window.shape[0]):
        idx = np.flatnonzero(mask[i])
        if idx.size >= 4:
            roc[i] = (window[i, idx[-1]] - window[i, idx[-4]]) / 3.0
        elif idx.size:
            roc[i] = 0.0
    frac = mask.mean(axis=1)
    return np.column_stack([last, mean, std, roc, frac]).astype(np.float64)


def run_baselines(bundle: dict[str, Any]) -> dict[str, Any]:
    dev = _index(bundle["split"], 1)
    train = _index(bundle["split"], 0)
    labels = bundle["labels"]
    hist = bundle["history"][dev]
    obs = bundle["observed"][dev]
    persist = persistence_path(hist, obs, HORIZON)
    damped = damped_path(hist, obs, HORIZON)
    band = 20.0
    out = {
        "persistence": _score_path(
            "persistence", labels[dev], persist, persist - band, persist + band
        ),
        "damped_linear_trend": _score_path(
            "damped_linear_trend",
            labels[dev],
            damped,
            damped - band,
            damped + band,
        ),
    }
    x = _tabular_features(bundle["history"], bundle["observed"])
    endpoints: dict[str, Any] = {}
    for minute, step in ((30, 5), (60, 11), (120, 23), (180, 35), (240, 47)):
        y = labels[:, step]
        fit_ok = np.isfinite(y[train]) & np.isfinite(x[train, 0])
        model = LightGBMForecaster(
            name=f"matched_{minute}", n_estimators=80, learning_rate=0.05
        )
        model.fit(x[train][fit_ok], y[train][fit_ok])
        point, _lo, _hi = model.predict_quantiles(x[dev])
        err = point - y[dev]
        ok = np.isfinite(err)
        endpoints[f"min_{minute}"] = {
            "status": "SCORED" if np.any(ok) else "INSUFFICIENT_DATA",
            "n": int(np.sum(ok)),
            "mae": round(float(np.mean(np.abs(err[ok]))), 4)
            if np.any(ok)
            else None,
            "rmse": (
                round(float(np.sqrt(np.mean(err[ok] ** 2))), 4)
                if np.any(ok)
                else None
            ),
            "bias": round(float(np.mean(err[ok])), 4) if np.any(ok) else None,
        }
    out["lightgbm_matched_window"] = {
        "endpoints": endpoints,
        "note": (
            "Direct LightGBM on the same causal windows. "
            "It is an endpoint model, not a joint 48-step path. "
            "The Phase 1.5 frozen bundle was not refit."
        ),
    }
    out["status"] = "complete"
    return out


def run_history(
    bundle: dict[str, Any], summary: dict[str, Any]
) -> dict[str, Any]:
    """Retrain the stronger compact family under each prespecified history."""
    tier3 = summary.get("stages", {}).get("tier3", {})
    lstm_mae = (tier3.get("lstm") or {}).get("best_mae_60")
    patch_mae = (tier3.get("patchtst") or {}).get("best_mae_60")
    if lstm_mae is None and patch_mae is None:
        return {"status": "skipped", "reason": "no tier 3 result"}
    if patch_mae is None or (lstm_mae is not None and lstm_mae <= patch_mae):
        kind = "lstm"
        params = tier3["lstm"]["best_params"]
    else:
        kind = "patchtst"
        params = tier3["patchtst"]["best_params"]
    cfg = _config_from_params(kind, params)
    cfg = SequenceFitConfig(**{**cfg.__dict__, "max_epochs": 8})
    dev = _index(bundle["split"], 1)
    age = bundle["age_days"]
    regime = bundle["regime"]
    dev_regimes, dev_counts = np.unique(regime[dev], return_counts=True)
    regime_name = str(dev_regimes[int(np.argmax(dev_counts))])
    results: dict[str, Any] = {"family": kind, "regime_name": regime_name}
    strategies = (
        "full",
        "recent_12m",
        "recent_6m",
        "recent_3m",
        "recency_weighted",
        "regime",
    )
    for name in strategies:
        selected = history_mask(age, bundle["split"], name, regime, regime_name)
        stats = sufficiency(bundle["observed"], age, regime, selected)
        if int(np.sum(selected)) < 32:
            results[name] = {"sufficiency": stats, "status": "INSUFFICIENT"}
            continue
        rows = np.flatnonzero(selected)
        weights = recency_weights(age) if name == "recency_weighted" else None
        model, info = _fit_sequence(
            kind,
            cfg,
            bundle["history"],
            bundle["observed"],
            bundle["labels"],
            rows,
            weights=weights,
        )
        point, low, high = _predict_sequence(
            model, bundle["history"], bundle["observed"], dev
        )
        results[name] = {
            "status": "complete",
            "sufficiency": stats,
            "gpu": info["gpu"],
            "dev": _score_path(kind, bundle["labels"][dev], point, low, high),
        }
        del model
        release_cuda()
    older = history_mask(age, bundle["split"], "pretrain_older")
    recent = history_mask(age, bundle["split"], "adapt_recent_3m")
    adapt_stats = {
        "pretrain": sufficiency(bundle["observed"], age, regime, older),
        "adapt": sufficiency(bundle["observed"], age, regime, recent),
    }
    if int(np.sum(older)) >= 32 and int(np.sum(recent)) >= 32:
        results["pretrain_then_adapt"] = _continue_adapt(
            kind,
            cfg,
            bundle,
            np.flatnonzero(older),
            np.flatnonzero(recent),
            dev,
        )
        results["pretrain_then_adapt"]["sufficiency"] = adapt_stats
    else:
        results["pretrain_then_adapt"] = {
            "status": "INSUFFICIENT",
            "sufficiency": adapt_stats,
        }
    results["status"] = "complete"
    return results


def _continue_adapt(
    kind: str,
    cfg: SequenceFitConfig,
    bundle: dict[str, Any],
    older: np.ndarray,
    recent: np.ndarray,
    dev: np.ndarray,
) -> dict[str, Any]:
    features = pack_channels(
        *_suffix(
            bundle["history"][older],
            bundle["observed"][older],
            cfg.context_length,
        )
    )
    target = bundle["labels"][older, : cfg.horizon]
    model_cls = (
        CompactLSTMForecaster if kind == "lstm" else CompactPatchTSTForecaster
    )
    model = model_cls(cfg)
    with GpuRun(int(older.shape[0])) as pre:
        model.fit(features, target)
    saved_net = model.net
    saved_mean, saved_std = model.mean, model.std
    adapt = SequenceFitConfig(
        **{
            **cfg.__dict__,
            "max_epochs": 2,
            "learning_rate": cfg.learning_rate * 0.3,
        }
    )
    model.config = adapt
    recent_x = pack_channels(
        *_suffix(
            bundle["history"][recent],
            bundle["observed"][recent],
            cfg.context_length,
        )
    )
    recent_y = bundle["labels"][recent, : cfg.horizon]
    model.net = saved_net
    model.mean, model.std = saved_mean, saved_std
    with GpuRun(int(recent.shape[0])) as post:
        model.fit(recent_x, recent_y, resume=True)
    if model.net is None:
        model.net = saved_net
    point, low, high = _predict_sequence(
        model, bundle["history"], bundle["observed"], dev
    )
    scored = _score_path(kind, bundle["labels"][dev], point, low, high)
    del model
    release_cuda()
    return {
        "status": "complete",
        "pretrain_gpu": pre.record,
        "adapt_gpu": post.record,
        "dev": scored,
    }


def _chronos_quantiles(
    pipe: Any, history: np.ndarray, batch_size: int, context: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    inputs = [{"target": row.astype(np.float32)} for row in history]
    kwargs = predict_call_kwargs(
        prediction_length=HORIZON,
        batch_size=batch_size,
        context_length=int(history.shape[1]),
    )
    del context
    q_list, _mean = pipe.predict_quantiles(inputs, **kwargs)
    return _stack_chronos(q_list)


def _stack_chronos(
    q_list: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = []
    for quant in q_list:
        arr = quant.detach().cpu().float().numpy()
        if arr.ndim == 3:
            arr = arr[0]
        if arr.shape[0] == 3 and arr.shape[-1] != 3:
            arr = arr.T
        rows.append(np.sort(arr, axis=-1))
    stacked = np.stack(rows, axis=0)
    return stacked[:, :, 1], stacked[:, :, 0], stacked[:, :, -1]


def _chronos_from_inputs(
    pipe: Any,
    inputs: list[dict[str, Any]],
    batch_size: int,
    context: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kwargs = predict_call_kwargs(
        prediction_length=HORIZON,
        batch_size=batch_size,
        context_length=context,
    )
    q_list, _mean = pipe.predict_quantiles(inputs, **kwargs)
    return _stack_chronos(q_list)


def _scored_mae(block: dict[str, Any], key: str) -> float | None:
    row = ((block.get("dev") or {}).get("endpoints") or {}).get(key) or {}
    if row.get("status") != "SCORED":
        return None
    return float(row["mae"])


def _winning_chronos_mode(report: dict[str, Any]) -> str:
    scores: dict[str, float] = {}
    zero = _scored_mae(report.get("zero_shot") or {}, "min_60")
    if zero is not None:
        scores["zero_shot"] = zero
    for mode, row in (report.get("finetune") or {}).items():
        if not isinstance(row, dict):
            continue
        value = _scored_mae(row, "min_60")
        if value is not None:
            scores[str(mode)] = value
    if not scores:
        return "zero_shot"
    return min(scores, key=lambda name: scores[name])


def _load_pipeline(repo: str, revision: str | None, dtype: torch.dtype) -> Any:
    import os

    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from chronos import BaseChronosPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs: dict[str, Any] = {"device_map": device, "dtype": dtype}
    if revision:
        kwargs["revision"] = revision
    return BaseChronosPipeline.from_pretrained(repo, **kwargs)


def run_chronos3(
    bundle: dict[str, Any], summary: dict[str, Any]
) -> dict[str, Any]:
    dev = _index(bundle["split"], 1)[:256]
    hist = bundle["history"][dev, -288:]
    labels = bundle["labels"][dev]
    out: dict[str, Any] = {}
    specs = (
        (
            "chronos_3_mini",
            str(_root() / "models_local" / "chronos-3-mini"),
            None,
        ),
        ("chronos_3_tiny", "amazon/chronos-3-tiny", CHRONOS3_TINY_REVISION),
        ("chronos_3_small", "amazon/chronos-3-small", CHRONOS3_SMALL_REVISION),
    )
    mini_file = (
        _root() / "models_local" / "chronos-3-mini" / "model.safetensors"
    )
    digest = sha256_file(mini_file)
    out["mini_weights_sha256_match"] = digest == CHRONOS3_MINI_WEIGHTS_SHA256
    out["mini_revision"] = CHRONOS3_MINI_REVISION
    if not out["mini_weights_sha256_match"]:
        raise RuntimeError("Pinned Chronos-3 Mini weights hash changed.")
    for name, repo, revision in specs:
        try:
            with GpuRun(int(dev.shape[0])) as run:
                pipe = _load_pipeline(
                    repo,
                    revision,
                    torch.float16
                    if name != "chronos_3_mini"
                    else torch.float32,
                )
                if name == "chronos_3_mini":
                    local_rev = getattr(pipe, "model", None)
                    del local_rev
                point, low, high = _chronos_quantiles(pipe, hist, 8, 288)
            scored = _score_path(name, labels, point, low, high)
            out[name] = {
                "status": "complete",
                "revision": revision or CHRONOS3_MINI_REVISION,
                "cross_learning": False,
                "gpu": run.record,
                "dev": scored,
                "dtype": "float32" if name == "chronos_3_mini" else "float16",
            }
            del pipe
        except RuntimeError as exc:
            out[name] = {"status": "failed", "error": _public_error(exc)}
        release_cuda()
    tiny = (out.get("chronos_3_tiny") or {}).get("dev", {}).get("endpoints", {})
    small = (
        (out.get("chronos_3_small") or {}).get("dev", {}).get("endpoints", {})
    )
    promote = small_shows_scaling_gain(tiny, small)
    out["base_gate"] = {
        "margin_mgdl": 1.0,
        "promote": promote,
        "large": "DEFERRED",
    }
    if promote:
        registry = build_incumbent_registry()
        register_wave2_challengers(registry)
        register_chronos3_base(registry)
        out["base_registered"] = registry.spec("chronos_3_base").trainable
        try:
            with GpuRun(int(dev.shape[0])) as run:
                pipe = _load_pipeline(
                    "amazon/chronos-3-base",
                    CHRONOS3_BASE_REVISION,
                    torch.float16,
                )
                point, low, high = _chronos_quantiles(pipe, hist[:128], 2, 288)
            out["chronos_3_base"] = {
                "status": "complete",
                "revision": CHRONOS3_BASE_REVISION,
                "gpu": run.record,
                "dev": _score_path(
                    "chronos_3_base", labels[:128], point, low, high
                ),
                "n_windows": 128,
            }
            del pipe
        except RuntimeError as exc:
            out["chronos_3_base"] = {
                "status": "failed",
                "error": _public_error(exc),
            }
        release_cuda()
    else:
        out["chronos_3_base"] = {
            "status": "not_run",
            "reason": (
                "Small did not beat Tiny by 1 mg/dL at both 30 and 60 minutes."
            ),
        }
    out["contextual"] = _chronos3_contextual(bundle)
    out["status"] = "complete"
    summary["chronos3_note"] = "Phase 1.5 Mini cache was not rewritten."
    return out


def _tasks_from_rows(
    bundle: dict[str, Any],
    rows: np.ndarray,
    partition: str,
    context: int,
) -> list[CausalChronos2Task]:
    tasks: list[CausalChronos2Task] = []
    hist, obs = _suffix(
        bundle["history"][rows], bundle["observed"][rows], context
    )
    labels = bundle["labels"][rows]
    for i in range(rows.shape[0]):
        history = hist[i].copy()
        history[obs[i] <= 0] = np.nan
        tasks.append(
            CausalChronos2Task(
                origin_id=int(i),
                partition=partition,
                context_length=context,
                prediction_length=HORIZON,
                history=history,
                labels=labels[i],
                past_only={},
                known_future_history={},
                known_future_horizon={},
            )
        )
    return tasks


def _bias_path(
    point: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    labels: np.ndarray,
    val_point: np.ndarray,
    val_low: np.ndarray,
    val_high: np.ndarray,
    val_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    step = 11
    cal = ChronosPersonalCalibrator().fit(
        val_labels[:, step],
        val_point[:, step],
        val_low[:, step],
        val_high[:, step],
    )
    shifted = point + cal.median_bias
    widened_low = low + cal.median_bias - float(cal.conformal.q_hat)
    widened_high = high + cal.median_bias + float(cal.conformal.q_hat)
    return (
        shifted,
        np.minimum(widened_low, shifted),
        np.maximum(widened_high, shifted),
        cal.snapshot(),
    )


def _window_parts(
    window: dict[str, Any], context: int
) -> tuple[
    np.ndarray,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    from ml_research.foundation.context import ALLOWED_FUTURE_COVARIATES

    past = window.get("past_covariates") or {}
    future = window.get("future_covariates") or {}
    past_only: dict[str, np.ndarray] = {}
    known_h: dict[str, np.ndarray] = {}
    known_f: dict[str, np.ndarray] = {}
    for key, values in past.items():
        arr = np.asarray(values, dtype=np.float32).reshape(-1)[-context:]
        if key in ALLOWED_FUTURE_COVARIATES:
            known_h[key] = arr
        else:
            past_only[key] = arr
    for key, values in future.items():
        if key not in ALLOWED_FUTURE_COVARIATES:
            raise ValueError(f"refusing future covariate {key}")
        known_f[key] = np.asarray(values, dtype=np.float32).reshape(-1)[
            :HORIZON
        ]
    for key in known_f:
        if key not in known_h:
            known_h[key] = np.full(context, np.nan, dtype=np.float32)
    history = np.asarray(window["target"], dtype=np.float32).reshape(-1)[
        -context:
    ]
    return history, past_only, known_h, known_f


def _predict_item(
    history: np.ndarray,
    past_only: dict[str, np.ndarray],
    known_h: dict[str, np.ndarray],
    known_f: dict[str, np.ndarray],
) -> dict[str, Any]:
    item: dict[str, Any] = {"target": history}
    past = {**past_only, **known_h}
    if past:
        item["past_covariates"] = past
    if known_f:
        item["future_covariates"] = known_f
    return item


def _run_past_covariates(
    bundle: dict[str, Any],
    models: Path,
    pipe: Any,
    report: dict[str, Any],
) -> dict[str, Any]:
    """Best CGM-only mode, rerun with causal past-only wearable covariates."""
    from ml_research.foundation.context import build_chronos_input_window
    from ml_research.ingest import load_processed_tables

    origins = bundle.get("origins")
    if origins is None:
        return {"status": "skipped", "reason": "origins were not cached"}
    mode = _winning_chronos_mode(report)
    context = 144
    dev = _index(bundle["split"], 1)[:32]
    train = _index(bundle["split"], 0)
    fit_rows = train[:32]
    val_rows = train[32:48]
    tables = load_processed_tables(_root() / "data_local" / "processed")

    def _one(
        index: int,
    ) -> tuple[
        np.ndarray,
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
    ]:
        window = build_chronos_input_window(
            tables,
            int(origins[index]),
            context_len=context,
            prediction_steps=HORIZON,
            covariate_mode="wearables",
        )
        return _window_parts(window, context)

    try:
        dev_parts = [_one(int(index)) for index in dev]
        dev_inputs = [_predict_item(*parts) for parts in dev_parts]
        if mode == "zero_shot":
            with GpuRun(len(dev_inputs)) as run:
                point, low, high = _chronos_from_inputs(
                    pipe, dev_inputs, 2, context
                )
            return {
                "status": "complete",
                "mode": mode,
                "context_length": context,
                "n_dev": int(dev.shape[0]),
                "covariate_mode": "wearables",
                "past_only": True,
                "gpu": run.record,
                "dev": _score_path(
                    "chronos_2_small_wearables",
                    bundle["labels"][dev],
                    point,
                    low,
                    high,
                ),
            }
        fit_tasks = []
        for index in fit_rows:
            history, past_only, known_h, known_f = _one(int(index))
            fit_tasks.append(
                CausalChronos2Task(
                    origin_id=int(index),
                    partition="train",
                    context_length=context,
                    prediction_length=HORIZON,
                    history=history,
                    labels=np.asarray(
                        bundle["labels"][int(index), :HORIZON], dtype=np.float32
                    ),
                    past_only=past_only,
                    known_future_history=known_h,
                    known_future_horizon=known_f,
                )
            )
        val_tasks = []
        for index in val_rows:
            history, past_only, known_h, known_f = _one(int(index))
            val_tasks.append(
                CausalChronos2Task(
                    origin_id=int(index),
                    partition="val",
                    context_length=context,
                    prediction_length=HORIZON,
                    history=history,
                    labels=np.asarray(
                        bundle["labels"][int(index), :HORIZON], dtype=np.float32
                    ),
                    past_only=past_only,
                    known_future_history=known_h,
                    known_future_horizon=known_f,
                )
            )
        with GpuRun(len(fit_tasks) + len(dev_inputs)) as run:
            finetuned, info = fit_locked_chronos2(
                pipe,
                fit_tasks,
                val_tasks,
                finetune_mode=mode,
                output_dir=models / f"chronos2_small_covariate_{mode}",
                num_steps=40,
                batch_size=2,
                learning_rate=1e-6 if mode == "full" else 1e-5,
            )
            point, low, high = _chronos_from_inputs(
                finetuned, dev_inputs, 2, context
            )
            del finetuned
        return {
            "status": "complete",
            "mode": mode,
            "context_length": context,
            "n_train": len(fit_tasks),
            "n_dev": int(dev.shape[0]),
            "covariate_mode": "wearables",
            "past_only": True,
            "gpu": run.record,
            "fit": info,
            "dev": _score_path(
                "chronos_2_small_wearables",
                bundle["labels"][dev],
                point,
                low,
                high,
            ),
        }
    except (RuntimeError, ValueError, LoRAGuardError) as exc:
        return {"status": "failed", "error": _public_error(exc), "mode": mode}


def _chronos3_contextual(bundle: dict[str, Any]) -> dict[str, Any]:
    """Circadian covariates for Tiny and Small. Cross-learning stays off."""
    from ml_research.foundation.context import build_chronos_input_window
    from ml_research.ingest import load_processed_tables

    origins = bundle.get("origins")
    if origins is None:
        return {"status": "skipped", "reason": "origins were not cached"}
    dev = _index(bundle["split"], 1)[:32]
    context = 288
    tables = load_processed_tables(_root() / "data_local" / "processed")
    try:
        inputs = []
        for index in dev:
            window = build_chronos_input_window(
                tables,
                int(origins[int(index)]),
                context_len=context,
                prediction_steps=HORIZON,
                covariate_mode="circadian",
            )
            inputs.append(_predict_item(*_window_parts(window, context)))
    except (RuntimeError, ValueError) as exc:
        return {"status": "failed", "error": _public_error(exc)}
    out: dict[str, Any] = {
        "status": "complete",
        "covariate_mode": "circadian",
        "cross_learning": False,
        "n_dev": int(dev.shape[0]),
        "context_length": context,
    }
    specs = (
        ("chronos_3_tiny", "amazon/chronos-3-tiny", CHRONOS3_TINY_REVISION),
        ("chronos_3_small", "amazon/chronos-3-small", CHRONOS3_SMALL_REVISION),
    )
    for name, repo, revision in specs:
        try:
            with GpuRun(len(inputs)) as run:
                pipe = _load_pipeline(repo, revision, torch.float16)
                point, low, high = _chronos_from_inputs(
                    pipe, inputs, 4, context
                )
            out[name] = {
                "status": "complete",
                "revision": revision,
                "cross_learning": False,
                "gpu": run.record,
                "dev": _score_path(
                    name, bundle["labels"][dev], point, low, high
                ),
            }
            del pipe
        except RuntimeError as exc:
            out[name] = {"status": "failed", "error": _public_error(exc)}
        release_cuda()
    return out


def run_chronos2(bundle: dict[str, Any], models: Path) -> dict[str, Any]:
    context = 288
    train = _index(bundle["split"], 0)
    dev = _index(bundle["split"], 1)[:256]
    probe_n = max(16, int(0.15 * train.shape[0]))
    val_n = max(16, int(0.15 * train.shape[0]))
    probe = train[:probe_n]
    val = train[-val_n:]
    fit_rows = train[probe_n:-val_n][:256]
    out: dict[str, Any] = {
        "audit": chronos2_fit_audit(),
        "context_length": context,
    }
    try:
        with GpuRun(int(dev.shape[0])) as run:
            pipe = _load_pipeline(
                "autogluon/chronos-2-small",
                CHRONOS2_SMALL_REVISION,
                torch.float32,
            )
            point, low, high = _chronos_quantiles(
                pipe, bundle["history"][dev, -context:], 4, context
            )
        out["zero_shot"] = {
            "status": "complete",
            "gpu": run.record,
            "dev": _score_path(
                "chronos_2_small", bundle["labels"][dev], point, low, high
            ),
            "revision": CHRONOS2_SMALL_REVISION,
        }
        with GpuRun(int(val.shape[0])) as val_run:
            v_point, v_low, v_high = _chronos_quantiles(
                pipe, bundle["history"][val, -context:], 4, context
            )
        shifted, slo, shi, snap = _bias_path(
            point,
            low,
            high,
            bundle["labels"][dev],
            v_point,
            v_low,
            v_high,
            bundle["labels"][val],
        )
        out["calibration"] = {
            "status": "complete",
            "gpu": val_run.record,
            "snapshot": snap,
            "fit_on": "train_tail_60m",
            "dev": _score_path(
                "chronos_2_small_cal", bundle["labels"][dev], shifted, slo, shi
            ),
        }
        with GpuRun(int(probe.shape[0])) as probe_run:
            p_point, _pl, _ph = _chronos_quantiles(
                pipe, bundle["history"][probe, -context:], 4, context
            )
        zero_probe = endpoint_scores(bundle["labels"][probe], p_point)
        modes: dict[str, Any] = {}
        schedule = (
            ()
            if fit_rows.shape[0] < 8
            else (("full", 1e-6, 100), ("lora", 1e-5, 100))
        )
        if fit_rows.shape[0] < 8:
            modes["skipped"] = {
                "status": "skipped",
                "reason": (
                    "Too few train rows after the probe and validation cuts."
                ),
            }
        for mode, lr, steps in schedule:
            try:
                with GpuRun(int(fit_rows.shape[0])) as fit_run:
                    finetuned, info = fit_locked_chronos2(
                        pipe,
                        _tasks_from_rows(bundle, fit_rows, "train", context),
                        _tasks_from_rows(bundle, val[:64], "val", context),
                        finetune_mode=mode,
                        output_dir=models / f"chronos2_small_{mode}",
                        num_steps=steps,
                        batch_size=4,
                        learning_rate=lr,
                    )
                    f_point, f_low, f_high = _chronos_quantiles(
                        finetuned,
                        bundle["history"][dev, -context:],
                        4,
                        context,
                    )
                    probe_point, _a, _b = _chronos_quantiles(
                        finetuned,
                        bundle["history"][probe, -context:],
                        4,
                        context,
                    )
                dev_scores = _score_path(
                    f"chronos_2_small_{mode}",
                    bundle["labels"][dev],
                    f_point,
                    f_low,
                    f_high,
                )
                probe_scores = endpoint_scores(
                    bundle["labels"][probe], probe_point
                )
                modes[mode] = {
                    "status": "complete",
                    "gpu": fit_run.record,
                    "fit": info,
                    "dev": dev_scores,
                    "probe_endpoints": probe_scores,
                    "forgetting_60m_delta": _delta(
                        zero_probe, probe_scores, "min_60"
                    ),
                }
                del finetuned
            except (RuntimeError, LoRAGuardError) as exc:
                modes[mode] = {"status": "failed", "error": _public_error(exc)}
            release_cuda()
        out["finetune"] = modes
        out["zero_shot_probe_60"] = zero_probe.get("min_60") or {}
        out["probe_gpu"] = probe_run.record
        out["past_covariates"] = _run_past_covariates(bundle, models, pipe, out)
        del pipe
    except RuntimeError as exc:
        out["status"] = "failed"
        out["error"] = _public_error(exc)
        release_cuda()
        return out
    release_cuda()
    out["base_120m"] = _run_120m(bundle, models, dev)
    out["status"] = "complete"
    return out


def _delta(
    before: dict[str, Any], after: dict[str, Any], key: str
) -> float | None:
    left = (before.get(key) or {}).get("mae")
    right = (after.get(key) or {}).get("mae")
    if left is None or right is None:
        return None
    return round(float(right) - float(left), 4)


def _run_120m(
    bundle: dict[str, Any], models: Path, dev: np.ndarray
) -> dict[str, Any]:
    context = 288
    small_dev = dev[:64]
    result: dict[str, Any] = {"full_finetune": "not_attempted"}
    try:
        with GpuRun(int(small_dev.shape[0])) as run:
            pipe = _load_pipeline(
                "amazon/chronos-2", CHRONOS2_120M_REVISION, torch.float32
            )
            point, low, high = _chronos_quantiles(
                pipe, bundle["history"][small_dev, -context:], 2, context
            )
        result["zero_shot"] = {
            "status": "complete",
            "revision": CHRONOS2_120M_REVISION,
            "gpu": run.record,
            "dev": _score_path(
                "chronos_2_120m", bundle["labels"][small_dev], point, low, high
            ),
            "n_windows": int(small_dev.shape[0]),
        }
        train = _index(bundle["split"], 0)
        fit_rows = train[64:128]
        val_rows = train[-32:]
        with GpuRun(int(fit_rows.shape[0])) as fit_run:
            finetuned, info = fit_locked_chronos2(
                pipe,
                _tasks_from_rows(bundle, fit_rows, "train", 72),
                _tasks_from_rows(bundle, val_rows, "val", 72),
                finetune_mode="lora",
                output_dir=models / "chronos2_120m_lora",
                num_steps=40,
                batch_size=2,
                learning_rate=1e-5,
            )
            lora_point, lora_low, lora_high = _chronos_quantiles(
                finetuned, bundle["history"][small_dev, -72:], 2, 72
            )
        result["lora"] = {
            "status": "complete",
            "context_length": 72,
            "gpu": fit_run.record,
            "fit": {k: v for k, v in info.items() if k != "warnings"},
            "dev": _score_path(
                "chronos_2_120m_lora",
                bundle["labels"][small_dev],
                lora_point,
                lora_low,
                lora_high,
            ),
        }
        del finetuned, pipe
    except (RuntimeError, LoRAGuardError) as exc:
        result["status"] = "failed"
        result["error"] = _public_error(exc)
    release_cuda()
    return result


def run_timesfm(bundle: dict[str, Any]) -> dict[str, Any]:
    """Zero-shot CGM screen after the pin check stays clean."""
    import importlib.metadata as metadata

    pins = {
        "torch": "2.11.0+cu128",
        "chronos-forecasting": "3.0.0",
        "transformers": "5.27.0",
    }
    found = {name: metadata.version(name) for name in pins}
    if found != pins:
        return {
            "status": "skipped",
            "reason": "Pinned packages changed.",
            "found": found,
            "expected": pins,
        }
    dev = _index(bundle["split"], 1)[:32]
    try:
        import timesfm
    except ImportError as exc:
        return {"status": "skipped", "reason": _public_error(exc)}
    try:
        with GpuRun(int(dev.shape[0])) as run:
            model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
                "google/timesfm-2.5-200m-pytorch",
                torch_compile=False,
            )
            model.compile(
                timesfm.ForecastConfig(
                    max_context=512,
                    max_horizon=48,
                    normalize_inputs=True,
                    use_continuous_quantile_head=True,
                    force_flip_invariance=True,
                    infer_is_positive=True,
                    fix_quantile_crossing=True,
                    per_core_batch_size=1,
                )
            )
            # Keep NaNs. The library interpolates inside the past window only.
            series = [
                row.astype(np.float64) for row in bundle["history"][dev, -512:]
            ]
            point, quantiles = model.forecast(48, series)
        quant = np.asarray(quantiles)
        low = high = None
        if quant.ndim == 3:
            if quant.shape[1] == 48:
                low = quant[:, :, 0]
                high = quant[:, :, -1]
            elif quant.shape[-1] == 48:
                low = quant[:, 0, :]
                high = quant[:, -1, :]
        scored = _score_path(
            "timesfm_2_5",
            bundle["labels"][dev],
            np.asarray(point)[: dev.shape[0], :48],
            None if low is None else low[: dev.shape[0], :48],
            None if high is None else high[: dev.shape[0], :48],
        )
        del model
        release_cuda()
        return {
            "status": "complete",
            "repo": "google/timesfm-2.5-200m-pytorch",
            "pins": found,
            "fine_tune": "not_attempted",
            "jax": False,
            "gpu": run.record,
            "dev": scored,
            "quantile_shape": list(quant.shape),
        }
    except (RuntimeError, OSError) as exc:
        release_cuda()
        return {"status": "failed", "error": _public_error(exc), "pins": found}


def run_registry_check() -> dict[str, Any]:
    registry = build_incumbent_registry()
    register_wave2_challengers(registry)
    trainable = [
        model_id
        for model_id in (
            "lstm_compact",
            "patchtst_compact",
            "chronos_3_tiny",
            "chronos_3_small",
            "chronos_2_small",
            "chronos_2_base_120m",
        )
        if registry.spec(model_id).trainable
    ]
    return {
        "trainable": trainable,
        "chronos_3_base": registry.spec("chronos_3_base").availability_status,
        "cgm_lsm": registry.spec("cgm_lsm").availability_status,
        "timesfm_3_0": registry.spec("timesfm_3_0").availability_status,
    }


def main() -> dict[str, Any]:
    report, models, cache = _dirs()
    summary_path = report / "summary.json"
    root = _root()
    before = _protected_counts(root)
    summary = _load_summary(summary_path)
    summary["protected_before"] = before
    summary["holdout_built"] = False
    summary["audit"] = chronos2_fit_audit()
    summary["registry"] = run_registry_check()
    bundle = build_bundle(cache)
    summary["data"] = bundle["meta"]
    summary["data"]["sufficiency_full_train"] = sufficiency(
        bundle["observed"],
        bundle["age_days"],
        bundle["regime"],
        bundle["split"] == 0,
    )
    _save(summary_path, summary)
    stages = summary.setdefault("stages", {})
    runners = (
        ("tier0", lambda: run_tier0(bundle)),
        ("baselines", lambda: run_baselines(bundle)),
        ("tier2", lambda: run_tier2(bundle, models)),
        ("tier3", lambda: run_tier3(bundle, models)),
        ("history", lambda: run_history(bundle, summary)),
        ("chronos3", lambda: run_chronos3(bundle, summary)),
        ("chronos2", lambda: run_chronos2(bundle, models)),
        ("timesfm", lambda: run_timesfm(bundle)),
    )
    for name, fn in runners:
        if stages.get(name, {}).get("status") == "complete":
            print(f"stage={name} status=skipped", flush=True)
            continue
        print(f"stage={name} status=start", flush=True)
        try:
            stages[name] = fn()
        except Exception as exc:  # noqa: BLE001
            stages[name] = {"status": "failed", "error": _public_error(exc)}
            release_cuda()
        print(
            f"stage={name} status={stages[name].get('status')}",
            flush=True,
        )
        summary["protected_after"] = _protected_counts(root)
        summary["protected_unchanged"] = summary["protected_after"] == before
        _save(summary_path, summary)
    failed = [
        name
        for name, row in stages.items()
        if isinstance(row, dict) and row.get("status") == "failed"
    ]
    summary["failed_stages"] = failed
    summary["status"] = "complete" if not failed else "partial"
    _save(summary_path, summary)
    return summary
