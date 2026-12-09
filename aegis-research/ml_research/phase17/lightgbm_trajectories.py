"""Genuine 5-minute LightGBM trajectories through 240 minutes.

Every architecture emits all 48 steps by direct prediction. Missing steps
stay missing. They are not filled by interpolation. Feature values come
from the existing feature matrix builder.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import nnls

from ml_research.evaluation import (
    compute_forecast_metrics,
    make_chronological_splits,
)
from ml_research.features import (
    FEATURE_GROUPS,
    build_feature_matrix,
    select_feature_columns,
)
from ml_research.models import LightGBMForecaster, ResidualOverStatisticalModel
from ml_research.phase17.protocol import (
    PREVIOUSLY_INSPECTED_DEVELOPMENT,
    LabeledAbsoluteError,
    ProtocolIdentity,
)
from ml_research.phase17.provenance_cache import (
    ProvenanceCache,
    ProvenanceRecord,
    current_dependency_versions,
    hash_ordered_origins,
)
from ml_research.provenance import compute_dataset_fingerprint
from ml_research.targets import _match_cgm_value

HORIZON_STEPS = 48
STEP_MINUTES = 5
REPORT_MINUTES: tuple[int, ...] = (15, 30, 60, 120, 180, 240)
PREPROCESSING_VERSION = "phase17_lightgbm_trajectory_v1"
KIND_INDEPENDENT = "independent_horizon"
KIND_CONDITIONED = "horizon_conditioned"
KIND_RESIDUAL = "statistical_residual"
KIND_ENSEMBLE = "multi_horizon_ensemble"
_KINDS = (
    KIND_INDEPENDENT,
    KIND_CONDITIONED,
    KIND_RESIDUAL,
    KIND_ENSEMBLE,
)
_ANCHORS = (2, 5, 11, 23, 35, 47)


@dataclass(frozen=True)
class TrajectoryTrainConfig:
    n_estimators: int = 40
    learning_rate: float = 0.05
    num_leaves: int = 31
    residual_estimators: int = 25
    min_train_rows: int = 30
    seed: int = 42

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "residual_estimators": self.residual_estimators,
            "min_train_rows": self.min_train_rows,
            "seed": self.seed,
        }


def wave1_bounded_config() -> TrajectoryTrainConfig:
    """Training identity of the sealed Phase 1.7 Wave 1 cache."""
    return TrajectoryTrainConfig(
        n_estimators=40,
        num_leaves=31,
        residual_estimators=20,
        min_train_rows=30,
    )


def trajectory_config_hash(config: TrajectoryTrainConfig) -> str:
    """Digest stored in the Wave 1 prediction cache key."""
    raw = json.dumps(config.as_dict(), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def assert_direct_trajectory(values: np.ndarray, kind: str) -> np.ndarray:
    """Accept a 48-step direct path and reject an interpolation claim."""
    rejected = kind in {"naive_interpolation", "recursive_rollout"}
    if rejected or kind not in _KINDS:
        raise ValueError(
            f"{kind} is not a direct LightGBM trajectory. "
            "Interpolation and rollouts are rejected."
        )
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != HORIZON_STEPS:
        raise ValueError(
            "A LightGBM trajectory must have shape (n, 48) with one "
            "prediction at every 5-minute step."
        )
    return array


def _matches_anchor_interpolation(
    values: np.ndarray, tol: float = 1e-6
) -> bool:
    if values.size == 0:
        return False
    grid = np.arange(HORIZON_STEPS, dtype=np.float64)
    anchors = np.asarray(_ANCHORS, dtype=np.int64)
    finite_rows = 0
    for row in values:
        if not np.all(np.isfinite(row)):
            continue
        finite_rows += 1
        filled = np.interp(grid, anchors, row[anchors])
        if float(np.max(np.abs(filled - row))) > tol:
            return False
    return finite_rows > 0


def trajectory_targets(
    cgm_events: list[int],
    cgm_values: list[float],
    cutoffs_utc: np.ndarray,
) -> np.ndarray:
    """Observed glucose at each 5-minute step through 240 minutes."""
    origins = np.asarray(cutoffs_utc, dtype=np.int64)
    targets = np.empty((len(origins), HORIZON_STEPS), dtype=np.float64)
    events = [int(value) for value in cgm_events]
    readings = [float(value) for value in cgm_values]
    for row, origin in enumerate(origins):
        for step in range(HORIZON_STEPS):
            targets[row, step] = _match_cgm_value(
                events, readings, int(origin) + (step + 1) * 300
            )
    return targets


def _point_model(
    name: str, config: TrajectoryTrainConfig
) -> LightGBMForecaster:
    return LightGBMForecaster(
        name=name,
        n_estimators=config.n_estimators,
        learning_rate=config.learning_rate,
        num_leaves=config.num_leaves,
        fit_quantiles=False,
    )


def _fit_independent(
    features: np.ndarray,
    targets: np.ndarray,
    train_mask: np.ndarray,
    config: TrajectoryTrainConfig,
) -> list[LightGBMForecaster | None]:
    models: list[LightGBMForecaster | None] = []
    train_x = features[train_mask]
    train_y = targets[train_mask]
    for step in range(HORIZON_STEPS):
        finite = np.isfinite(train_y[:, step])
        if int(np.sum(finite)) < config.min_train_rows:
            models.append(None)
            continue
        model = _point_model(f"lgb_h{step + 1}", config)
        model.fit(train_x[finite], train_y[finite, step])
        models.append(model)
    return models


def _predict_independent(
    models: list[LightGBMForecaster | None], features: np.ndarray
) -> np.ndarray:
    out = np.full((len(features), HORIZON_STEPS), np.nan, dtype=np.float64)
    for step, model in enumerate(models):
        if model is None:
            continue
        out[:, step] = model.predict_quantiles(features)[0]
    return out


def _fit_conditioned(
    features: np.ndarray,
    targets: np.ndarray,
    train_mask: np.ndarray,
    config: TrajectoryTrainConfig,
) -> LightGBMForecaster | None:
    train_x = features[train_mask]
    train_y = targets[train_mask]
    blocks_x: list[np.ndarray] = []
    blocks_y: list[np.ndarray] = []
    for step in range(HORIZON_STEPS):
        finite = np.isfinite(train_y[:, step])
        if not np.any(finite):
            continue
        horizon = np.full((int(np.sum(finite)), 1), (step + 1) * STEP_MINUTES)
        blocks_x.append(np.column_stack([train_x[finite], horizon]))
        blocks_y.append(train_y[finite, step])
    if not blocks_y:
        return None
    stacked_y = np.concatenate(blocks_y)
    if len(stacked_y) < config.min_train_rows:
        return None
    model = _point_model("lgb_horizon_conditioned", config)
    model.fit(np.vstack(blocks_x), stacked_y)
    return model


def _predict_conditioned(
    model: LightGBMForecaster | None, features: np.ndarray
) -> np.ndarray:
    out = np.full((len(features), HORIZON_STEPS), np.nan, dtype=np.float64)
    if model is None:
        return out
    for step in range(HORIZON_STEPS):
        horizon = np.full((len(features), 1), (step + 1) * STEP_MINUTES)
        block = np.column_stack([features, horizon])
        out[:, step] = model.predict_quantiles(block)[0]
    return out


def _observed_columns(
    features: np.ndarray, train_mask: np.ndarray
) -> np.ndarray:
    """Columns with at least one finite training value.

    A column that is missing on every training row cannot be imputed.
    The same mask is reused at prediction time.
    """
    observed = np.isfinite(features[train_mask])
    keep = np.any(observed, axis=0)
    if not np.any(keep):
        raise ValueError("Training rows have no finite feature columns.")
    return keep


def _fit_residual(
    features: np.ndarray,
    targets: np.ndarray,
    train_mask: np.ndarray,
    config: TrajectoryTrainConfig,
) -> tuple[list[ResidualOverStatisticalModel | None], np.ndarray]:
    models: list[ResidualOverStatisticalModel | None] = []
    keep = _observed_columns(features, train_mask)
    train_x = features[train_mask][:, keep]
    train_y = targets[train_mask]
    for step in range(HORIZON_STEPS):
        finite = np.isfinite(train_y[:, step])
        if int(np.sum(finite)) < max(config.min_train_rows, 40):
            models.append(None)
            continue
        model = ResidualOverStatisticalModel(
            n_estimators=config.residual_estimators
        )
        model.fit(train_x[finite], train_y[finite, step])
        models.append(model)
    return models, keep


def _predict_residual(
    models: list[ResidualOverStatisticalModel | None],
    features: np.ndarray,
    keep: np.ndarray,
) -> np.ndarray:
    out = np.full((len(features), HORIZON_STEPS), np.nan, dtype=np.float64)
    view = features[:, keep]
    for step, model in enumerate(models):
        if model is None:
            continue
        out[:, step] = model.predict_quantiles(view)[0]
    return out


def _ensemble_weights(
    parts: list[np.ndarray],
    targets: np.ndarray,
    dev_mask: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Non-negative weights fit on the development split only."""
    weights = np.full((HORIZON_STEPS, len(parts)), 1.0 / len(parts))
    source = "equal_weight"
    dev_y = targets[dev_mask]
    dev_parts = [part[dev_mask] for part in parts]
    fitted = 0
    for step in range(HORIZON_STEPS):
        columns = [part[:, step] for part in dev_parts]
        finite = np.isfinite(dev_y[:, step])
        for column in columns:
            finite &= np.isfinite(column)
        if int(np.sum(finite)) < 5:
            continue
        design = np.column_stack([column[finite] for column in columns])
        coef, _residual = nnls(design, dev_y[finite, step])
        total = float(np.sum(coef))
        if total > 0.0:
            weights[step] = coef / total
            fitted += 1
    if fitted:
        source = "dev_nnls_simplex"
    return weights, source


def _predict_ensemble(
    parts: list[np.ndarray], weights: np.ndarray
) -> np.ndarray:
    stacked = np.stack(parts, axis=0)
    out = np.full(parts[0].shape, np.nan, dtype=np.float64)
    for step in range(HORIZON_STEPS):
        block = stacked[:, :, step]
        if not np.all(np.isfinite(block)):
            continue
        out[:, step] = block.T @ weights[step]
    return out


def _score_split(
    targets: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
    protocol: ProtocolIdentity,
    label: str,
) -> dict[str, Any]:
    scored: dict[str, Any] = {}
    rows = np.asarray(mask, dtype=bool)
    for minutes in REPORT_MINUTES:
        step = minutes // STEP_MINUTES - 1
        truth = targets[rows, step]
        pred = prediction[rows, step]
        finite = np.isfinite(truth) & np.isfinite(pred)
        metrics = compute_forecast_metrics(
            truth[finite],
            pred[finite],
            pred[finite],
            pred[finite],
            np.zeros(int(np.sum(finite)), dtype=bool),
        )
        labeled = LabeledAbsoluteError(
            mae=float(metrics.get("mae", float("nan"))),
            n_eval=int(metrics.get("n_eval", 0)),
            label=f"{label}_{minutes}m",
            protocol=protocol,
        )
        scored[str(minutes)] = labeled.as_public_dict()
        scored[str(minutes)]["rmse"] = metrics.get("rmse")
    truth_all = targets[rows]
    pred_all = prediction[rows]
    finite_all = np.isfinite(truth_all) & np.isfinite(pred_all)
    if int(np.sum(finite_all)) == 0:
        trajectory_mae = float("nan")
        trajectory_n = 0
    else:
        err = np.abs(pred_all[finite_all] - truth_all[finite_all])
        trajectory_mae = float(np.mean(err))
        trajectory_n = int(err.size)
    labeled_path = LabeledAbsoluteError(
        mae=trajectory_mae,
        n_eval=trajectory_n,
        label=f"{label}_trajectory",
        protocol=protocol,
    )
    scored["trajectory"] = labeled_path.as_public_dict()
    scored["trajectory"]["n_points"] = trajectory_n
    return scored


def _model_blob(model: Any) -> bytes:
    if isinstance(model, ResidualOverStatisticalModel):
        ridge = model.base.model
        ridge_blob = np.asarray(ridge.coef_, dtype=np.float64).tobytes()
        ridge_blob += np.asarray([ridge.intercept_], dtype=np.float64).tobytes()
        return _model_blob(model.resid) + ridge_blob
    booster = getattr(model, "m_pt", None)
    if booster is not None and hasattr(booster, "booster_"):
        return str(booster.booster_.model_to_string()).encode("utf-8")
    return repr(model).encode("utf-8")


def _artifact_hash(models: Any) -> str:
    hasher = hashlib.sha256()
    if isinstance(models, list):
        for model in models:
            hasher.update(_model_blob(model) if model is not None else b"none")
    elif models is None:
        hasher.update(b"none")
    else:
        hasher.update(_model_blob(models))
    return hasher.hexdigest()


def _save_models(directory: Path, kind: str, models: Any) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    total = 0
    if isinstance(models, list):
        for step, model in enumerate(models):
            if model is None:
                continue
            path = directory / f"{kind}_step_{step:02d}.txt"
            path.write_bytes(_model_blob(model))
            total += path.stat().st_size
        return total
    if models is None:
        return 0
    path = directory / f"{kind}.txt"
    path.write_bytes(_model_blob(models))
    return path.stat().st_size


def compare_lightgbm_trajectories(
    features_by_contract: dict[str, np.ndarray],
    targets: np.ndarray,
    origins: np.ndarray,
    train_mask: np.ndarray,
    dev_mask: np.ndarray,
    holdout_mask: np.ndarray,
    *,
    config: TrajectoryTrainConfig | None = None,
    source_fingerprint: str = "unit",
    availability_scenario: str = "A_ORACLE",
    window_id: str = "unit_split",
    model_dir: Path | None = None,
    cache: ProvenanceCache | None = None,
) -> dict[str, Any]:
    """Fit four architectures on matched CGM-only and contextual rows."""
    started = time.perf_counter()
    stages: dict[str, float] = {}
    train_config = config or TrajectoryTrainConfig()
    predictions: dict[str, dict[str, np.ndarray]] = {}
    sizes: dict[str, dict[str, int]] = {}
    hashes: dict[str, dict[str, str]] = {}
    latency_ms: dict[str, dict[str, float]] = {}
    weight_source: dict[str, str] = {}
    for contract, features in features_by_contract.items():
        tick = time.perf_counter()
        independent = _fit_independent(
            features, targets, train_mask, train_config
        )
        conditioned = _fit_conditioned(
            features, targets, train_mask, train_config
        )
        residual, residual_columns = _fit_residual(
            features, targets, train_mask, train_config
        )
        stages[f"fit_{contract}"] = time.perf_counter() - tick
        tick = time.perf_counter()
        hold_x = features[holdout_mask]
        pred_i = _predict_independent(independent, features)
        pred_c = _predict_conditioned(conditioned, features)
        pred_r = _predict_residual(residual, features, residual_columns)
        weights, source = _ensemble_weights(
            [pred_i, pred_c, pred_r], targets, dev_mask
        )
        pred_e = _predict_ensemble([pred_i, pred_c, pred_r], weights)
        family = {
            KIND_INDEPENDENT: pred_i,
            KIND_CONDITIONED: pred_c,
            KIND_RESIDUAL: pred_r,
            KIND_ENSEMBLE: pred_e,
        }
        for kind, values in family.items():
            assert_direct_trajectory(values, kind)
        predictions[contract] = family
        weight_source[contract] = source
        latency_ms[contract] = {}
        hold_tick = time.perf_counter()
        _predict_independent(independent, hold_x)
        latency_ms[contract][KIND_INDEPENDENT] = (
            time.perf_counter() - hold_tick
        ) * 1000.0
        hold_tick = time.perf_counter()
        _predict_conditioned(conditioned, hold_x)
        latency_ms[contract][KIND_CONDITIONED] = (
            time.perf_counter() - hold_tick
        ) * 1000.0
        hold_tick = time.perf_counter()
        _predict_residual(residual, hold_x, residual_columns)
        latency_ms[contract][KIND_RESIDUAL] = (
            time.perf_counter() - hold_tick
        ) * 1000.0
        hold_tick = time.perf_counter()
        _predict_ensemble(
            [pred_i[holdout_mask], pred_c[holdout_mask], pred_r[holdout_mask]],
            weights,
        )
        latency_ms[contract][KIND_ENSEMBLE] = (
            time.perf_counter() - hold_tick
        ) * 1000.0
        stages[f"predict_{contract}"] = time.perf_counter() - tick
        hashes[contract] = {
            KIND_INDEPENDENT: _artifact_hash(independent),
            KIND_CONDITIONED: _artifact_hash(conditioned),
            KIND_RESIDUAL: _artifact_hash(residual),
            KIND_ENSEMBLE: hashlib.sha256(
                np.ascontiguousarray(weights).tobytes()
            ).hexdigest(),
        }
        sizes[contract] = {}
        if model_dir is not None:
            for kind, fitted in (
                (KIND_INDEPENDENT, independent),
                (KIND_CONDITIONED, conditioned),
                (KIND_RESIDUAL, residual),
            ):
                sizes[contract][kind] = _save_models(
                    model_dir / contract / kind, kind, fitted
                )
            weight_path = model_dir / contract / KIND_ENSEMBLE / "weights.json"
            weight_path.parent.mkdir(parents=True, exist_ok=True)
            weight_path.write_text(
                json.dumps(
                    {
                        "weight_source": source,
                        "weights": np.round(weights, 6).tolist(),
                        "components": [
                            KIND_INDEPENDENT,
                            KIND_CONDITIONED,
                            KIND_RESIDUAL,
                        ],
                    }
                ),
                encoding="utf-8",
            )
            sizes[contract][KIND_ENSEMBLE] = (
                weight_path.stat().st_size
                + sizes[contract][KIND_INDEPENDENT]
                + sizes[contract][KIND_CONDITIONED]
                + sizes[contract][KIND_RESIDUAL]
            )
        else:
            for kind in _KINDS:
                sizes[contract][kind] = len(
                    hashes[contract][kind].encode("utf-8")
                )
        if cache is not None:
            _cache_predictions(
                cache,
                contract=contract,
                family=family,
                origins=origins,
                source_fingerprint=source_fingerprint,
                availability_scenario=availability_scenario,
                config=train_config,
                hashes=hashes[contract],
            )
    metrics: dict[str, Any] = {}
    for contract, family in predictions.items():
        metrics[contract] = {}
        for kind, values in family.items():
            dev_protocol = _wave1_protocol(
                contract, "dev_cal", window_id
            )
            hold_protocol = _wave1_protocol(
                contract, "holdout", window_id
            )
            metrics[contract][kind] = {
                "dev": _score_split(
                    targets,
                    values,
                    dev_mask,
                    dev_protocol,
                    f"{contract}_{kind}",
                ),
                "holdout": _score_split(
                    targets,
                    values,
                    holdout_mask,
                    hold_protocol,
                    f"{contract}_{kind}",
                ),
                "n_finite_steps": int(
                    np.sum(np.any(np.isfinite(values), axis=0))
                ),
                "artifact_bytes": sizes[contract][kind],
                "holdout_predict_ms": round(latency_ms[contract][kind], 3),
                "model_artifact_hash": hashes[contract][kind],
            }
    stages["total"] = time.perf_counter() - started
    bottleneck = max(
        (name for name in stages if name != "total"),
        key=lambda name: stages[name],
    )
    return {
        "preprocessing_version": PREPROCESSING_VERSION,
        "horizon_steps": HORIZON_STEPS,
        "step_minutes": STEP_MINUTES,
        "report_minutes": list(REPORT_MINUTES),
        "interpolation_used": False,
        "weight_source": weight_source,
        "n_train": int(np.sum(train_mask)),
        "n_dev": int(np.sum(dev_mask)),
        "n_holdout": int(np.sum(holdout_mask)),
        "metrics": metrics,
        "stage_seconds": {
            key: round(value, 4) for key, value in stages.items()
        },
        "bottleneck_stage": bottleneck,
        "config": train_config.as_dict(),
    }


def _wave1_protocol(
    contract: str, split_id: str, window_id: str
) -> ProtocolIdentity:
    return PREVIOUSLY_INSPECTED_DEVELOPMENT.derive(
        split_id=split_id,
        window_id=window_id,
        origin_stride_steps=6,
        horizon_steps=HORIZON_STEPS,
        input_contract=contract,
        eligibility_id=f"wave1_matched_{contract}",
        cohort_rule="matched_finite_feature_rows_same_origins",
    )


def _cache_predictions(
    cache: ProvenanceCache,
    *,
    contract: str,
    family: dict[str, np.ndarray],
    origins: np.ndarray,
    source_fingerprint: str,
    availability_scenario: str,
    config: TrajectoryTrainConfig,
    hashes: dict[str, str],
) -> None:
    versions = current_dependency_versions()
    config_hash = trajectory_config_hash(config)
    for kind, values in family.items():
        record = ProvenanceRecord(
            source_data_fingerprint=source_fingerprint,
            ordered_origins_sha256=hash_ordered_origins(origins),
            ordered_origins_count=int(len(origins)),
            preprocessing_version=PREPROCESSING_VERSION,
            availability_scenario=availability_scenario,
            input_feature_contract=contract,
            model_artifact_hash=hashes[kind],
            checkpoint_revision="phase17_wave1",
            context_length=0,
            forecast_horizon_steps=HORIZON_STEPS,
            forecast_horizon_minutes=240,
            numerical_precision="float64",
            dependency_versions=versions,
            config_hashes={"trajectory_train": config_hash},
            artifact_role=f"lightgbm_{kind}",
        )
        cache.put_array(record, values.astype(np.float32))


def prepare_feature_contracts(
    tables: dict[str, dict[str, list[Any]]],
    origins: np.ndarray,
    config: Any,
) -> tuple[dict[str, np.ndarray], dict[str, list[str]], np.ndarray]:
    """One unchanged feature build, then two input contracts."""
    matrix, names, _groups = build_feature_matrix(tables, origins, config)
    cgm, cgm_names, _cgm_groups = select_feature_columns(
        matrix, names, ("cgm_history",)
    )
    contextual, contextual_names, _ctx_groups = select_feature_columns(
        matrix, names, FEATURE_GROUPS
    )
    targets = trajectory_targets(
        tables["cgm"]["event_utc"],
        tables["cgm"]["glucose_mgdl"],
        origins,
    )
    return (
        {"cgm_only": cgm, "contextual": contextual},
        {"cgm_only": cgm_names, "contextual": contextual_names},
        targets,
    )


def select_bounded_origins(
    event_utc: list[int],
    *,
    span_days: int = 60,
    stride_steps: int = 6,
) -> np.ndarray:
    """Recent development origins. This is not the Phase 1.6 full history."""
    events = np.asarray(event_utc, dtype=np.int64)
    end = int(events[-1])
    start = end - int(span_days) * 86400
    horizon_sec = HORIZON_STEPS * 300
    eligible = events[(events >= start) & (events <= end - horizon_sec)]
    return np.ascontiguousarray(eligible[::stride_steps])


def run_bounded_development_comparison(
    tables: dict[str, dict[str, list[Any]]],
    phase_config: Any,
    *,
    span_days: int = 60,
    stride_steps: int = 6,
    train_config: TrajectoryTrainConfig | None = None,
    model_dir: Path | None = None,
    cache: ProvenanceCache | None = None,
) -> dict[str, Any]:
    """Matched dev/holdout on a bounded inspected slice."""
    stages: dict[str, float] = {}
    tick = time.perf_counter()
    origins = select_bounded_origins(
        tables["cgm"]["event_utc"],
        span_days=span_days,
        stride_steps=stride_steps,
    )
    stages["select_origins"] = time.perf_counter() - tick
    tick = time.perf_counter()
    features, name_map, targets = prepare_feature_contracts(
        tables, origins, phase_config
    )
    stages["features_and_targets"] = time.perf_counter() - tick
    splits = make_chronological_splits(origins)
    finite_rows = np.any(np.isfinite(targets), axis=1)
    train = splits.train_mask & finite_rows
    dev = splits.cal_mask & finite_rows
    hold = splits.holdout_mask & finite_rows
    window_id = f"bounded_recent_{span_days}d_stride_{stride_steps}"
    compared = compare_lightgbm_trajectories(
        features,
        targets,
        origins,
        train,
        dev,
        hold,
        config=train_config,
        source_fingerprint=compute_dataset_fingerprint(tables),
        window_id=window_id,
        model_dir=model_dir,
        cache=cache,
    )
    for key, value in compared["stage_seconds"].items():
        stages[key] = value
    wearable_names = (
        "hr_latest",
        "steps_1h",
        "active_kcal_30m",
        "sleep_mins_last_24h",
        "workout_active_flag",
    )
    contextual_names = name_map["contextual"]
    contextual_index = {
        name: index for index, name in enumerate(contextual_names)
    }
    contextual_hit = np.zeros(len(origins), dtype=bool)
    for name in wearable_names:
        index = contextual_index.get(name)
        if index is None:
            continue
        contextual_hit |= np.isfinite(features["contextual"][:, index])
    cgm_names = name_map["cgm_only"]
    glucose_index = cgm_names.index("bg_now") if "bg_now" in cgm_names else 0
    glucose_hit = np.isfinite(features["cgm_only"][:, glucose_index])
    compared["cohorts"] = {
        "n_origins": int(len(origins)),
        "cgm_only_n": int(np.sum(glucose_hit)),
        "contextual_observed_n": int(np.sum(contextual_hit)),
        "matched_n": int(np.sum(finite_rows)),
        "phase16_style_complement_n": int(
            np.sum(glucose_hit & ~contextual_hit)
        ),
    }
    if compared["cohorts"]["cgm_only_n"] <= 0:
        raise RuntimeError("CGM-only cohort is empty.")
    if compared["cohorts"]["contextual_observed_n"] <= 0:
        raise RuntimeError("Contextual cohort is empty.")
    compared["stage_seconds"] = {
        key: round(float(value), 4) for key, value in stages.items()
    }
    compared["bottleneck_stage"] = max(
        (name for name in stages if name != "total"),
        key=lambda name: stages[name],
    )
    compared["window_id"] = window_id
    compared["protocol_id"] = PREVIOUSLY_INSPECTED_DEVELOPMENT.protocol_id
    compared["not_comparable_with"] = [
        "phase15_exhaustive_historical",
        "phase16_stride6_historical",
        "genuine_future_observations",
    ]
    return compared
