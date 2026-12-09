"""Synthetic raw-archive LightGBM multi-horizon ensemble fixture.

The document starts at raw CGM and wearable rows. Python builds the
causal contextual features, fits the three Phase 1.7 trajectory heads,
and exports each head through the native lightweight JSON evaluator.
Swift reads the same bytes, rebuilds the features, and scores
``CompiledLightweightModel``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.mobile_export.lightweight_contract import evaluate_lightweight
from ml_research.mobile_export.lightweight_export import (
    export_lightgbm_direct,
    export_lightgbm_hybrid,
)
from ml_research.models import LightGBMForecaster, ResidualOverStatisticalModel
from ml_research.phase17.lightgbm_trajectories import (
    HORIZON_STEPS,
    STEP_MINUTES,
    _ensemble_weights,
)
from ml_research.phase17.native_contextual import (
    FEATURE_CONTRACT,
    FEATURE_NAMES,
    feature_matrix,
    features_at,
    max_abs_against_research,
)

SEED = 1701
SCHEMA_VERSION = "aegis.phase17_raw_trajectory.v1"
GENERATOR = "aegis.phase17_raw_trajectory.generator.v1"
FIXTURE_NAME = "phase17_raw_trajectory_parity_v1.json"
T0 = 1_700_000_100
SPAN_DAYS = 8
_CALIBRATION = {
    "method": "none",
    "q_hat": None,
    "lower_offset": 0.0,
    "upper_offset": 0.0,
}
_ABSTENTION = {
    "min_finite_features": 0,
    "max_missing_fraction": 1.0,
    "min_cgm_mg_dl": 1.0,
    "max_cgm_mg_dl": 1000.0,
}


def _hour(timestamp: int) -> float:
    return (timestamp % 86400) / 3600.0


def _dow(timestamp: int) -> int:
    return int((timestamp // 86400 + 4) % 7)


def _glucose(timestamp: int) -> float:
    hour = _hour(timestamp)
    return (
        118.0
        + 22.0 * math.sin(2.0 * math.pi * hour / 24.0)
        + 6.0 * math.sin(2.0 * math.pi * hour / 8.0)
        + 0.15 * hour
    )


def _heart(timestamp: int) -> float:
    hour = _hour(timestamp)
    return 70.0 + 14.0 * math.sin(2.0 * math.pi * hour / 24.0) + 0.05 * hour


def _steps(timestamp: int) -> float:
    hour = _hour(timestamp)
    if 8.0 <= hour < 20.0:
        return 12.0 + hour
    return 0.4


def _energy(timestamp: int) -> float:
    hour = _hour(timestamp)
    if 8.0 <= hour < 20.0:
        return 0.35 + 0.01 * hour
    return 0.02


def build_synthetic_archive(
    *,
    leak_event: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Eight synthetic days. One CGM row is not yet available."""
    start = T0
    end = T0 + SPAN_DAYS * 86400
    cgm: list[dict[str, Any]] = []
    heart: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    energy: list[dict[str, Any]] = []
    timestamp = start
    while timestamp <= end:
        cgm.append(
            {
                "event_utc": timestamp,
                "available_utc": timestamp,
                "glucose_mgdl": _glucose(timestamp),
                "local_hour": _hour(timestamp),
                "day_of_week": _dow(timestamp),
            }
        )
        heart.append(
            {
                "start_utc": timestamp,
                "end_utc": timestamp + 300,
                "available_utc": timestamp,
                "value": _heart(timestamp),
            }
        )
        steps.append(
            {
                "start_utc": timestamp,
                "end_utc": timestamp + 300,
                "available_utc": timestamp,
                "value": _steps(timestamp),
            }
        )
        energy.append(
            {
                "start_utc": timestamp,
                "end_utc": timestamp + 300,
                "available_utc": timestamp,
                "value": _energy(timestamp),
            }
        )
        timestamp += 300
    if leak_event is not None:
        cgm = [row for row in cgm if int(row["event_utc"]) != leak_event]
        cgm.append(
            {
                "event_utc": leak_event,
                "available_utc": leak_event + 10 * 86400,
                "glucose_mgdl": 999.0,
                "local_hour": _hour(leak_event),
                "day_of_week": _dow(leak_event),
            }
        )
    sleep: list[dict[str, Any]] = []
    workouts: list[dict[str, Any]] = []
    first_day = start // 86400 - 1
    last_day = end // 86400 + 1
    for day in range(first_day, last_day + 1):
        night = day * 86400 + 23 * 3600
        sleep.append(
            {
                "start_utc": night,
                "end_utc": night + 8 * 3600,
                "available_utc": night,
                "category": "HKCategoryValueSleepAnalysisAsleepCore",
                "value": 0.0,
            }
        )
        workout = day * 86400 + 14 * 3600
        workouts.append(
            {
                "start_utc": workout,
                "end_utc": workout + 2 * 3600 + 1800,
                "available_utc": workout,
                "total_kcal": 180.0,
            }
        )
    return {
        "cgm": cgm,
        "heart_rate": heart,
        "steps": steps,
        "active_energy": energy,
        "sleep": sleep,
        "workouts": workouts,
    }


def select_origins() -> np.ndarray:
    """Origins with a full day of history and a 240-minute future."""
    first = T0 + 26 * 3600
    last = T0 + SPAN_DAYS * 86400 - HORIZON_STEPS * 300
    origins = list(range(first, last + 1, 7200))
    return np.asarray(origins, dtype=np.int64)


def trajectory_targets(
    archive: dict[str, list[dict[str, Any]]], origins: np.ndarray
) -> np.ndarray:
    glucose = {
        int(row["event_utc"]): float(row["glucose_mgdl"])
        for row in archive["cgm"]
        if int(row["available_utc"]) == int(row["event_utc"])
    }
    targets = np.empty((len(origins), HORIZON_STEPS), dtype=np.float64)
    for row, origin in enumerate(origins):
        for step in range(HORIZON_STEPS):
            stamp = int(origin) + (step + 1) * 300
            targets[row, step] = glucose.get(stamp, np.nan)
    return targets


def _splits(count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_train = int(count * 0.60)
    n_dev = int(count * 0.20)
    train = np.zeros(count, dtype=bool)
    dev = np.zeros(count, dtype=bool)
    hold = np.zeros(count, dtype=bool)
    train[:n_train] = True
    dev[n_train : n_train + n_dev] = True
    hold[n_train + n_dev :] = True
    return train, dev, hold


def _lock_threads(estimator: Any, *, leaves: int | None = None) -> None:
    params: dict[str, Any] = {"n_jobs": 1, "verbose": -1}
    if leaves is not None:
        params["num_leaves"] = leaves
    try:
        estimator.set_params(**params, deterministic=True)
    except (TypeError, ValueError):
        estimator.set_params(**params)


def _fit_direct(
    name: str, features: np.ndarray, target: np.ndarray
) -> LightGBMForecaster:
    model = LightGBMForecaster(
        name,
        n_estimators=4,
        learning_rate=0.05,
        num_leaves=7,
        fit_quantiles=True,
    )
    for estimator in (model.m_pt, model.m_lo, model.m_hi):
        _lock_threads(estimator)
    model.fit(features, target)
    return model


def _fit_residual(
    features: np.ndarray, target: np.ndarray
) -> ResidualOverStatisticalModel:
    model = ResidualOverStatisticalModel(n_estimators=4)
    for estimator in (model.resid.m_pt, model.resid.m_lo, model.resid.m_hi):
        _lock_threads(estimator, leaves=7)
    model.fit(features, target)
    return model


def _point(artifact: dict[str, Any], values: list[float]) -> float:
    scored = evaluate_lightweight(artifact, values, None)
    if scored["abstained"] or scored["point"] is None:
        raise RuntimeError(f"native evaluator abstained: {scored}")
    return float(scored["point"])


def score_trajectory(
    independent: list[dict[str, Any]],
    conditioned: dict[str, Any],
    residual: list[dict[str, Any]],
    weights: list[list[float]],
    feature_row: list[float],
    feature_names: list[str],
) -> list[float]:
    """Blend the three native heads into a 48-step point trajectory."""
    named = {
        name: float(value)
        for name, value in zip(feature_names, feature_row, strict=True)
    }
    trajectory: list[float] = []
    for step in range(HORIZON_STEPS):
        named["horizon_minutes"] = float((step + 1) * STEP_MINUTES)
        parts: list[float] = []
        for artifact in (
            independent[step],
            conditioned,
            residual[step],
        ):
            ordered = [named[name] for name in artifact["feature_names"]]
            parts.append(_point(artifact, ordered))
        blend = 0.0
        for weight, value in zip(weights[step], parts, strict=True):
            blend += float(weight) * value
        trajectory.append(blend)
    return trajectory


def _export_direct(
    model: LightGBMForecaster,
    rows: np.ndarray,
    names: list[str],
    model_id: str,
    horizon_minutes: int,
) -> dict[str, Any]:
    return export_lightgbm_direct(
        model,
        rows,
        model_id=model_id,
        horizon_minutes=horizon_minutes,
        feature_names=names,
        calibration=_CALIBRATION,
        abstention=_ABSTENTION,
    )


def _export_hybrid(
    model: ResidualOverStatisticalModel,
    rows: np.ndarray,
    names: list[str],
    model_id: str,
    horizon_minutes: int,
) -> dict[str, Any]:
    return export_lightgbm_hybrid(
        model,
        rows,
        model_id=model_id,
        horizon_minutes=horizon_minutes,
        feature_names=names,
        calibration=_CALIBRATION,
        abstention=_ABSTENTION,
    )


def _replace_glucose(
    archive: dict[str, Any], event: int, *, available_utc: int, glucose: float
) -> dict[str, Any]:
    """Return a copy whose CGM row at ``event`` has the supplied reading."""
    copied = {
        key: value for key, value in archive.items() if key != "cgm"
    }
    copied["cgm"] = [
        row for row in archive["cgm"] if int(row["event_utc"]) != event
    ]
    copied["cgm"].append(
        {
            "event_utc": event,
            "available_utc": available_utc,
            "glucose_mgdl": glucose,
            "local_hour": _hour(event),
            "day_of_week": _dow(event),
        }
    )
    return copied


def build_fixture_document() -> dict[str, Any]:
    """Fit the synthetic ensemble and return the shared JSON document."""
    origins = select_origins()
    leak_event = int(origins[-1])
    archive = build_synthetic_archive(leak_event=None)
    features = feature_matrix(archive, origins)
    if not np.all(np.isfinite(features)):
        missing = [
            FEATURE_NAMES[index]
            for index in range(features.shape[1])
            if not np.all(np.isfinite(features[:, index]))
        ]
        raise RuntimeError(f"contextual features are missing: {missing}")
    research_gap = max_abs_against_research(archive, origins)
    if research_gap != 0.0:
        raise RuntimeError(
            "native features differ from the research matrix "
            f"by {research_gap}"
        )
    targets = trajectory_targets(archive, origins)
    if not np.all(np.isfinite(targets)):
        raise RuntimeError("synthetic targets are missing a 5-minute step")
    train, dev, hold = _splits(len(origins))
    names = list(FEATURE_NAMES)
    independent: list[LightGBMForecaster] = []
    residual: list[ResidualOverStatisticalModel] = []
    pred_i = np.empty_like(targets)
    pred_r = np.empty_like(targets)
    train_x = features[train]
    for step in range(HORIZON_STEPS):
        minutes = (step + 1) * STEP_MINUTES
        direct = _fit_direct(f"lgb_h{minutes}", train_x, targets[train, step])
        hybrid = _fit_residual(train_x, targets[train, step])
        independent.append(direct)
        residual.append(hybrid)
        pred_i[:, step] = direct.predict_quantiles(features)[0]
        pred_r[:, step] = hybrid.predict_quantiles(features)[0]
    conditioned = _fit_direct(
        "lgb_horizon_conditioned",
        np.vstack(
            [
                np.column_stack(
                    [
                        train_x,
                        np.full((len(train_x), 1), (step + 1) * STEP_MINUTES),
                    ]
                )
                for step in range(HORIZON_STEPS)
                if np.any(np.isfinite(targets[train, step]))
            ]
        ),
        np.concatenate(
            [
                targets[train, step]
                for step in range(HORIZON_STEPS)
                if np.any(np.isfinite(targets[train, step]))
            ]
        ),
    )
    pred_c = np.empty_like(targets)
    for step in range(HORIZON_STEPS):
        block = np.column_stack(
            [features, np.full((len(features), 1), (step + 1) * STEP_MINUTES)]
        )
        pred_c[:, step] = conditioned.predict_quantiles(block)[0]
    weights, source = _ensemble_weights([pred_i, pred_c, pred_r], targets, dev)
    hold_index = np.flatnonzero(hold)
    chosen = [
        int(hold_index[0]),
        int(hold_index[len(hold_index) // 2]),
        int(hold_index[-1]),
    ]
    probe_rows = features[chosen]
    cond_names = names + ["horizon_minutes"]
    cond_probe = np.column_stack(
        [probe_rows, np.full((len(probe_rows), 1), STEP_MINUTES)]
    )
    independent_json = [
        _export_direct(
            model,
            probe_rows,
            names,
            (
                "synthetic-lgb-independent-"
                f"h{(step + 1) * STEP_MINUTES}-seed{SEED}"
            ),
            (step + 1) * STEP_MINUTES,
        )
        for step, model in enumerate(independent)
    ]
    residual_json = [
        _export_hybrid(
            model,
            probe_rows,
            names,
            f"synthetic-lgb-residual-h{(step + 1) * STEP_MINUTES}-seed{SEED}",
            (step + 1) * STEP_MINUTES,
        )
        for step, model in enumerate(residual)
    ]
    conditioned_json = _export_direct(
        conditioned,
        cond_probe,
        cond_names,
        f"synthetic-lgb-conditioned-seed{SEED}",
        HORIZON_STEPS * STEP_MINUTES,
    )
    weight_rows = json.loads(
        json.dumps(np.asarray(weights, dtype=np.float64).tolist())
    )
    library_gap = 0.0
    cases: list[dict[str, Any]] = []
    for index in chosen:
        row = [float(value) for value in features[index]]
        native = score_trajectory(
            independent_json,
            conditioned_json,
            residual_json,
            weight_rows,
            row,
            names,
        )
        library = (
            pred_i[index] * weights[:, 0]
            + pred_c[index] * weights[:, 1]
            + pred_r[index] * weights[:, 2]
        )
        library_gap = max(
            library_gap,
            float(np.max(np.abs(np.asarray(native) - library))),
        )
        cases.append(
            {
                "origin_utc": int(origins[index]),
                "expected_features": row,
                "expected_trajectory": native,
            }
        )
    hidden_archive = _replace_glucose(
        archive,
        leak_event,
        available_utc=leak_event + 10 * 86400,
        glucose=999.0,
    )
    hidden_gap = max_abs_against_research(hidden_archive, origins)
    if hidden_gap != 0.0:
        raise RuntimeError(
            "hidden-glucose features differ from the research matrix "
            f"by {hidden_gap}"
        )
    hidden = features_at(hidden_archive, leak_event)
    if float(hidden[0]) == 999.0 or not math.isfinite(float(hidden[0])):
        raise RuntimeError("future-unavailable glucose leaked into bg_now")
    revealed = _replace_glucose(
        archive, leak_event, available_utc=leak_event, glucose=999.0
    )
    if float(features_at(revealed, leak_event)[0]) != 999.0:
        raise RuntimeError("available glucose at the origin was ignored")
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": GENERATOR,
        "seed": SEED,
        "feature_contract": FEATURE_CONTRACT,
        "feature_names": names,
        "step_minutes": STEP_MINUTES,
        "horizon_steps": HORIZON_STEPS,
        "components": [
            "independent_horizon",
            "horizon_conditioned",
            "statistical_residual",
        ],
        "weight_source": source,
        "weights_fit_on": "development_split_only",
        "split": "synthetic_chronological_60_20_20",
        "research_feature_max_abs": research_gap,
        "library_evaluator_max_abs": library_gap,
        "archive": archive,
        "leak_archive": hidden_archive,
        "independent": independent_json,
        "conditioned": conditioned_json,
        "residual": residual_json,
        "ensemble_weights": weight_rows,
        "leak_probe": {
            "origin_utc": int(origins[-1]),
            "event_utc": leak_event,
            "hidden_glucose_mgdl": 999.0,
            "causal_bg_now": float(hidden[0]),
        },
        "cases": cases,
        "intended_research_use": "offline_observational_research_only",
        "prohibited_for_treatment": True,
    }


def fixture_bytes(document: dict[str, Any]) -> bytes:
    return (
        json.dumps(document, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def shared_fixture_paths(repo_root: Path) -> tuple[Path, Path]:
    research = (
        repo_root / "aegis-research" / "tests" / "fixtures" / FIXTURE_NAME
    )
    swift = (
        repo_root / "aegis-observational" / "Tests" / "Fixtures" / FIXTURE_NAME
    )
    return research, swift


def write_shared_fixture(repo_root: Path) -> tuple[Path, Path]:
    """Write byte-identical copies for Python and Swift."""
    payload = fixture_bytes(build_fixture_document())
    research, swift = shared_fixture_paths(repo_root)
    research.parent.mkdir(parents=True, exist_ok=True)
    swift.parent.mkdir(parents=True, exist_ok=True)
    research.write_bytes(payload)
    swift.write_bytes(payload)
    return research, swift
