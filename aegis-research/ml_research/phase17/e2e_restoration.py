"""End-to-end restoration from a raw synthetic archive.

The reload path builds causal features, runs the frozen neural net and
the frozen LightGBM boosters, forms trajectories, applies the frozen
ensemble weights and calibrator, abstains, and scores matured outcomes.
It does not refit those models and it does not return persistence.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import torch

from ml_research.models import LightGBMForecaster
from ml_research.phase16.tier4_metrics import abstain_mask
from ml_research.phase17.ensembles import (
    apply_calibration,
    apply_scheme,
    calibrate_on_dev,
    fit_schemes,
)
from ml_research.phase17.freeze import (
    canonical_config_hash,
    hash_tree,
    write_phase17_epoch,
)
from ml_research.phase17.lightgbm_trajectories import (
    HORIZON_STEPS,
    TrajectoryTrainConfig,
    trajectory_targets,
)
from ml_research.phase17.neural_data import (
    apply_channel_stats,
    observation_mask,
    pack_typed,
    slice_context,
)
from ml_research.phase17.neural_trainer import predict_path
from ml_research.phase17.sequence_contract import (
    build_causal_sequences,
    channel_names_for,
)
from ml_research.phase17.typed_channels import (
    ModelSpec,
    build_model,
    roles_for,
    value_flags,
)

SYNTHETIC_SEED = 17
CONTEXT = 32
_BASE = 1_700_000_000


def synthetic_tables(n_steps: int = 240) -> dict[str, Any]:
    """Deterministic archive. Values are not a health export."""
    generator = np.random.default_rng(SYNTHETIC_SEED)
    start = _BASE
    events = [start + step * 300 for step in range(n_steps)]
    wave = 120.0 + 15.0 * np.sin(np.arange(n_steps) / 8.0)
    noise = generator.normal(0.0, 1.5, size=n_steps)
    glucose = np.round(wave + noise, 3)
    return {
        "cgm": {
            "event_utc": events,
            "available_utc": list(events),
            "glucose_mgdl": [float(value) for value in glucose],
            "utc_offset_min": [-480] * n_steps,
            "local_hour": [12.0] * n_steps,
            "day_of_week": [2] * n_steps,
            "is_tz_shift": [False] * n_steps,
        },
        "insulin": {
            "start_utc": [],
            "end_utc": [],
            "available_utc": [],
            "units": [],
            "delivery_reason": [],
            "source_name": [],
            "is_suspend": [],
        },
        "meals": {
            "event_utc": [],
            "available_utc": [],
            "nutrient_type": [],
            "grams": [],
        },
        "manual_context": {
            "event_utc": [],
            "available_utc": [],
            "tag": [],
            "value": [],
        },
        "wearables": {
            "record_type": [],
            "start_utc": [],
            "end_utc": [],
            "available_utc": [],
            "value": [],
        },
        "workouts": {
            "start_utc": [],
            "end_utc": [],
            "available_utc": [],
            "total_kcal": [],
        },
        "timezone_context": {"iana": "America/Los_Angeles"},
    }


def synthetic_origins(tables: dict[str, Any]) -> np.ndarray:
    events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    start = CONTEXT - 1
    stop = len(events) - HORIZON_STEPS
    return np.ascontiguousarray(events[start:stop])


def causal_features(
    tables: dict[str, Any], origins: np.ndarray
) -> tuple[np.ndarray, tuple[str, ...], np.ndarray]:
    """Causal CGM sequences and the matured 48-step targets."""
    batch = build_causal_sequences(
        tables,
        origins,
        contract="cgm_only",
        context_len=CONTEXT,
    )
    targets = trajectory_targets(
        tables["cgm"]["event_utc"],
        tables["cgm"]["glucose_mgdl"],
        origins,
    )
    return batch.values, batch.channel_names, targets


def _spec(names: tuple[str, ...]) -> ModelSpec:
    flags = value_flags(roles_for(names))
    return ModelSpec(
        family="lstm",
        encoder="typed",
        n_channels=len(names),
        context_length=CONTEXT,
        horizon=HORIZON_STEPS,
        hidden=8,
        n_layers=1,
        dropout=0.0,
        is_value=flags,
        tier="restoration",
    )


def _pack(
    values: np.ndarray,
    names: tuple[str, ...],
    stats: list[dict[str, Any]],
) -> np.ndarray:
    roles = roles_for(names)
    window = slice_context(values, CONTEXT)
    observed = observation_mask(window, roles)
    scaled = apply_channel_stats(window, observed, roles, stats)
    return pack_typed(scaled, observed)


def _channel_stats_from_train(
    values: np.ndarray,
    names: tuple[str, ...],
    train: np.ndarray,
) -> list[dict[str, Any]]:
    roles = roles_for(names)
    window = slice_context(values, CONTEXT)
    observed = observation_mask(window, roles)
    stats: list[dict[str, Any]] = []
    fit = window[train]
    fit_obs = observed[train]
    for col, role in enumerate(roles):
        if role.kind != "value":
            stats.append(
                {"center": 0.0, "scale": 1.0, "method": "identity"}
            )
            continue
        sample = fit[:, :, col][fit_obs[:, :, col] > 0.5]
        sample = sample[np.isfinite(sample)]
        center = float(np.mean(sample)) if sample.size else 0.0
        scale = float(np.std(sample)) if sample.size else 1.0
        if scale < 1e-6:
            scale = 1.0
        stats.append(
            {"center": center, "scale": scale, "method": "zscore"}
        )
    return stats


def _train_neural(
    packed: np.ndarray,
    targets: np.ndarray,
    train: np.ndarray,
    spec: ModelSpec,
    center: float,
    scale: float,
) -> torch.nn.Module:
    net = build_model(spec)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    x = torch.from_numpy(packed[train])
    y = torch.from_numpy(targets[train].astype(np.float32))
    y = (y - np.float32(center)) / np.float32(scale)
    net.train()
    for _epoch in range(4):
        opt.zero_grad(set_to_none=True)
        median = net(x)[:, :, 1]
        loss = torch.mean((median - y) ** 2)
        loss.backward()
        opt.step()
    net.eval()
    return net


def _tabular(values: np.ndarray) -> np.ndarray:
    glucose = np.asarray(values[:, -8:, 0], dtype=np.float64)
    last = glucose[:, -1]
    mean = np.nanmean(glucose, axis=1)
    std = np.nanstd(glucose, axis=1)
    return np.column_stack([last, mean, std])


def _fit_lightgbm(
    tabular: np.ndarray, targets: np.ndarray, train: np.ndarray
) -> list[lgb.Booster]:
    config = TrajectoryTrainConfig(
        n_estimators=3, num_leaves=4, min_train_rows=8
    )
    boosters: list[lgb.Booster] = []
    for step in range(HORIZON_STEPS):
        model = LightGBMForecaster(
            name=f"restore_h{step}",
            n_estimators=config.n_estimators,
            learning_rate=0.1,
            num_leaves=config.num_leaves,
            fit_quantiles=False,
        )
        y = targets[train, step]
        finite = np.isfinite(y)
        model.fit(tabular[train][finite], y[finite])
        booster = model.m_pt.booster_
        boosters.append(booster)
    return boosters


def _predict_lightgbm(
    boosters: list[lgb.Booster], tabular: np.ndarray
) -> np.ndarray:
    out = np.empty((tabular.shape[0], HORIZON_STEPS), dtype=np.float64)
    for step, booster in enumerate(boosters):
        out[:, step] = booster.predict(tabular)
    return out


def _splits(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dev is long enough for a 20-row conformal slice."""
    hold_n = 24
    dev_n = 48
    if n < hold_n + dev_n + 20:
        raise RuntimeError("Synthetic archive is too short to restore.")
    train = np.zeros(n, dtype=bool)
    dev = np.zeros(n, dtype=bool)
    hold = np.zeros(n, dtype=bool)
    train_end = n - hold_n - dev_n
    dev_end = train_end + dev_n
    train[:train_end] = True
    dev[train_end:dev_end] = True
    hold[dev_end:] = True
    return train, dev, hold


def _neural_path(
    net: torch.nn.Module,
    packed: np.ndarray,
    center: float,
    scale: float,
) -> np.ndarray:
    info = {
        "amp": "fp32",
        "target_center": center,
        "target_scale": scale,
    }
    return predict_path(
        net,
        packed,
        info,
        tuple(range(HORIZON_STEPS)),
        device=torch.device("cpu"),
    )


def write_restoration_files(epoch_dir: Path) -> dict[str, Any]:
    """Fit restoration models and write them. Does not seal the epoch."""
    tables = synthetic_tables()
    origins = synthetic_origins(tables)
    values, names, targets = causal_features(tables, origins)
    if tuple(names) != channel_names_for("cgm_only"):
        raise RuntimeError("Synthetic CGM channels changed.")
    train, dev, hold = _splits(len(origins))
    stats = _channel_stats_from_train(values, names, train)
    packed = _pack(values, names, stats)
    glucose = values[:, -1, 0]
    finite = glucose[np.isfinite(glucose)]
    center = float(np.mean(finite))
    scale = float(np.std(finite))
    if scale < 1e-6:
        scale = 1.0
    spec = _spec(names)
    net = _train_neural(packed, targets, train, spec, center, scale)
    neural = _neural_path(net, packed, center, scale)
    tabular = _tabular(values)
    boosters = _fit_lightgbm(tabular, targets, train)
    trees = _predict_lightgbm(boosters, tabular)
    schemes = fit_schemes(
        targets[:, 11],
        {"neural": neural[:, 11], "lightgbm": trees[:, 11]},
        dev,
    )
    chosen = "mse"
    point = apply_scheme(
        schemes,
        chosen,
        {"neural": neural[:, 11], "lightgbm": trees[:, 11]},
    )
    # Broadcast the 60-minute blend across the trajectory by mixing paths
    # with the same weights. Every step stays a model output.
    weights = {
        key: float(value)
        for key, value in zip(
            schemes[chosen]["keys"], schemes[chosen]["weights"]
        )
    }
    blended = (
        weights["neural"] * neural + weights["lightgbm"] * trees
    )
    calibration = calibrate_on_dev(targets[:, 11], point, dev)
    epoch_dir.mkdir(parents=True, exist_ok=True)
    model_path = epoch_dir / "restoration_lstm.pt"
    torch.save(
        {"state_dict": net.state_dict(), "spec": spec.as_dict()},
        model_path,
    )
    tree_dir = epoch_dir / "restoration_lightgbm"
    tree_dir.mkdir(parents=True, exist_ok=True)
    for step, booster in enumerate(boosters):
        text = booster.model_to_string()
        (tree_dir / f"step_{step:02d}.txt").write_text(text, encoding="utf-8")
    contract = {
        "channel_names": list(names),
        "standardization": stats,
        "target_center": center,
        "target_scale": scale,
        "context_length": CONTEXT,
        "horizon_steps": HORIZON_STEPS,
        "scheme": chosen,
        "weights": schemes[chosen],
        "calibration": calibration,
        "seed": SYNTHETIC_SEED,
        "n_origins": int(len(origins)),
    }
    contract_path = epoch_dir / "restoration_contract.json"
    contract_path.write_text(
        json.dumps(contract, indent=2), encoding="utf-8"
    )
    persistence = np.repeat(glucose[:, None], HORIZON_STEPS, axis=1)
    if np.allclose(neural, persistence, equal_nan=True):
        raise RuntimeError("Neural restoration collapsed to persistence.")
    probe = {
        "neural": neural[hold],
        "lightgbm": trees[hold],
        "blended": blended[hold],
    }
    np.savez(epoch_dir / "probe.npz", **probe)
    return {
        "n_holdout": int(np.sum(hold)),
        "weights": weights,
        "contract": contract,
        "config_hash": canonical_config_hash(contract),
    }


def seal_synthetic_epoch(epoch_dir: Path) -> dict[str, Any]:
    """Fit the restoration models and seal a phase17 epoch around them."""
    info = write_restoration_files(epoch_dir)
    files = hash_tree(epoch_dir)
    manifest = {
        "epoch_id": "phase17_epoch",
        "freeze_version": "phase1.7_v1",
        "files": files,
        "external_hashes": {},
        "config_hashes": {
            "restoration_contract": info["config_hash"],
        },
        "restoration": {
            "seed": SYNTHETIC_SEED,
            "inference": "frozen_forward",
            "n_holdout": info["n_holdout"],
        },
        "portfolio": {"restoration_models": True},
        "n_post_freeze_cutoffs": 0,
    }
    write_phase17_epoch(epoch_dir, manifest, allow_public_synthetic=True)
    return info


def _load_boosters(tree_dir: Path) -> list[lgb.Booster]:
    boosters: list[lgb.Booster] = []
    for step in range(HORIZON_STEPS):
        text = (tree_dir / f"step_{step:02d}.txt").read_text(encoding="utf-8")
        boosters.append(lgb.Booster(model_str=text))
    return boosters


def _max_abs(left: np.ndarray, right: np.ndarray) -> float:
    gap = np.abs(np.asarray(left) - np.asarray(right))
    return float(np.max(gap))


def run_frozen_e2e(epoch_dir: str | Path) -> dict[str, Any]:
    """Reload the sealed epoch and score matured synthetic outcomes."""
    root = Path(epoch_dir)
    manifest = json.loads(
        (root / "freeze_manifest.json").read_text(encoding="utf-8")
    )
    contract = json.loads(
        (root / "restoration_contract.json").read_text(encoding="utf-8")
    )
    if int(contract["seed"]) != SYNTHETIC_SEED:
        raise RuntimeError("Restoration seed does not match the archive.")
    tables = synthetic_tables()
    origins = synthetic_origins(tables)
    values, names, targets = causal_features(tables, origins)
    _train, dev, hold = _splits(len(origins))
    packed = _pack(values, tuple(names), contract["standardization"])
    blob = torch.load(
        root / "restoration_lstm.pt", map_location="cpu", weights_only=False
    )
    spec = ModelSpec.from_dict(blob["spec"])
    net = build_model(spec)
    net.load_state_dict(blob["state_dict"])
    net.eval()
    neural = _neural_path(
        net,
        packed,
        float(contract["target_center"]),
        float(contract["target_scale"]),
    )
    boosters = _load_boosters(root / "restoration_lightgbm")
    trees = _predict_lightgbm(boosters, _tabular(values))
    scheme = contract["scheme"]
    weights = contract["weights"]
    point60 = apply_scheme(
        {scheme: weights},
        scheme,
        {"neural": neural[:, 11], "lightgbm": trees[:, 11]},
    )
    key_w = {
        key: float(value)
        for key, value in zip(weights["keys"], weights["weights"])
    }
    blended = key_w["neural"] * neural + key_w["lightgbm"] * trees
    lo, hi = apply_calibration(point60, contract["calibration"]["params"])
    observed = np.ones(len(origins), dtype=np.float64)
    abstain = abstain_mask(lo, hi, observed, 60)
    scored = hold & ~abstain & np.isfinite(targets[:, 11])
    err = np.abs(blended[scored, 11] - targets[scored, 11])
    stored = np.load(root / "probe.npz")
    neural_gap = _max_abs(neural[hold], stored["neural"])
    tree_gap = _max_abs(trees[hold], stored["lightgbm"])
    blend_gap = _max_abs(blended[hold], stored["blended"])
    persistence = np.repeat(values[:, -1, 0:1], HORIZON_STEPS, axis=1)
    distinct = not np.allclose(neural[hold], persistence[hold], equal_nan=True)
    passed = (
        neural_gap < 1e-4
        and tree_gap < 1e-4
        and blend_gap < 1e-4
        and distinct
        and int(np.sum(scored)) > 0
        and manifest.get("restoration", {}).get("inference") == "frozen_forward"
    )
    return {
        "passed": passed,
        "inference": "frozen_forward",
        "persistence_only": False,
        "stages": [
            "causal_features",
            "frozen_neural_inference",
            "frozen_lightgbm_inference",
            "trajectory",
            "ensemble",
            "calibration",
            "abstention",
            "matured_outcome",
        ],
        "neural_reload_max_abs": neural_gap,
        "lightgbm_reload_max_abs": tree_gap,
        "ensemble_reload_max_abs": blend_gap,
        "n_matured": int(np.sum(scored)),
        "matured_mae_60m": (
            None if err.size == 0 else round(float(np.mean(err)), 4)
        ),
        "n_abstained_holdout": int(np.sum(hold & abstain)),
        "holdout_used_for_weights": False,
        "dev_rows": int(np.sum(dev)),
    }
