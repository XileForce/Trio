"""Reload frozen controls and score new origins without refitting them.

Phase 1.7 residual trees are read from the sealed text dumps. The Ridge
imputer and scaler were not stored, so those two transforms are refit on
the original bounded training rows and checked against the sealed
2824-origin cache before any later origin is scored. A mismatch stops
the control. The historical holdout is not a fit row.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import torch

from ml_research.features import FEATURE_GROUPS, select_feature_columns
from ml_research.models import RidgeARModel
from ml_research.phase17.lightgbm_trajectories import (
    HORIZON_STEPS,
    STEP_MINUTES,
    _observed_columns,
)
from ml_research.phase17.neural_data import (
    apply_channel_stats,
    observation_mask,
    pack_typed,
)
from ml_research.phase17.neural_trainer import release_gpu
from ml_research.phase17.typed_channels import (
    ModelSpec,
    build_model,
    roles_for,
)

MATCH_TOLERANCE_MGDL = 0.05


def _booster_text(path: Path) -> lgb.Booster:
    return lgb.Booster(model_str=path.read_text(encoding="utf-8"))


def split_residual_blob(
    raw: bytes, n_features: int
) -> tuple[str, np.ndarray, float]:
    """Separate a LightGBM string from the trailing Ridge coefficients."""
    width = (int(n_features) + 1) * 8
    if width <= 0 or len(raw) <= width:
        raise ValueError("Residual artifact has no model string.")
    text = raw[:-width].decode("utf-8")
    trailer = np.frombuffer(raw[-width:], dtype="<f8").copy()
    return text, trailer[:-1], float(trailer[-1])


def _finite_max_abs(left: np.ndarray, right: np.ndarray) -> float:
    ok = np.isfinite(left) & np.isfinite(right)
    if not np.any(ok):
        return float("nan")
    return float(np.max(np.abs(left[ok] - right[ok])))


def replay_phase17_lightgbm(
    model_dir: Path,
    features: np.ndarray,
    names: list[str],
    targets: np.ndarray,
    train_mask: np.ndarray,
    reference: np.ndarray | None = None,
) -> dict[str, Any]:
    """Predict the sealed contextual ensemble.

    ``features`` includes the original bounded rows in front when a
    reference is supplied, or only the query rows when the reference
    check has already passed. This function fits no tree.
    """
    contextual, contextual_names, _groups = select_feature_columns(
        features, names, FEATURE_GROUPS
    )
    del contextual_names
    probe = (
        model_dir
        / "independent_horizon"
        / "independent_horizon_step_00.txt"
    )
    if probe.is_file():
        width = int(_booster_text(probe).num_feature())
        if width != contextual.shape[1]:
            raise RuntimeError(
                "Sealed LightGBM width does not match the feature contract "
                f"({width} vs {contextual.shape[1]})."
            )
    keep = _observed_columns(contextual, train_mask)
    kept = contextual[:, keep]
    n_keep = int(np.sum(keep))
    independent = []
    kind_dir = model_dir / "independent_horizon"
    for step in range(HORIZON_STEPS):
        path = kind_dir / f"independent_horizon_step_{step:02d}.txt"
        independent.append(_booster_text(path) if path.is_file() else None)
    conditioned_path = (
        model_dir / "horizon_conditioned" / "horizon_conditioned.txt"
    )
    conditioned = (
        _booster_text(conditioned_path) if conditioned_path.is_file() else None
    )
    residual_dir = model_dir / "statistical_residual"
    residual_boosters: list[lgb.Booster | None] = []
    ridge_models: list[RidgeARModel | None] = []
    train_x = kept[train_mask]
    train_y = np.asarray(targets, dtype=np.float64)[train_mask]
    for step in range(HORIZON_STEPS):
        path = residual_dir / f"statistical_residual_step_{step:02d}.txt"
        finite = np.isfinite(train_y[:, step])
        if not path.is_file() or int(np.sum(finite)) < 40:
            residual_boosters.append(None)
            ridge_models.append(None)
            continue
        text, coef, intercept = split_residual_blob(path.read_bytes(), n_keep)
        booster = lgb.Booster(model_str=text)
        if int(booster.num_feature()) != n_keep:
            raise RuntimeError(
                "Residual booster width does not match the training columns."
            )
        if coef.shape != (n_keep,):
            raise RuntimeError("Residual ridge width does not match.")
        view = train_x[finite]
        split = max(30, int(0.70 * len(view)))
        ridge = RidgeARModel()
        ridge.fit(view[:split], train_y[finite, step][:split])
        restored = np.asarray(ridge.model.coef_, dtype=np.float64)
        intercept_gap = abs(float(ridge.model.intercept_) - intercept)
        coef_gap = (
            float(np.max(np.abs(restored - coef)))
            if restored.shape == coef.shape
            else float("inf")
        )
        if coef_gap > 1e-3 or intercept_gap > 1e-3:
            raise RuntimeError(
                "Restored ridge coefficients do not match the sealed trailer "
                f"at step {step} (coef {coef_gap}, intercept {intercept_gap})."
            )
        residual_boosters.append(booster)
        ridge_models.append(ridge)
    weights = json.loads(
        (model_dir / "multi_horizon_ensemble" / "weights.json").read_text(
            encoding="utf-8"
        )
    )
    bank = np.asarray(weights["weights"], dtype=np.float64)
    if bank.shape != (HORIZON_STEPS, 3):
        raise RuntimeError("Phase 1.7 ensemble weight shape is not 48 by 3.")
    pred_i = _predict_independent(independent, contextual)
    pred_c = _predict_conditioned(conditioned, contextual)
    pred_r = _predict_residual(residual_boosters, ridge_models, kept)
    pred_e = _blend(pred_i, pred_c, pred_r, bank)
    check = {"status": "NOT_CHECKED"}
    if reference is not None:
        gap = _finite_max_abs(pred_e, np.asarray(reference, dtype=np.float64))
        if not np.isfinite(gap) or gap > MATCH_TOLERANCE_MGDL:
            raise RuntimeError(
                "Phase 1.7 LightGBM replay does not match the sealed cache "
                f"(max abs {gap})."
            )
        check = {
            "status": "MATCH",
            "max_abs_mgdl": round(gap, 6),
            "tolerance_mgdl": MATCH_TOLERANCE_MGDL,
        }
    return {
        "independent": pred_i,
        "conditioned": pred_c,
        "residual": pred_r,
        "ensemble": pred_e,
        "verification": check,
        "components": list(weights["components"]),
        "weight_source": weights.get("weight_source"),
        "holdout_used_for_fit": False,
    }


def _predict_independent(
    models: list[lgb.Booster | None], features: np.ndarray
) -> np.ndarray:
    out = np.full((len(features), HORIZON_STEPS), np.nan, dtype=np.float64)
    block = np.asarray(features, dtype=np.float32)
    for step, model in enumerate(models):
        if model is None:
            continue
        out[:, step] = model.predict(block)
    return out


def _predict_conditioned(
    model: lgb.Booster | None, features: np.ndarray
) -> np.ndarray:
    out = np.full((len(features), HORIZON_STEPS), np.nan, dtype=np.float64)
    if model is None:
        return out
    base = np.asarray(features, dtype=np.float32)
    for step in range(HORIZON_STEPS):
        horizon = np.full((len(features), 1), (step + 1) * STEP_MINUTES)
        out[:, step] = model.predict(np.column_stack([base, horizon]))
    return out


def _predict_residual(
    boosters: list[lgb.Booster | None],
    ridges: list[RidgeARModel | None],
    kept: np.ndarray,
) -> np.ndarray:
    out = np.full((len(kept), HORIZON_STEPS), np.nan, dtype=np.float64)
    view = np.asarray(kept, dtype=np.float64)
    for step, booster in enumerate(boosters):
        ridge = ridges[step]
        if booster is None or ridge is None:
            continue
        base, _lo, _hi = ridge.predict_quantiles(view)
        residual = booster.predict(np.asarray(view, dtype=np.float32))
        out[:, step] = np.asarray(base, dtype=np.float64) + residual
    return out


def _blend(
    independent: np.ndarray,
    conditioned: np.ndarray,
    residual: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    parts = (independent, conditioned, residual)
    out = np.full_like(independent, np.nan)
    for step in range(HORIZON_STEPS):
        block = np.column_stack([part[:, step] for part in parts])
        ok = np.all(np.isfinite(block), axis=1)
        if not np.any(ok):
            continue
        out[ok, step] = block[ok] @ weights[step]
    return out


def predict_phase17_lstm(
    model_path: Path,
    contract_path: Path,
    windows: np.ndarray,
    *,
    batch_size: int = 512,
) -> np.ndarray:
    """Median path from a context-144 window. The window is not a slice."""
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if int(contract["context_length"]) != int(windows.shape[1]):
        raise ValueError(
            "Phase 1.7 LSTM context does not match the rebuilt window."
        )
    names = tuple(contract["channel_names"])
    if windows.shape[-1] != len(names):
        raise ValueError("Phase 1.7 LSTM channels do not match the window.")
    blob = torch.load(model_path, map_location="cpu", weights_only=False)
    spec = ModelSpec.from_dict(blob["spec"])
    if int(spec.context_length) != int(windows.shape[1]):
        raise ValueError("Checkpoint context does not match the contract.")
    net = build_model(spec)
    net.load_state_dict(blob["state_dict"])
    net.eval()
    roles = roles_for(names)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    center = float(contract["target_center"])
    scale = float(contract["target_scale"])
    emitted = tuple(int(step) for step in contract["emitted_step_indices"])
    out = np.full((windows.shape[0], 48), np.nan, dtype=np.float64)
    try:
        net = net.to(device)
        with torch.no_grad():
            for start in range(0, windows.shape[0], batch_size):
                stop = min(windows.shape[0], start + batch_size)
                raw = np.array(windows[start:stop], dtype=np.float32, copy=True)
                observed = observation_mask(raw, roles)
                scaled = apply_channel_stats(
                    raw, observed, roles, contract["standardization"]
                )
                packed = pack_typed(scaled, observed)
                xb = torch.from_numpy(np.ascontiguousarray(packed)).to(device)
                forecast = net(xb).float().cpu().numpy()
                median = forecast[:, :, 1].astype(np.float64) * scale + center
                for column, step in enumerate(emitted):
                    out[start:stop, step] = median[:, column]
    finally:
        net.to("cpu")
        release_gpu()
    return out
