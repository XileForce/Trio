"""Serializable contextual LightGBM graph.

Independent boosters, the horizon-conditioned booster, residual
boosters, Ridge coefficients, imputation medians, scales, the column
mask, feature names, and per-horizon weights are all files. A
prediction array is not accepted as a substitute.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from ml_research.phase17.lightgbm_trajectories import (
    HORIZON_STEPS,
    STEP_MINUTES,
    _predict_ensemble,
)
from ml_research.phase19.parity import require_feature_width

GRAPH_KIND = "phase19_contextual_lightgbm_graph_v1"
N_COMPONENTS = 3


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def booster_from_text(text: str) -> lgb.Booster:
    """Load one point booster. Quantile heads are not part of this graph."""
    if not text or "tree" not in text:
        raise ValueError("Booster text is empty or not a LightGBM model.")
    return lgb.Booster(model_str=text)


def booster_text(model: Any) -> str:
    """Point-booster string from a fitted ``LightGBMForecaster``."""
    point = getattr(model, "m_pt", None)
    booster = getattr(point, "booster_", None)
    if booster is None:
        raise ValueError("Fitted model has no LightGBM point booster.")
    return str(booster.model_to_string())


def residual_payload(model: Any) -> dict[str, Any]:
    """Ridge, imputer, scaler, and residual booster. No pickle."""
    base = model.base
    coef = np.asarray(base.model.coef_, dtype=np.float64).reshape(-1)
    intercept = float(np.asarray(base.model.intercept_).reshape(-1)[0])
    return {
        "imputer_statistics": np.asarray(
            base.imputer.statistics_, dtype=np.float64
        ).tolist(),
        "scaler_mean": np.asarray(base.scaler.mean_, dtype=np.float64).tolist(),
        "scaler_scale": np.asarray(
            base.scaler.scale_, dtype=np.float64
        ).tolist(),
        "ridge_coef": coef.tolist(),
        "ridge_intercept": intercept,
        "booster_text": booster_text(model.resid),
    }


def _predict_booster(booster: lgb.Booster, features: np.ndarray) -> np.ndarray:
    return np.asarray(
        booster.predict(np.asarray(features, dtype=np.float32)),
        dtype=np.float64,
    )


def predict_residual_step(
    payload: dict[str, Any], features: np.ndarray
) -> np.ndarray:
    """Ridge on median-imputed scaled columns plus a residual booster.

    The residual booster sees the raw columns, including NaN, which is
    how ``ResidualOverStatisticalModel`` was fit.
    """
    raw = np.asarray(features, dtype=np.float64)
    stats = np.asarray(payload["imputer_statistics"], dtype=np.float64)
    mean = np.asarray(payload["scaler_mean"], dtype=np.float64)
    scale = np.asarray(payload["scaler_scale"], dtype=np.float64)
    coef = np.asarray(payload["ridge_coef"], dtype=np.float64)
    if raw.shape[1] != stats.shape[0]:
        raise ValueError("Residual features do not match the stored mask.")
    finite = np.isfinite(raw)
    filled = np.where(finite, raw, stats)
    scaled = (filled - mean) / scale
    base = scaled @ coef + float(payload["ridge_intercept"])
    text = payload["booster_text"]
    booster = payload.get("_booster")
    if booster is None:
        booster = booster_from_text(text)
        payload["_booster"] = booster
    resid = _predict_booster(booster, raw)
    return base + resid


def _predict_independent(
    boosters: list[lgb.Booster | None], features: np.ndarray
) -> np.ndarray:
    out = np.full((features.shape[0], HORIZON_STEPS), np.nan, dtype=np.float64)
    matrix = np.asarray(features, dtype=np.float32)
    for step, booster in enumerate(boosters):
        if booster is None:
            continue
        out[:, step] = _predict_booster(booster, matrix)
    return out


def _predict_conditioned_reference(
    booster: lgb.Booster | None, features: np.ndarray
) -> np.ndarray:
    """One LightGBM call per horizon. Row-identical to the batched path."""
    out = np.full((features.shape[0], HORIZON_STEPS), np.nan, dtype=np.float64)
    if booster is None:
        return out
    matrix = np.asarray(features, dtype=np.float64)
    for step in range(HORIZON_STEPS):
        horizon = np.full((matrix.shape[0], 1), (step + 1) * STEP_MINUTES)
        block = np.column_stack([matrix, horizon])
        out[:, step] = _predict_booster(booster, block)
    return out


def _predict_conditioned(
    booster: lgb.Booster | None, features: np.ndarray
) -> np.ndarray:
    """All horizons for a row chunk in one LightGBM call.

    Each row is still the feature vector plus that step's horizon
    minute. The booster sees the same rows as the per-step loop.
    """
    out = np.full((features.shape[0], HORIZON_STEPS), np.nan, dtype=np.float64)
    if booster is None or features.shape[0] == 0:
        return out
    matrix = np.asarray(features, dtype=np.float32)
    horizons = (
        (np.arange(1, HORIZON_STEPS + 1) * STEP_MINUTES).astype(np.float32)
    )
    chunk = 2048
    for start in range(0, matrix.shape[0], chunk):
        block = matrix[start : start + chunk]
        width = int(block.shape[0])
        repeated = np.repeat(block, HORIZON_STEPS, axis=0)
        hor = np.tile(horizons, width).reshape(-1, 1)
        stacked = np.concatenate([repeated, hor], axis=1)
        pred = _predict_booster(booster, stacked)
        out[start : start + width] = pred.reshape(width, HORIZON_STEPS)
    return out


def _predict_residual(
    steps: list[dict[str, Any] | None],
    features: np.ndarray,
    keep: np.ndarray,
) -> np.ndarray:
    out = np.full((features.shape[0], HORIZON_STEPS), np.nan, dtype=np.float64)
    view = np.asarray(features, dtype=np.float64)[:, keep]
    for step, payload in enumerate(steps):
        if payload is None:
            continue
        out[:, step] = predict_residual_step(payload, view)
    return out


def predict_components(
    graph: dict[str, Any], features: np.ndarray
) -> dict[str, np.ndarray]:
    """Independent, conditioned, residual, and the weighted ensemble."""
    matrix = require_feature_width(features, len(graph["feature_names"]))
    independent = _predict_independent(graph["independent"], matrix)
    conditioned = _predict_conditioned(graph["conditioned"], matrix)
    residual = _predict_residual(
        graph["residual"],
        matrix,
        np.asarray(graph["residual_keep"], dtype=bool),
    )
    weights = np.asarray(graph["weights"], dtype=np.float64)
    ensemble = _predict_ensemble(
        [independent, conditioned, residual], weights
    )
    return {
        "independent": independent,
        "conditioned": conditioned,
        "residual": residual,
        "ensemble": ensemble,
    }


def predict_graph(graph: dict[str, Any], features: np.ndarray) -> np.ndarray:
    """Ensemble trajectory. This does not by itself authorize a score."""
    return predict_components(graph, features)["ensemble"]


def predict_executable(
    graph: dict[str, Any], features: np.ndarray
) -> np.ndarray:
    """Score only a graph that was saved, reloaded, and parity-checked."""
    if isinstance(graph, np.ndarray):
        raise TypeError("A prediction array is not an executable model.")
    if not graph.get("export_verified"):
        raise RuntimeError(
            "Refusing to evaluate an in-memory fit. Save the graph, "
            "reload it, and require numerical parity first."
        )
    return predict_graph(graph, features)


def predict_blend(
    broad: np.ndarray, recent: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Per-horizon convex mix. A missing parent stays missing."""
    left = np.asarray(broad, dtype=np.float64)
    right = np.asarray(recent, dtype=np.float64)
    coef = np.asarray(weights, dtype=np.float64)
    if left.shape != right.shape or coef.shape != (HORIZON_STEPS, 2):
        raise ValueError("Blend inputs must be (n, 48) with 48x2 weights.")
    mixed = np.full(left.shape, np.nan, dtype=np.float64)
    for step in range(HORIZON_STEPS):
        finite = np.isfinite(left[:, step]) & np.isfinite(right[:, step])
        mixed[finite, step] = (
            coef[step, 0] * left[finite, step]
            + coef[step, 1] * right[finite, step]
        )
    return mixed


def _step_name(kind: str, step: int) -> str:
    return f"{kind}_step_{step:02d}"


def save_parent_graph(directory: str | Path, graph: dict[str, Any]) -> Path:
    """Write every component. Coefficients stay in this private directory."""
    dest = Path(directory)
    dest.mkdir(parents=True, exist_ok=True)
    names = list(graph["feature_names"])
    keep = np.asarray(graph["residual_keep"], dtype=bool)
    weights = np.asarray(graph["weights"], dtype=np.float64)
    if weights.shape != (HORIZON_STEPS, N_COMPONENTS):
        raise ValueError("Ensemble weights must have shape (48, 3).")
    if keep.shape != (len(names),):
        raise ValueError("Residual mask does not match the feature names.")
    meta = {
        "kind": GRAPH_KIND,
        "feature_names": names,
        "residual_keep": keep.astype(int).tolist(),
        "weights": weights.tolist(),
        "weight_source": str(graph["weight_source"]),
        "fit_excludes_holdout": True,
        "independent_present": [
            booster is not None for booster in graph["independent"]
        ],
        "conditioned_present": graph["conditioned"] is not None,
        "residual_present": [
            payload is not None for payload in graph["residual"]
        ],
    }
    (dest / "graph.json").write_text(
        json.dumps(meta), encoding="utf-8"
    )
    for step, booster in enumerate(graph["independent"]):
        if booster is None:
            continue
        text = graph["independent_text"][step]
        _write_text(
            dest / "independent" / f"{_step_name('independent', step)}.txt",
            text,
        )
    if graph["conditioned"] is not None:
        _write_text(dest / "conditioned.txt", graph["conditioned_text"])
    for step, payload in enumerate(graph["residual"]):
        if payload is None:
            continue
        body = {
            key: payload[key]
            for key in (
                "imputer_statistics",
                "scaler_mean",
                "scaler_scale",
                "ridge_coef",
                "ridge_intercept",
            )
        }
        path = dest / "residual" / f"{_step_name('residual', step)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body), encoding="utf-8")
        _write_text(
            dest / "residual" / f"{_step_name('residual', step)}.txt",
            payload["booster_text"],
        )
    return dest


def load_parent_graph(directory: str | Path) -> dict[str, Any]:
    """Reload boosters and linear pieces. The result is not yet sealed."""
    dest = Path(directory)
    meta = json.loads((dest / "graph.json").read_text(encoding="utf-8"))
    if meta.get("kind") != GRAPH_KIND:
        raise ValueError("Directory is not a Phase 1.9 LightGBM graph.")
    independent: list[lgb.Booster | None] = []
    independent_text: list[str | None] = []
    for step, present in enumerate(meta["independent_present"]):
        if not present:
            independent.append(None)
            independent_text.append(None)
            continue
        text = _read_text(
            dest / "independent" / f"{_step_name('independent', step)}.txt"
        )
        independent.append(booster_from_text(text))
        independent_text.append(text)
    conditioned = None
    conditioned_text = None
    if meta["conditioned_present"]:
        conditioned_text = _read_text(dest / "conditioned.txt")
        conditioned = booster_from_text(conditioned_text)
    residual: list[dict[str, Any] | None] = []
    for step, present in enumerate(meta["residual_present"]):
        if not present:
            residual.append(None)
            continue
        payload = json.loads(
            (
                dest / "residual" / f"{_step_name('residual', step)}.json"
            ).read_text(encoding="utf-8")
        )
        payload["booster_text"] = _read_text(
            dest / "residual" / f"{_step_name('residual', step)}.txt"
        )
        residual.append(payload)
    graph = {
        "kind": GRAPH_KIND,
        "feature_names": list(meta["feature_names"]),
        "residual_keep": np.asarray(meta["residual_keep"], dtype=bool),
        "weights": np.asarray(meta["weights"], dtype=np.float64),
        "weight_source": str(meta["weight_source"]),
        "independent": independent,
        "independent_text": independent_text,
        "conditioned": conditioned,
        "conditioned_text": conditioned_text,
        "residual": residual,
        "export_verified": False,
    }
    return graph


def load_independent_texts(
    directory: str | Path, n_steps: int = HORIZON_STEPS
) -> list[str | None]:
    """Recover persisted independent boosters. Missing steps stay absent."""
    dest = Path(directory)
    texts: list[str | None] = []
    found = 0
    for step in range(n_steps):
        path = dest / f"independent_step_{step:02d}.txt"
        if not path.is_file():
            texts.append(None)
            continue
        texts.append(_read_text(path))
        found += 1
    if found == 0:
        raise FileNotFoundError(f"No independent boosters under {dest.name}.")
    return texts


def graph_from_parts(
    *,
    feature_names: list[str],
    independent_text: list[str | None],
    conditioned_text: str | None,
    residual: list[dict[str, Any] | None],
    residual_keep: np.ndarray,
    weights: np.ndarray,
    weight_source: str,
) -> dict[str, Any]:
    """Assemble an in-memory graph. It cannot be scored until sealed."""
    boosters = [
        None if text is None else booster_from_text(text)
        for text in independent_text
    ]
    conditioned = (
        None
        if conditioned_text is None
        else booster_from_text(conditioned_text)
    )
    return {
        "kind": GRAPH_KIND,
        "feature_names": list(feature_names),
        "residual_keep": np.asarray(residual_keep, dtype=bool),
        "weights": np.asarray(weights, dtype=np.float64),
        "weight_source": weight_source,
        "independent": boosters,
        "independent_text": list(independent_text),
        "conditioned": conditioned,
        "conditioned_text": conditioned_text,
        "residual": residual,
        "export_verified": False,
    }
