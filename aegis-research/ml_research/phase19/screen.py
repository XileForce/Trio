"""Development-only LightGBM family screening.

Every comparison uses the calibration slice. The historical holdout is
not an argument of the decision rule.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.phase19.causality import CausalFeatureError


def assert_rows_disjoint(
    left: np.ndarray, right: np.ndarray, label: str
) -> None:
    if left.size == 0 or right.size == 0:
        return
    overlap = int(np.intersect1d(left, right).size)
    if overlap:
        raise CausalFeatureError(f"{label} overlaps the excluded rows")


def path_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    """Mean absolute error over finite cells, plus the row-wise tail."""
    actual = np.asarray(truth, dtype=np.float64)
    pred = np.asarray(prediction, dtype=np.float64)
    if actual.shape != pred.shape or actual.ndim != 2:
        raise ValueError("Metrics need matching (rows, horizons) arrays.")
    error = np.abs(pred - actual)
    finite = np.isfinite(error)
    if not np.any(finite):
        return {
            "mae": float("nan"),
            "rmse": float("nan"),
            "p90": float("nan"),
            "p95": float("nan"),
            "n_cells": 0.0,
            "n_rows": 0.0,
        }
    flat = error[finite]
    row = np.full(actual.shape[0], np.nan, dtype=np.float64)
    counts = np.sum(finite, axis=1)
    sums = np.sum(np.where(finite, error, 0.0), axis=1)
    ok = counts > 0
    row[ok] = sums[ok] / counts[ok]
    tail = row[np.isfinite(row)]
    return {
        "mae": float(np.mean(flat)),
        "rmse": float(np.sqrt(np.mean((pred - actual)[finite] ** 2))),
        "p90": float(np.quantile(tail, 0.90)),
        "p95": float(np.quantile(tail, 0.95)),
        "n_cells": float(flat.size),
        "n_rows": float(tail.size),
    }


def skill_of(baseline_mae: float, candidate_mae: float) -> float:
    if not np.isfinite(baseline_mae) or not np.isfinite(candidate_mae):
        return float("nan")
    return float(baseline_mae - candidate_mae)


def _row_mae(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    error = np.abs(prediction - truth)
    finite = np.isfinite(error)
    counts = np.sum(finite, axis=1)
    sums = np.sum(np.where(finite, error, 0.0), axis=1)
    out = np.full(truth.shape[0], np.nan, dtype=np.float64)
    ok = counts > 0
    out[ok] = sums[ok] / counts[ok]
    return out


def block_skill_test(
    truth: np.ndarray,
    baseline: np.ndarray,
    candidate: np.ndarray,
    *,
    n_blocks: int = 8,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    """One-sided block bootstrap of baseline MAE minus candidate MAE."""
    base_row = _row_mae(truth, baseline)
    cand_row = _row_mae(truth, candidate)
    finite = np.isfinite(base_row) & np.isfinite(cand_row)
    base_row = base_row[finite]
    cand_row = cand_row[finite]
    if base_row.size < n_blocks * 5:
        return {"skill": float("nan"), "p_value": float("nan"), "n_blocks": 0.0}
    size = base_row.size // n_blocks
    usable = size * n_blocks
    base_blocks = base_row[:usable].reshape(n_blocks, size)
    cand_blocks = cand_row[:usable].reshape(n_blocks, size)
    skills = np.mean(base_blocks, axis=1) - np.mean(cand_blocks, axis=1)
    observed = float(np.mean(skills))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, skills.size, size=(n_boot, skills.size))
    boots = np.mean(skills[draws], axis=1)
    p_value = float(np.mean(boots <= 0.0))
    p_value = max(p_value, 1.0 / (n_boot + 1.0))
    return {
        "skill": observed,
        "p_value": p_value,
        "n_blocks": float(skills.size),
    }


def fold_stability(
    truth: np.ndarray,
    baseline: np.ndarray,
    candidate: np.ndarray,
    *,
    n_folds: int = 4,
) -> dict[str, float]:
    """Sign agreement of skill across chronological folds of the eval set."""
    base_row = _row_mae(truth, baseline)
    cand_row = _row_mae(truth, candidate)
    finite = np.isfinite(base_row) & np.isfinite(cand_row)
    base_row = base_row[finite]
    cand_row = cand_row[finite]
    if base_row.size < n_folds * 5:
        return {"positive_folds": 0.0, "n_folds": 0.0, "stable": 0.0}
    size = base_row.size // n_folds
    positive = 0
    for fold in range(n_folds):
        sl = slice(fold * size, (fold + 1) * size)
        skill = float(np.mean(base_row[sl]) - np.mean(cand_row[sl]))
        if skill > 0.0:
            positive += 1
    return {
        "positive_folds": float(positive),
        "n_folds": float(n_folds),
        "stable": 1.0 if positive >= n_folds - 1 else 0.0,
    }


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Adjusted p-values. NaN inputs stay NaN and are not counted."""
    raw = np.asarray(p_values, dtype=np.float64)
    adjusted = np.full(raw.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(raw)
    if not np.any(finite):
        return adjusted
    values = raw[finite]
    order = np.argsort(values)
    ranked = values[order]
    width = ranked.size
    running = 1.0
    adj_ranked = np.empty(width, dtype=np.float64)
    for index in range(width - 1, -1, -1):
        running = min(running, float(ranked[index]) * width / (index + 1))
        adj_ranked[index] = running
    placed = np.empty(width, dtype=np.float64)
    placed[order] = np.clip(adj_ranked, 0.0, 1.0)
    adjusted[np.flatnonzero(finite)] = placed
    return adjusted


def missingness(matrix: np.ndarray) -> float:
    values = np.asarray(matrix, dtype=np.float64)
    if values.size == 0:
        return float("nan")
    return float(np.mean(~np.isfinite(values)))


def max_abs_correlation(
    candidate: np.ndarray,
    baseline: np.ndarray,
    *,
    max_rows: int = 4000,
) -> float:
    """Largest absolute correlation between a new column and the baseline."""
    left = np.asarray(candidate, dtype=np.float64)
    right = np.asarray(baseline, dtype=np.float64)
    if left.ndim == 1:
        left = left.reshape(-1, 1)
    if left.shape[0] != right.shape[0] or left.shape[1] == 0:
        return float("nan")
    if left.shape[0] > max_rows:
        left = left[:max_rows]
        right = right[:max_rows]
    best = 0.0
    found = False
    for column in range(left.shape[1]):
        series = left[:, column]
        for other in range(right.shape[1]):
            pair = np.isfinite(series) & np.isfinite(right[:, other])
            if int(np.sum(pair)) < 30:
                continue
            x = series[pair]
            y = right[pair, other]
            if float(np.std(x)) < 1e-8 or float(np.std(y)) < 1e-8:
                continue
            corr = float(np.corrcoef(x, y)[0, 1])
            if np.isfinite(corr):
                best = max(best, abs(corr))
                found = True
    if not found:
        return float("nan")
    return best


def gain_and_split(boosters: list[Any]) -> dict[str, list[float]]:
    """Average LightGBM gain and split counts across horizon boosters."""
    gain = None
    split = None
    count = 0
    for booster in boosters:
        if booster is None:
            continue
        gain_row = np.asarray(
            booster.feature_importance(importance_type="gain"), dtype=np.float64
        )
        split_row = np.asarray(
            booster.feature_importance(importance_type="split"),
            dtype=np.float64,
        )
        gain = gain_row if gain is None else gain + gain_row
        split = split_row if split is None else split + split_row
        count += 1
    if gain is None or split is None or count == 0:
        return {"gain": [], "split": []}
    return {
        "gain": (gain / count).tolist(),
        "split": (split / count).tolist(),
    }


def shap_mean_abs(
    booster: Any, features: np.ndarray, limit: int = 512
) -> list[float]:
    """Mean absolute TreeSHAP contribution, excluding the bias column."""
    if booster is None or features.size == 0:
        return []
    block = np.asarray(features[:limit], dtype=np.float32)
    contrib = np.asarray(
        booster.predict(block, pred_contrib=True), dtype=np.float64
    )
    if contrib.ndim != 2 or contrib.shape[1] < 2:
        return []
    return np.mean(np.abs(contrib[:, :-1]), axis=0).tolist()


def permute_block_columns(
    matrix: np.ndarray,
    columns: np.ndarray,
    *,
    n_blocks: int,
    seed: int,
) -> np.ndarray:
    """Reorder chronological blocks of the selected columns."""
    out = np.array(matrix, copy=True)
    chosen = np.asarray(columns, dtype=np.int64)
    if chosen.size == 0:
        return out
    size = out.shape[0] // n_blocks
    usable = size * n_blocks
    if size < 1:
        return out
    view = out[:usable, chosen].reshape(n_blocks, size, chosen.size)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_blocks)
    out[:usable, chosen] = view[order].reshape(usable, chosen.size)
    return out


def decide_family(
    *,
    skill: float,
    adjusted_p: float,
    missing: float,
    redundancy: float,
    stable: bool,
    n_rows: float,
    family_id: str,
) -> str:
    """Retain, reject, or leave a family inconclusive. Holdout is not used."""
    if not np.isfinite(skill) or n_rows < 500 or missing > 0.95:
        return "inconclusive"
    redundant = np.isfinite(redundancy) and redundancy >= 0.98 and skill < 0.05
    if skill <= 0.0 or redundant:
        return "reject"
    if family_id == "F" and skill <= 0.0:
        return "reject"
    if not np.isfinite(adjusted_p) or adjusted_p > 0.10 or not stable:
        return "inconclusive"
    return "retain"
