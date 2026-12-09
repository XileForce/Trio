"""Numerical parity between two forecast tensors.

Tolerances are absolute milligrams per deciliter. A finite-mask
mismatch is never absorbed into the value tolerance: a NaN on one
side and a number on the other is a different emission.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Same booster, same float32 input, after a text reload.
RELOAD_ATOL_MGDL = 1e-4
# Float32 storage of a float64 prediction.
FLOAT32_ROUNDTRIP_ATOL_MGDL = 1e-3
# Phase 1.7 replay used this bound for "the same scored model".
MATERIAL_MODEL_ATOL_MGDL = 0.05


def numerical_parity(
    left: np.ndarray,
    right: np.ndarray,
    *,
    atol: float,
    rtol: float = 0.0,
) -> dict[str, Any]:
    """Compare values and finite masks. Shapes must already agree."""
    actual = np.asarray(left, dtype=np.float64)
    expected = np.asarray(right, dtype=np.float64)
    if actual.shape != expected.shape:
        return {
            "equivalent": False,
            "reason": "shape",
            "left_shape": list(actual.shape),
            "right_shape": list(expected.shape),
            "atol_mgdl": atol,
        }
    finite_left = np.isfinite(actual)
    finite_right = np.isfinite(expected)
    mismatch = finite_left != finite_right
    both = finite_left & finite_right
    n_both = int(np.sum(both))
    max_abs = 0.0
    max_rel = 0.0
    within = True
    if n_both:
        delta = np.abs(actual[both] - expected[both])
        scale = np.maximum(np.abs(actual[both]), np.abs(expected[both]))
        max_abs = float(np.max(delta))
        with np.errstate(divide="ignore", invalid="ignore"):
            relative = np.where(scale > 0.0, delta / scale, 0.0)
        max_rel = float(np.max(relative))
        limit = float(atol) + float(rtol) * scale
        within = bool(np.all(delta <= limit))
    equivalent = int(np.sum(mismatch)) == 0 and within
    return {
        "equivalent": equivalent,
        "reason": "ok" if equivalent else "values_or_mask",
        "atol_mgdl": float(atol),
        "rtol": float(rtol),
        "n": int(actual.size),
        "n_both_finite": n_both,
        "n_mask_mismatch": int(np.sum(mismatch)),
        "n_left_finite": int(np.sum(finite_left)),
        "n_right_finite": int(np.sum(finite_right)),
        "max_abs_mgdl": None if n_both == 0 else round(max_abs, 6),
        "max_rel": None if n_both == 0 else round(max_rel, 8),
    }


def require_feature_width(features: np.ndarray, width: int) -> np.ndarray:
    """Reject a matrix that is not the frozen feature contract."""
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != int(width):
        raise ValueError(
            f"Feature matrix must have width {width}; "
            f"received {matrix.shape}."
        )
    return matrix


def hide_columns(features: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Set selected columns to NaN. Missing context is not stored as zero."""
    matrix = np.array(np.asarray(features, dtype=np.float64), copy=True)
    index = np.asarray(columns, dtype=np.int64)
    if index.size and (np.any(index < 0) or np.any(index >= matrix.shape[1])):
        raise ValueError("Column index is outside the feature matrix.")
    if index.size:
        matrix[:, index] = np.nan
    return matrix
