"""Conditional distillation. The quantitative gate runs before any fit.

Students are fit on development rows and scored against observed glucose.
A closed gate does not train a student.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.phase16.tier4_metrics import (
    distillation_gate,
    endpoint_table,
)
from ml_research.phase17.teacher_registry import (
    ensemble_license,
    license_for_teacher_name,
)


def teacher_gate_row(
    name: str,
    challenger: dict[str, Any],
    lightgbm: dict[str, Any],
    patchtst: dict[str, Any],
    skill_vs_lightgbm: dict[str, Any],
    skill_vs_patchtst: dict[str, Any],
) -> dict[str, Any]:
    """License comes from checkpoint metadata, then the numeric gate."""
    decision = license_for_teacher_name(name)
    row = distillation_gate(
        name,
        challenger,
        lightgbm,
        patchtst,
        skill_vs_lightgbm,
        skill_vs_patchtst,
        license_id=decision.get("license"),
        license_allows_distillation=bool(decision["eligible"]),
    )
    row["license_status"] = decision["status"]
    row["repo"] = decision.get("repo")
    return row


def ensemble_gate_row(
    name: str,
    members: list[str],
    challenger: dict[str, Any],
    lightgbm: dict[str, Any],
    patchtst: dict[str, Any],
    skill_vs_lightgbm: dict[str, Any],
    skill_vs_patchtst: dict[str, Any],
) -> dict[str, Any]:
    decision = ensemble_license(members)
    row = distillation_gate(
        name,
        challenger,
        lightgbm,
        patchtst,
        skill_vs_lightgbm,
        skill_vs_patchtst,
        license_id=decision.get("license"),
        license_allows_distillation=bool(decision["eligible"]),
    )
    row["license_status"] = decision["status"]
    row["member_licenses"] = decision.get("members")
    return row


def _design(features: np.ndarray) -> np.ndarray:
    flat = np.asarray(features, dtype=np.float64)
    if flat.ndim == 1:
        flat = flat.reshape(-1, 1)
    elif flat.ndim > 2:
        flat = flat.reshape(flat.shape[0], -1)
    finite = np.isfinite(flat)
    filled = np.where(finite, flat, 0.0)
    bias = np.ones((filled.shape[0], 1), dtype=np.float64)
    return np.column_stack([bias, filled])


def _fit_linear(design: np.ndarray, target: np.ndarray) -> np.ndarray:
    ok = np.isfinite(target) & np.all(np.isfinite(design), axis=1)
    if int(np.sum(ok)) < design.shape[1]:
        raise ValueError("Not enough development rows to fit a student.")
    coef, *_rest = np.linalg.lstsq(design[ok], target[ok], rcond=None)
    return np.asarray(coef, dtype=np.float64)


def _predict(design: np.ndarray, coef: np.ndarray) -> np.ndarray:
    return design @ coef


def fit_dev_students(
    features: np.ndarray,
    observed: np.ndarray,
    teacher: np.ndarray,
    dev_mask: np.ndarray,
    holdout_mask: np.ndarray,
) -> dict[str, Any]:
    """Three students. Targets on the development mask only.

    Evaluation is against observed glucose on the holdout mask. Teacher
    values on the holdout are not training targets.
    """
    design = _design(features)
    dev = np.asarray(dev_mask, dtype=bool)
    hold = np.asarray(holdout_mask, dtype=bool)
    if np.any(dev & hold):
        raise ValueError("Development and holdout masks overlap.")
    y = np.asarray(observed, dtype=np.float64)
    teach = np.asarray(teacher, dtype=np.float64)
    y_dev = np.where(dev, y, np.nan)
    teach_dev = np.where(dev, teach, np.nan)
    observed_coef = _fit_linear(design, y_dev)
    teacher_coef = _fit_linear(design, teach_dev)
    combined_target = np.where(
        dev & np.isfinite(y) & np.isfinite(teach),
        0.5 * y + 0.5 * teach,
        np.nan,
    )
    combined_coef = _fit_linear(design, combined_target)
    students = {
        "observed_outcome_only": observed_coef,
        "teacher_only": teacher_coef,
        "combined_objective": combined_coef,
    }
    scored: dict[str, Any] = {}
    for name, coef in students.items():
        pred = _predict(design, coef)
        ok = hold & np.isfinite(y) & np.isfinite(pred)
        mae = None if not np.any(ok) else round(
            float(np.mean(np.abs(pred[ok] - y[ok]))), 4
        )
        body: dict[str, Any] = {
            "fit_split": "development",
            "eval_target": "observed_glucose",
            "holdout_used_for_fit": False,
            "mae": mae,
            "n": int(np.sum(ok)),
        }
        if y.ndim == 2 and y.shape[1] >= 12 and pred.ndim == 2:
            body["endpoints"] = endpoint_table(y, pred, hold)
        scored[name] = body
    return {
        "ran": True,
        "students": scored,
        "n_dev": int(np.sum(dev)),
        "n_holdout": int(np.sum(hold)),
    }


def closed_gate(reason: str, checks: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "run": False,
        "skipped": True,
        "reason": reason,
        "checks": checks,
        "students": None,
    }
