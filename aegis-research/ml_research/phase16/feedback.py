"""Offline feedback over an ``aegis.archive.v1`` document.

Import, validate, and link matured outcomes without rewriting forecasts.
Train a challenger only on the earlier partition and score it on the
untouched later partition. Nothing here installs a model or talks to a phone.

Shadow predictions are paired alternative forecasts under Trio's treatment
policy. They are not counterfactual treatment outcomes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.models import RidgeARModel
from ml_research.phase16.archive import (
    SHADOW_PREDICTION_MEANING,
    duplicate_report,
    validate_archive,
)
from ml_research.privacy import assert_private_output_path

PRODUCTION_PURGE_HOURS = 30.0


def load_archive(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def import_archive(path: str | Path) -> dict[str, Any]:
    """Validate provenance, schema, integrity, and duplicates."""
    document = load_archive(path)
    errors = validate_archive(document)
    dupes = duplicate_report(document)
    if dupes["duplicate_records"] or dupes["duplicate_forecasts"]:
        errors.append("duplicates")
    synthetic = bool(
        isinstance(document.get("source_provenance"), dict)
        and document["source_provenance"].get("synthetic") is True
    )
    return {
        "document": document,
        "errors": errors,
        "duplicates": dupes,
        "synthetic": synthetic,
        "valid": not errors,
        "shadow_prediction_meaning": SHADOW_PREDICTION_MEANING,
    }


def link_matured_outcomes(document: dict[str, Any]) -> list[dict[str, Any]]:
    """Join outcomes onto copies. The original forecast lists are not edited."""
    by_id = {str(row["record_id"]): row for row in document["records"]}
    linked: list[dict[str, Any]] = []
    for outcome in document["matured_outcomes"]:
        source = by_id[str(outcome["record_id"])]
        linked.append(
            {
                "record_id": source["record_id"],
                "origin_timestamp_utc": source["origin_timestamp_utc"],
                "native_forecasts": source["native_forecasts"],
                "experimental_forecasts": source["experimental_forecasts"],
                "outcome": outcome,
            }
        )
    return linked


def _series(values: list[float] | tuple[float, ...], step: int) -> float | None:
    if step < 0 or step >= len(values):
        return None
    value = values[step]
    if value is None:
        return None
    return float(value)


def evaluate_native_vs_experimental(
    linked: list[dict[str, Any]],
    horizon_min: int = 30,
) -> dict[str, Any]:
    """Point error of archived forecasts against matured glucose."""
    step = horizon_min // 5 - 1
    native_ae: list[float] = []
    experimental_ae: list[float] = []
    abstained = 0
    for row in linked:
        outcome = row["outcome"]
        if outcome.get("maturity_status") != "matured":
            continue
        observations = outcome.get("observations") or []
        if step >= len(observations):
            continue
        truth = observations[step].get("value_mg_dl")
        if truth is None:
            continue
        truth_f = float(truth)
        for forecast in row["native_forecasts"]:
            if forecast.get("available") is not True:
                abstained += 1
                continue
            pred = _series(forecast.get("values_mg_dl") or [], step)
            if pred is None:
                continue
            native_ae.append(abs(pred - truth_f))
        for forecast in row["experimental_forecasts"]:
            if forecast.get("eligible") is not True:
                abstained += 1
                continue
            pred = _series(forecast.get("point_mg_dl") or [], step)
            if pred is None:
                continue
            experimental_ae.append(abs(pred - truth_f))
    return {
        "horizon_min": horizon_min,
        "native_mae": _mae(native_ae),
        "experimental_mae": _mae(experimental_ae),
        "n_native": len(native_ae),
        "n_experimental": len(experimental_ae),
        "abstention_count": abstained,
        "shadow_prediction_meaning": SHADOW_PREDICTION_MEANING,
        "counterfactual_treatment_effect": None,
    }


def _mae(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(values))


def build_training_examples(
    linked: list[dict[str, Any]],
    horizon_min: int = 30,
) -> list[dict[str, Any]]:
    """Chronological examples whose inputs stop at the forecast origin."""
    step = horizon_min // 5 - 1
    ordered = sorted(linked, key=lambda row: int(row["origin_timestamp_utc"]))
    history: list[tuple[int, float]] = []
    examples: list[dict[str, Any]] = []
    for row in ordered:
        origin = int(row["origin_timestamp_utc"])
        usable_pairs = sorted(
            (ts, value) for ts, value in history if ts <= origin
        )
        usable = [value for _, value in usable_pairs]
        outcome = row["outcome"]
        target = None
        if outcome.get("maturity_status") == "matured":
            observations = outcome.get("observations") or []
            if step < len(observations):
                raw = observations[step].get("value_mg_dl")
                target = None if raw is None else float(raw)
        if len(usable) >= 3 and target is not None:
            examples.append(
                {
                    "origin_timestamp_utc": origin,
                    "features": [usable[-3], usable[-2], usable[-1]],
                    "target": target,
                }
            )
        for point in row["outcome"].get("observations") or []:
            history.append(
                (
                    int(point["timestamp_utc"]),
                    float(point["value_mg_dl"]),
                )
            )
    examples.sort(key=lambda row: int(row["origin_timestamp_utc"]))
    return examples


def partition_examples(
    examples: list[dict[str, Any]],
    *,
    synthetic: bool,
    holdout_frac: float = 0.30,
    horizon_min: int = 30,
) -> dict[str, Any]:
    """Keep the last slice untouched. Real archives use a 30 hour purge."""
    if len(examples) < 8:
        raise ValueError("Not enough archived examples to partition.")
    origins = [int(row["origin_timestamp_utc"]) for row in examples]
    span_hours = (origins[-1] - origins[0]) / 3600.0
    purge_hours = PRODUCTION_PURGE_HOURS
    limitation = None
    if span_hours <= PRODUCTION_PURGE_HOURS * 2:
        if not synthetic:
            raise ValueError(
                "Archive span is shorter than the 30 hour production purge. "
                "Refusing a weaker split for a non-synthetic archive."
            )
        purge_hours = horizon_min / 60.0
        limitation = (
            "Synthetic span is shorter than the 30 hour production purge. "
            "The fixture uses a horizon embargo only."
        )
    purge_sec = int(purge_hours * 3600)
    cut = max(4, int(len(examples) * (1.0 - holdout_frac)))
    train = examples[:cut]
    rest = examples[cut:]
    if not rest:
        raise ValueError("Untouched partition is empty.")
    train_end = int(train[-1]["origin_timestamp_utc"])
    untouched = [
        row
        for row in rest
        if int(row["origin_timestamp_utc"]) >= train_end + purge_sec
    ]
    if len(untouched) < 2:
        raise ValueError("Untouched partition is empty after the embargo.")
    return {
        "train": train,
        "untouched": untouched,
        "purge_hours": purge_hours,
        "limitation": limitation,
    }


def train_and_freeze_challenger(
    examples: list[dict[str, Any]],
    *,
    synthetic: bool,
    freeze_dir: str | Path,
    horizon_min: int = 30,
    allow_public_synthetic: bool = False,
) -> dict[str, Any]:
    """Fit on the early partition and score the later one without refitting."""
    parts = partition_examples(
        examples, synthetic=synthetic, horizon_min=horizon_min
    )
    x_train = np.asarray(
        [row["features"] for row in parts["train"]], dtype=np.float64
    )
    y_train = np.asarray(
        [row["target"] for row in parts["train"]], dtype=np.float64
    )
    x_test = np.asarray(
        [row["features"] for row in parts["untouched"]], dtype=np.float64
    )
    y_test = np.asarray(
        [row["target"] for row in parts["untouched"]], dtype=np.float64
    )
    model = RidgeARModel(alpha=1.0)
    model.fit(x_train, y_train)
    pred, lo, hi = model.predict_quantiles(x_test)
    abs_err = np.abs(pred - y_test)
    out_dir = assert_private_output_path(
        freeze_dir, allow_public_synthetic=allow_public_synthetic
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    candidate = {
        "model_id": "archive_ridge_challenger",
        "family": "RidgeAR",
        "status": "REVIEWED_CANDIDATE_NOT_PROMOTED",
        "prohibited_for_treatment": True,
        "shadow_prediction_meaning": SHADOW_PREDICTION_MEANING,
        "counterfactual_treatment_effect": None,
        "train_origins": [
            row["origin_timestamp_utc"] for row in parts["train"]
        ],
        "untouched_origins": [
            row["origin_timestamp_utc"] for row in parts["untouched"]
        ],
        "untouched_mae": float(np.mean(abs_err)),
        "untouched_n": int(len(y_test)),
        "purge_hours": parts["purge_hours"],
        "limitation": parts["limitation"],
        "coef": [float(v) for v in model.model.coef_],
        "intercept": float(model.model.intercept_),
        "interval_note": (
            "q05/q95 are the RidgeAR fixed offsets, not a new calibrator."
        ),
    }
    path = out_dir / "reviewed_candidate.json"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.write_text(json.dumps(candidate, indent=2), encoding="utf-8")
    return {"candidate": candidate, "path": str(path), "lo": lo, "hi": hi}


def run_offline_feedback(
    archive_path: str | Path,
    freeze_dir: str | Path,
    *,
    allow_public_synthetic: bool = False,
) -> dict[str, Any]:
    """Full local pipeline. Returns before any forecast object is mutated."""
    loaded = import_archive(archive_path)
    if not loaded["valid"]:
        return {
            "status": "BLOCKED",
            "errors": loaded["errors"],
            "duplicates": loaded["duplicates"],
        }
    document = loaded["document"]
    forecast_snapshot = json.dumps(document["records"], sort_keys=True)
    linked = link_matured_outcomes(document)
    comparison = evaluate_native_vs_experimental(linked)
    examples = build_training_examples(linked)
    frozen = train_and_freeze_challenger(
        examples,
        synthetic=loaded["synthetic"],
        freeze_dir=freeze_dir,
        allow_public_synthetic=allow_public_synthetic,
    )
    if json.dumps(document["records"], sort_keys=True) != forecast_snapshot:
        raise RuntimeError("Offline feedback mutated archived forecasts.")
    return {
        "status": "PASS",
        "comparison": comparison,
        "n_examples": len(examples),
        "candidate": frozen["candidate"],
        "candidate_path": frozen["path"],
        "shadow_prediction_meaning": SHADOW_PREDICTION_MEANING,
    }
