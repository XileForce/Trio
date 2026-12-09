"""Synthetic multi-horizon LightGBM trajectory ensemble fixture.

The selected research architecture (``TrajectoryTrainConfig`` defaults)
is 48 direct 5-minute steps, an independent forest of 40 trees, a
horizon-conditioned forest of 40 trees, and a residual forest of 25
trees, each with 31 leaves. Storing a separate forest for every step
would be 3,160 trees. This module stores one forest per member at that
tree count and depth, then evaluates it at all 48 horizons and combines
the three members with per-horizon non-negative weights.

Weights and leaf values are synthetic. Nothing here is a fitted
checkpoint or a personal health record.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ml_research.mobile_export.lightweight_compiled import (
    CompiledLightweightModel,
    benchmark_compiled_model,
)
from ml_research.mobile_export.lightweight_contract import (
    evaluate_lightweight,
    with_integrity,
)

GENERATOR_VERSION = "aegis.representative_trajectory_ensemble.generator.v1"
SCHEMA_VERSION = "aegis.representative_trajectory_ensemble.v1"
FIXTURE_NAME = "representative_trajectory_ensemble_v1.json"
HORIZON_STEPS = 48
STEP_MINUTES = 5
LEAVES = 31
INDEPENDENT_TREES = 40
CONDITIONED_TREES = 40
RESIDUAL_TREES = 25
FEATURE_WIDTH = 60
TRAINING_LEARNING_RATE = 0.05
MEMBER_ORDER = (
    "independent_horizon",
    "horizon_conditioned",
    "statistical_residual",
)
_UNIT = 1.0 / 256.0
_PASSING_CONTEXT = {
    "input_schema_version": "aegis.features.v1",
    "data_age_seconds": 60.0,
    "observation_staleness_seconds": 30.0,
    "eligibility_flags": ["cgm_sensor_active"],
}


def feature_names() -> list[str]:
    """Sixty synthetic contextual names. ``bg_now`` stays first."""
    names = ["bg_now", "bg_roc_15m", "hr"]
    names.extend(f"ctx_{index:02d}" for index in range(3, FEATURE_WIDTH))
    if len(names) != FEATURE_WIDTH:
        raise ValueError("feature width drifted from 60")
    return names


def _abstention(fixtures: Path) -> dict[str, Any]:
    golden = fixtures / "lightweight_golden_fixtures_v1.json"
    document = json.loads(golden.read_text(encoding="utf-8"))
    block = document["models"]["ridge_ar"]["abstention"]
    if not isinstance(block, dict):
        raise ValueError("golden abstention block is missing")
    return json.loads(json.dumps(block))


def _scale(head: str, tree_index: int) -> float:
    if head == "point":
        return _UNIT if tree_index % 2 == 0 else 0.0
    if head == "0.05":
        return -_UNIT
    return _UNIT


def _balanced_tree(
    leaf_values: list[float],
    feature_count: int,
    tree_index: int,
    horizon_feature: int | None,
) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any] | None] = []
    missing = ("NaN", "None", "Zero")[tree_index % 3]

    def build(lo: int, hi: int, depth: int) -> int:
        node_id = len(nodes)
        nodes.append(None)
        if hi - lo == 1:
            nodes[node_id] = {
                "node_id": node_id,
                "is_leaf": True,
                "leaf_value": leaf_values[lo],
            }
            return node_id
        mid = (lo + hi) // 2
        feature = (tree_index + depth) % feature_count
        threshold = 0.0
        if feature == 0:
            threshold = 120.0
        elif feature == 2:
            threshold = 80.0
        if (
            horizon_feature is not None
            and depth == 0
            and tree_index % 4 == 0
        ):
            feature = horizon_feature
            threshold = 120.0
        left = build(lo, mid, depth + 1)
        right = build(mid, hi, depth + 1)
        nodes[node_id] = {
            "node_id": node_id,
            "is_leaf": False,
            "feature_index": feature,
            "threshold": threshold,
            "default_left": True,
            "missing_type": missing,
            "decision_type": "<=",
            "left_child": left,
            "right_child": right,
        }
        return node_id

    build(0, len(leaf_values), 0)
    built = [node for node in nodes if node is not None]
    if len(built) != len(nodes):
        raise ValueError("tree builder left an empty slot")
    return built


def _max_depth(nodes: list[dict[str, Any]]) -> int:
    children: dict[int, tuple[int, ...]] = {}
    for node in nodes:
        if node["is_leaf"]:
            children[int(node["node_id"])] = ()
        else:
            children[int(node["node_id"])] = (
                int(node["left_child"]),
                int(node["right_child"]),
            )

    def walk(index: int) -> int:
        kids = children[index]
        if not kids:
            return 0
        return 1 + max(walk(child) for child in kids)

    return walk(0)


def _forest(
    head: str,
    tree_count: int,
    feature_count: int,
    horizon_feature: int | None,
) -> dict[str, Any]:
    trees = []
    for tree_index in range(tree_count):
        scale = _scale(head, tree_index)
        values = [scale if index % 2 else 0.0 for index in range(LEAVES)]
        trees.append(
            {
                "nodes": _balanced_tree(
                    values,
                    feature_count,
                    tree_index,
                    horizon_feature,
                )
            }
        )
    return {
        "base_score": 0.0,
        "learning_rate": 1.0,
        "training_learning_rate": TRAINING_LEARNING_RATE,
        "shrinkage_folded_into_leaves": True,
        "trees": trees,
    }


def _artifact(
    *,
    model_id: str,
    family: str,
    names: list[str],
    tree_count: int,
    horizon_feature: int | None,
    abstention: dict[str, Any],
    ridge: dict[str, Any] | None,
) -> dict[str, Any]:
    width = len(names)
    preprocessing: dict[str, Any] = {
        "imputer_medians": [0.0] * width,
    }
    body: dict[str, Any] = {
        "schema_version": "aegis.lightweight_model.v1",
        "model_id": model_id,
        "model_family": family,
        "horizon_minutes": HORIZON_STEPS * STEP_MINUTES,
        "feature_names": list(names),
        "missing_sentinel": None,
        "approval_status": "research_only_unapproved",
        "preprocessing": preprocessing,
        "calibration": {
            "method": "none",
            "q_hat": None,
            "lower_offset": 0.0,
            "upper_offset": 0.0,
        },
        "abstention": abstention,
        "trees": _forest("point", tree_count, width, horizon_feature),
        "quantile_heads": {
            "0.05": {
                "trees": _forest(
                    "0.05", tree_count, width, horizon_feature
                )
            },
            "0.95": {
                "trees": _forest(
                    "0.95", tree_count, width, horizon_feature
                )
            },
        },
    }
    if ridge is not None:
        preprocessing["scaler_means"] = [0.0] * width
        preprocessing["scaler_stds"] = [1.0] * width
        body["ridge"] = ridge
    return with_integrity(body)


def _row(step: int) -> list[float | None]:
    """Dyadic contextual row. One slot is missing on some steps."""
    roc_unit = float((step % 5) - 2) * 0.25
    values: list[float | None] = [100.0 + float(step), roc_unit, 72.0]
    for index in range(3, FEATURE_WIDTH):
        if step % 11 == 0 and index == 7:
            values.append(None)
            continue
        sign = -1.0 if (step + index) % 2 else 1.0
        values.append(sign * 0.5)
    if len(values) != FEATURE_WIDTH:
        raise ValueError("row width drifted")
    return values


def _weights(step: int) -> list[float]:
    """Non-negative dyadic weights that sum to 1."""
    slot = step % 3
    independent = (4 + slot) / 8.0
    residual = 1.0 / 8.0
    conditioned = 1.0 - independent - residual
    weights = [independent, conditioned, residual]
    if abs(sum(weights) - 1.0) > 0.0 or any(item < 0.0 for item in weights):
        raise ValueError("ensemble weights are not a probability vector")
    return weights


def _numeric(prediction: dict[str, Any]) -> dict[str, float]:
    if prediction["abstained"]:
        raise ValueError("representative row abstained: " + str(prediction))
    return {
        "point": float(prediction["point"]),
        "q05": float(prediction["q05"]),
        "q95": float(prediction["q95"]),
    }


def _combine(
    parts: dict[str, dict[str, float]], weights: list[float]
) -> dict[str, float]:
    combined = {"point": 0.0, "q05": 0.0, "q95": 0.0}
    for name, weight in zip(MEMBER_ORDER, weights, strict=True):
        for key in combined:
            combined[key] += weight * parts[name][key]
    return combined


def build_representative_document(fixtures: Path) -> dict[str, Any]:
    """Build the ensemble document and prove Python parity before return."""
    names = feature_names()
    conditioned_names = [*names, "horizon_minutes"]
    abstention = _abstention(fixtures)
    independent = _artifact(
        model_id="synthetic-independent-h48-t40-l31",
        family="lightgbm_direct",
        names=names,
        tree_count=INDEPENDENT_TREES,
        horizon_feature=None,
        abstention=abstention,
        ridge=None,
    )
    conditioned = _artifact(
        model_id="synthetic-conditioned-h48-t40-l31",
        family="lightgbm_direct",
        names=conditioned_names,
        tree_count=CONDITIONED_TREES,
        horizon_feature=FEATURE_WIDTH,
        abstention=abstention,
        ridge=None,
    )
    residual = _artifact(
        model_id="synthetic-residual-h48-t25-l31",
        family="lightgbm_hybrid_ridge",
        names=names,
        tree_count=RESIDUAL_TREES,
        horizon_feature=None,
        abstention=abstention,
        ridge={
            "intercept": 128.0,
            "coefficients": [0.0] * FEATURE_WIDTH,
        },
    )
    members = {
        "independent_horizon": independent,
        "horizon_conditioned": conditioned,
        "statistical_residual": residual,
    }
    depth = _max_depth(independent["trees"]["trees"][0]["nodes"])
    nodes_per_tree = len(independent["trees"]["trees"][0]["nodes"])
    if depth != 5 or nodes_per_tree != 61:
        raise ValueError(
            f"tree shape depth={depth} nodes={nodes_per_tree}, want 5 and 61"
        )
    compiled = {
        name: CompiledLightweightModel(model)
        for name, model in members.items()
    }
    cases = []
    for step in range(HORIZON_STEPS):
        raw = _row(step)
        horizon_minutes = (step + 1) * STEP_MINUTES
        conditioned_row: list[float | None] = [*raw, float(horizon_minutes)]
        rows = {
            "independent_horizon": raw,
            "horizon_conditioned": conditioned_row,
            "statistical_residual": raw,
        }
        parts: dict[str, dict[str, float]] = {}
        for name in MEMBER_ORDER:
            reference = _numeric(
                evaluate_lightweight(
                    members[name], rows[name], _PASSING_CONTEXT
                )
            )
            flat = _numeric(
                compiled[name].evaluate(rows[name], _PASSING_CONTEXT)
            )
            for key in reference:
                if reference[key] != flat[key]:
                    raise ValueError(f"{name} compiled drift on {key}")
            parts[name] = reference
        weights = _weights(step)
        expected = _combine(parts, weights)
        cases.append(
            {
                "id": f"horizon_{step:02d}",
                "step_index": step,
                "horizon_minutes": horizon_minutes,
                "features": raw,
                "conditioned_features": conditioned_row,
                "weights": weights,
                "members": parts,
                "expected": expected,
            }
        )
    points = [case["expected"]["point"] for case in cases]
    if len(set(points)) < 2:
        raise ValueError("48-step ensemble did not vary across horizons")
    return {
        "schema_version": SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "weights": "synthetic",
        "not_a_trained_checkpoint": True,
        "not_personal_health_data": True,
        "architecture": {
            "kind": "multi_horizon_ensemble",
            "selected_reference": (
                "TrajectoryTrainConfig defaults: 48 steps, "
                "40 independent trees, 40 conditioned trees, "
                "25 residual trees, 31 leaves, learning rate 0.05"
            ),
            "horizon_steps": HORIZON_STEPS,
            "step_minutes": STEP_MINUTES,
            "horizon_minutes": HORIZON_STEPS * STEP_MINUTES,
            "independent_estimators": INDEPENDENT_TREES,
            "conditioned_estimators": CONDITIONED_TREES,
            "residual_estimators": RESIDUAL_TREES,
            "num_leaves": LEAVES,
            "nodes_per_tree": nodes_per_tree,
            "max_depth": depth,
            "feature_width": FEATURE_WIDTH,
            "conditioned_extra_feature": "horizon_minutes",
            "training_learning_rate": TRAINING_LEARNING_RATE,
            "formula_learning_rate": 1.0,
            "member_order": list(MEMBER_ORDER),
            "stored_forests": (
                "One forest per member. A distinct forest for every "
                "horizon would be 3160 trees and is not duplicated."
            ),
            "full_horizon_forest_count": (
                HORIZON_STEPS * INDEPENDENT_TREES
                + CONDITIONED_TREES
                + HORIZON_STEPS * RESIDUAL_TREES
            ),
        },
        "context": _PASSING_CONTEXT,
        "members": members,
        "cases": cases,
    }


def measure_python_parity(document: dict[str, Any]) -> dict[str, Any]:
    """Cold/warm timing for each member, then exact ensemble parity."""
    context = document["context"]
    benches = {}
    worst = 0.0
    for name in MEMBER_ORDER:
        if name == "horizon_conditioned":
            rows = [case["conditioned_features"] for case in document["cases"]]
        else:
            rows = [case["features"] for case in document["cases"]]
        bench = benchmark_compiled_model(
            document["members"][name], rows, context
        )
        benches[name] = bench
        worst = max(worst, float(bench["parity_max_abs"]))
    ensemble_gap = 0.0
    compiled = {
        name: CompiledLightweightModel(document["members"][name])
        for name in MEMBER_ORDER
    }
    for case in document["cases"]:
        parts = {}
        for name in MEMBER_ORDER:
            row = (
                case["conditioned_features"]
                if name == "horizon_conditioned"
                else case["features"]
            )
            parts[name] = _numeric(compiled[name].evaluate(row, context))
            for key in ("point", "q05", "q95"):
                ensemble_gap = max(
                    ensemble_gap,
                    abs(parts[name][key] - float(case["members"][name][key])),
                )
        combined = _combine(parts, [float(item) for item in case["weights"]])
        for key in ("point", "q05", "q95"):
            ensemble_gap = max(
                ensemble_gap,
                abs(combined[key] - float(case["expected"][key])),
            )
    if worst > 0.0 or ensemble_gap > 0.0:
        raise ValueError(
            f"representative parity gap member={worst} ensemble={ensemble_gap}"
        )
    return {
        "members": benches,
        "ensemble_max_abs": ensemble_gap,
        "iphone_compatibility_claimed": False,
    }


def dump_document(document: dict[str, Any]) -> bytes:
    return (json.dumps(document, indent=2, allow_nan=False) + "\n").encode(
        "utf-8"
    )


def file_record(payload: bytes) -> dict[str, Any]:
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
    }
