"""Pure-Python evaluator for ``aegis.lightweight_model.v1``.

The artifact is data. This module does not import ONNX, Core ML, or
LightGBM. Prediction rules, matched to the research classes:

* ``ridge_ar`` imputes medians, applies the optional scaler, then
  ``intercept + dot(coefficients, x)``.
* ``lightgbm_direct`` walks trees. Missing values follow LightGBM's
  ``missing_type`` and ``default_left``. Medians are not applied.
* ``lightgbm_hybrid_ridge`` adds the ridge output to each residual tree
  head. Quantile crossing is applied to the residual heads first, then
  the ridge output is added, matching ``ResidualOverStatisticalModel``.
* Direct quantile crossing is ``min(q05, point)`` and ``max(q95, point)``,
  matching ``LightGBMForecaster``.
* Calibration runs after that composition.

Tree formula, exact for LightGBM 4.7 dumps::

    output = base_score + learning_rate * sum(leaf_value)

``leaf_value`` is the contribution LightGBM's dump already uses in
``predict``. ``learning_rate`` is the formula multiplier and is 1.
``training_learning_rate`` is the fit hyperparameter and is not applied
again. The model file's per-tree shrinkage is not a second multiplier.

Split comparison is float64 ``value <= threshold``. There is no output
rounding. LightGBM categorical splits and linear leaves are rejected.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

SCHEMA_VERSION = "aegis.lightweight_model.v1"
FAMILIES = ("ridge_ar", "lightgbm_direct", "lightgbm_hybrid_ridge")
MISSING_TYPES = ("NaN", "None", "Zero")
# LightGBM basic.ZERO_THRESHOLD. Values inside this band are "zero"
# when missing_type is Zero.
ZERO_THRESHOLD = 1e-35
MAX_FEATURES = 512
MAX_TREES = 2000
MAX_NODES = 8192
CALIBRATION_METHODS = ("none", "fixed_offset", "additive", "split_conformal")


def canonical_payload(model: dict[str, Any]) -> bytes:
    """UTF-8 JSON of ``model`` without ``integrity_sha256``.

    Keys are sorted. Separators are ``","`` and ``":"``. NaN is rejected.
    """
    body = {
        key: value for key, value in model.items() if key != "integrity_sha256"
    }
    text = json.dumps(
        body,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return text.encode("utf-8")


def integrity_sha256(model: dict[str, Any]) -> str:
    """SHA-256 hex digest of :func:`canonical_payload`."""
    return hashlib.sha256(canonical_payload(model)).hexdigest()


def with_integrity(model: dict[str, Any]) -> dict[str, Any]:
    """Return a copy whose ``integrity_sha256`` matches the payload."""
    stamped = dict(model)
    stamped.pop("integrity_sha256", None)
    stamped["integrity_sha256"] = integrity_sha256(stamped)
    return stamped


def verify_integrity(model: dict[str, Any]) -> None:
    """Raise ``ValueError`` when the stored digest does not match."""
    found = model.get("integrity_sha256")
    expected = integrity_sha256(model)
    if found != expected:
        raise ValueError(
            "integrity_sha256 does not match the canonical payload"
        )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _as_floats(values: Any, name: str, width: int) -> list[float]:
    _require(
        isinstance(values, list) and len(values) == width,
        f"{name} length != {width}",
    )
    out: list[float] = []
    for item in values:
        _require(
            isinstance(item, (int, float)) and not isinstance(item, bool), name
        )
        number = float(item)
        _require(math.isfinite(number), f"{name} is not finite")
        out.append(number)
    return out


def _validate_trees(trees: Any, width: int, label: str) -> None:
    _require(isinstance(trees, dict), f"{label} trees must be an object")
    _require("base_score" in trees, f"{label} missing base_score")
    _require("learning_rate" in trees, f"{label} missing learning_rate")
    base = float(trees["base_score"])
    rate = float(trees["learning_rate"])
    _require(
        math.isfinite(base) and math.isfinite(rate),
        f"{label} non-finite ensemble",
    )
    forest = trees.get("trees")
    _require(isinstance(forest, list) and 0 < len(forest) <= MAX_TREES, label)
    for tree_index, tree in enumerate(forest):
        nodes = tree.get("nodes") if isinstance(tree, dict) else None
        _require(
            isinstance(nodes, list) and 0 < len(nodes) <= MAX_NODES,
            f"{label} tree {tree_index} nodes",
        )
        ids = [node.get("node_id") for node in nodes]
        _require(
            ids == list(range(len(nodes))), f"{label} tree {tree_index} node_id"
        )
        for node in nodes:
            _validate_node(node, width, len(nodes), label)


def _validate_node(node: Any, width: int, count: int, label: str) -> None:
    _require(isinstance(node, dict), f"{label} node")
    if node.get("is_leaf") is True:
        leaf = float(node["leaf_value"])
        _require(math.isfinite(leaf), f"{label} non-finite leaf")
        return
    _require(node.get("is_leaf") is False, f"{label} is_leaf")
    feature = node.get("feature_index")
    _require(isinstance(feature, int) and not isinstance(feature, bool), label)
    _require(0 <= feature < width, f"{label} feature_index")
    threshold = float(node["threshold"])
    _require(math.isfinite(threshold), f"{label} threshold")
    _require(
        isinstance(node.get("default_left"), bool), f"{label} default_left"
    )
    missing = node.get("missing_type")
    _require(missing in MISSING_TYPES, f"{label} missing_type {missing}")
    decision = node.get("decision_type", "<=")
    _require(decision == "<=", f"{label} unsupported decision_type {decision}")
    for child_key in ("left_child", "right_child"):
        child = node.get(child_key)
        _require(
            isinstance(child, int) and 0 <= child < count,
            f"{label} {child_key}",
        )


def validate_lightweight(model: dict[str, Any]) -> None:
    """Raise ``ValueError`` when ``model`` is not a supported artifact."""
    _require(isinstance(model, dict), "artifact must be an object")
    _require(
        model.get("schema_version") == SCHEMA_VERSION,
        "schema_version must be aegis.lightweight_model.v1",
    )
    family = model.get("model_family")
    _require(family in FAMILIES, f"unsupported model_family {family}")
    _require(
        isinstance(model.get("model_id"), str) and model["model_id"], "model_id"
    )
    horizon = model.get("horizon_minutes")
    _require(
        isinstance(horizon, int) and not isinstance(horizon, bool), "horizon"
    )
    _require(horizon > 0, "horizon_minutes must be positive")
    names = model.get("feature_names")
    _require(
        isinstance(names, list) and 0 < len(names) <= MAX_FEATURES, "features"
    )
    _require(
        all(isinstance(name, str) and name for name in names), "feature name"
    )
    _require(len(set(names)) == len(names), "duplicate feature name")
    _require(
        model.get("missing_sentinel") is None, "missing_sentinel must be null"
    )
    prep = model.get("preprocessing")
    _require(isinstance(prep, dict), "preprocessing")
    width = len(names)
    _as_floats(prep.get("imputer_medians"), "imputer_medians", width)
    if "scaler_means" in prep or "scaler_stds" in prep:
        _as_floats(prep.get("scaler_means"), "scaler_means", width)
        stds = _as_floats(prep.get("scaler_stds"), "scaler_stds", width)
        _require(all(std > 0.0 for std in stds), "scaler_stds must be positive")
    if family in ("ridge_ar", "lightgbm_hybrid_ridge"):
        ridge = model.get("ridge")
        _require(isinstance(ridge, dict), "ridge")
        intercept = float(ridge["intercept"])
        _require(math.isfinite(intercept), "ridge intercept")
        _as_floats(ridge.get("coefficients"), "coefficients", width)
        _require(
            "scaler_means" in prep and "scaler_stds" in prep, "ridge scaler"
        )
    if family == "ridge_ar":
        _require(
            "trees" not in model, "ridge_ar does not take a point tree head"
        )
    else:
        _validate_trees(model.get("trees"), width, family)
        heads = model.get("quantile_heads")
        _require(isinstance(heads, dict), "quantile_heads")
        for level in ("0.05", "0.95"):
            head = heads.get(level)
            _require(isinstance(head, dict), f"quantile head {level}")
            _validate_trees(head.get("trees"), width, f"{family} q{level}")
    _validate_calibration(model.get("calibration"))
    _validate_abstention(model.get("abstention"), width)
    verify_integrity(model)


def _validate_calibration(calibration: Any) -> None:
    if calibration is None:
        return
    _require(isinstance(calibration, dict), "calibration")
    method = calibration.get("method")
    _require(method in CALIBRATION_METHODS, f"calibration method {method}")
    for key in ("lower_offset", "upper_offset"):
        if calibration.get(key) is None:
            continue
        number = float(calibration[key])
        _require(math.isfinite(number), key)
    if method == "split_conformal":
        q_hat = float(calibration["q_hat"])
        _require(math.isfinite(q_hat) and q_hat >= 0.0, "q_hat")
    if method in ("fixed_offset", "additive"):
        _require(calibration.get("lower_offset") is not None, "lower_offset")
        _require(calibration.get("upper_offset") is not None, "upper_offset")


def _validate_abstention(abstention: Any, width: int) -> None:
    if abstention is None:
        return
    _require(isinstance(abstention, dict), "abstention")
    minimum = abstention.get("min_finite_features")
    fraction = abstention.get("max_missing_fraction")
    low = abstention.get("min_cgm_mg_dl")
    high = abstention.get("max_cgm_mg_dl")
    _require(isinstance(minimum, int) and 0 <= minimum <= width, "min_finite")
    _require(
        isinstance(fraction, (int, float)) and 0.0 <= float(fraction) <= 1.0,
        "fraction",
    )
    _require(
        isinstance(low, (int, float)) and isinstance(high, (int, float)), "cgm"
    )
    _require(float(low) < float(high), "cgm bounds")


def _parse_row(features: Any, width: int) -> tuple[list[float | None], int]:
    _require(
        len(features) == width,
        f"expected {width} features, found {len(features)}",
    )
    parsed: list[float | None] = []
    missing = 0
    for value in features:
        if isinstance(value, bool) or value is None:
            if value is None:
                parsed.append(None)
                missing += 1
                continue
            raise ValueError("boolean feature")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("feature is not a number") from exc
        if not math.isfinite(number):
            parsed.append(None)
            missing += 1
        else:
            parsed.append(number)
    return parsed, missing


def _abstain(
    model: dict[str, Any],
    row: list[float | None],
    missing_count: int,
) -> bool:
    rule = model.get("abstention")
    if rule is None:
        return False
    width = len(row)
    finite = width - missing_count
    if finite < int(rule["min_finite_features"]):
        return True
    if missing_count / width > float(rule["max_missing_fraction"]):
        return True
    names = model["feature_names"]
    index = names.index("bg_now") if "bg_now" in names else 0
    cgm = row[index]
    if cgm is None:
        return False
    return cgm < float(rule["min_cgm_mg_dl"]) or cgm > float(
        rule["max_cgm_mg_dl"]
    )


def _imputed(model: dict[str, Any], row: list[float | None]) -> list[float]:
    medians = model["preprocessing"]["imputer_medians"]
    filled: list[float] = []
    for value, median in zip(row, medians, strict=True):
        filled.append(float(median) if value is None else float(value))
    prep = model["preprocessing"]
    if "scaler_means" not in prep:
        return filled
    scaled: list[float] = []
    for value, mean, std in zip(
        filled, prep["scaler_means"], prep["scaler_stds"], strict=True
    ):
        scale = float(std)
        if scale == 0.0:
            scale = 1.0
        scaled.append((value - float(mean)) / scale)
    return scaled


def _ridge_point(model: dict[str, Any], row: list[float | None]) -> float:
    scaled = _imputed(model, row)
    ridge = model["ridge"]
    total = float(ridge["intercept"])
    for value, coefficient in zip(scaled, ridge["coefficients"], strict=True):
        total += value * float(coefficient)
    return total


def _go_left(node: dict[str, Any], value: float | None) -> bool:
    """LightGBM numeric branch, including missing and zero-as-missing."""
    missing_type = node["missing_type"]
    numeric = math.nan if value is None else float(value)
    if math.isnan(numeric) and missing_type != "NaN":
        numeric = 0.0
    tracks_missing = (
        missing_type == "Zero" and abs(numeric) <= ZERO_THRESHOLD
    ) or (missing_type == "NaN" and math.isnan(numeric))
    if tracks_missing:
        return bool(node["default_left"])
    return numeric <= float(node["threshold"])


def evaluate_tree(
    tree: dict[str, Any],
    row: list[float | None],
    start: int = 0,
) -> float:
    """Return the leaf reached from ``start``.

    ``tree`` is ``{"nodes": [...]}``. ``start`` selects a node id, which
    branch probes use to test one split without depending on earlier
    splits.
    """
    nodes = tree["nodes"]
    index = start
    for _ in range(len(nodes) + 1):
        node = nodes[index]
        if node["is_leaf"]:
            return float(node["leaf_value"])
        feature = int(node["feature_index"])
        child_key = (
            "left_child" if _go_left(node, row[feature]) else "right_child"
        )
        index = int(node[child_key])
    raise ValueError("tree walk exceeded the node count")


def _ensemble(trees: dict[str, Any], row: list[float | None]) -> float:
    total = float(trees["base_score"])
    rate = float(trees["learning_rate"])
    for tree in trees["trees"]:
        total += rate * evaluate_tree(tree, row)
    return total


def _apply_calibration(
    point: float, q05: float, q95: float, calibration: dict[str, Any] | None
) -> tuple[float, float, float]:
    if calibration is None or calibration.get("method") in (None, "none"):
        return point, q05, q95
    method = calibration["method"]
    if method == "fixed_offset":
        return (
            point,
            point + float(calibration["lower_offset"]),
            point + float(calibration["upper_offset"]),
        )
    if method == "additive":
        return (
            point,
            q05 + float(calibration["lower_offset"]),
            q95 + float(calibration["upper_offset"]),
        )
    if method == "split_conformal":
        width = float(calibration["q_hat"])
        return point, point - width, point + width
    raise ValueError(f"unsupported calibration {method}")


def _compose(
    model: dict[str, Any], row: list[float | None]
) -> tuple[float, float, float]:
    family = model["model_family"]
    if family == "ridge_ar":
        point = _ridge_point(model, row)
        return _apply_calibration(point, point, point, model.get("calibration"))
    if family == "lightgbm_direct":
        point = _ensemble(model["trees"], row)
        q05 = _ensemble(model["quantile_heads"]["0.05"]["trees"], row)
        q95 = _ensemble(model["quantile_heads"]["0.95"]["trees"], row)
        q05 = min(q05, point)
        q95 = max(q95, point)
        return _apply_calibration(point, q05, q95, model.get("calibration"))
    base = _ridge_point(model, row)
    residual = _ensemble(model["trees"], row)
    q05 = _ensemble(model["quantile_heads"]["0.05"]["trees"], row)
    q95 = _ensemble(model["quantile_heads"]["0.95"]["trees"], row)
    q05 = base + min(q05, residual)
    q95 = base + max(q95, residual)
    point = base + residual
    return _apply_calibration(point, q05, q95, model.get("calibration"))


def evaluate_lightweight(
    model: dict[str, Any], features: Any
) -> dict[str, Any]:
    """Evaluate one feature row.

    Args:
        model: Validated ``aegis.lightweight_model.v1`` object.
        features: Sequence of numbers. ``None`` and non-finite values are
            missing. Length must equal ``feature_names``.

    Returns:
        ``abstained``, ``point``, ``q05``, and ``q95``. Abstained outputs
        are ``None``.
    """
    validate_lightweight(model)
    row, missing_count = _parse_row(features, len(model["feature_names"]))
    if _abstain(model, row, missing_count):
        return {"abstained": True, "point": None, "q05": None, "q95": None}
    point, q05, q95 = _compose(model, row)
    return {
        "abstained": False,
        "point": point,
        "q05": q05,
        "q95": q95,
    }


def evaluate_rows(model: dict[str, Any], rows: Any) -> list[dict[str, Any]]:
    """Evaluate each row. The artifact is validated once."""
    validate_lightweight(model)
    outputs: list[dict[str, Any]] = []
    width = len(model["feature_names"])
    for features in rows:
        row, missing_count = _parse_row(features, width)
        if _abstain(model, row, missing_count):
            outputs.append(
                {"abstained": True, "point": None, "q05": None, "q95": None}
            )
            continue
        point, q05, q95 = _compose(model, row)
        outputs.append(
            {"abstained": False, "point": point, "q05": q05, "q95": q95}
        )
    return outputs
