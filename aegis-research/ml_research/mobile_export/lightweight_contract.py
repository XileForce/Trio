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
from dataclasses import dataclass
from typing import Any

SCHEMA_VERSION = "aegis.lightweight_model.v1"
FAMILIES = ("ridge_ar", "lightgbm_direct", "lightgbm_hybrid_ridge")
MISSING_TYPES = ("NaN", "None", "Zero")
# LightGBM basic.ZERO_THRESHOLD. Values inside this band are "zero"
# when missing_type is Zero.
ZERO_THRESHOLD = 1e-35
MAX_FEATURES = 512
MAX_TREES = 2000
MAX_ARTIFACT_BYTES = 16 * 1024 * 1024
MAX_NODES_PER_TREE = 65_536
MAX_TOTAL_NODES = 1_000_000
MAX_TREE_DEPTH = 64
# Kept as the per-tree cap. Older notes said 8192; the shared contract
# now allows a tree up to 65,536 nodes and rejects the total separately.
MAX_NODES = MAX_NODES_PER_TREE
CALIBRATION_METHODS = ("none", "fixed_offset", "additive", "split_conformal")
APPROVAL_STATUS = "research_only_unapproved"
ABSTENTION_SCHEMA = "aegis.abstention.v1"
COMPLETE_RUNTIME = "complete_for_declared_contract"
INCOMPLETE_RUNTIME = "incomplete_research_runtime"
REQUIRED_CONDITIONS = (
    "missing_features",
    "cgm_range",
    "input_schema_version",
    "data_freshness",
    "observation_staleness",
    "model_eligibility_flags",
    "forecast_uncertainty_width",
    "ood_feature_bounds",
)
TREATMENT_CLAIM_KEYS = (
    "treatment_authorized",
    "authorized_for_treatment",
    "approved_for_treatment",
    "clinical_authorization",
    "treatment_authorization",
)
PASSING_EVALUATION_CONTEXT: dict[str, Any] = {
    "input_schema_version": "aegis.features.v1",
    "data_age_seconds": 60.0,
    "observation_staleness_seconds": 30.0,
    "eligibility_flags": ["cgm_sensor_active"],
}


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


def _validate_trees(
    trees: Any, width: int, label: str, *, seen_nodes: list[int]
) -> None:
    _require(isinstance(trees, dict), f"{label} trees must be an object")
    _require("base_score" in trees, f"{label} missing base_score")
    _require("learning_rate" in trees, f"{label} missing learning_rate")
    base = float(trees["base_score"])
    rate = float(trees["learning_rate"])
    _require(
        math.isfinite(base) and math.isfinite(rate),
        f"{label} non-finite ensemble is not finite",
    )
    forest = trees.get("trees")
    _require(isinstance(forest, list) and 0 < len(forest) <= MAX_TREES, label)
    counted: list[tuple[str, list[Any]]] = []
    for tree_index, tree in enumerate(forest):
        nodes = tree.get("nodes") if isinstance(tree, dict) else None
        _require(isinstance(nodes, list) and len(nodes) > 0, label)
        tree_label = f"{label} tree {tree_index}"
        if len(nodes) > MAX_NODES_PER_TREE:
            raise ValueError(
                f"{tree_label} exceeds MAX_NODES_PER_TREE {MAX_NODES_PER_TREE}"
            )
        seen_nodes[0] += len(nodes)
        if seen_nodes[0] > MAX_TOTAL_NODES:
            raise ValueError(
                f"{tree_label} exceeds MAX_TOTAL_NODES {MAX_TOTAL_NODES}"
            )
        counted.append((tree_label, nodes))
    for tree_label, nodes in counted:
        ids = [node.get("node_id") for node in nodes]
        _require(ids == list(range(len(nodes))), f"{tree_label} node_id")
        for node in nodes:
            _validate_node(node, width, len(nodes), tree_label)
        _validate_tree_graph(nodes, tree_label)


def _validate_node(node: Any, width: int, count: int, label: str) -> None:
    _require(isinstance(node, dict), f"{label} node")
    if node.get("is_leaf") is True:
        leaf = float(node["leaf_value"])
        _require(math.isfinite(leaf), f"{label} leaf is not finite")
        return
    _require(node.get("is_leaf") is False, f"{label} is_leaf")
    if "categories" in node:
        raise ValueError(f"{label} categorical split is rejected")
    feature = node.get("feature_index")
    _require(isinstance(feature, int) and not isinstance(feature, bool), label)
    _require(0 <= feature < width, f"{label} feature_index")
    threshold = float(node["threshold"])
    _require(math.isfinite(threshold), f"{label} threshold is not finite")
    _require(
        isinstance(node.get("default_left"), bool), f"{label} default_left"
    )
    missing = node.get("missing_type")
    _require(missing in MISSING_TYPES, f"{label} missing_type {missing}")
    if "decision_type" not in node:
        raise ValueError(f"{label} decision_type must be <=")
    decision = node.get("decision_type")
    if decision in {"==", "categorical", "is_in"}:
        raise ValueError(f"{label} categorical split is rejected")
    _require(decision == "<=", f"{label} unsupported decision_type {decision}")
    for child_key in ("left_child", "right_child"):
        child = node.get(child_key)
        _require(
            isinstance(child, int) and 0 <= child < count,
            f"{label} {child_key}",
        )


def _validate_tree_graph(nodes: list[dict[str, Any]], label: str) -> None:
    """Reject cycles, excessive depth, and nodes not reached from node 0."""
    count = len(nodes)
    links: list[tuple[int, ...]] = []
    for node in nodes:
        if node.get("is_leaf") is True:
            links.append(())
            continue
        links.append((int(node["left_child"]), int(node["right_child"])))
    seen: set[int] = set()

    def visit(index: int, depth: int, stack: set[int]) -> None:
        if index in stack:
            raise ValueError(f"{label} cycle at node {index}")
        if depth > MAX_TREE_DEPTH:
            raise ValueError(
                f"{label} depth exceeds MAX_TREE_DEPTH {MAX_TREE_DEPTH}"
            )
        if index in seen:
            return
        seen.add(index)
        stack.add(index)
        for child in links[index]:
            visit(child, depth + 1, stack)
        stack.remove(index)

    visit(0, 0, set())
    if len(seen) != count:
        missing = next(index for index in range(count) if index not in seen)
        raise ValueError(f"{label} unreachable node {missing}")


def _reject_treatment_claims(model: dict[str, Any]) -> None:
    status = model.get("approval_status")
    if status != APPROVAL_STATUS:
        raise ValueError(
            "approval_status must be research_only_unapproved; "
            "treatment authorization is rejected"
        )
    for key in TREATMENT_CLAIM_KEYS:
        if model.get(key):
            raise ValueError(f"treatment authorization is rejected ({key})")


def validate_lightweight(model: dict[str, Any]) -> None:
    """Raise ``ValueError`` when ``model`` is not a supported artifact."""
    _require(isinstance(model, dict), "artifact must be an object")
    _require(
        model.get("schema_version") == SCHEMA_VERSION,
        "schema_version must be aegis.lightweight_model.v1",
    )
    _reject_treatment_claims(model)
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
        _require(all(std >= 0.0 for std in stds), "scaler_stds must be >= 0")
    if family in ("ridge_ar", "lightgbm_hybrid_ridge"):
        ridge = model.get("ridge")
        _require(isinstance(ridge, dict), "ridge")
        intercept = float(ridge["intercept"])
        _require(math.isfinite(intercept), "ridge intercept")
        _as_floats(ridge.get("coefficients"), "coefficients", width)
        _require(
            "scaler_means" in prep and "scaler_stds" in prep, "ridge scaler"
        )
    seen_nodes = [0]
    if family == "ridge_ar":
        _require(
            "trees" not in model, "ridge_ar does not take a point tree head"
        )
    else:
        _validate_trees(
            model.get("trees"), width, family, seen_nodes=seen_nodes
        )
        heads = model.get("quantile_heads")
        _require(isinstance(heads, dict), "quantile_heads")
        for level in ("0.05", "0.95"):
            head = heads.get(level)
            _require(isinstance(head, dict), f"quantile head {level}")
            _validate_trees(
                head.get("trees"),
                width,
                f"{family} q{level}",
                seen_nodes=seen_nodes,
            )
    _validate_calibration(model.get("calibration"))
    _validate_abstention(model.get("abstention"), names)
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
        _require(
            math.isfinite(q_hat) and q_hat >= 0.0,
            "q_hat is not finite or is negative",
        )
    if method in ("fixed_offset", "additive"):
        _require(calibration.get("lower_offset") is not None, "lower_offset")
        _require(calibration.get("upper_offset") is not None, "upper_offset")
    if method == "fixed_offset":
        lower = float(calibration["lower_offset"])
        upper = float(calibration["upper_offset"])
        _require(
            lower <= upper,
            "calibration ordering lower_offset <= upper_offset",
        )


def _finite_optional(value: Any, name: str) -> None:
    if value is None:
        return
    number = float(value)
    _require(math.isfinite(number) and number >= 0.0, f"{name} is not finite")


def _validate_abstention(abstention: Any, names: list[str]) -> None:
    if abstention is None:
        return
    _require(isinstance(abstention, dict), "abstention")
    width = len(names)
    if "schema_version" in abstention:
        _require(
            abstention["schema_version"] == ABSTENTION_SCHEMA,
            "abstention schema_version must be aegis.abstention.v1",
        )
    if "min_finite_features" in abstention:
        minimum = abstention["min_finite_features"]
        _require(
            isinstance(minimum, int)
            and not isinstance(minimum, bool)
            and 0 <= minimum <= width,
            "min_finite",
        )
    if "max_missing_fraction" in abstention:
        fraction = abstention["max_missing_fraction"]
        _require(
            isinstance(fraction, (int, float))
            and not isinstance(fraction, bool)
            and 0.0 <= float(fraction) <= 1.0,
            "fraction",
        )
    if "min_cgm_mg_dl" in abstention or "max_cgm_mg_dl" in abstention:
        low = abstention.get("min_cgm_mg_dl")
        high = abstention.get("max_cgm_mg_dl")
        _require(
            isinstance(low, (int, float))
            and not isinstance(low, bool)
            and isinstance(high, (int, float))
            and not isinstance(high, bool),
            "cgm",
        )
        _require(
            math.isfinite(float(low)) and math.isfinite(float(high)),
            "cgm is not finite",
        )
        _require(float(low) < float(high), "cgm bounds")
    for key in (
        "max_data_age_seconds",
        "max_observation_staleness_seconds",
        "max_interval_width_mg_dl",
    ):
        if key in abstention:
            _finite_optional(abstention[key], key)
    bounds = abstention.get("ood_feature_bounds")
    if bounds is not None:
        _require(isinstance(bounds, dict), "ood_feature_bounds")
        for name, pair in bounds.items():
            _require(name in names, f"ood feature {name}")
            _require(
                isinstance(pair, list) and len(pair) == 2,
                f"ood pair {name}",
            )
            low = float(pair[0])
            high = float(pair[1])
            _require(
                math.isfinite(low) and math.isfinite(high) and low <= high,
                f"ood bounds {name} are not finite",
            )
    flags = abstention.get("required_eligibility_flags")
    if flags is not None:
        _require(
            isinstance(flags, list)
            and all(isinstance(flag, str) and flag for flag in flags),
            "required_eligibility_flags",
        )
    supported = abstention.get("supported_conditions")
    if supported is not None:
        _require(isinstance(supported, list), "supported_conditions")
        _require(
            all(item in REQUIRED_CONDITIONS for item in supported),
            "supported_conditions",
        )
    unsupported = abstention.get("unsupported_required_conditions")
    if unsupported is not None:
        _require(
            isinstance(unsupported, list),
            "unsupported_required_conditions",
        )
        _require(
            all(item in REQUIRED_CONDITIONS for item in unsupported),
            "unsupported_required_conditions",
        )
    status = abstention.get("research_runtime_completeness")
    if status is not None:
        _require(
            status in (COMPLETE_RUNTIME, INCOMPLETE_RUNTIME),
            "research_runtime_completeness",
        )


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


@dataclass(frozen=True)
class EvaluationContext:
    """Optional request context for ``aegis.abstention.v1``.

    A missing field is not a passing value. When the artifact declares
    that condition, the evaluator abstains instead of skipping the check.
    """

    input_schema_version: str | None = None
    data_age_seconds: float | None = None
    observation_staleness_seconds: float | None = None
    eligibility_flags: tuple[str, ...] = ()

    @classmethod
    def from_value(cls, value: Any) -> EvaluationContext:
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise ValueError("EvaluationContext must be a mapping or None")
        flags = value.get("eligibility_flags") or ()
        if isinstance(flags, str):
            raise ValueError("eligibility_flags must be a list")
        age = value.get("data_age_seconds")
        stale = value.get("observation_staleness_seconds")
        if age is not None and not math.isfinite(float(age)):
            raise ValueError("data_age_seconds is not finite")
        if stale is not None and not math.isfinite(float(stale)):
            raise ValueError("observation_staleness_seconds is not finite")
        return cls(
            input_schema_version=value.get("input_schema_version"),
            data_age_seconds=None if age is None else float(age),
            observation_staleness_seconds=None
            if stale is None
            else float(stale),
            eligibility_flags=tuple(str(flag) for flag in flags),
        )


def _has_parameters(abstention: dict[str, Any], name: str) -> bool:
    if name == "missing_features":
        return (
            "min_finite_features" in abstention
            and "max_missing_fraction" in abstention
        )
    if name == "cgm_range":
        return "min_cgm_mg_dl" in abstention and "max_cgm_mg_dl" in abstention
    if name == "input_schema_version":
        return bool(abstention.get("required_input_schema_version"))
    if name == "data_freshness":
        return "max_data_age_seconds" in abstention
    if name == "observation_staleness":
        return "max_observation_staleness_seconds" in abstention
    if name == "model_eligibility_flags":
        return "required_eligibility_flags" in abstention
    if name == "forecast_uncertainty_width":
        return "max_interval_width_mg_dl" in abstention
    if name == "ood_feature_bounds":
        return "ood_feature_bounds" in abstention
    return False


def resolve_runtime_contract(abstention: Any) -> dict[str, Any]:
    """Classify a declared abstention block.

    An artifact that omits any required condition is
    ``incomplete_research_runtime``. That status is returned on every
    prediction so a short block cannot be read as a full research runtime.
    """
    if not isinstance(abstention, dict):
        return {
            "status": INCOMPLETE_RUNTIME,
            "omitted_conditions": list(REQUIRED_CONDITIONS),
            "unsupported_required_conditions": [],
            "active": set(),
        }
    declared = abstention.get("supported_conditions")
    declared_set = set(declared) if isinstance(declared, list) else None
    raw_unsupported = abstention.get("unsupported_required_conditions") or []
    unsupported = (
        [item for item in raw_unsupported if isinstance(item, str)]
        if isinstance(raw_unsupported, list)
        else []
    )
    omitted: list[str] = []
    active: set[str] = set()
    for name in REQUIRED_CONDITIONS:
        parameterized = _has_parameters(abstention, name)
        if declared_set is None:
            if parameterized:
                active.add(name)
            else:
                omitted.append(name)
            continue
        if name not in declared_set or not parameterized:
            omitted.append(name)
            continue
        active.add(name)
    incomplete = bool(omitted or unsupported) or declared_set is None
    if abstention.get("research_runtime_completeness") == INCOMPLETE_RUNTIME:
        incomplete = True
    status = INCOMPLETE_RUNTIME if incomplete else COMPLETE_RUNTIME
    return {
        "status": status,
        "omitted_conditions": omitted,
        "unsupported_required_conditions": list(unsupported),
        "active": active,
    }


def _prediction(
    contract: dict[str, Any],
    *,
    abstained: bool,
    point: float | None,
    q05: float | None,
    q95: float | None,
    reason: str | None,
) -> dict[str, Any]:
    return {
        "abstained": abstained,
        "point": None if abstained else point,
        "q05": None if abstained else q05,
        "q95": None if abstained else q95,
        "abstain_reason": reason,
        "runtime_status": contract["status"],
        "research_runtime_completeness": contract["status"],
        "omitted_conditions": list(contract["omitted_conditions"]),
        "unsupported_required_conditions": list(
            contract["unsupported_required_conditions"]
        ),
    }


def _abstain_reason(
    model: dict[str, Any],
    row: list[float | None],
    missing_count: int,
    context: EvaluationContext,
    contract: dict[str, Any],
) -> str | None:
    if contract["unsupported_required_conditions"]:
        return "incomplete_research_runtime"
    rule = model.get("abstention")
    if not isinstance(rule, dict):
        return None
    active: set[str] = contract["active"]
    if "input_schema_version" in active:
        required = rule.get("required_input_schema_version")
        if context.input_schema_version != required:
            return "unsupported_input_schema"
    if "data_freshness" in active:
        age = context.data_age_seconds
        if age is None or age > float(rule["max_data_age_seconds"]):
            return "stale_data_freshness"
    if "observation_staleness" in active:
        stale = context.observation_staleness_seconds
        limit = float(rule["max_observation_staleness_seconds"])
        if stale is None or stale > limit:
            return "stale_observation"
    if "model_eligibility_flags" in active:
        required_flags = set(rule.get("required_eligibility_flags") or [])
        if not required_flags.issubset(set(context.eligibility_flags)):
            return "ineligible_model_context"
    if "missing_features" in active:
        width = len(row)
        finite = width - missing_count
        if finite < int(rule["min_finite_features"]):
            return "missing_features"
        if missing_count / width > float(rule["max_missing_fraction"]):
            return "missing_features"
    if "cgm_range" in active:
        names = model["feature_names"]
        index = names.index("bg_now") if "bg_now" in names else 0
        cgm = row[index]
        if cgm is not None and (
            cgm < float(rule["min_cgm_mg_dl"])
            or cgm > float(rule["max_cgm_mg_dl"])
        ):
            return "cgm_out_of_range"
    if "ood_feature_bounds" in active:
        bounds = rule.get("ood_feature_bounds") or {}
        names = model["feature_names"]
        for name, pair in bounds.items():
            if name not in names:
                continue
            value = row[names.index(name)]
            if value is None:
                continue
            if value < float(pair[0]) or value > float(pair[1]):
                return "ood_feature_value"
    return None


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


def _finish_row(
    model: dict[str, Any],
    row: list[float | None],
    missing_count: int,
    context: EvaluationContext,
    contract: dict[str, Any],
    compose: Any = None,
) -> dict[str, Any]:
    reason = _abstain_reason(model, row, missing_count, context, contract)
    if reason is not None:
        return _prediction(
            contract,
            abstained=True,
            point=None,
            q05=None,
            q95=None,
            reason=reason,
        )
    point, q05, q95 = (_compose if compose is None else compose)(model, row)
    active: set[str] = contract["active"]
    rule = model.get("abstention")
    if (
        isinstance(rule, dict)
        and "forecast_uncertainty_width" in active
        and (q95 - q05) > float(rule["max_interval_width_mg_dl"])
    ):
        return _prediction(
            contract,
            abstained=True,
            point=None,
            q05=None,
            q95=None,
            reason="excessive_forecast_uncertainty",
        )
    return _prediction(
        contract,
        abstained=False,
        point=point,
        q05=q05,
        q95=q95,
        reason=None,
    )


def evaluate_lightweight(
    model: dict[str, Any],
    features: Any,
    context: EvaluationContext | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one feature row.

    Args:
        model: ``aegis.lightweight_model.v1`` object. Validated on entry.
        features: Sequence of numbers. ``None`` and non-finite values are
            missing. Length must equal ``feature_names``.
        context: Optional ``EvaluationContext``. Required context fields
            that are absent abstain when that condition is declared.

    Returns:
        Prediction plus ``abstain_reason`` and
        ``research_runtime_completeness``. Abstained outputs are ``None``.
        ``incomplete_research_runtime`` is set whenever a required
        condition is omitted or listed as unsupported.
    """
    validate_lightweight(model)
    parsed = EvaluationContext.from_value(context)
    contract = resolve_runtime_contract(model.get("abstention"))
    row, missing_count = _parse_row(features, len(model["feature_names"]))
    return _finish_row(model, row, missing_count, parsed, contract)


def evaluate_rows(
    model: dict[str, Any],
    rows: Any,
    context: EvaluationContext | dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate each row. The artifact is validated once."""
    validate_lightweight(model)
    parsed = EvaluationContext.from_value(context)
    contract = resolve_runtime_contract(model.get("abstention"))
    outputs: list[dict[str, Any]] = []
    width = len(model["feature_names"])
    for features in rows:
        row, missing_count = _parse_row(features, width)
        outputs.append(_finish_row(model, row, missing_count, parsed, contract))
    return outputs


def loads_lightweight(payload: bytes | str) -> dict[str, Any]:
    """Parse an artifact, rejecting oversized bytes before ``json.loads``.

    Args:
        payload: UTF-8 JSON text or bytes.

    Returns:
        The validated object.

    Raises:
        ValueError: The payload exceeds ``MAX_ARTIFACT_BYTES`` or the
            document is not a supported artifact. Oversized payloads are
            rejected before JSON decode.
    """
    if isinstance(payload, str):
        raw = payload.encode("utf-8")
    elif isinstance(payload, (bytes, bytearray, memoryview)):
        raw = bytes(payload)
    else:
        raise ValueError("artifact payload must be UTF-8 bytes or text")
    if len(raw) > MAX_ARTIFACT_BYTES:
        raise ValueError(
            f"artifact is {len(raw)} bytes, over MAX_ARTIFACT_BYTES "
            f"{MAX_ARTIFACT_BYTES}, rejected before decode"
        )
    model = json.loads(raw.decode("utf-8"))
    validate_lightweight(model)
    return model
