"""Authoritative lightweight fixture documents.

``scripts/generate_lightweight_fixtures.py`` is the only writer. Tests
load the committed JSON; they do not refit models.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ml_research.mobile_export.lightweight_contract import (
    MAX_ARTIFACT_BYTES,
    MAX_NODES_PER_TREE,
    MAX_TREE_DEPTH,
    PASSING_EVALUATION_CONTEXT,
    with_integrity,
)
from ml_research.mobile_export.lightweight_export import (
    _case,
    build_golden_fixture_document,
    complete_abstention,
)

GENERATOR_VERSION = "aegis.lightweight_fixtures.generator.v2"
FEATURE_NAMES = [
    "bg_now",
    "bg_lag_1",
    "bg_roc_15m",
    "hr",
    "sin_tod",
    "cos_tod",
]


def _restamp(model: dict[str, Any]) -> dict[str, Any]:
    body = json.loads(json.dumps(model, allow_nan=False))
    body.pop("integrity_sha256", None)
    return with_integrity(body)


def _context(**overrides: Any) -> dict[str, Any]:
    body = {
        "input_schema_version": PASSING_EVALUATION_CONTEXT[
            "input_schema_version"
        ],
        "data_age_seconds": PASSING_EVALUATION_CONTEXT["data_age_seconds"],
        "observation_staleness_seconds": PASSING_EVALUATION_CONTEXT[
            "observation_staleness_seconds"
        ],
        "eligibility_flags": list(
            PASSING_EVALUATION_CONTEXT["eligibility_flags"]
        ),
    }
    body.update(overrides)
    return body


def _normal_row() -> list[float]:
    return [128.0, 126.0, 0.25, 72.0, 0.0, 1.0]


def _leaf(node_id: int, value: float) -> dict[str, Any]:
    return {"node_id": node_id, "is_leaf": True, "leaf_value": value}


def _split(
    node_id: int,
    feature: int,
    left: int,
    right: int,
    *,
    threshold: float = 0.0,
) -> dict[str, Any]:
    return {
        "node_id": node_id,
        "is_leaf": False,
        "feature_index": feature,
        "threshold": threshold,
        "default_left": True,
        "missing_type": "NaN",
        "decision_type": "<=",
        "left_child": left,
        "right_child": right,
    }


def _balanced_tree(
    leaf_values: list[float], feature: int
) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []

    def build(lo: int, hi: int, feature_index: int) -> int:
        node_id = len(nodes)
        nodes.append({})
        if hi - lo == 1:
            nodes[node_id] = _leaf(node_id, leaf_values[lo])
            return node_id
        mid = (lo + hi) // 2
        left = build(lo, mid, (feature_index + 1) % len(FEATURE_NAMES))
        right = build(mid, hi, (feature_index + 1) % len(FEATURE_NAMES))
        nodes[node_id] = _split(node_id, feature_index, left, right)
        return node_id

    build(0, len(leaf_values), feature)
    return nodes


def _scale(head: str, tree_index: int) -> float:
    unit = 1.0 / 256.0
    if head == "point":
        return unit if tree_index % 2 == 0 else 0.0
    if head == "0.05":
        return -unit
    return unit


def _forest(head: str, tree_count: int, leaves: int) -> dict[str, Any]:
    trees = []
    for tree_index in range(tree_count):
        scale = _scale(head, tree_index)
        values = [scale if index % 2 else 0.0 for index in range(leaves)]
        trees.append(
            {"nodes": _balanced_tree(values, tree_index % len(FEATURE_NAMES))}
        )
    return {
        "base_score": 0.0,
        "learning_rate": 1.0,
        "training_learning_rate": 0.05,
        "shrinkage_folded_into_leaves": True,
        "trees": trees,
    }


def build_realistic_direct_model(
    *, tree_count: int = 200, leaves: int = 31
) -> dict[str, Any]:
    """Synthetic direct booster at the review's realistic tree size.

    Leaf values are multiples of 1/256 so the 48-step sum stays inside
    the 250 mg/dL interval ceiling. This is not a LightGBM fit. Parity
    is compiled-versus-reference on this document.
    """
    body: dict[str, Any] = {
        "schema_version": "aegis.lightweight_model.v1",
        "model_id": f"synthetic-direct-{tree_count}x{leaves}-h240",
        "model_family": "lightgbm_direct",
        "horizon_minutes": 240,
        "feature_names": list(FEATURE_NAMES),
        "missing_sentinel": None,
        "approval_status": "research_only_unapproved",
        "preprocessing": {"imputer_medians": [0.0] * len(FEATURE_NAMES)},
        "calibration": {
            "method": "none",
            "q_hat": None,
            "lower_offset": 0.0,
            "upper_offset": 0.0,
        },
        "abstention": complete_abstention(),
        "trees": _forest("point", tree_count, leaves),
        "quantile_heads": {
            "0.05": {"trees": _forest("0.05", tree_count, leaves)},
            "0.95": {"trees": _forest("0.95", tree_count, leaves)},
        },
    }
    return with_integrity(body)


def _trajectory_rows() -> list[list[float]]:
    rows = []
    for step in range(48):
        rows.append(
            [
                120.0 + step,
                118.0,
                0.1 * ((step % 5) - 2),
                70.0,
                0.0,
                1.0,
            ]
        )
    return rows


def _extend_golden(document: dict[str, Any]) -> dict[str, Any]:
    ridge = document["models"]["ridge_ar"]
    normal = _normal_row()
    context = _context()
    abstention_cases = [
        _case(
            case_id="ridge_unsupported_input_schema",
            artifact=ridge,
            features=normal,
            library=None,
            context=_context(input_schema_version="aegis.features.v0"),
        ),
        _case(
            case_id="ridge_stale_data_freshness",
            artifact=ridge,
            features=normal,
            library=None,
            context=_context(data_age_seconds=901.0),
        ),
        _case(
            case_id="ridge_stale_observation",
            artifact=ridge,
            features=normal,
            library=None,
            context=_context(observation_staleness_seconds=601.0),
        ),
        _case(
            case_id="ridge_ineligible_model_context",
            artifact=ridge,
            features=normal,
            library=None,
            context=_context(eligibility_flags=[]),
        ),
        _case(
            case_id="ridge_ood_hr",
            artifact=ridge,
            features=[128.0, 126.0, 0.25, 10.0, 0.0, 1.0],
            library=None,
            context=context,
        ),
        _case(
            case_id="ridge_ood_roc",
            artifact=ridge,
            features=[128.0, 126.0, 12.0, 72.0, 0.0, 1.0],
            library=None,
            context=context,
        ),
    ]
    wide = json.loads(json.dumps(ridge))
    wide["calibration"] = {
        "method": "fixed_offset",
        "q_hat": None,
        "lower_offset": -200.0,
        "upper_offset": 200.0,
    }
    wide["model_id"] = ridge["model_id"] + "-wide-interval"
    wide = _restamp(wide)
    abstention_cases.append(
        _case(
            case_id="ridge_excessive_forecast_uncertainty",
            artifact=wide,
            features=normal,
            library=None,
            context=context,
        )
    )
    incomplete = json.loads(json.dumps(ridge))
    incomplete["model_id"] = ridge["model_id"] + "-incomplete-runtime"
    incomplete["abstention"] = {
        "min_finite_features": 3,
        "max_missing_fraction": 0.5,
        "min_cgm_mg_dl": 40.0,
        "max_cgm_mg_dl": 400.0,
    }
    incomplete = _restamp(incomplete)
    incomplete_case = _case(
        case_id="ridge_incomplete_research_runtime",
        artifact=incomplete,
        features=normal,
        library=None,
        context=context,
    )
    unsupported = json.loads(json.dumps(ridge))
    unsupported["model_id"] = ridge["model_id"] + "-unsupported-condition"
    block = complete_abstention()
    block["unsupported_required_conditions"] = ["forecast_uncertainty_width"]
    block["research_runtime_completeness"] = "incomplete_research_runtime"
    unsupported["abstention"] = block
    unsupported = _restamp(unsupported)
    abstention_cases.append(
        _case(
            case_id="ridge_unsupported_required_condition",
            artifact=unsupported,
            features=normal,
            library=None,
            context=context,
        )
    )
    realistic = build_realistic_direct_model()
    compact = json.dumps(realistic, separators=(",", ":"), allow_nan=False)
    if len(compact.encode("utf-8")) > MAX_ARTIFACT_BYTES:
        raise ValueError("realistic artifact exceeds MAX_ARTIFACT_BYTES")
    trajectory = [
        _case(
            case_id=f"realistic_step_{step:02d}",
            artifact=realistic,
            features=row,
            library=None,
            context=context,
        )
        for step, row in enumerate(_trajectory_rows())
    ]
    document["abstention_cases"] = abstention_cases
    document["incomplete_runtime_case"] = incomplete_case
    document["abstention_models"] = {
        "wide_interval": wide,
        "incomplete_runtime": incomplete,
        "unsupported_condition": unsupported,
    }
    document["realistic_scale"] = {
        "tree_count_per_head": 200,
        "leaves_per_tree": 31,
        "heads": ["point", "0.05", "0.95"],
        "step_minutes": 5,
        "steps": 48,
        "horizon_indexes": {"15": 2, "30": 5, "60": 11, "120": 23},
        "note": (
            "Indexes select the +15/+30/+60/+120 minute rows of a "
            "future-only 5-minute trajectory whose first row is +5 minutes "
            "and whose last row is +240 minutes."
        ),
        "model": realistic,
        "context": context,
        "cases": trajectory,
    }
    document["notes"]["approval_status"] = "research_only_unapproved"
    document["notes"]["abstention_schema"] = "aegis.abstention.v1"
    document["generator_version"] = GENERATOR_VERSION
    return document


def _depth_chain(depth: int) -> list[dict[str, Any]]:
    """Left spine of ``depth`` edges, with a private right leaf per split."""
    leaves_start = depth
    nodes: list[dict[str, Any]] = []
    for index in range(depth):
        right = leaves_start + index
        left = index + 1 if index < depth - 1 else leaves_start + depth
        nodes.append(_split(index, 0, left, right))
    leaf_count = depth + 1
    for offset in range(leaf_count):
        nodes.append(_leaf(leaves_start + offset, 0.0))
    return nodes


def _direct_shell(trees: list[dict[str, Any]]) -> dict[str, Any]:
    forest = {
        "base_score": 0.0,
        "learning_rate": 1.0,
        "trees": trees,
    }
    body: dict[str, Any] = {
        "schema_version": "aegis.lightweight_model.v1",
        "model_id": "malformed-direct-shell",
        "model_family": "lightgbm_direct",
        "horizon_minutes": 60,
        "feature_names": ["bg_now"],
        "missing_sentinel": None,
        "approval_status": "research_only_unapproved",
        "preprocessing": {"imputer_medians": [0.0]},
        "calibration": {
            "method": "none",
            "q_hat": None,
            "lower_offset": 0.0,
            "upper_offset": 0.0,
        },
        "trees": forest,
        "quantile_heads": {
            "0.05": {"trees": forest},
            "0.95": {"trees": forest},
        },
    }
    return body


def build_malformed_fixture_document(
    prototype: dict[str, Any],
) -> dict[str, Any]:
    """Rejection classes from the shared contract, section A1.

    Oversized payloads and million-node forests are construct recipes.
    Materializing them inside this file would either exceed the byte cap
    or duplicate a limit the loader is supposed to reject before decode.
    """
    direct = json.loads(json.dumps(prototype))
    root = direct["trees"]["trees"][0]["nodes"][0]
    if root.get("is_leaf") is not False:
        raise ValueError("malformed prototype root must be a split")

    def mutated(edit: Any, model_id: str) -> dict[str, Any]:
        body = json.loads(json.dumps(direct))
        body["model_id"] = model_id
        edit(body)
        return _restamp(body)

    def cycle(body: dict[str, Any]) -> None:
        node = body["trees"]["trees"][0]["nodes"][0]
        node["left_child"] = 0
        node["right_child"] = 0

    def unreachable(body: dict[str, Any]) -> None:
        nodes = body["trees"]["trees"][0]["nodes"]
        nodes.append(_leaf(len(nodes), 0.0))

    def bad_operator(body: dict[str, Any]) -> None:
        body["trees"]["trees"][0]["nodes"][0]["decision_type"] = ">"

    def categorical(body: dict[str, Any]) -> None:
        body["trees"]["trees"][0]["nodes"][0]["decision_type"] = "=="

    def depth(body: dict[str, Any]) -> None:
        body["trees"]["trees"][0]["nodes"] = _depth_chain(MAX_TREE_DEPTH + 1)

    def bad_hash(body: dict[str, Any]) -> None:
        del body

    def treatment(body: dict[str, Any]) -> None:
        body["approval_status"] = "approved_for_treatment"

    def bad_method(body: dict[str, Any]) -> None:
        body["calibration"] = {
            "method": "platt",
            "q_hat": None,
            "lower_offset": 0.0,
            "upper_offset": 0.0,
        }

    def bad_order(body: dict[str, Any]) -> None:
        body["calibration"] = {
            "method": "fixed_offset",
            "q_hat": None,
            "lower_offset": 10.0,
            "upper_offset": -10.0,
        }

    hashed_bad = mutated(bad_hash, "bad-sha")
    hashed_bad["integrity_sha256"] = "0" * 64
    cases: list[dict[str, Any]] = [
        {
            "id": "oversized_payload",
            "rejection_class": "oversized_payload",
            "expect_message_contains": "MAX_ARTIFACT_BYTES",
            "construct": {
                "kind": "utf8_space_pad",
                "core": '{"rejected_before_decode":true}',
                "total_bytes": MAX_ARTIFACT_BYTES + 1,
            },
        },
        {
            "id": "per_tree_node_limit",
            "rejection_class": "max_nodes_per_tree",
            "expect_message_contains": "MAX_NODES_PER_TREE",
            "construct": {
                "kind": "repeated_leaf_tree",
                "node_count": MAX_NODES_PER_TREE + 1,
            },
        },
        {
            "id": "total_node_limit",
            "rejection_class": "max_total_nodes",
            "expect_message_contains": "MAX_TOTAL_NODES",
            "construct": {
                "kind": "repeated_leaf_trees",
                "trees": 21,
                "nodes_per_tree": 50_001,
            },
        },
        {
            "id": "depth_limit",
            "rejection_class": "max_tree_depth",
            "expect_message_contains": "MAX_TREE_DEPTH",
            "payload": mutated(depth, "depth-limit"),
        },
        {
            "id": "cycle",
            "rejection_class": "cycle",
            "expect_message_contains": "cycle",
            "payload": mutated(cycle, "cycle"),
        },
        {
            "id": "unreachable_node",
            "rejection_class": "unreachable_node",
            "expect_message_contains": "unreachable",
            "payload": mutated(unreachable, "unreachable"),
        },
        {
            "id": "invalid_split_operator",
            "rejection_class": "invalid_split_operator",
            "expect_message_contains": "decision_type",
            "payload": mutated(bad_operator, "bad-operator"),
        },
        {
            "id": "categorical_split",
            "rejection_class": "categorical_split",
            "expect_message_contains": "categorical",
            "payload": mutated(categorical, "categorical"),
        },
        {
            "id": "non_finite_threshold",
            "rejection_class": "non_finite_parameter",
            "expect_message_contains": "not finite",
            "construct": {
                "kind": "set_first_threshold",
                "value": "Infinity",
            },
            "payload": json.loads(json.dumps(direct)),
        },
        {
            "id": "invalid_calibration_method",
            "rejection_class": "invalid_calibration",
            "expect_message_contains": "calibration method",
            "payload": mutated(bad_method, "bad-calibration-method"),
        },
        {
            "id": "invalid_calibration_ordering",
            "rejection_class": "invalid_calibration",
            "expect_message_contains": "calibration ordering",
            "payload": mutated(bad_order, "bad-calibration-order"),
        },
        {
            "id": "bad_sha256",
            "rejection_class": "bad_sha256",
            "expect_message_contains": "integrity_sha256",
            "payload": hashed_bad,
        },
        {
            "id": "treatment_claim",
            "rejection_class": "treatment_claim",
            "expect_message_contains": "treatment authorization",
            "payload": mutated(treatment, "treatment-claim"),
        },
    ]
    return {
        "schema_version": "aegis.lightweight_malformed_fixtures.v1",
        "generator_version": GENERATOR_VERSION,
        "notes": {
            "construct_cases_are_not_inline_payloads": True,
            "oversized_pad_is_applied_before_json_loads": True,
            "node_limits_are_materialized_in_memory": True,
            "non_finite_values_are_not_legal_json": True,
        },
        "cases": cases,
    }


def _leaf_nodes(count: int) -> list[dict[str, Any]]:
    return [_leaf(index, 0.0) for index in range(count)]


def materialize_malformed_case(case: dict[str, Any]) -> tuple[str, Any]:
    """Return ``("bytes", raw)`` or ``("model", artifact)``.

    Bytes cases must be handed to :func:`loads_lightweight` so the size
    check runs before decode. Model cases are already decoded and are
    handed to :func:`validate_lightweight`.
    """
    construct = case.get("construct")
    if construct is None:
        return "model", case["payload"]
    kind = construct["kind"]
    if kind == "utf8_space_pad":
        core = construct["core"].encode("utf-8")
        total = int(construct["total_bytes"])
        if len(core) > total:
            raise ValueError("pad core is longer than total_bytes")
        return "bytes", core + (b" " * (total - len(core)))
    if kind == "repeated_leaf_tree":
        forest = [{"nodes": _leaf_nodes(int(construct["node_count"]))}]
        return "model", _direct_shell(forest)
    if kind == "repeated_leaf_trees":
        count = int(construct["nodes_per_tree"])
        forest = [
            {"nodes": _leaf_nodes(count)}
            for _ in range(int(construct["trees"]))
        ]
        return "model", _direct_shell(forest)
    if kind == "set_first_threshold":
        if construct["value"] != "Infinity":
            raise ValueError("unsupported non-finite token")
        body = json.loads(json.dumps(case["payload"]))
        body["trees"]["trees"][0]["nodes"][0]["threshold"] = float("inf")
        return "model", body
    raise ValueError(f"unknown malformed construct {kind}")


def build_fixture_bundle() -> dict[str, Any]:
    """Fit the research fixtures and attach the review cases."""
    golden = _extend_golden(build_golden_fixture_document())
    malformed = build_malformed_fixture_document(
        golden["models"]["lightgbm_direct"]
    )
    return {"golden": golden, "malformed": malformed}


def _dump(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=2, allow_nan=False) + "\n"


def write_fixture_bundle(directory: Path) -> dict[str, Any]:
    """Write the golden and malformed fixtures and return the manifest.

    The representative ensemble file is produced by
    ``generate_representative_ensemble_fixture.py``. When those bytes are
    already in ``directory``, this writer keeps them in the manifest.
    """
    bundle = build_fixture_bundle()
    directory.mkdir(parents=True, exist_ok=True)
    golden_path = directory / "lightweight_golden_fixtures_v1.json"
    malformed_path = directory / "lightweight_malformed_fixtures_v1.json"
    golden_bytes = _dump(bundle["golden"]).encode("utf-8")
    malformed_bytes = _dump(bundle["malformed"]).encode("utf-8")
    golden_path.write_bytes(golden_bytes)
    malformed_path.write_bytes(malformed_bytes)
    files = {
        golden_path.name: {
            "sha256": hashlib.sha256(golden_bytes).hexdigest(),
            "bytes": len(golden_bytes),
        },
        malformed_path.name: {
            "sha256": hashlib.sha256(malformed_bytes).hexdigest(),
            "bytes": len(malformed_bytes),
        },
    }
    ensemble_name = "representative_trajectory_ensemble_v1.json"
    ensemble_path = directory / ensemble_name
    if ensemble_path.is_file():
        ensemble_bytes = ensemble_path.read_bytes()
        files[ensemble_name] = {
            "sha256": hashlib.sha256(ensemble_bytes).hexdigest(),
            "bytes": len(ensemble_bytes),
        }
    manifest = {
        "schema_version": "aegis.lightweight_fixtures_manifest.v1",
        "generator_version": GENERATOR_VERSION,
        "files": files,
    }
    manifest_path = directory / "lightweight_fixtures_manifest_v1.json"
    manifest_path.write_text(_dump(manifest))
    return manifest


def copy_fixture_bundle(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    names = [
        "lightweight_golden_fixtures_v1.json",
        "lightweight_malformed_fixtures_v1.json",
        "lightweight_fixtures_manifest_v1.json",
        "representative_trajectory_ensemble_v1.json",
    ]
    for name in names:
        origin = source / name
        if name.startswith("representative") and not origin.is_file():
            continue
        (destination / name).write_bytes(origin.read_bytes())
