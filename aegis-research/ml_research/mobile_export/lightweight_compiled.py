"""Pre-indexed evaluator for ``aegis.lightweight_model.v1``.

Validation, the SHA-256 check, and JSON parsing happen once in
``CompiledLightweightModel``. Later calls walk flat node tuples. They do
not look up dictionaries, re-hash the artifact, or re-read JSON.

The numeric rules match :func:`evaluate_lightweight`. A parity check
against that reference is the proof the flat walk did not drift.
"""

from __future__ import annotations

import math
import time
import tracemalloc
from typing import Any

from ml_research.mobile_export.lightweight_contract import (
    ZERO_THRESHOLD,
    EvaluationContext,
    _apply_calibration,
    _finish_row,
    _parse_row,
    _ridge_point,
    evaluate_rows,
    resolve_runtime_contract,
    validate_lightweight,
)

_MISSING_CODE = {"NaN": 0, "None": 1, "Zero": 2}
# is_leaf, feature, threshold, missing_code, default_left, left, right, leaf
_Node = tuple[bool, int, float, int, bool, int, int, float]


def _flatten_forest(forest: dict[str, Any]) -> tuple[tuple[_Node, ...], ...]:
    trees: list[tuple[_Node, ...]] = []
    for tree in forest["trees"]:
        flat: list[_Node] = []
        for node in tree["nodes"]:
            if node["is_leaf"]:
                flat.append(
                    (True, -1, 0.0, 0, False, -1, -1, float(node["leaf_value"]))
                )
                continue
            flat.append(
                (
                    False,
                    int(node["feature_index"]),
                    float(node["threshold"]),
                    _MISSING_CODE[node["missing_type"]],
                    bool(node["default_left"]),
                    int(node["left_child"]),
                    int(node["right_child"]),
                    0.0,
                )
            )
        trees.append(tuple(flat))
    return tuple(trees)


def _walk(
    nodes: tuple[_Node, ...], row: list[float | None], start: int
) -> float:
    index = start
    for _ in range(len(nodes) + 1):
        node = nodes[index]
        if node[0]:
            return node[7]
        value = row[node[1]]
        numeric = math.nan if value is None else float(value)
        if math.isnan(numeric) and node[3] != 0:
            numeric = 0.0
        tracks = (node[3] == 2 and abs(numeric) <= ZERO_THRESHOLD) or (
            node[3] == 0 and math.isnan(numeric)
        )
        go_left = node[4] if tracks else numeric <= node[2]
        index = node[5] if go_left else node[6]
    raise ValueError("tree walk exceeded the node count")


def _sum_forest(
    forest: dict[str, Any],
    flat: tuple[tuple[_Node, ...], ...],
    row: list[float | None],
) -> float:
    total = float(forest["base_score"])
    rate = float(forest["learning_rate"])
    for tree in flat:
        total += rate * _walk(tree, row, 0)
    return total


class CompiledLightweightModel:
    """Immutable evaluator. Constructing it is the only validation."""

    def __init__(self, model: dict[str, Any]) -> None:
        validate_lightweight(model)
        self.model = model
        self.contract = resolve_runtime_contract(model.get("abstention"))
        self._point: tuple[tuple[_Node, ...], ...] | None = None
        self._low: tuple[tuple[_Node, ...], ...] | None = None
        self._high: tuple[tuple[_Node, ...], ...] | None = None
        if model["model_family"] != "ridge_ar":
            self._point = _flatten_forest(model["trees"])
            self._low = _flatten_forest(
                model["quantile_heads"]["0.05"]["trees"]
            )
            self._high = _flatten_forest(
                model["quantile_heads"]["0.95"]["trees"]
            )

    def _compose(
        self, model: dict[str, Any], row: list[float | None]
    ) -> tuple[float, float, float]:
        family = model["model_family"]
        if family == "ridge_ar":
            point = _ridge_point(model, row)
            return _apply_calibration(
                point, point, point, model.get("calibration")
            )
        assert self._point is not None
        assert self._low is not None
        assert self._high is not None
        residual = _sum_forest(model["trees"], self._point, row)
        q05 = _sum_forest(
            model["quantile_heads"]["0.05"]["trees"], self._low, row
        )
        q95 = _sum_forest(
            model["quantile_heads"]["0.95"]["trees"], self._high, row
        )
        if family == "lightgbm_direct":
            q05 = min(q05, residual)
            q95 = max(q95, residual)
            return _apply_calibration(
                residual, q05, q95, model.get("calibration")
            )
        base = _ridge_point(model, row)
        q05 = base + min(q05, residual)
        q95 = base + max(q95, residual)
        return _apply_calibration(
            base + residual, q05, q95, model.get("calibration")
        )

    def evaluate(
        self,
        features: Any,
        context: EvaluationContext | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        parsed = EvaluationContext.from_value(context)
        row, missing = _parse_row(features, len(self.model["feature_names"]))
        return _finish_row(
            self.model,
            row,
            missing,
            parsed,
            self.contract,
            compose=self._compose,
        )

    def evaluate_rows(
        self,
        rows: Any,
        context: EvaluationContext | dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return [self.evaluate(row, context) for row in rows]


def benchmark_compiled_model(
    model: dict[str, Any],
    rows: list[Any],
    context: EvaluationContext | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Time a cold compile and warm evaluations, then check parity.

    Peak memory is the tracemalloc high-water mark for the compile plus
    the batch. It is process-local and not an iPhone measurement.
    """
    if not rows:
        raise ValueError("benchmark rows are empty")
    started = tracemalloc.is_tracing()
    if not started:
        tracemalloc.start()
    origin = time.perf_counter()
    compiled = CompiledLightweightModel(model)
    cold_init = time.perf_counter() - origin
    origin = time.perf_counter()
    compiled.evaluate(rows[0], context)
    warm_single = time.perf_counter() - origin
    origin = time.perf_counter()
    batch = compiled.evaluate_rows(rows, context)
    warm_batch = time.perf_counter() - origin
    _current, peak = tracemalloc.get_traced_memory()
    if not started:
        tracemalloc.stop()
    reference = evaluate_rows(model, rows, context)
    gap = 0.0
    for left, right in zip(batch, reference, strict=True):
        if left["abstained"] != right["abstained"]:
            raise ValueError("compiled abstention diverged from the reference")
        if left["abstained"]:
            continue
        for key in ("point", "q05", "q95"):
            gap = max(gap, abs(float(left[key]) - float(right[key])))
    if gap > 1e-12:
        raise ValueError(f"compiled parity gap {gap} exceeds 1e-12")
    return {
        "cold_init_seconds": cold_init,
        "warm_single_seconds": warm_single,
        "warm_batch_seconds": warm_batch,
        "batch_rows": len(rows),
        "peak_bytes": int(peak),
        "parity_max_abs": gap,
        "iphone_compatibility_claimed": False,
    }
