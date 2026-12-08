"""Build a Core ML TreeEnsemble spec from a lightweight LightGBM head.

This bypasses ``ct.converters.sklearn``, which coremltools 9 disables
above scikit-learn 1.5.1 and which has no LightGBM converter. The spec
is not executed on iPhone here. NaN handling is not equivalent to
LightGBM when ``missing_type`` is ``None`` or ``Zero``: Core ML only
has ``missingValueTracksTrueChild``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from ml_research.mobile_export.conversion_status import (
    blocked_report,
    missing_conversion_packages,
)


def _failure(exc: BaseException) -> dict[str, Any]:
    return {
        "ok": False,
        "error_type": type(exc).__name__,
        "error": f"{type(exc).__name__}: {exc}"[:2000],
    }


def run_tree_ensemble_bypass(
    artifact: dict[str, Any],
    out_dir: str | Path,
    *,
    head: str = "point",
) -> dict[str, Any]:
    """Write a TreeEnsembleRegressor ``.mlmodel`` for one tree head.

    Args:
        artifact: ``aegis.lightweight_model.v1`` document.
        out_dir: Directory for the spec file.
        head: ``point``, ``0.05``, or ``0.95``.

    Returns:
        Report. ``missing_semantics_equivalent`` is false. iPhone
        compatibility is not claimed.
    """
    if importlib_missing():
        missing = missing_conversion_packages()
        report = blocked_report(
            missing or ["coremltools"], kind="coreml_tree_ensemble"
        )
        report["iphone_compatibility_claimed"] = False
        return report
    try:
        import coremltools as ct
        from coremltools.models import datatypes
        from coremltools.models.tree_ensemble import TreeEnsembleRegressor
        from coremltools.models.utils import save_spec
    except Exception as exc:  # noqa: BLE001
        body = _failure(exc)
        body["status"] = "BLOCKED"
        body["iphone_compatibility_claimed"] = False
        return body

    if head == "point":
        trees = artifact["trees"]
    else:
        trees = artifact["quantile_heads"][head]["trees"]
    names = list(artifact["feature_names"])
    ensemble = TreeEnsembleRegressor(
        features=[("features", datatypes.Array(len(names)))],
        target="prediction",
    )
    base = float(trees["base_score"])
    rate = float(trees["learning_rate"])
    ensemble.set_default_prediction_value(base)
    nodes_written = 0
    none_or_zero = 0
    for tree_id, tree in enumerate(trees["trees"]):
        for node in tree["nodes"]:
            nodes_written += 1
            if node["is_leaf"]:
                ensemble.add_leaf_node(
                    tree_id,
                    int(node["node_id"]),
                    rate * float(node["leaf_value"]),
                )
                continue
            missing_type = node["missing_type"]
            if missing_type != "NaN":
                none_or_zero += 1
            ensemble.add_branch_node(
                tree_id,
                int(node["node_id"]),
                int(node["feature_index"]),
                float(node["threshold"]),
                "BranchOnValueLessThanEqual",
                int(node["left_child"]),
                int(node["right_child"]),
                missing_value_tracks_true_child=bool(node["default_left"]),
            )
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"{artifact['model_id']}_{head}.mlmodel"
    try:
        save_spec(ensemble.spec, str(path))
    except Exception as exc:  # noqa: BLE001
        body = _failure(exc)
        body["iphone_compatibility_claimed"] = False
        return body
    predict = _try_predict(ct, path, len(names))
    return {
        "status": "MEASURED",
        "ok": True,
        "spec_bytes": path.stat().st_size,
        "path": str(path),
        "head": head,
        "trees": len(trees["trees"]),
        "nodes": nodes_written,
        "nodes_with_missing_type_none_or_zero": none_or_zero,
        "missing_semantics_equivalent": False,
        "missing_semantics_gap": (
            "TreeEnsemble missingValueTracksTrueChild matches LightGBM "
            "only for missing_type NaN. missing_type None treats NaN as 0 "
            "before the threshold compare, and missing_type Zero treats "
            "near-zero values as missing. Those rows must stay on the "
            "JSON evaluator."
        ),
        "sklearn_converter_bypassed": True,
        "predict": predict,
        "stages": {
            "converted": True,
            "compiled": False,
            "native_executed": bool(predict.get("executed")),
            "numerical_parity_verified": {"fp32": False, "fp16": False},
        },
        "outcome": "NATIVE_VALIDATION_REQUIRED",
        "iphone_compatibility_claimed": False,
    }


def importlib_missing() -> bool:
    """True when coremltools cannot be found."""
    return importlib.util.find_spec("coremltools") is None


def _try_predict(ct: Any, path: Path, width: int) -> dict[str, Any]:
    try:
        import numpy as np

        model = ct.models.MLModel(str(path))
        model.predict({"features": np.zeros(width, dtype=np.float64)})
        return {
            "ok": True,
            "executed": True,
            "note": (
                "predict returned on this host. That is still not an "
                "iPhone or macOS-device parity result."
            ),
        }
    except Exception as exc:  # noqa: BLE001
        body = _failure(exc)
        body["executed"] = False
        body["note"] = (
            "Spec bytes were written. Apple MLModel execution did not run."
        )
        return body
