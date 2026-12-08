"""Export frozen RidgeAR and LightGBM research models to JSON.

The bytes are a non-executable ``aegis.lightweight_model.v1`` document.
Nothing here imports ONNX or Core ML. Leaf values are copied from
LightGBM's dump. That dump value is what ``predict`` adds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.impute import SimpleImputer

from ml_research.mobile_export.lightweight_contract import (
    APPROVAL_STATUS,
    PASSING_EVALUATION_CONTEXT,
    REQUIRED_CONDITIONS,
    evaluate_lightweight,
    evaluate_tree,
    with_integrity,
)
from ml_research.models import (
    LightGBMForecaster,
    ResidualOverStatisticalModel,
    RidgeARModel,
)

_PARITY_LIMIT = 1e-12


def _float_list(values: Any) -> list[float]:
    return [
        float(value)
        for value in np.asarray(values, dtype=np.float64).reshape(-1)
    ]


def _positive_stds(scale: Any) -> list[float]:
    stds: list[float] = []
    for value in _float_list(scale):
        stds.append(1.0 if value == 0.0 else value)
    return stds


def _preprocessing_from_ridge(model: RidgeARModel) -> dict[str, Any]:
    return {
        "imputer_medians": _float_list(model.imputer.statistics_),
        "scaler_means": _float_list(model.scaler.mean_),
        "scaler_stds": _positive_stds(model.scaler.scale_),
    }


def _medians_only(features: np.ndarray) -> dict[str, list[float]]:
    imputer = SimpleImputer(strategy="median")
    imputer.fit(features)
    return {"imputer_medians": _float_list(imputer.statistics_)}


def _flatten_tree(raw_root: dict[str, Any]) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []

    def walk(raw: dict[str, Any]) -> int:
        node_id = len(nodes)
        nodes.append({})
        if "split_feature" not in raw:
            nodes[node_id] = {
                "node_id": node_id,
                "is_leaf": True,
                "leaf_value": float(raw["leaf_value"]),
            }
            return node_id
        decision = raw.get("decision_type", "<=")
        if decision != "<=":
            raise ValueError(
                f"unsupported LightGBM decision_type {decision!r}; "
                "categorical and linear leaves are rejected"
            )
        threshold = raw["threshold"]
        if isinstance(threshold, str):
            raise ValueError("categorical LightGBM thresholds are rejected")
        left = walk(raw["left_child"])
        right = walk(raw["right_child"])
        nodes[node_id] = {
            "node_id": node_id,
            "is_leaf": False,
            "feature_index": int(raw["split_feature"]),
            "threshold": float(threshold),
            "default_left": bool(raw["default_left"]),
            "missing_type": str(raw["missing_type"]),
            "decision_type": "<=",
            "left_child": left,
            "right_child": right,
        }
        return node_id

    walk(raw_root)
    return nodes


def _export_booster(
    booster: lgb.Booster, training_learning_rate: float
) -> dict[str, Any]:
    dumped = booster.dump_model()
    if int(dumped.get("num_class", 1)) != 1:
        raise ValueError("multiclass LightGBM boosters are rejected")
    forest: list[dict[str, Any]] = []
    for info in dumped["tree_info"]:
        if int(info.get("num_cat", 0)) != 0:
            raise ValueError("categorical LightGBM splits are rejected")
        # dump leaf_value is the contribution predict() adds. The
        # model-file shrinkage field is not a second multiplier.
        forest.append({"nodes": _flatten_tree(info["tree_structure"])})
    return {
        "base_score": 0.0,
        "learning_rate": 1.0,
        "training_learning_rate": float(training_learning_rate),
        "shrinkage_folded_into_leaves": True,
        "trees": forest,
    }


def _learning_rate(model: LightGBMForecaster) -> float:
    return float(model.params["learning_rate"])


def _tree_sum(trees: dict[str, Any], row: np.ndarray) -> float:
    values = [None if not np.isfinite(value) else float(value) for value in row]
    total = float(trees["base_score"])
    rate = float(trees["learning_rate"])
    for tree in trees["trees"]:
        total += rate * evaluate_tree(tree, values)
    return total


def _assert_booster_parity(
    booster: lgb.Booster, trees: dict[str, Any], rows: np.ndarray
) -> None:
    native = np.asarray(
        booster.predict(np.asarray(rows, dtype=np.float64)), dtype=np.float64
    )
    copied = np.array(
        [_tree_sum(trees, row) for row in np.asarray(rows, dtype=np.float64)]
    )
    gap = float(np.max(np.abs(native - copied)))
    if gap >= _PARITY_LIMIT:
        raise ValueError(
            f"tree export parity {gap} is not under {_PARITY_LIMIT}"
        )


def complete_abstention() -> dict[str, Any]:
    """Full ``aegis.abstention.v1`` block used by the golden fixtures."""
    return {
        "schema_version": "aegis.abstention.v1",
        "required_input_schema_version": "aegis.features.v1",
        "min_finite_features": 3,
        "max_missing_fraction": 0.5,
        "min_cgm_mg_dl": 40.0,
        "max_cgm_mg_dl": 400.0,
        "max_data_age_seconds": 900.0,
        "max_observation_staleness_seconds": 600.0,
        "max_interval_width_mg_dl": 250.0,
        "ood_feature_bounds": {
            "bg_roc_15m": [-10.0, 10.0],
            "hr": [30.0, 220.0],
        },
        "required_eligibility_flags": ["cgm_sensor_active"],
        "supported_conditions": list(REQUIRED_CONDITIONS),
        "unsupported_required_conditions": [],
        "research_runtime_completeness": "complete_for_declared_contract",
    }


def _abstention() -> dict[str, Any]:
    return complete_abstention()


def _base_fields(
    *,
    model_id: str,
    family: str,
    horizon_minutes: int,
    feature_names: list[str],
    preprocessing: dict[str, Any],
    abstention: dict[str, Any] | None,
    calibration: dict[str, Any] | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "schema_version": "aegis.lightweight_model.v1",
        "model_id": model_id,
        "model_family": family,
        "horizon_minutes": int(horizon_minutes),
        "feature_names": list(feature_names),
        "missing_sentinel": None,
        "approval_status": APPROVAL_STATUS,
        "preprocessing": preprocessing,
    }
    if calibration is not None:
        body["calibration"] = calibration
    if abstention is not None:
        body["abstention"] = abstention
    return body


def export_ridge_ar(
    model: RidgeARModel,
    *,
    model_id: str,
    horizon_minutes: int,
    feature_names: list[str],
    calibration: dict[str, Any] | None = None,
    abstention: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a fitted ``RidgeARModel``.

    Default calibration is the research fixed band of point ± 25.
    """
    if calibration is None:
        calibration = {
            "method": "fixed_offset",
            "q_hat": None,
            "lower_offset": -25.0,
            "upper_offset": 25.0,
        }
    width = len(feature_names)
    coefficients = _float_list(model.model.coef_)
    if len(coefficients) != width:
        raise ValueError(
            f"Ridge coefficients {len(coefficients)} != features {width}"
        )
    body = _base_fields(
        model_id=model_id,
        family="ridge_ar",
        horizon_minutes=horizon_minutes,
        feature_names=feature_names,
        preprocessing=_preprocessing_from_ridge(model),
        abstention=abstention,
        calibration=calibration,
    )
    body["ridge"] = {
        "intercept": float(model.model.intercept_),
        "coefficients": coefficients,
    }
    return with_integrity(body)


def _export_quantile_heads(
    model: LightGBMForecaster, rows: np.ndarray
) -> dict[str, dict[str, Any]]:
    if model.m_lo is None or model.m_hi is None:
        raise ValueError("LightGBM quantile heads were not fit")
    rate = _learning_rate(model)
    heads = {
        "0.05": {"trees": _export_booster(model.m_lo.booster_, rate)},
        "0.95": {"trees": _export_booster(model.m_hi.booster_, rate)},
    }
    _assert_booster_parity(model.m_lo.booster_, heads["0.05"]["trees"], rows)
    _assert_booster_parity(model.m_hi.booster_, heads["0.95"]["trees"], rows)
    return heads


def export_lightgbm_direct(
    model: LightGBMForecaster,
    features: np.ndarray,
    *,
    model_id: str,
    horizon_minutes: int,
    feature_names: list[str],
    calibration: dict[str, Any] | None = None,
    abstention: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a fitted ``LightGBMForecaster`` point and quantile heads.

    ``features`` is the matrix used to prove dump parity. It is not
    stored. Tree splits do not use ``imputer_medians``.
    """
    rows = np.asarray(features, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != len(feature_names):
        raise ValueError("feature matrix width does not match feature_names")
    trees = _export_booster(model.m_pt.booster_, _learning_rate(model))
    _assert_booster_parity(model.m_pt.booster_, trees, rows)
    body = _base_fields(
        model_id=model_id,
        family="lightgbm_direct",
        horizon_minutes=horizon_minutes,
        feature_names=feature_names,
        preprocessing=_medians_only(rows),
        abstention=abstention,
        calibration=calibration,
    )
    body["trees"] = trees
    body["quantile_heads"] = _export_quantile_heads(model, rows)
    return with_integrity(body)


def export_lightgbm_hybrid(
    model: ResidualOverStatisticalModel,
    features: np.ndarray,
    *,
    model_id: str,
    horizon_minutes: int,
    feature_names: list[str],
    calibration: dict[str, Any] | None = None,
    abstention: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export RidgeAR plus the residual LightGBM heads.

    Ridge preprocessing is applied only to the linear head. Residual
    trees keep LightGBM's missing branches.
    """
    rows = np.asarray(features, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != len(feature_names):
        raise ValueError("feature matrix width does not match feature_names")
    trees = _export_booster(
        model.resid.m_pt.booster_, _learning_rate(model.resid)
    )
    _assert_booster_parity(model.resid.m_pt.booster_, trees, rows)
    body = _base_fields(
        model_id=model_id,
        family="lightgbm_hybrid_ridge",
        horizon_minutes=horizon_minutes,
        feature_names=feature_names,
        preprocessing=_preprocessing_from_ridge(model.base),
        abstention=abstention,
        calibration=calibration,
    )
    coefficients = _float_list(model.base.model.coef_)
    body["ridge"] = {
        "intercept": float(model.base.model.intercept_),
        "coefficients": coefficients,
    }
    body["trees"] = trees
    body["quantile_heads"] = _export_quantile_heads(model.resid, rows)
    return with_integrity(body)


def _json_ready(value: Any) -> Any:
    return json.loads(json.dumps(value, allow_nan=False))


def _row_list(row: np.ndarray) -> list[float | None]:
    values: list[float | None] = []
    for item in np.asarray(row, dtype=np.float64).reshape(-1):
        values.append(None if not np.isfinite(item) else float(item))
    return values


def _library_quantiles(model: Any, row: np.ndarray) -> dict[str, float]:
    point, low, high = model.predict_quantiles(
        np.asarray(row, dtype=np.float64).reshape(1, -1)
    )
    return {
        "point": float(point[0]),
        "q05": float(low[0]),
        "q95": float(high[0]),
    }


def _case(
    *,
    case_id: str,
    artifact: dict[str, Any],
    features: list[float | None],
    library: dict[str, float] | None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    loaded = _json_ready(artifact)
    bound = (
        PASSING_EVALUATION_CONTEXT if context is None else _json_ready(context)
    )
    expected = evaluate_lightweight(loaded, _json_ready(features), bound)
    if library is not None and not expected["abstained"]:
        for key in ("point", "q05", "q95"):
            gap = abs(float(expected[key]) - float(library[key]))
            if gap >= _PARITY_LIMIT:
                raise ValueError(
                    f"{case_id} {key} gap {gap} vs the research class"
                )
    body: dict[str, Any] = {
        "id": case_id,
        "model_id": artifact["model_id"],
        "model_family": artifact["model_family"],
        "features": features,
        "context": bound,
        "expected": expected,
    }
    if library is not None:
        body["library"] = library
    return body


def _both_default_directions(trees: dict[str, Any]) -> bool:
    flags = set()
    for tree in trees["trees"]:
        for node in tree["nodes"]:
            if node["is_leaf"]:
                continue
            if node["missing_type"] == "NaN":
                flags.add(bool(node["default_left"]))
    return flags == {True, False}


def _probe_candidates(
    trees: dict[str, Any], default_left: bool
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    found: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for tree in trees["trees"]:
        for node in tree["nodes"]:
            if node["is_leaf"] or node["missing_type"] != "NaN":
                continue
            if bool(node["default_left"]) != default_left:
                continue
            if abs(float(node["threshold"])) >= 1e20:
                continue
            found.append((tree, node))
    return found


def _branch_probe(
    artifact: dict[str, Any],
    *,
    case_id: str,
    default_left: bool,
    base: list[float | None],
) -> dict[str, Any]:
    """Walk from the split itself so earlier nodes cannot hide the branch."""
    for tree, node in _probe_candidates(artifact["trees"], default_left):
        index = int(node["feature_index"])
        threshold = float(node["threshold"])
        start = int(node["node_id"])
        left_row = list(base)
        right_row = list(base)
        missing_row = list(base)
        left_row[index] = threshold
        right_row[index] = float(np.nextafter(threshold, np.inf))
        missing_row[index] = None
        left_leaf = evaluate_tree(tree, left_row, start=start)
        right_leaf = evaluate_tree(tree, right_row, start=start)
        missing_leaf = evaluate_tree(tree, missing_row, start=start)
        matched = left_leaf if default_left else right_leaf
        if left_leaf == right_leaf or missing_leaf != matched:
            continue
        tree_index = next(
            index
            for index, item in enumerate(artifact["trees"]["trees"])
            if item is tree
        )
        return {
            "id": case_id,
            "model_id": artifact["model_id"],
            "tree_index": tree_index,
            "node_id": start,
            "feature_index": index,
            "threshold": threshold,
            "default_left": default_left,
            "missing_type": "NaN",
            "left_features": left_row,
            "right_features": right_row,
            "missing_features": missing_row,
            "expected_left_leaf": left_leaf,
            "expected_right_leaf": right_leaf,
            "expected_missing_leaf": missing_leaf,
            "missing_matches": "left" if default_left else "right",
        }
    raise ValueError(f"{case_id} found no separating NaN split")


def _synthetic_matrix(seed: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    rows = 800
    bg = rng.normal(140.0, 18.0, rows)
    matrix = np.column_stack(
        [
            bg,
            bg + rng.normal(0.0, 8.0, rows),
            rng.normal(0.0, 2.0, rows),
            rng.normal(70.0, 10.0, rows),
            rng.normal(0.0, 1.0, rows),
            rng.normal(0.0, 1.0, rows),
        ]
    ).astype(np.float64)
    # Research LightGBM predicts on float32. Keep every finite value
    # inside that grid so the class and the float64 walk see the same bits.
    matrix = np.asarray(np.asarray(matrix, dtype=np.float32), dtype=np.float64)
    target_hint = 0.7 * matrix[:, 0] + rng.normal(0.0, 5.0, rows)
    high = target_hint > np.median(target_hint)
    # Missingness on both sides of the label so LightGBM records both
    # default_left directions. bg_now stays finite.
    rate = 0.45
    matrix[rng.random(rows) < rate, 1] = np.nan
    matrix[high & (rng.random(rows) < rate), 2] = np.nan
    matrix[~high & (rng.random(rows) < rate), 3] = np.nan
    matrix[rng.random(rows) < rate / 2.0, 4] = np.nan
    target = (
        0.72 * np.nan_to_num(matrix[:, 0])
        + 0.15 * np.nan_to_num(matrix[:, 1])
        - 4.0 * np.nan_to_num(matrix[:, 2])
        + rng.normal(0.0, 2.0, rows)
    )
    names = ["bg_now", "bg_lag_1", "bg_roc_15m", "hr", "sin_tod", "cos_tod"]
    return matrix, target, names


def build_golden_fixture_document() -> dict[str, Any]:
    """Fit synthetic research models and freeze exact input/output cases.

    The seed is retried only until the direct booster contains both
    LightGBM missing directions. The written document is the Swift
    parity fixture; it does not need to be regenerated to be checked.
    """
    artifact_set: dict[str, Any] | None = None
    chosen_seed = None
    matrix = target = None
    names: list[str] = []
    fitted: dict[str, Any] = {}
    for seed in range(1000, 1012):
        matrix, target, names = _synthetic_matrix(seed)
        train, y_train = matrix[:640], target[:640]
        ridge = RidgeARModel(alpha=10.0).fit(train, y_train)
        direct = LightGBMForecaster(
            "LightGBM_Direct",
            n_estimators=12,
            learning_rate=0.05,
            num_leaves=7,
        ).fit(train, y_train)
        hybrid = ResidualOverStatisticalModel(n_estimators=8).fit(
            train, y_train
        )
        direct_doc = export_lightgbm_direct(
            direct,
            matrix[640:],
            model_id=f"synthetic-lightgbm-direct-h60-seed{seed}",
            horizon_minutes=60,
            feature_names=names,
            calibration={
                "method": "additive",
                "q_hat": 1.25,
                "lower_offset": -1.25,
                "upper_offset": 1.25,
            },
            abstention=_abstention(),
        )
        if not _both_default_directions(direct_doc["trees"]):
            continue
        ridge_doc = export_ridge_ar(
            ridge,
            model_id=f"synthetic-ridge-ar-h60-seed{seed}",
            horizon_minutes=60,
            feature_names=names,
            abstention=_abstention(),
        )
        hybrid_doc = export_lightgbm_hybrid(
            hybrid,
            matrix[640:],
            model_id=f"synthetic-lightgbm-hybrid-h60-seed{seed}",
            horizon_minutes=60,
            feature_names=names,
            calibration={
                "method": "none",
                "q_hat": None,
                "lower_offset": 0.0,
                "upper_offset": 0.0,
            },
            abstention=_abstention(),
        )
        artifact_set = {
            "ridge_ar": ridge_doc,
            "lightgbm_direct": direct_doc,
            "lightgbm_hybrid_ridge": hybrid_doc,
        }
        fitted = {
            "ridge_ar": ridge,
            "lightgbm_direct": direct,
            "lightgbm_hybrid_ridge": hybrid,
        }
        chosen_seed = seed
        break
    if (
        artifact_set is None
        or matrix is None
        or target is None
        or chosen_seed is None
    ):
        raise ValueError(
            "synthetic LightGBM fits did not produce both missing directions"
        )

    holdout = matrix[640]
    missing = holdout.copy()
    missing[1] = np.nan
    missing[3] = np.nan
    if np.isfinite(missing[2]):
        missing[2] = float(np.clip(missing[2], -9.0, 9.0))
    if np.isfinite(missing[4]):
        missing[4] = float(np.clip(missing[4], -1.0, 1.0))
    normal = np.nan_to_num(holdout, nan=0.0)
    normal[0] = 128.0
    # Keep finite covariates inside the declared OOD bounds so the
    # original cases exercise the model rather than the range check.
    normal[2] = float(np.clip(normal[2], -9.0, 9.0))
    normal[3] = float(np.clip(normal[3], 40.0, 180.0))
    low = normal.copy()
    low[0] = 20.0
    high = normal.copy()
    high[0] = 450.0
    edge_low = normal.copy()
    edge_low[0] = 40.0
    edge_high = normal.copy()
    edge_high[0] = 400.0
    half_missing = normal.copy()
    half_missing[1] = np.nan
    half_missing[2] = np.nan
    half_missing[3] = np.nan
    too_missing = normal.copy()
    too_missing[1] = np.nan
    too_missing[2] = np.nan
    too_missing[3] = np.nan
    too_missing[4] = np.nan
    ood_limits = {
        2: (-10.0, 10.0),
        3: (30.0, 220.0),
    }
    threshold = None
    for tree in artifact_set["lightgbm_direct"]["trees"]["trees"]:
        for node in tree["nodes"]:
            if node["is_leaf"] or abs(float(node["threshold"])) >= 1e20:
                continue
            feature = int(node["feature_index"])
            value = float(node["threshold"])
            limits = ood_limits.get(feature)
            if limits is not None and not (limits[0] <= value <= limits[1]):
                continue
            threshold = (feature, value)
            break
        if threshold is not None:
            break
    if threshold is None:
        raise ValueError("direct model has no finite threshold")
    boundary = normal.copy()
    boundary[threshold[0]] = threshold[1]
    above = normal.copy()
    above[threshold[0]] = np.nextafter(threshold[1], np.inf)

    specs = {
        "normal": normal,
        "missing_features": missing,
        "threshold_equal": boundary,
        "threshold_above": above,
        "cgm_low_abstain": low,
        "cgm_high_abstain": high,
        "cgm_inclusive_low": edge_low,
        "cgm_inclusive_high": edge_high,
        "missing_fraction_equal_limit": half_missing,
        "too_many_missing_abstain": too_missing,
    }
    cases = []
    for family, artifact in artifact_set.items():
        library_model = fitted[family]
        for name, row in specs.items():
            library = None
            if name not in {
                "cgm_low_abstain",
                "cgm_high_abstain",
                "too_many_missing_abstain",
                "threshold_equal",
                "threshold_above",
            }:
                library = _library_quantiles(library_model, row)
                if family == "lightgbm_direct":
                    library = {
                        "point": library["point"],
                        "q05": library["q05"] - 1.25,
                        "q95": library["q95"] + 1.25,
                    }
            cases.append(
                _case(
                    case_id=f"{family}_{name}",
                    artifact=artifact,
                    features=_row_list(row),
                    library=library,
                )
            )
    probes = [
        _branch_probe(
            artifact_set["lightgbm_direct"],
            case_id="direct_default_left",
            default_left=True,
            base=_row_list(normal),
        ),
        _branch_probe(
            artifact_set["lightgbm_direct"],
            case_id="direct_default_right",
            default_left=False,
            base=_row_list(normal),
        ),
    ]
    return {
        "schema_version": "aegis.lightweight_golden_fixtures.v1",
        "generator_seed": chosen_seed,
        "notes": {
            "synthetic_only": True,
            "tree_formula": "base_score + learning_rate * sum(leaf_value)",
            "learning_rate_is_multiplier": 1.0,
            "training_learning_rate_is_not_applied_again": True,
            "tree_missing_uses_lightgbm_rules": True,
            "ridge_imputes_then_scales": True,
            "direct_calibration": "additive offsets after quantile crossing",
            "hybrid_calibration": "none",
            "ridge_calibration": "fixed_offset point-25 and point+25",
            "abstain_when_missing_fraction_strictly_exceeds_max": True,
            "cgm_bounds_are_inclusive": True,
        },
        "models": artifact_set,
        "cases": cases,
        "branch_probes": probes,
    }


def write_golden_fixtures(path: str | Path) -> dict[str, Any]:
    """Write the golden fixture JSON and return the document."""
    document = build_golden_fixture_document()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(document, indent=2, allow_nan=False) + "\n"
    )
    return document
