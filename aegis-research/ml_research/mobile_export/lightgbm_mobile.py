"""Mobile export feasibility for the research Direct and Hybrid LightGBM models.

Direct is ``LightGBMForecaster("LightGBM_Direct")`` with the class defaults
(200 trees, learning rate 0.05, 31 leaves, point plus 0.05 and 0.95
quantiles). Hybrid is ``ResidualOverStatisticalModel``: RidgeAR
(alpha 10) plus a residual LightGBM with 150 trees. Both are fit on
synthetic matrices with 60 columns, the number of columns registered by
``build_feature_matrix``.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.mobile_export.chronos_pathways import (
    package_versions,
    runtime_facts,
)
from ml_research.mobile_export.conversion_status import (
    blocked_report,
    missing_conversion_packages,
)
from ml_research.models import LightGBMForecaster, ResidualOverStatisticalModel

N_FEATURES = 60
DIRECT_TREES = 200
HYBRID_TREES = 150


def _synthetic(
    seed: int = 11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_rows = 800
    features = rng.normal(size=(n_rows, N_FEATURES)).astype(np.float32)
    features[rng.random(features.shape) < 0.02] = np.nan
    signal = (
        0.35 * np.nan_to_num(features[:, 0])
        - 0.15 * np.nan_to_num(features[:, 3])
        + 0.05 * np.nan_to_num(features[:, 10])
    )
    target = signal + rng.normal(0.0, 0.25, size=n_rows)
    return features[:640], target[:640], features[640:], target[640:]


def _failure(exc: BaseException) -> dict[str, Any]:
    return {
        "ok": False,
        "error_type": type(exc).__name__,
        "error": f"{type(exc).__name__}: {exc}"[:2500],
    }


def _stats(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    diff = np.asarray(reference, dtype=np.float64) - np.asarray(
        candidate, dtype=np.float64
    )
    return {
        "max_abs": float(np.max(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
    }


def _onnx_lightgbm(booster: Any, n_features: int, path: Path) -> None:
    from onnxmltools.convert import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType

    model = convert_lightgbm(
        booster,
        initial_types=[("input", FloatTensorType([None, n_features]))],
    )
    path.write_bytes(model.SerializeToString())


def _ort_predict(path: Path, features: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    session = ort.InferenceSession(
        str(path), providers=["CPUExecutionProvider"]
    )
    name = session.get_inputs()[0].name
    output = session.run(None, {name: np.asarray(features, dtype=np.float32)})[
        0
    ]
    return np.asarray(output, dtype=np.float64).reshape(-1)


def _export_booster(
    booster: Any,
    features: np.ndarray,
    native: np.ndarray,
    out_dir: Path,
    stem: str,
) -> dict[str, Any]:
    text_path = out_dir / f"{stem}.txt"
    booster.save_model(str(text_path))
    onnx_path = out_dir / f"{stem}.onnx"
    try:
        _onnx_lightgbm(booster, features.shape[1], onnx_path)
        predicted = _ort_predict(onnx_path, features)
        parity = _stats(native, predicted)
        return {
            "ok": True,
            "text_bytes": text_path.stat().st_size,
            "onnx_bytes": onnx_path.stat().st_size,
            "onnxruntime_parity": parity,
        }
    except Exception as exc:  # noqa: BLE001
        body = _failure(exc)
        body["text_bytes"] = text_path.stat().st_size
        return body


def _ridge_onnx(
    hybrid: ResidualOverStatisticalModel, features: np.ndarray, path: Path
) -> dict[str, Any]:
    try:
        import onnxruntime as ort
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
        from sklearn.pipeline import Pipeline

        pipe = Pipeline(
            [
                ("imputer", hybrid.base.imputer),
                ("scaler", hybrid.base.scaler),
                ("ridge", hybrid.base.model),
            ]
        )
        converted = convert_sklearn(
            pipe,
            initial_types=[
                ("input", FloatTensorType([None, features.shape[1]]))
            ],
        )
        path.write_bytes(converted.SerializeToString())
        session = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        name = session.get_inputs()[0].name
        predicted = session.run(
            None, {name: np.asarray(features, dtype=np.float32)}
        )[0]
        predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
        reference, _, _ = hybrid.base.predict_quantiles(features)
        return {
            "ok": True,
            "onnx_bytes": path.stat().st_size,
            "parity_vs_ridge_point": _stats(reference, predicted),
        }
    except Exception as exc:  # noqa: BLE001
        return _failure(exc)


def _coreml_sklearn(model: Any, label: str) -> dict[str, Any]:
    try:
        import coremltools as ct

        converted = ct.converters.sklearn.convert(model)
        return {"ok": True, "label": label, "type": type(converted).__name__}
    except Exception as exc:  # noqa: BLE001
        body = _failure(exc)
        body["label"] = label
        return body


def run_lightgbm_export_feasibility(out_dir: str | Path) -> dict[str, Any]:
    """Fit research Direct and Hybrid models and try mobile export paths.

    Args:
        out_dir: Directory for text and ONNX artifacts. Not for Git.

    Returns:
        JSON-serializable feasibility report.
    """
    missing = missing_conversion_packages()
    if missing:
        report = blocked_report(missing, kind="lightgbm_onnx_coreml")
        report["runtime"] = runtime_facts()
        report["packages"] = package_versions()
        return report
    artifact_dir = Path(out_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train, x_test, _y_test = _synthetic()
    direct = LightGBMForecaster("LightGBM_Direct").fit(x_train, y_train)
    hybrid = ResidualOverStatisticalModel().fit(x_train, y_train)

    point, low, high = direct.predict_quantiles(x_test)
    started = time.perf_counter()
    direct.predict_quantiles(x_test)
    direct_ms = 1000.0 * (time.perf_counter() - started) / len(x_test)
    started = time.perf_counter()
    h_point, h_low, h_high = hybrid.predict_quantiles(x_test)
    hybrid_ms = 1000.0 * (time.perf_counter() - started) / len(x_test)

    direct_heads = {
        "point": _export_booster(
            direct.m_pt.booster_, x_test, point, artifact_dir, "direct_point"
        ),
        "quantile_0.05": _export_booster(
            direct.m_lo.booster_,
            x_test,
            direct.m_lo.predict(x_test),
            artifact_dir,
            "direct_q05",
        ),
        "quantile_0.95": _export_booster(
            direct.m_hi.booster_,
            x_test,
            direct.m_hi.predict(x_test),
            artifact_dir,
            "direct_q95",
        ),
    }
    residual_point, residual_low, residual_high = (
        hybrid.resid.predict_quantiles(x_test)
    )
    hybrid_heads = {
        "point": _export_booster(
            hybrid.resid.m_pt.booster_,
            x_test,
            residual_point,
            artifact_dir,
            "hybrid_residual_point",
        ),
        "quantile_0.05": _export_booster(
            hybrid.resid.m_lo.booster_,
            x_test,
            hybrid.resid.m_lo.predict(x_test),
            artifact_dir,
            "hybrid_residual_q05",
        ),
        "quantile_0.95": _export_booster(
            hybrid.resid.m_hi.booster_,
            x_test,
            hybrid.resid.m_hi.predict(x_test),
            artifact_dir,
            "hybrid_residual_q95",
        ),
    }
    ridge_point, _, _ = hybrid.base.predict_quantiles(x_test)
    reconstructed = ridge_point + residual_point
    reconstructed_low = ridge_point + residual_low
    reconstructed_high = ridge_point + residual_high

    import coremltools as ct

    return {
        "status": "MEASURED",
        "runtime": runtime_facts(),
        "packages": package_versions(),
        "configuration": {
            "n_features": N_FEATURES,
            "feature_width_source": (
                "Count of columns registered in "
                "ml_research.features.build_feature_matrix"
            ),
            "direct": {
                "class": "LightGBMForecaster",
                "name": "LightGBM_Direct",
                "n_estimators": DIRECT_TREES,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "min_child_samples": 20,
                "quantiles": [0.05, 0.95],
                "random_state": 42,
            },
            "hybrid": {
                "class": "ResidualOverStatisticalModel",
                "name": "LightGBM_Over_RidgeAR",
                "ridge_alpha": 10.0,
                "residual_n_estimators": HYBRID_TREES,
                "ridge_fit_fraction": 0.70,
            },
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "synthetic_only": True,
        },
        "direct": {
            "crossing_holds": bool(
                np.all(low <= point) and np.all(point <= high)
            ),
            "ms_per_row": round(direct_ms, 4),
            "heads": direct_heads,
        },
        "hybrid": {
            "crossing_holds": bool(
                np.all(h_low <= h_point) and np.all(h_point <= h_high)
            ),
            "ms_per_row": round(hybrid_ms, 4),
            "sum_matches_hybrid_point": _stats(h_point, reconstructed),
            "sum_matches_hybrid_q05": _stats(h_low, reconstructed_low),
            "sum_matches_hybrid_q95": _stats(h_high, reconstructed_high),
            "ridge_onnx": _ridge_onnx(
                hybrid, x_test, artifact_dir / "hybrid_ridge.onnx"
            ),
            "residual_heads": hybrid_heads,
        },
        "coreml_sklearn": {
            "supported_families_documented": [
                "LinearRegression",
                "Ridge",
                "GradientBoostingRegressor",
                "DecisionTreeRegressor",
                "RandomForestRegressor",
            ],
            "lightgbm_converter_present": hasattr(ct.converters, "lightgbm"),
            "onnx_converter_present": hasattr(ct.converters, "onnx"),
            "sklearn_max_version": "1.5.1",
            "direct_lgbm": _coreml_sklearn(direct.m_pt, "LightGBM_Direct.m_pt"),
            "hybrid_ridge": _coreml_sklearn(hybrid.base.model, "RidgeAR.model"),
        },
        "iphone_compatibility_claimed": False,
    }
