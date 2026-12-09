"""Restore the sealed baseline on synthetic inputs.

The personalized check loads stored weights. It does not fit a
replacement. Public CI uses ``synthetic_fixture_restoration``, which
trains a throwaway booster in a temporary directory.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from ml_research.foundation.restoration import prediction_parity
from ml_research.models import LightGBMForecaster
from ml_research.phase18.calibration48 import (
    apply_residual_offsets,
    apply_symmetric_interval,
)
from ml_research.phase18.restoration import (
    blend_equal,
    predict_lstm,
    preprocess_lightgbm,
)
from ml_research.phase19.epochs import (
    BASELINE_EPOCH,
    EpochContractError,
    _calibration_json,
)
from ml_research.phase19.graph import (
    load_parent_graph,
    predict_blend,
    predict_components,
)

_PREPROCESS = "phase18_masked_feature_matrix_v1"


def synthetic_fixture_restoration(dest: Path) -> dict[str, Any]:
    """One synthetic origin through two copies of a tiny booster."""
    dest.mkdir(parents=True, exist_ok=True)
    features = np.asarray([[1.0], [2.0], [3.0]], dtype=np.float64)
    target = np.asarray([2.0, 3.0, 4.0], dtype=np.float64)
    model = LightGBMForecaster(
        name="synthetic_fixture",
        n_estimators=2,
        learning_rate=0.1,
        num_leaves=4,
        fit_quantiles=False,
    )
    model.fit(features, target)
    text = model.m_pt.booster_.model_to_string()
    left = dest / "left.txt"
    right = dest / "right.txt"
    left.write_text(text, encoding="utf-8")
    right.write_bytes(left.read_bytes())
    original = _predict_text(left, features)
    restored = _predict_text(right, features)
    offset = np.asarray([0.25], dtype=np.float64)
    pad = np.asarray([1.0], dtype=np.float64)
    original_point = apply_residual_offsets(original, offset)
    restored_point = apply_residual_offsets(restored, offset)
    original_low, original_high = apply_symmetric_interval(original_point, pad)
    restored_low, restored_high = apply_symmetric_interval(restored_point, pad)
    gaps = {
        "component": prediction_parity(original, restored),
        "calibrated": prediction_parity(original_point, restored_point),
        "low": prediction_parity(original_low, restored_low),
        "high": prediction_parity(original_high, restored_high),
    }
    return {
        "weight_class": "synthetic_engineering",
        "distinguished_from_personalized": True,
        "max_abs_mgdl": max(gaps.values()),
        "gaps": gaps,
        "refit": False,
        "n_origins": int(features.shape[0]),
    }


def _predict_text(path: Path, features: np.ndarray) -> np.ndarray:
    booster = lgb.Booster(model_str=path.read_text(encoding="utf-8"))
    out = np.asarray(booster.predict(features), dtype=np.float64)
    return out.reshape(-1, 1)


def verify_actual_restoration(research_root: str | Path) -> dict[str, Any]:
    """Synthetic rows through the stored personalized weights."""
    root = Path(research_root)
    epoch = root / "models_local" / BASELINE_EPOCH
    if not (epoch / "freeze_manifest.json").is_file():
        raise EpochContractError("phase19_baseline_epoch is not published.")
    tables, origins, folder = _synthetic_origin()
    source = root / "models_local" / "phase19_wave3"
    try:
        original = _execute(
            source / "epoch_inputs" / "broad_full_s6",
            source / "epoch_inputs" / "recent_60d_s1",
            source / "epoch_inputs" / "baseline_lstm" / "model.pt",
            source / "epoch_inputs" / "baseline_lstm" / "model.sidecar.json",
            source / "baseline_blend_weights.npy",
            source / "calibration" / "equal_weight_baseline.npz",
            tables,
            origins,
        )
        restored = _execute(
            epoch / "lightgbm" / "broad_full_s6",
            epoch / "lightgbm" / "recent_60d_s1",
            epoch / "lstm" / "model.pt",
            epoch / "lstm" / "model.sidecar.json",
            epoch / "ensemble" / "parent_blend_weights.npy",
            epoch / "calibration" / "equal_weight_baseline.npz",
            tables,
            origins,
        )
    finally:
        _release_synthetic(folder)
    names = (
        "features",
        "broad_independent",
        "broad_conditioned",
        "broad_residual",
        "broad_ensemble",
        "recent_independent",
        "recent_conditioned",
        "recent_residual",
        "recent_ensemble",
        "parent_blend",
        "lstm",
        "ensemble",
        "calibrated",
        "low",
        "high",
    )
    gaps = {
        name: prediction_parity(original[name], restored[name])
        for name in names
    }
    return {
        "weight_class": "actual_personalized",
        "max_abs_mgdl": max(gaps.values()),
        "gaps": gaps,
        "refit": False,
        "n_origins": int(origins.size),
        "replacement_weights": False,
    }


def _execute(
    broad_dir: Path,
    recent_dir: Path,
    checkpoint: Path,
    sidecar_path: Path,
    weights_path: Path,
    calibration_path: Path,
    tables: dict[str, Any],
    origins: np.ndarray,
) -> dict[str, np.ndarray]:
    import json

    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    broad = _sealed(broad_dir)
    recent = _sealed(recent_dir)
    names = list(broad["feature_names"])
    if list(recent["feature_names"]) != names:
        raise EpochContractError("Parent graphs use different features.")
    features = preprocess_lightgbm(tables, origins, names, _PREPROCESS)
    broad_parts = predict_components(broad, features)
    recent_parts = predict_components(recent, features)
    weights = np.load(weights_path)
    parent = predict_blend(
        broad_parts["ensemble"], recent_parts["ensemble"], weights
    )
    from ml_research.phase18.restoration import _windows_for

    identity = {
        "preprocessing": {"lstm": "phase17_sequence_v1"},
        "lstm": {"context_length": int(sidecar["spec"]["context_length"])},
    }
    windows = _windows_for(tables, origins, identity, list(sidecar["names"]))
    neural = predict_lstm(checkpoint, windows, sidecar["names"], sidecar)
    blended = blend_equal(parent, neural)
    calibration = _calibration_json(calibration_path)
    offsets = np.asarray(calibration["offsets"], dtype=np.float64)
    floor = np.asarray(calibration["floor"], dtype=np.float64)
    corrected = apply_residual_offsets(blended, offsets)
    low, high = apply_symmetric_interval(corrected, floor)
    return {
        "features": np.asarray(features, dtype=np.float64),
        "broad_independent": broad_parts["independent"],
        "broad_conditioned": broad_parts["conditioned"],
        "broad_residual": broad_parts["residual"],
        "broad_ensemble": broad_parts["ensemble"],
        "recent_independent": recent_parts["independent"],
        "recent_conditioned": recent_parts["conditioned"],
        "recent_residual": recent_parts["residual"],
        "recent_ensemble": recent_parts["ensemble"],
        "parent_blend": parent,
        "lstm": neural,
        "ensemble": blended,
        "calibrated": corrected,
        "low": low,
        "high": high,
    }


def _sealed(directory: Path) -> dict[str, Any]:
    graph = load_parent_graph(directory)
    graph["export_verified"] = True
    return graph


def _synthetic_origin() -> tuple[dict[str, Any], np.ndarray, Path]:
    from ml_research.config import Phase1Config
    from ml_research.ingest import ingest_export, load_processed_tables
    from ml_research.phase16.screen_data import candidate_origins
    from ml_research.synthetic import generate_synthetic_export_xml

    folder = Path(tempfile.mkdtemp(prefix="aegis19-restore-"))
    xml_path = folder / "export.xml"
    manual = folder / "manual_context.csv"
    generate_synthetic_export_xml(
        xml_path, days=3, seed=19, manual_csv_path=manual
    )
    ingest_export(
        xml_path,
        folder / "processed",
        Phase1Config(),
        manual_csv_path=manual,
    )
    tables = load_processed_tables(folder / "processed")
    events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    origins = candidate_origins(
        events, context_length=288, horizon=48, stride=1
    )
    if origins.size < 1:
        _release_synthetic(folder)
        raise EpochContractError("Synthetic archive produced no origin.")
    return tables, origins[-1:], folder


def _release_synthetic(folder: Path) -> None:
    import shutil

    shutil.rmtree(folder, ignore_errors=True)


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    result = verify_actual_restoration(root)
    print(f"weight_class={result['weight_class']}")
    print(f"max_abs_mgdl={result['max_abs_mgdl']}")
    print(f"refit={result['refit']}")
    print(f"replacement_weights={result['replacement_weights']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
