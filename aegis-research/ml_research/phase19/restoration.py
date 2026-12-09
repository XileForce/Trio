"""Restore the sealed baseline on synthetic inputs.

The personalized check loads stored weights. It does not fit a
replacement and it does not write the epoch. Contexts cover morning,
afternoon, overnight, a sensor gap, a timezone shift, an insulin gap,
absent streams, and a short glucose context. Public CI uses
``synthetic_fixture_restoration``, which trains a throwaway booster
in a temporary directory.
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


_SCORE_FIELDS = (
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


def verify_actual_restoration(research_root: str | Path) -> dict[str, Any]:
    """Synthetic contexts through the stored personalized weights.

    Each case is scored twice, once from the Wave 3 inputs and once
    from the sealed epoch. Nothing is fit and the epoch is not written.
    """
    root = Path(research_root)
    epoch = root / "models_local" / BASELINE_EPOCH
    if not (epoch / "freeze_manifest.json").is_file():
        raise EpochContractError("phase19_baseline_epoch is not published.")
    tables, origins, folder = _ingest_varied_archive()
    source = root / "models_local" / "phase19_wave3"
    try:
        cases = _restoration_cases(tables, origins)
        original = _load_side(
            source / "epoch_inputs" / "broad_full_s6",
            source / "epoch_inputs" / "recent_60d_s1",
            source / "epoch_inputs" / "baseline_lstm" / "model.pt",
            source / "epoch_inputs" / "baseline_lstm" / "model.sidecar.json",
            source / "baseline_blend_weights.npy",
            source / "calibration" / "equal_weight_baseline.npz",
        )
        restored = _load_side(
            epoch / "lightgbm" / "broad_full_s6",
            epoch / "lightgbm" / "recent_60d_s1",
            epoch / "lstm" / "model.pt",
            epoch / "lstm" / "model.sidecar.json",
            epoch / "ensemble" / "parent_blend_weights.npy",
            epoch / "calibration" / "equal_weight_baseline.npz",
        )
        scenarios: list[dict[str, Any]] = []
        gaps = {name: 0.0 for name in _SCORE_FIELDS}
        for name, case_tables, case_origins in cases:
            left = _score(original, case_tables, case_origins)
            right = _score(restored, case_tables, case_origins)
            case_gaps = {
                field: prediction_parity(left[field], right[field])
                for field in _SCORE_FIELDS
            }
            for field, gap in case_gaps.items():
                gaps[field] = max(gaps[field], gap)
            scenarios.append(
                {
                    "name": name,
                    "n_origins": int(case_origins.size),
                    "max_abs_mgdl": max(case_gaps.values()),
                    "refit": False,
                }
            )
    finally:
        _release_synthetic(folder)
    return {
        "weight_class": "actual_personalized",
        "max_abs_mgdl": max(gaps.values()) if gaps else 0.0,
        "gaps": gaps,
        "refit": False,
        "n_origins": sum(int(row["n_origins"]) for row in scenarios),
        "replacement_weights": False,
        "scenarios": scenarios,
    }


def _load_side(
    broad_dir: Path,
    recent_dir: Path,
    checkpoint: Path,
    sidecar_path: Path,
    weights_path: Path,
    calibration_path: Path,
) -> dict[str, Any]:
    import json

    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    broad = _sealed(broad_dir)
    recent = _sealed(recent_dir)
    names = list(broad["feature_names"])
    if list(recent["feature_names"]) != names:
        raise EpochContractError("Parent graphs use different features.")
    calibration = _calibration_json(calibration_path)
    return {
        "broad": broad,
        "recent": recent,
        "names": names,
        "weights": np.load(weights_path),
        "checkpoint": checkpoint,
        "sidecar": sidecar,
        "offsets": np.asarray(calibration["offsets"], dtype=np.float64),
        "floor": np.asarray(calibration["floor"], dtype=np.float64),
    }


def _score(
    side: dict[str, Any],
    tables: dict[str, Any],
    origins: np.ndarray,
) -> dict[str, np.ndarray]:
    from ml_research.phase18.restoration import _windows_for

    features = preprocess_lightgbm(
        tables, origins, side["names"], _PREPROCESS
    )
    broad_parts = predict_components(side["broad"], features)
    recent_parts = predict_components(side["recent"], features)
    parent = predict_blend(
        broad_parts["ensemble"],
        recent_parts["ensemble"],
        side["weights"],
    )
    sidecar = side["sidecar"]
    identity = {
        "preprocessing": {"lstm": "phase17_sequence_v1"},
        "lstm": {"context_length": int(sidecar["spec"]["context_length"])},
    }
    windows = _windows_for(
        tables, origins, identity, list(sidecar["names"])
    )
    neural = predict_lstm(
        side["checkpoint"], windows, sidecar["names"], sidecar
    )
    blended = blend_equal(parent, neural)
    corrected = apply_residual_offsets(blended, side["offsets"])
    low, high = apply_symmetric_interval(corrected, side["floor"])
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


def _ingest_varied_archive() -> tuple[dict[str, Any], np.ndarray, Path]:
    from ml_research.config import Phase1Config
    from ml_research.ingest import ingest_export, load_processed_tables
    from ml_research.phase16.screen_data import candidate_origins
    from ml_research.synthetic import generate_synthetic_export_xml

    folder = Path(tempfile.mkdtemp(prefix="aegis19-restore-"))
    xml_path = folder / "export.xml"
    manual = folder / "manual_context.csv"
    generate_synthetic_export_xml(
        xml_path, days=12, seed=19, manual_csv_path=manual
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
    if origins.size < 8:
        _release_synthetic(folder)
        raise EpochContractError("Synthetic archive produced too few origins.")
    return tables, origins, folder


def _restoration_cases(
    tables: dict[str, Any], origins: np.ndarray
) -> list[tuple[str, dict[str, Any], np.ndarray]]:
    events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    hours = tables["cgm"]["local_hour"]
    gap_times = events[np.asarray(tables["cgm"]["is_sensor_gap"], dtype=bool)]
    shift_times = events[np.asarray(tables["cgm"]["is_tz_shift"], dtype=bool)]
    if gap_times.size == 0 or shift_times.size == 0:
        raise EpochContractError("Synthetic export omitted a gap or a shift.")
    insulin = np.asarray(tables["insulin"]["start_utc"], dtype=np.int64)
    morning = _select(
        tables,
        origins,
        lambda row, _origin: 7.0 <= float(hours[row]) < 10.0,
        "morning",
    )
    afternoon = _select(
        tables,
        origins,
        lambda row, _origin: 13.0 <= float(hours[row]) < 17.0,
        "afternoon",
    )
    overnight = _select(
        tables,
        origins,
        lambda row, _origin: 0.0 <= float(hours[row]) < 5.0,
        "overnight",
    )
    sensor = _select(
        tables,
        origins,
        lambda _row, origin: _within(origin, gap_times, 6 * 3600),
        "sensor_gap",
    )
    shifted = _select(
        tables,
        origins,
        lambda _row, origin: _within(origin, shift_times, 6 * 3600),
        "timezone_shift",
    )
    hole = _select(
        tables,
        origins,
        lambda _row, origin: _insulin_hole(insulin, origin),
        "insulin_gap",
    )
    anchor = int(afternoon[0])
    return [
        ("morning", tables, morning),
        ("afternoon", tables, afternoon),
        ("overnight", tables, overnight),
        ("sensor_gap", tables, sensor),
        ("timezone_shift", tables, shifted),
        ("insulin_gap", tables, hole),
        ("workouts_absent", _blank_stream(tables, "workouts"), afternoon),
        ("wearables_absent", _blank_stream(tables, "wearables"), afternoon),
        ("meals_absent", _blank_stream(tables, "meals"), afternoon),
        ("insulin_absent", _blank_stream(tables, "insulin"), afternoon),
        (
            "manual_context_absent",
            _blank_stream(tables, "manual_context"),
            afternoon,
        ),
        ("short_cgm_context", _thin_cgm(tables, anchor), afternoon),
    ]


def _select(
    tables: dict[str, Any],
    origins: np.ndarray,
    predicate: Any,
    label: str,
) -> np.ndarray:
    mapping = {
        int(stamp): index
        for index, stamp in enumerate(tables["cgm"]["event_utc"])
    }
    for origin in origins:
        row = mapping.get(int(origin))
        if row is None:
            continue
        if predicate(row, int(origin)):
            return np.asarray([int(origin)], dtype=np.int64)
    raise EpochContractError(f"No synthetic origin for {label}.")


def _within(origin: int, stamps: np.ndarray, limit: int) -> bool:
    delta = int(origin) - stamps
    return bool(np.any((delta >= 0) & (delta <= limit)))


def _insulin_hole(insulin: np.ndarray, origin: int) -> bool:
    if insulin.size == 0:
        return False
    recent = (insulin <= origin) & (insulin >= origin - 2 * 3600)
    if int(np.count_nonzero(recent)):
        return False
    return bool(np.any(insulin < origin - 2 * 3600))


def _clone_tables(tables: dict[str, Any]) -> dict[str, Any]:
    return {
        name: {column: list(values) for column, values in columns.items()}
        for name, columns in tables.items()
    }


def _blank_stream(tables: dict[str, Any], stream: str) -> dict[str, Any]:
    cloned = _clone_tables(tables)
    if stream not in cloned:
        raise EpochContractError(f"Synthetic tables lack {stream}.")
    cloned[stream] = {column: [] for column in cloned[stream]}
    return cloned


def _thin_cgm(tables: dict[str, Any], origin: int) -> dict[str, Any]:
    """Keep one hour of glucose ending at the origin. Older rows drop out."""
    cloned = _clone_tables(tables)
    start = int(origin) - 3600
    stop = int(origin)
    for key in ("cgm", "cgm_raw", "cgm_canonical"):
        table = cloned.get(key)
        if not table or "event_utc" not in table:
            continue
        keep = [
            index
            for index, stamp in enumerate(table["event_utc"])
            if start <= int(stamp) <= stop
        ]
        if not keep:
            raise EpochContractError("Thinned context kept no glucose rows.")
        cloned[key] = {
            column: [values[index] for index in keep]
            for column, values in table.items()
        }
    return cloned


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
    print(f"n_origins={result['n_origins']}")
    for row in result["scenarios"]:
        print(
            f"scenario={row['name']} n={row['n_origins']} "
            f"max_abs_mgdl={row['max_abs_mgdl']} refit={row['refit']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
