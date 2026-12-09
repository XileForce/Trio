"""Restore a sealed portfolio and score one supplied archive.

Actual personalized weights and synthetic engineering weights use the
same blend, calibration, and abstention code. The manifest's
``weight_class`` is what tells them apart. Nothing in this module fits
a model.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import torch

from ml_research.foundation.restoration import prediction_parity
from ml_research.phase17.neural_data import (
    apply_channel_stats,
    observation_mask,
    pack_typed,
)
from ml_research.phase17.typed_channels import (
    ModelSpec,
    build_model,
    roles_for,
)
from ml_research.phase18.artifacts import load_checkpoint
from ml_research.phase18.calibration48 import (
    apply_residual_offsets,
    apply_symmetric_interval,
)
from ml_research.phase18.freeze import (
    EPOCH_ID,
    FreezeContractError,
    _read_json,
    verify_phase18_manifest,
)

_SYNTHETIC_PREPROCESS = "synthetic_lag_matrix_v1"
_ACTUAL_PREPROCESS = "phase18_masked_feature_matrix_v1"


def predict_independent(model_dir: Path, features: np.ndarray) -> np.ndarray:
    """One stored booster per horizon. Trees are not fit here."""
    paths = sorted(model_dir.glob("independent_step_*.txt"))
    if not paths:
        raise FreezeContractError(f"No boosters in {model_dir.name}")
    block = np.asarray(features, dtype=np.float32)
    out = np.empty((block.shape[0], len(paths)), dtype=np.float64)
    for step, path in enumerate(paths):
        booster = lgb.Booster(model_str=path.read_text(encoding="utf-8"))
        if int(booster.num_feature()) != block.shape[1]:
            raise FreezeContractError(
                "Booster width does not match the feature matrix."
            )
        out[:, step] = booster.predict(block)
    return out


def blend_equal(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Equal weights. A missing component stays missing."""
    if left.shape != right.shape:
        raise FreezeContractError("Ensemble members differ in shape.")
    out = 0.5 * left + 0.5 * right
    missing = ~np.isfinite(left) | ~np.isfinite(right)
    out[missing] = np.nan
    return out


def apply_frozen_calibration(
    point: np.ndarray, calibration: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Offsets and floor pads already stored. This does not fit them."""
    if calibration.get("holdout_used_for_fit") is True:
        raise FreezeContractError("Refusing a calibrator fit on the holdout.")
    offsets = np.asarray(calibration["offsets"], dtype=np.float64)
    pads = np.asarray(calibration["floor_pads"], dtype=np.float64)
    corrected = apply_residual_offsets(point, offsets)
    low, high = apply_symmetric_interval(corrected, pads)
    return corrected, low, high


def apply_eligibility(
    point: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    eligibility: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Abstain. Missing insulin is not rewritten as zero."""
    if eligibility.get("missing_insulin_is_not_zero") is not True:
        raise FreezeContractError(
            "Eligibility contract dropped the insulin rule."
        )
    if eligibility.get("live_alerts") is True:
        raise FreezeContractError("Live alerts are not part of this portfolio.")
    abstain = ~np.isfinite(point)
    if eligibility.get("abstain_nonfinite_interval", True):
        abstain = abstain | ~np.isfinite(low) | ~np.isfinite(high)
    steps = [int(step) for step in eligibility.get("short_horizon_steps", [])]
    caps = eligibility.get("max_width_mgdl") or {}
    minutes = (30, 60)
    if len(steps) > len(minutes):
        raise FreezeContractError("Width caps do not cover the short steps.")
    width = high - low
    for step, minute in zip(steps, minutes):
        if str(minute) not in caps or step >= point.shape[1]:
            continue
        cap = float(caps[str(minute)])
        abstain[:, step] = abstain[:, step] | (
            np.isfinite(width[:, step]) & (width[:, step] > cap)
        )
    kept_point = np.array(point, dtype=np.float64, copy=True)
    kept_low = np.array(low, dtype=np.float64, copy=True)
    kept_high = np.array(high, dtype=np.float64, copy=True)
    kept_point[abstain] = np.nan
    kept_low[abstain] = np.nan
    kept_high[abstain] = np.nan
    return kept_point, kept_low, kept_high, abstain


def synthetic_lag_features(
    tables: dict[str, Any], origins: np.ndarray, width: int
) -> np.ndarray:
    """Engineering features for the public CI model. Not a health schema."""
    events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    values = np.asarray(tables["cgm"]["glucose_mgdl"], dtype=np.float64)
    lookup = {int(stamp): float(value) for stamp, value in zip(events, values)}
    rows = []
    for origin in np.asarray(origins, dtype=np.int64):
        lags = [
            lookup.get(int(origin) - 300 * lag, np.nan)
            for lag in range(width)
        ]
        rows.append(lags)
    return np.asarray(rows, dtype=np.float64)


def preprocess_lightgbm(
    tables: dict[str, Any],
    origins: np.ndarray,
    schema: list[str],
    preprocessing: str,
) -> np.ndarray:
    if preprocessing == _SYNTHETIC_PREPROCESS:
        return synthetic_lag_features(tables, origins, len(schema))
    if preprocessing != _ACTUAL_PREPROCESS:
        raise FreezeContractError(f"Unknown preprocessor: {preprocessing}")
    from ml_research.config import Phase1Config
    from ml_research.phase18.lightgbm_broad import masked_feature_contracts

    features, names, _rates = masked_feature_contracts(
        tables, origins, Phase1Config()
    )
    if list(names["contextual"]) != list(schema):
        raise FreezeContractError("Frozen feature schema does not match.")
    return np.asarray(features["contextual"], dtype=np.float64)


def predict_lstm(
    checkpoint: Path,
    windows: np.ndarray,
    names: tuple[str, ...] | list[str],
    sidecar: dict[str, Any],
) -> np.ndarray:
    """Frozen forward pass. Channel stats are read, not recomputed."""
    if list(names) != list(sidecar["names"]):
        raise FreezeContractError(
            "LSTM channel names do not match the sidecar."
        )
    spec = ModelSpec.from_dict(sidecar["spec"])
    if int(windows.shape[1]) != int(spec.context_length):
        raise FreezeContractError("LSTM window is not the frozen context.")
    if int(windows.shape[2]) != int(spec.n_channels):
        raise FreezeContractError("LSTM window width does not match.")
    net = build_model(spec)
    load_checkpoint(checkpoint, net)
    roles = roles_for(tuple(names))
    observed = observation_mask(windows, roles)
    scaled = apply_channel_stats(
        windows, observed, roles, list(sidecar["channel_stats"])
    )
    packed = pack_typed(scaled, observed)
    net.eval()
    with torch.no_grad():
        raw = net(torch.from_numpy(np.ascontiguousarray(packed)))
        out = raw.float().cpu().numpy()
    center = float(sidecar["target_center"])
    scale = float(sidecar["target_scale"])
    restored = out.astype(np.float64) * scale + center
    return restored[:, :, 1]


def _windows_for(
    tables: dict[str, Any],
    origins: np.ndarray,
    identity: dict[str, Any],
    names: list[str],
) -> np.ndarray:
    context = int(identity["lstm"]["context_length"])
    if identity["preprocessing"]["lstm"] == "synthetic_window_v1":
        events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
        values = np.asarray(tables["cgm"]["glucose_mgdl"], dtype=np.float64)
        lookup = {
            int(stamp): float(value)
            for stamp, value in zip(events, values)
        }
        windows = np.full(
            (len(origins), context, len(names)), np.nan, np.float32
        )
        for row, origin in enumerate(np.asarray(origins, dtype=np.int64)):
            for lag in range(context):
                stamp = int(origin) - 300 * (context - 1 - lag)
                if stamp in lookup:
                    windows[row, lag, 0] = lookup[stamp]
                    if len(names) > 1:
                        windows[row, lag, 1] = 1.0
        return windows
    from ml_research.phase17.sequence_contract import build_causal_sequences

    batch = build_causal_sequences(
        tables,
        np.asarray(origins, dtype=np.int64),
        contract="contextual",
        context_len=context,
    )
    if list(batch.channel_names) != list(names):
        raise FreezeContractError("Sequence channels do not match the sidecar.")
    return np.asarray(batch.values, dtype=np.float32)


def execute_portfolio(
    epoch_dir: str | Path,
    tables: dict[str, Any],
    origins: np.ndarray,
    *,
    lightgbm_dir: Path | None = None,
    lstm_checkpoint: Path | None = None,
    research_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run preprocessing, frozen models, the equal blend, and calibration."""
    root = Path(epoch_dir)
    checked = verify_phase18_manifest(root, research_root)
    if not checked["passed"]:
        raise FreezeContractError(
            "Epoch failed verification: " + ", ".join(checked["mismatches"])
        )
    manifest = _read_json(root / "freeze_manifest.json")
    identity = _read_json(root / str(manifest["identity"]))
    schema = _read_json(root / str(manifest["feature_schema"]))["names"]
    calibration = _read_json(root / str(manifest["calibration"]))
    eligibility = _read_json(root / str(manifest["eligibility"]))
    features = preprocess_lightgbm(
        tables,
        origins,
        list(schema),
        str(identity["preprocessing"]["lightgbm"]),
    )
    group = identity["executable_lightgbm"]
    relative = identity["lightgbm_groups"][group]["relative_dir"]
    model_dir = lightgbm_dir or (root / relative)
    trees = predict_independent(model_dir, features)
    sidecar = _read_json(root / str(identity["lstm"]["sidecar"]))
    windows = _windows_for(tables, origins, identity, list(sidecar["names"]))
    checkpoint = lstm_checkpoint or (root / str(identity["lstm"]["checkpoint"]))
    neural = predict_lstm(checkpoint, windows, sidecar["names"], sidecar)
    weights = [float(item) for item in identity["ensemble"]["weights"]]
    if weights != [0.5, 0.5]:
        raise FreezeContractError(
            "This runner applies the stored equal weights."
        )
    blended = blend_equal(trees, neural)
    corrected, low, high = apply_frozen_calibration(blended, calibration)
    point, low, high, abstain = apply_eligibility(
        corrected, low, high, eligibility
    )
    recent = None
    extra = identity["lightgbm_groups"].get("independent_recent_60d_s1")
    if extra is not None and lightgbm_dir is None:
        recent = predict_independent(root / extra["relative_dir"], features)
    return {
        "weight_class": identity["weight_class"],
        "features": features,
        "lightgbm": trees,
        "lstm": neural,
        "recent_lightgbm": recent,
        "point": point,
        "low": low,
        "high": high,
        "abstain": abstain,
        "refit": False,
    }


def _synthetic_tables(n_steps: int = 360) -> dict[str, Any]:
    start = 1_700_000_000
    events = [start + step * 300 for step in range(n_steps)]
    glucose = 120.0 + 8.0 * np.sin(np.arange(n_steps) / 6.0)
    return {
        "cgm": {
            "event_utc": events,
            "available_utc": list(events),
            "glucose_mgdl": [float(value) for value in glucose],
            "utc_offset_min": [-480] * n_steps,
            "local_hour": [12.0] * n_steps,
            "day_of_week": [2] * n_steps,
            "is_tz_shift": [False] * n_steps,
        }
    }


def verify_actual_restoration(research_root: str | Path) -> dict[str, Any]:
    """Synthetic rows through the personalized weights. No replacement fit."""
    root = Path(research_root)
    epoch = root / "models_local" / EPOCH_ID
    if not (epoch / "freeze_manifest.json").is_file():
        raise FreezeContractError("phase18_epoch is not published.")
    from ml_research.config import Phase1Config
    from ml_research.ingest import ingest_export, load_processed_tables
    from ml_research.phase16.screen_data import candidate_origins
    from ml_research.synthetic import generate_synthetic_export_xml

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        xml_path = folder / "export.xml"
        manual = folder / "manual_context.csv"
        generate_synthetic_export_xml(
            xml_path, days=3, seed=18, manual_csv_path=manual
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
            raise FreezeContractError("Synthetic archive produced no origin.")
        chosen = origins[-1:]
        from ml_research.phase18.freeze import FULL_RUN, LSTM_RUN

        source_trees = (
            root
            / "models_local"
            / "phase18_wave2"
            / "runs"
            / FULL_RUN
            / "models"
        )
        source_lstm = (
            root
            / "models_local"
            / "phase18_wave2"
            / "runs"
            / LSTM_RUN
            / "model.pt"
        )
        restored = execute_portfolio(
            epoch, tables, chosen, research_root=root
        )
        original = execute_portfolio(
            epoch,
            tables,
            chosen,
            lightgbm_dir=source_trees,
            lstm_checkpoint=source_lstm,
            research_root=root,
        )
    gaps = {
        name: prediction_parity(original[name], restored[name])
        for name in ("features", "lightgbm", "lstm", "point", "low", "high")
    }
    return {
        "weight_class": restored["weight_class"],
        "max_abs_mgdl": max(gaps.values()),
        "gaps": gaps,
        "refit": False,
        "n_origins": 1,
    }


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    result = verify_actual_restoration(root)
    print(f"weight_class={result['weight_class']}")
    print(f"max_abs_mgdl={result['max_abs_mgdl']}")
    print(f"refit={result['refit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
