"""Phase 1.8E–1.8G ensemble evaluation, calibration, and rare events.

Controls share the stride-1 holdout. Weights and interval parameters see
only earlier development rows. Previously inspected periods stay
historical development evidence.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml_research.artifacts import load_frozen_bundle
from ml_research.availability import (
    SCENARIO_C1_NEAR_RT,
    apply_availability_scenario,
)
from ml_research.config import Phase1Config, load_config
from ml_research.evaluation import make_chronological_splits
from ml_research.features import build_feature_matrix
from ml_research.foundation.schedule import (
    build_prespecified_prediction_schedule,
)
from ml_research.manifest import sha256_file
from ml_research.phase16.tier4_data import (
    locate_feature_matrix,
    slice_named_columns,
)
from ml_research.phase17.lightgbm_trajectories import (
    select_bounded_origins,
    trajectory_targets,
)
from ml_research.phase17.provenance_cache import hash_ordered_origins
from ml_research.phase17.typed_channels import ModelSpec, build_model, roles_for
from ml_research.phase18.artifacts import load_checkpoint
from ml_research.phase18.calibration48 import (
    ALPHA,
    apply_quantile_pads,
    apply_residual_offsets,
    apply_symmetric_interval,
    apply_trajectory_interval,
    endpoint_slice,
    fit_quantile_pads,
    fit_residual_offsets,
    fit_symmetric_pads,
    fit_trajectory_pad,
    horizon_interval_table,
    missing_context_floor,
    pads_are_horizon_specific,
    selection_calibration_split,
    simultaneous_coverage,
)
from ml_research.phase18.cohorts import diversity
from ml_research.phase18.ensemble_select import select_portfolio
from ml_research.phase18.frozen_replay import (
    predict_phase17_lstm,
    replay_phase17_lightgbm,
)
from ml_research.phase18.masking import apply_scenario
from ml_research.phase18.materialize import write_chunked_sequences
from ml_research.phase18.paired import (
    ENDPOINT_STEPS,
    block_sensitivity,
    endpoint_summary,
    error_summary,
    matched_rows,
    paired_endpoint_improvement,
    paired_mae_improvement,
)
from ml_research.phase18.rare_holdout import holdout_rare_report
from ml_research.phase18.sequence_builder import IndexedSequenceBuilder
from ml_research.phase18.train_loop import predict_absolute
from ml_research.phase18.wave2 import prepare
from ml_research.privacy import assert_private_output_path
from ml_research.regimes import classify_cutoffs_by_regime

PHASE17_LGBM_LSTM = (0.491768, 0.508232)
WAVE2_LGBM_HOLDOUT = (
    "9e94477ef97aba2d4635d9cbeeddc0f8269a204840f6c5c1a45734ce3e70b006"
)
WAVE2_LGBM_CAL = (
    "6105e1f63accd9e3796c9b8ec97c582183489d5c98b97c4e47bff2c40fe519ea"
)
WAVE2_LSTM_HOLDOUT = (
    "961ecc9508824c7d1a6944097614a49626d824af5b0bd7c5ef90ece8a3da92de"
)
WAVE2_LSTM_CAL = (
    "4c4ec800089e64ed9517221daa65f4f51f1b32dfee71deb76463ba082a2245de"
)
WAVE2_LSTM_QUANTILES = (
    "27cd1b39038214caf1dd5d20ffb7f6055d8ff73814c9dde36a77126aa2074967"
)
LGBM_RUN = (
    "lightgbm_contextual-history-full_then_recent_60d-s6-c0-"
    "seed42-lr0p001-wd0p0001-uniform-nodrop-absolute-adapt"
)
LSTM_RUN = (
    "lstm_contextual-history-full_then_recent_60d-s1-c288-"
    "seed42-lr0p001-wd0p0001-uniform-nodrop-absolute-adapt"
)
N_BOOT = 400


def _log(message: str) -> None:
    print(f"[phase18-wave3] {message}", flush=True)


def _cache(root: Path) -> Path:
    dest = root / "data_local" / "cache" / "phase18_wave3"
    checked = assert_private_output_path(dest)
    checked.mkdir(parents=True, exist_ok=True)
    return checked


def _models(root: Path) -> Path:
    dest = root / "models_local" / "phase18_wave3"
    checked = assert_private_output_path(dest)
    checked.mkdir(parents=True, exist_ok=True)
    return checked


def _read_npy(directory: Path, key: str) -> np.ndarray:
    path = directory / f"{key}.npy"
    manifest = json.loads(
        path.with_suffix(".manifest.json").read_text(encoding="utf-8")
    )
    if manifest.get("content_sha256") != sha256_file(path):
        raise RuntimeError(f"Prediction checksum failed for {key}.")
    return np.load(path)


def _save_array(path: Path, values: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.ascontiguousarray(values, dtype=np.float32)
    np.save(path, array)
    digest = sha256_file(path)
    path.with_suffix(".sha256").write_text(digest + "\n", encoding="utf-8")
    return digest


def _load_array(path: Path, shape: tuple[int, ...]) -> np.ndarray | None:
    stamp = path.with_suffix(".sha256")
    if not path.is_file() or not stamp.is_file():
        return None
    if stamp.read_text(encoding="utf-8").strip() != sha256_file(path):
        raise RuntimeError(f"Cached array checksum failed: {path.name}")
    values = np.load(path)
    if tuple(values.shape) != tuple(shape):
        raise RuntimeError(f"Cached array shape changed: {path.name}")
    return values


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.floating):
        number = float(value)
        return None if not np.isfinite(number) else number
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _feature_matrix(
    root: Path,
    tables: dict[str, Any],
    origins: np.ndarray,
    name: str,
    *,
    dtype: Any = np.float64,
) -> tuple[np.ndarray, list[str]]:
    dest = _cache(root) / f"features_{name}.npy"
    names_path = dest.with_suffix(".names.json")
    digest = hash_ordered_origins(origins)
    stamp = dest.with_suffix(".origin_sha256")
    if dest.is_file() and names_path.is_file() and stamp.is_file():
        if stamp.read_text(encoding="utf-8").strip() == digest:
            _log(f"reusing feature matrix {name}")
            return np.load(dest), json.loads(
                names_path.read_text(encoding="utf-8")
            )
    _log(f"building feature matrix {name} rows={len(origins)}")
    matrix, names, _groups = build_feature_matrix(
        tables, origins, Phase1Config()
    )
    np.save(dest, np.ascontiguousarray(matrix, dtype=dtype))
    names_path.write_text(json.dumps(names), encoding="utf-8")
    stamp.write_text(digest + "\n", encoding="utf-8")
    return matrix, names


def _blend_fixed(
    left: np.ndarray, right: np.ndarray, weights: tuple[float, float]
) -> np.ndarray:
    out = np.full(left.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(left) & np.isfinite(right)
    out[ok] = weights[0] * left[ok] + weights[1] * right[ok]
    return out


def _coverage_block(
    y_true: np.ndarray,
    pred: np.ndarray,
    rows: np.ndarray,
) -> dict[str, Any]:
    chosen = np.asarray(rows, dtype=np.int64)
    return {
        "path": error_summary(y_true[chosen], pred[chosen]),
        "endpoints": endpoint_summary(y_true[chosen], pred[chosen]),
        "n_rows": int(chosen.size),
    }


def _parent_mmap(root: Path) -> np.ndarray:
    coverage = json.loads(
        (
            root
            / "data_local"
            / "cache"
            / "phase18_sequences"
            / "coverage.json"
        ).read_text(encoding="utf-8")
    )
    relative = coverage["parent"]["relative_array"]
    path = root / "data_local" / "cache" / "phase18_sequences" / relative
    return np.load(path, mmap_mode="r")


def _wave2_quantiles(
    root: Path,
    rows: np.ndarray,
    scenario: str,
) -> np.ndarray:
    dest = _cache(root) / f"lstm_{scenario}.npy"
    cached = _load_array(dest, (int(rows.size), 48, 3))
    if cached is not None and scenario != "holdout_quantiles":
        return cached
    if scenario == "holdout_quantiles":
        return _read_npy(
            root / "data_local" / "cache" / "phase18_wave2" / "predictions",
            WAVE2_LSTM_QUANTILES,
        )
    _log(f"scoring wave2 lstm scenario={scenario} rows={len(rows)}")
    run = (
        root / "models_local" / "phase18_wave2" / "runs" / LSTM_RUN / "model.pt"
    )
    sidecar_path = run.with_suffix(".sidecar.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    spec = ModelSpec.from_dict(sidecar["spec"])
    net = build_model(spec)
    load_checkpoint(run, net)
    names = tuple(sidecar["names"])
    roles = roles_for(names)
    info = {
        "target_center": sidecar["target_center"],
        "target_scale": sidecar["target_scale"],
        "amp": sidecar.get("amp", "fp32"),
    }
    emitted = tuple(range(int(spec.horizon)))
    parent = _parent_mmap(root)
    transform = None
    if scenario != "calibration_quantiles":

        def transform(packed: np.ndarray) -> np.ndarray:
            return apply_scenario(packed, names, "missing_all_wearables")
    _median, quantiles = predict_absolute(
        net,
        parent,
        np.asarray(rows, dtype=np.int64),
        names,
        roles,
        sidecar["channel_stats"],
        info,
        emitted,
        int(spec.context_length),
        device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        delta=False,
        batch_size=256,
        transform=transform,
    )
    del net, parent
    _save_array(dest, quantiles)
    return quantiles


def _context_144(
    root: Path, tables: dict[str, Any], origins: np.ndarray
) -> np.ndarray:
    dest = _cache(root) / "context144"
    _log(f"context 144 windows rows={len(origins)}")
    written = write_chunked_sequences(
        tables,
        origins,
        dest,
        contract="contextual",
        context_len=144,
        regime="wave3_holdout_context144",
        chunk_rows=2048,
        builder=IndexedSequenceBuilder(tables),
    )
    path = dest / str(written["relative_array"])
    return np.load(path, mmap_mode="r")


def _incumbent(
    root: Path,
    tables: dict[str, Any],
    origins: np.ndarray,
) -> dict[str, Any]:
    dest = _cache(root) / "incumbent_holdout.npy"
    cached = _load_array(dest, (len(origins), 48))
    if cached is not None:
        meta = json.loads(
            dest.with_suffix(".meta.json").read_text(encoding="utf-8")
        )
        return {"point": cached, **meta}
    _log("scoring frozen short-horizon LightGBM")
    located = locate_feature_matrix(root)
    events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    schedule = build_prespecified_prediction_schedule(
        int(events[0]), int(events[-1])
    )
    order = np.argsort(schedule)
    pos = np.searchsorted(schedule[order], origins)
    valid = pos < schedule.shape[0]
    matched = np.zeros(len(origins), dtype=bool)
    matched[valid] = schedule[order][pos[valid]] == origins[valid]
    freeze_dir = root / "data_local" / "freeze" / "phase15_epoch"
    freeze = json.loads(
        (freeze_dir / "freeze_manifest.json").read_text(encoding="utf-8")
    )
    names = list(freeze["feature_names"])
    cfg = load_config()
    point = np.full((len(origins), 48), np.nan, dtype=np.float64)
    abstain_rate = {}
    source = "phase15_feature_cache"
    if located["status"] == "hit" and float(np.mean(matched)) > 0.995:
        matrix_path = root / "data_local" / "cache" / str(located["path_name"])
        meta = json.loads(
            matrix_path.with_name(f"{matrix_path.stem}.meta.json").read_text(
                encoding="utf-8"
            )
        )
        with np.load(matrix_path) as payload:
            matrix = payload["x_mat"]
        sliced = slice_named_columns(matrix, list(meta["feature_names"]), names)
        source_index = np.full(len(origins), -1, dtype=np.int64)
        source_index[matched] = order[pos[matched]]
        block = sliced[source_index[matched]]
    else:
        source = "rebuilt_c1_near_rt"
        projected = apply_availability_scenario(tables, SCENARIO_C1_NEAR_RT)
        matrix, built_names = _feature_matrix(
            root, projected, origins, "incumbent_c1"
        )
        block = slice_named_columns(matrix, built_names, names)
        matched = np.ones(len(origins), dtype=bool)
    cfg_hash = str(freeze["config_hash"])
    for minute, step in ((30, 5), (60, 11)):
        art = freeze_dir / f"C1_NEAR_RT_{minute}m_LightGBM.bundle.json"
        man = freeze_dir / f"C1_NEAR_RT_{minute}m_LightGBM.manifest_v2.json"
        loaded = load_frozen_bundle(
            art,
            man,
            cfg,
            expected_config_hash=cfg_hash,
            expected_feature_names=names,
        )
        pred, _lo, _hi, abstained, _reasons = loaded.predict(block)
        pred = np.asarray(pred, dtype=np.float64).copy()
        pred[np.asarray(abstained, dtype=bool)] = np.nan
        point[np.flatnonzero(matched), step] = pred
        abstain_rate[f"min_{minute}"] = round(float(np.mean(abstained)), 4)
        del loaded
    digest = _save_array(dest, point)
    meta = {
        "source": source,
        "matched_fraction": round(float(np.mean(matched)), 4),
        "abstain_rate": abstain_rate,
        "finite_steps": [5, 11],
        "sha256": digest,
        "holdout_used_for_fit": False,
    }
    _write_json(dest.with_suffix(".meta.json"), meta)
    return {"point": point, **meta}


def _phase17_lightgbm(
    root: Path, tables: dict[str, Any], hold_origins: np.ndarray
) -> np.ndarray:
    dest = _cache(root) / "phase17_lightgbm_holdout.npy"
    cached = _load_array(dest, (len(hold_origins), 48))
    if cached is not None:
        _log("reusing phase17 lightgbm holdout")
        return cached
    bounded = select_bounded_origins(tables["cgm"]["event_utc"])
    _log("replaying phase17 lightgbm on bounded cache then holdout")
    bound_x, names = _feature_matrix(
        root, tables, bounded, "phase17_bounded_full"
    )
    events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    glucose = np.asarray(tables["cgm"]["glucose_mgdl"], dtype=np.float64)
    splits_y = trajectory_targets(events, glucose, bounded)
    splits = make_chronological_splits(bounded)
    finite = np.any(np.isfinite(splits_y), axis=1)
    train = splits.train_mask & finite
    reference = _sealed_lightgbm(root, bounded)
    hold_x, hold_names = _feature_matrix(
        root, tables, hold_origins, "phase17_holdout_full"
    )
    if hold_names != names:
        raise RuntimeError(
            "Holdout feature names drifted from the bounded fit."
        )
    stacked = np.vstack([bound_x, hold_x])
    targets = np.vstack(
        [
            splits_y,
            np.full((len(hold_origins), 48), np.nan, dtype=np.float64),
        ]
    )
    train_mask = np.zeros(stacked.shape[0], dtype=bool)
    train_mask[: len(bounded)] = train
    aligned = np.full((stacked.shape[0], 48), np.nan, dtype=np.float64)
    aligned[: len(bounded)] = reference
    replay = replay_phase17_lightgbm(
        root / "models_local" / "phase17_wave1" / "contextual",
        stacked,
        names,
        targets,
        train_mask,
        aligned,
    )
    hold = replay["ensemble"][len(bounded) :]
    _save_array(dest, hold)
    _write_json(
        dest.with_suffix(".verification.json"),
        replay["verification"],
    )
    return hold


def _sealed_array(manifest_path: Path) -> Path:
    name = manifest_path.name.replace(".manifest.json", ".npy")
    return manifest_path.with_name(name)


def _sealed_lightgbm(root: Path, origins: np.ndarray) -> np.ndarray:
    cache = root / "data_local" / "cache" / "phase17_wave1"
    wanted = hash_ordered_origins(origins)
    for manifest_path in sorted(cache.glob("*.manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("artifact_role") != "lightgbm_multi_horizon_ensemble":
            continue
        if manifest.get("input_feature_contract") != "contextual":
            continue
        if manifest.get("ordered_origins_sha256") != wanted:
            continue
        array_path = _sealed_array(manifest_path)
        if manifest.get("content_sha256") != sha256_file(array_path):
            raise RuntimeError("Sealed LightGBM ensemble checksum failed.")
        return np.load(array_path)
    raise RuntimeError(
        "Sealed Phase 1.7 LightGBM ensemble cache was not found."
    )


def _phase17_lstm(
    root: Path, tables: dict[str, Any], origins: np.ndarray
) -> np.ndarray:
    dest = _cache(root) / "phase17_lstm_holdout.npy"
    cached = _load_array(dest, (len(origins), 48))
    if cached is not None:
        _log("reusing phase17 lstm holdout")
        return cached
    windows = _context_144(root, tables, origins)
    _log("scoring phase17 contextual lstm")
    model = (
        root
        / "models_local"
        / "phase17_wave2b"
        / "finalists"
        / "lstm"
        / "contextual"
    )
    point = predict_phase17_lstm(
        model / "model.pt", model / "contract.json", windows
    )
    _save_array(dest, point)
    return point


def _score_controls(
    y_hold: np.ndarray,
    origins: np.ndarray,
    controls: dict[str, np.ndarray],
    baseline: str,
) -> dict[str, Any]:
    full_steps = tuple(range(48))
    endpoint_steps = tuple(ENDPOINT_STEPS.values())
    short_steps = (ENDPOINT_STEPS[30], ENDPOINT_STEPS[60])
    trajectory_names = [
        name for name in controls if name != "short_horizon_lightgbm"
    ]
    trajectory = {name: controls[name] for name in trajectory_names}
    matched_path = matched_rows(y_hold, trajectory, full_steps)
    # 120/180/240 are absent from the short-horizon incumbent, so the
    # five-endpoint intersection is taken over the full-path models only.
    matched_full_endpoints = matched_rows(
        y_hold, trajectory, endpoint_steps
    )
    matched_short = matched_rows(y_hold, controls, short_steps)
    scored: dict[str, Any] = {}
    base = controls[baseline]
    prior = controls["phase17_contextual_lightgbm"]
    path_rows = np.flatnonzero(matched_path)
    full_rows = np.flatnonzero(matched_full_endpoints)
    short_rows = np.flatnonzero(matched_short)
    for name, pred in controls.items():
        own = np.flatnonzero(np.any(np.isfinite(pred), axis=1))
        block: dict[str, Any] = {
            "model_specific": _coverage_block(y_hold, pred, own),
        }
        if name in trajectory_names:
            block["matched_trajectory"] = _coverage_block(
                y_hold, pred, path_rows
            )
            block["matched_endpoints_30_to_240"] = _coverage_block(
                y_hold, pred, full_rows
            )
        else:
            block["matched_trajectory"] = {"status": "NARROWER_HORIZON"}
            block["matched_endpoints_30_to_240"] = {
                "status": "NARROWER_HORIZON"
            }
        block["matched_endpoints_30_60"] = _coverage_block(
            y_hold, pred, short_rows
        )
        if name != baseline:
            block["paired_vs_short_horizon_path"] = paired_mae_improvement(
                y_hold, pred, base, origins, n_boot=N_BOOT
            )
            block["paired_vs_short_horizon_endpoints"] = (
                paired_endpoint_improvement(
                    y_hold, pred, base, origins, n_boot=N_BOOT
                )
            )
        if name in trajectory_names and name != "phase17_contextual_lightgbm":
            block["paired_vs_phase17_lightgbm_path"] = paired_mae_improvement(
                y_hold, pred, prior, origins, n_boot=N_BOOT
            )
            block["paired_vs_phase17_lightgbm_endpoints"] = (
                paired_endpoint_improvement(
                    y_hold, pred, prior, origins, n_boot=N_BOOT
                )
            )
        scored[name] = block
    return {
        "baseline": baseline,
        "n_holdout": int(y_hold.shape[0]),
        "n_matched_trajectory": int(path_rows.size),
        "n_matched_endpoints_30_to_240": int(full_rows.size),
        "n_matched_endpoints_30_60": int(short_rows.size),
        "controls": scored,
    }


def _calibrate(
    y_cal: np.ndarray,
    point_cal: np.ndarray,
    y_hold: np.ndarray,
    point_hold: np.ndarray,
    quant_cal: np.ndarray,
    quant_hold: np.ndarray,
    masked_cal: np.ndarray,
    masked_hold: np.ndarray,
    hold_rows_for_table: np.ndarray,
    regime: np.ndarray,
) -> dict[str, Any]:
    _log("fitting 48-step calibration on the later calibration slice")
    selection, calibration = selection_calibration_split(y_cal.shape[0], 48)
    # selection is unused here on purpose: weights were already chosen.
    del selection
    offsets = fit_residual_offsets(y_cal, point_cal, calibration)
    corrected_cal = apply_residual_offsets(point_cal, offsets)
    corrected_hold = apply_residual_offsets(point_hold, offsets)
    pads = fit_symmetric_pads(y_cal, corrected_cal, calibration)
    if not pads_are_horizon_specific(pads):
        raise RuntimeError("60-minute pad was copied across horizons.")
    low, high = apply_symmetric_interval(corrected_hold, pads)
    q_low = quant_cal[:, :, 0]
    q_high = quant_cal[:, :, 2]
    # Recenter the LSTM quantile band on the ensemble point.
    median = quant_cal[:, :, 1]
    band_lo = point_cal + (q_low - median)
    band_hi = point_cal + (q_high - median)
    q_pads = fit_quantile_pads(y_cal, band_lo, band_hi, calibration)
    hold_median = quant_hold[:, :, 1]
    hold_lo = point_hold + (quant_hold[:, :, 0] - hold_median)
    hold_hi = point_hold + (quant_hold[:, :, 2] - hold_median)
    q_lo, q_hi = apply_quantile_pads(hold_lo, hold_hi, q_pads)
    residual = np.abs(y_cal[calibration] - corrected_cal[calibration])
    scale = np.nanmedian(residual, axis=0)
    scale = np.where(np.isfinite(scale), scale, 1.0)
    traj_pad = fit_trajectory_pad(
        y_cal, corrected_cal, calibration, scale
    )
    t_lo, t_hi = apply_trajectory_interval(corrected_hold, scale, traj_pad)
    masked_point = masked_cal[:, :, 1]
    masked_corrected = apply_residual_offsets(masked_point, offsets)
    missing_pads = fit_symmetric_pads(
        y_cal, masked_corrected, calibration
    )
    floor = missing_context_floor(pads, missing_pads)
    floor_lo, floor_hi = apply_symmetric_interval(corrected_hold, floor)
    masked_hold_point = apply_residual_offsets(masked_hold[:, :, 1], offsets)
    missing_hold_lo, missing_hold_hi = apply_symmetric_interval(
        masked_hold_point, floor
    )
    naive_lo, naive_hi = apply_symmetric_interval(masked_hold_point, pads)
    rows = np.arange(y_hold.shape[0])
    table = horizon_interval_table(y_hold, low, high, rows, alpha=ALPHA)
    regimes: dict[str, Any] = {}
    for label in sorted(set(regime.tolist())):
        chosen = np.flatnonzero(regime == label)
        if chosen.size < 30:
            regimes[str(label)] = {
                "status": "INSUFFICIENT_DATA",
                "n": int(chosen.size),
            }
            continue
        piece = horizon_interval_table(y_hold, low, high, chosen, alpha=ALPHA)
        regimes[str(label)] = endpoint_slice(piece)
    uncalibrated_width = _mean_width(
        quant_cal[calibration, 11, 2], quant_cal[calibration, 11, 0]
    )
    hidden_width = _mean_width(
        masked_cal[calibration, 11, 2], masked_cal[calibration, 11, 0]
    )
    return {
        "primary": "per_horizon_residual_plus_split_conformal",
        "alpha": ALPHA,
        "offsets": offsets,
        "symmetric_pads": pads,
        "quantile_pads": q_pads,
        "missing_context_pads": missing_pads,
        "floor_pads": floor,
        "trajectory_scale": scale,
        "trajectory_pad": traj_pad,
        "pads_are_horizon_specific": True,
        "holdout_table": table,
        "holdout_endpoints": endpoint_slice(table),
        "simultaneous_marginal_intervals": simultaneous_coverage(
            y_hold, low, high, rows
        ),
        "simultaneous_trajectory_interval": simultaneous_coverage(
            y_hold, t_lo, t_hi, rows
        ),
        "quantile_endpoints": endpoint_slice(
            horizon_interval_table(y_hold, q_lo, q_hi, rows, alpha=ALPHA)
        ),
        "floor_endpoints": endpoint_slice(
            horizon_interval_table(
                y_hold, floor_lo, floor_hi, rows, alpha=ALPHA
            )
        ),
        "missing_wearable_naive": endpoint_slice(
            horizon_interval_table(
                y_hold, naive_lo, naive_hi, rows, alpha=ALPHA
            )
        ),
        "missing_wearable_floor": endpoint_slice(
            horizon_interval_table(
                y_hold,
                missing_hold_lo,
                missing_hold_hi,
                rows,
                alpha=ALPHA,
            )
        ),
        "uncalibrated_60m_width_full": uncalibrated_width,
        "uncalibrated_60m_width_wearables_hidden": hidden_width,
        "uncalibrated_holdout_60m_width_full": _mean_width(
            quant_hold[:, 11, 2], quant_hold[:, 11, 0]
        ),
        "uncalibrated_holdout_60m_width_wearables_hidden": _mean_width(
            masked_hold[:, 11, 2], masked_hold[:, 11, 0]
        ),
        "regimes": regimes,
        "holdout_rows_reported": int(hold_rows_for_table.size),
        "calibration_fit_rows": int(calibration.size),
        "holdout_used_for_fit": False,
    }


def _mean_width(high: np.ndarray, low: np.ndarray) -> float | None:
    width = np.asarray(high, dtype=np.float64) - np.asarray(
        low, dtype=np.float64
    )
    ok = np.isfinite(width)
    if not np.any(ok):
        return None
    return round(float(np.mean(width[ok])), 4)


def run_wave3(root: Path) -> dict[str, Any]:
    """Score the seven controls and write private artifacts."""
    started = time.perf_counter()
    root = Path(root)
    _log("preparing fixed cohort")
    prep = prepare(root)
    assert prep.cohort is not None
    hold_rows = prep.cohort.holdout_rows
    cal_rows = prep.cohort.calibration_rows
    if hold_rows.size != 77838 or cal_rows.size != 86572:
        raise RuntimeError("Fixed split counts drifted from Wave 2.")
    pred_dir = (
        root / "data_local" / "cache" / "phase18_wave2" / "predictions"
    )
    y_hold = np.asarray(prep.targets[hold_rows], dtype=np.float64)
    y_cal = np.asarray(prep.targets[cal_rows], dtype=np.float64)
    origins = np.asarray(prep.origins[hold_rows], dtype=np.int64)
    cal_origins = np.asarray(prep.origins[cal_rows], dtype=np.int64)
    order = np.argsort(cal_origins, kind="mergesort")
    y_cal = y_cal[order]
    cal_rows = cal_rows[order]
    cal_origins = cal_origins[order]
    lgbm_hold = _read_npy(pred_dir, WAVE2_LGBM_HOLDOUT)
    lgbm_cal = _read_npy(pred_dir, WAVE2_LGBM_CAL)[order]
    lstm_hold = _read_npy(pred_dir, WAVE2_LSTM_HOLDOUT)
    lstm_cal = _read_npy(pred_dir, WAVE2_LSTM_CAL)[order]
    tables = prep.tables
    assert tables is not None
    phase17_lgbm = _phase17_lightgbm(root, tables, origins)
    phase17_lstm = _phase17_lstm(root, tables, origins)
    phase17_fixed = _blend_fixed(
        phase17_lgbm, phase17_lstm, PHASE17_LGBM_LSTM
    )
    incumbent = _incumbent(root, tables, origins)
    _log("selecting wave2 ensemble on the early calibration slice")
    selection, calibration = selection_calibration_split(y_cal.shape[0], 48)
    portfolio = select_portfolio(
        y_cal,
        {
            "wave2_contextual_lightgbm": lgbm_cal,
            "wave2_contextual_lstm": lstm_cal,
        },
        selection,
    )
    fixed_hold = _apply_saved_fixed(portfolio, lgbm_hold, lstm_hold)
    horizon_hold = _apply_saved_horizon(
        portfolio, lgbm_hold, lstm_hold
    )
    selected_name = str(portfolio["selected_weighting"])
    selected_hold = horizon_hold if selected_name == "horizon" else fixed_hold
    selected_cal = (
        portfolio["horizon_prediction"]
        if selected_name == "horizon"
        else portfolio["fixed_prediction"]
    )
    controls = {
        "short_horizon_lightgbm": incumbent["point"],
        "phase17_contextual_lightgbm": phase17_lgbm,
        "phase17_contextual_lstm": phase17_lstm,
        "phase17_fixed_lightgbm_lstm": phase17_fixed,
        "wave2_contextual_lightgbm": lgbm_hold,
        "wave2_contextual_lstm": lstm_hold,
        "wave2_selected_ensemble": selected_hold,
    }
    _log("paired holdout scores")
    evaluation = _score_controls(
        y_hold, origins, controls, "short_horizon_lightgbm"
    )
    evaluation["horizon_specific_experiment"] = _coverage_block(
        y_hold, horizon_hold, np.arange(y_hold.shape[0])
    )
    evaluation["fixed_weight_experiment"] = _coverage_block(
        y_hold, fixed_hold, np.arange(y_hold.shape[0])
    )
    quant_cal = _wave2_quantiles(root, cal_rows, "calibration_quantiles")
    quant_hold = _wave2_quantiles(root, hold_rows, "holdout_quantiles")
    masked_cal = _wave2_quantiles(
        root, cal_rows, "calibration_wearables_hidden"
    )
    masked_hold = _wave2_quantiles(
        root, hold_rows, "holdout_wearables_hidden"
    )
    _log("controller regimes")
    regime = classify_cutoffs_by_regime(origins, tables)
    calibration = _calibrate(
        y_cal,
        np.asarray(selected_cal, dtype=np.float64),
        y_hold,
        np.asarray(selected_hold, dtype=np.float64),
        quant_cal,
        quant_hold,
        masked_cal,
        masked_hold,
        hold_rows,
        regime,
    )
    _log("rare-event counts")
    rare = holdout_rare_report(
        origins,
        y_hold,
        np.asarray(selected_hold, dtype=np.float64),
        np.asarray(tables["cgm"]["event_utc"], dtype=np.int64),
        np.asarray(tables["cgm"]["glucose_mgdl"], dtype=np.float64),
    )
    duration = diversity(prep.origins, hold_rows)
    regime_counts: dict[str, int] = {}
    for label in regime.tolist():
        regime_counts[str(label)] = regime_counts.get(str(label), 0) + 1
    absolute = np.abs(np.asarray(selected_hold) - y_hold)
    finite_steps = np.sum(np.isfinite(absolute), axis=1)
    path_error = np.full(y_hold.shape[0], np.nan, dtype=np.float64)
    keep = finite_steps > 0
    path_error[keep] = np.nansum(absolute[keep], axis=1) / finite_steps[keep]
    sensitivity = block_sensitivity(
        path_error,
        origins,
        n_boot=N_BOOT,
    )
    artifacts = _persist(
        root,
        portfolio,
        calibration,
        selected_name,
        incumbent,
    )
    wall = round(time.perf_counter() - started, 3)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    summary = {
        "phase": "1.8E-1.8G",
        "n_holdout": int(hold_rows.size),
        "n_calibration": int(cal_rows.size),
        "observation": duration,
        "regimes": regime_counts,
        "historical_holdout_is_prospective": False,
        "previously_inspected_is_development": True,
        "holdout_used_for_selection": False,
        "holdout_used_for_calibration": False,
        "live_alerts": False,
        "incumbent": {
            "source": incumbent["source"],
            "matched_fraction": incumbent["matched_fraction"],
            "abstain_rate": incumbent["abstain_rate"],
            "finite_steps": incumbent["finite_steps"],
        },
        "phase17_fixed_weights": {
            "lightgbm": PHASE17_LGBM_LSTM[0],
            "lstm": PHASE17_LGBM_LSTM[1],
            "refit": False,
        },
        "portfolio": {
            "components": portfolio["components"],
            "selected_weighting": selected_name,
            "fixed_scheme": portfolio["fixed_scheme"],
            "fixed_weights": portfolio["fixed_weights"],
            "fixed_selection_mae": portfolio["fixed_selection_mae"],
            "horizon_selection_mae": portfolio["horizon_selection_mae"],
            "holdout_used_for_weights": False,
        },
        "evaluation": _public_eval(evaluation),
        "calibration": _public_calibration(calibration),
        "rare_events": rare,
        "block_sensitivity_selected_path_mae": sensitivity,
        "artifacts": artifacts,
        "wall_seconds": wall,
        "gpu_name": gpu,
        "bootstrap_replicates": N_BOOT,
    }
    _write_json(_cache(root) / "summary.json", summary)
    _log(f"done wall_seconds={wall}")
    return summary


def _apply_saved_fixed(
    portfolio: dict[str, Any], lightgbm: np.ndarray, lstm: np.ndarray
) -> np.ndarray:
    from ml_research.phase18.ensemble_select import apply_fixed_scheme

    schemes = {
        portfolio["fixed_scheme"]: {
            "weights": portfolio["fixed_weights"],
            "keys": portfolio["components"],
        }
    }
    return apply_fixed_scheme(
        schemes,
        portfolio["fixed_scheme"],
        {
            "wave2_contextual_lightgbm": lightgbm,
            "wave2_contextual_lstm": lstm,
        },
    )


def _apply_saved_horizon(
    portfolio: dict[str, Any], lightgbm: np.ndarray, lstm: np.ndarray
) -> np.ndarray:
    from ml_research.phase17.ensembles import apply_horizon_weights

    return apply_horizon_weights(
        portfolio["horizon_state"],
        {
            "wave2_contextual_lightgbm": lightgbm,
            "wave2_contextual_lstm": lstm,
        },
        portfolio["horizon_scheme"],
    )


def _persist(
    root: Path,
    portfolio: dict[str, Any],
    calibration: dict[str, Any],
    selected_name: str,
    incumbent: dict[str, Any],
) -> dict[str, Any]:
    dest = _models(root)
    lgbm_dir = (
        root / "models_local" / "phase18_wave2" / "runs" / LGBM_RUN
    )
    lstm_pt = (
        root / "models_local" / "phase18_wave2" / "runs" / LSTM_RUN / "model.pt"
    )
    contract = {
        "eligible_grid": "stride1_chronological_holdout",
        "n_expected_holdout": 77838,
        "finite_outcome_required": True,
        "short_horizon_steps": [5, 11],
        "full_trajectory_steps": 48,
        "abstain_nonfinite_point": True,
        "abstain_nonfinite_interval": True,
        "max_width_mgdl": {"30": 160.0, "60": 220.0},
        "live_alerts": False,
        "live_model_switching": False,
        "historical_holdout_is_prospective": False,
        "missing_insulin_is_not_zero": True,
    }
    payload = {
        "selected_weighting": selected_name,
        "components": [
            {
                "role": "wave2_contextual_lightgbm",
                "run_id": LGBM_RUN,
                "run_dir": str(lgbm_dir),
                "holdout_prediction": WAVE2_LGBM_HOLDOUT,
                "calibration_prediction": WAVE2_LGBM_CAL,
            },
            {
                "role": "wave2_contextual_lstm",
                "run_id": LSTM_RUN,
                "checkpoint": str(lstm_pt),
                "weight_sha256": sha256_file(lstm_pt),
                "holdout_prediction": WAVE2_LSTM_HOLDOUT,
                "calibration_prediction": WAVE2_LSTM_CAL,
                "normalization": "model.sidecar.json channel_stats",
            },
        ],
        "fixed_scheme": portfolio["fixed_scheme"],
        "fixed_weights": portfolio["fixed_weights"],
        "horizon_scheme": portfolio["horizon_scheme"],
        "holdout_used_for_weights": False,
        "phase17_frozen_weights": {
            "lightgbm": PHASE17_LGBM_LSTM[0],
            "lstm": PHASE17_LGBM_LSTM[1],
            "refit": False,
        },
        "eligibility": contract,
        "incumbent_source": incumbent["source"],
        "prohibited_for_treatment": True,
    }
    _write_json(dest / "portfolio.json", payload)
    kept = {
        key: calibration[key]
        for key in (
            "primary",
            "alpha",
            "offsets",
            "symmetric_pads",
            "quantile_pads",
            "missing_context_pads",
            "floor_pads",
            "trajectory_scale",
            "trajectory_pad",
            "pads_are_horizon_specific",
            "holdout_used_for_fit",
        )
    }
    _write_json(dest / "calibration48.json", kept)
    _write_json(dest / "eligibility.json", contract)
    state_path = dest / "horizon_banks.json"
    banks = portfolio["horizon_state"]["banks"]
    compact = {
        step: {
            "scheme": portfolio["horizon_scheme"],
            "weights": banks[step][portfolio["horizon_scheme"]]["weights"],
        }
        for step in banks
    }
    _write_json(
        state_path,
        {
            "components": portfolio["components"],
            "steps": compact,
            "holdout_used_for_weights": False,
        },
    )
    return {
        "portfolio": str(dest / "portfolio.json"),
        "calibration": str(dest / "calibration48.json"),
        "eligibility": str(dest / "eligibility.json"),
        "horizon_banks": str(state_path),
        "summary": str(_cache(root) / "summary.json"),
    }


def _public_eval(evaluation: dict[str, Any]) -> dict[str, Any]:
    """Drop paired bootstrap draws. Keep the reported intervals."""
    return evaluation


def _public_calibration(calibration: dict[str, Any]) -> dict[str, Any]:
    hidden = {
        "offsets",
        "symmetric_pads",
        "quantile_pads",
        "missing_context_pads",
        "floor_pads",
        "trajectory_scale",
    }
    return {
        key: value
        for key, value in calibration.items()
        if key not in hidden
    }
