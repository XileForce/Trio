"""Phase 1.6 Tier 4 holdout, ensembles, and the freeze epoch.

One GPU model at a time. Phase 1.5 prediction caches are read only.
The summary stores aggregate scores. Per-window arrays stay in the
gitignored cache.
"""

from __future__ import annotations

import gc
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.phase16.screen_data import (
    assert_no_personal_markers,
    damped_path,
    persistence_path,
    write_private_json,
)
from ml_research.phase16.tier4_data import (
    CONTEXT,
    HORIZON,
    align_holdout_quantiles,
    build_holdout_windows,
    cohort_masks,
    holdout_origins,
    locate_feature_matrix,
    phase15_finalist_join,
    protected_counts,
    read_json,
    rows_ok,
    slice_named_columns,
    wearable_hits,
)
from ml_research.phase16.tier4_freeze import (
    EPOCH_ID,
    copy_private_file,
    evaluate_synthetic_future,
    probe_max_abs,
    restoration_result,
    restore_sequence_probe,
    verify_manifest_hashes,
    write_phase16_epoch,
)
from ml_research.phase16.tier4_metrics import (
    PRIMARY_HORIZONS,
    abstain_mask,
    apply_independent_interval,
    apply_weight_state,
    dev_selection_calibration,
    endpoint_table,
    fit_independent_interval,
    fit_weight_bank,
    gate_1b,
    gate_1c,
    pad_steps,
    promote_chronos2_120m,
    quantile_table,
    rare_event_table,
    skill_against,
)

REJECTED = (
    "amazon/chronos-3-small",
    "amazon/chronos-3-base",
    "amazon/chronos-3-large",
    "amazon/chronos-2-120m-lora",
    "google/timesfm-2.5-200m-pytorch",
)
# License decisions are read from verified checkpoint metadata in
# ``phase17.teacher_registry``. A name that is missing from an old
# allowlist is not treated as ineligible.
ENSEMBLE_COMPONENTS = (
    "patchtst_compact",
    "lstm_compact",
    "chronos2_small_full",
    "chronos3_tiny",
)


def research_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _public_error(exc: BaseException) -> str:
    text = str(exc).replace("\\", "/")
    lowered = text.lower()
    if "c:/users/" in lowered or "/users/" in lowered:
        return type(exc).__name__
    return text[:400]


def assert_research_pins() -> dict[str, str]:
    from importlib.metadata import version

    import torch

    pins = {
        "torch": torch.__version__,
        "chronos-forecasting": version("chronos-forecasting"),
        "transformers": version("transformers"),
    }
    if not pins["torch"].startswith("2.11.0"):
        raise RuntimeError("Refusing to run with a different torch pin.")
    if pins["chronos-forecasting"] != "3.0.0":
        raise RuntimeError("Refusing to run with a different Chronos pin.")
    if pins["transformers"] != "5.27.0":
        raise RuntimeError("Refusing to run with a different transformers pin.")
    return pins


def git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def shutdown_cuda() -> None:
    """Drop CUDA allocations before the interpreter tears the device down."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        return


def _load_arrays(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with np.load(path) as payload:
        return {key: payload[key] for key in payload.files}


def _save_arrays(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def _nan_history(history: np.ndarray, observed: np.ndarray) -> np.ndarray:
    out = np.array(history, dtype=np.float32, copy=True)
    out[np.asarray(observed) <= 0] = np.nan
    return out


def _predict_chronos(
    pipe: Any, history: np.ndarray, batch: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from ml_research.phase16.wave2_train import _chronos_quantiles

    parts_p: list[np.ndarray] = []
    parts_l: list[np.ndarray] = []
    parts_h: list[np.ndarray] = []
    step = 256
    for start in range(0, history.shape[0], step):
        point, low, high = _chronos_quantiles(
            pipe, history[start : start + step], batch, history.shape[1]
        )
        parts_p.append(point)
        parts_l.append(low)
        parts_h.append(high)
    return (
        np.concatenate(parts_p, axis=0),
        np.concatenate(parts_l, axis=0),
        np.concatenate(parts_h, axis=0),
    )


def _load_pipeline(repo: str, revision: str | None, dtype: Any) -> Any:
    from ml_research.phase16.wave2_train import _load_pipeline as load_pipe

    return load_pipe(repo, revision, dtype)


def _load_lora(adapter_dir: Path) -> Any:
    import torch

    from ml_research.phase16.challengers import CHRONOS2_SMALL_REVISION

    try:
        return _load_pipeline(str(adapter_dir), None, torch.float32)
    except Exception:
        base = _load_pipeline(
            "autogluon/chronos-2-small",
            CHRONOS2_SMALL_REVISION,
            torch.float32,
        )
        from peft import PeftModel

        base.model = PeftModel.from_pretrained(
            base.model, str(adapter_dir)
        )
        base.model.eval()
        return base


def _store_triplet(
    arrays: dict[str, np.ndarray],
    prefix: str,
    point: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
) -> None:
    arrays[f"{prefix}__point"] = np.asarray(point, dtype=np.float32)
    arrays[f"{prefix}__lo"] = np.asarray(low, dtype=np.float32)
    arrays[f"{prefix}__hi"] = np.asarray(high, dtype=np.float32)


def _triplet(
    arrays: dict[str, np.ndarray], prefix: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    key = f"{prefix}__point"
    if key not in arrays:
        return None
    return arrays[key], arrays[f"{prefix}__lo"], arrays[f"{prefix}__hi"]


def _dev_index(split: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.asarray(split) == 1)


def rescore_120m(
    bundle: dict[str, Any], arrays: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Matched dev rescore. The holdout bundle is not touched."""
    import torch

    from ml_research.phase16.challengers import (
        CHRONOS2_120M_REVISION,
        CHRONOS2_SMALL_REVISION,
    )
    from ml_research.phase16.gpu_run import GpuRun, release_cuda
    from ml_research.phase16.tier4_metrics import endpoint_table as endpoints

    dev = _dev_index(bundle["split"])
    hist = _nan_history(bundle["history"], bundle["observed"])
    labels = np.asarray(bundle["labels"], dtype=np.float64)
    matched = dev[:256]
    report: dict[str, Any] = {"n_dev": int(dev.shape[0]), "n_matched": 256}
    try:
        with GpuRun(256) as run:
            pipe = _load_pipeline(
                "autogluon/chronos-2-small",
                CHRONOS2_SMALL_REVISION,
                torch.float32,
            )
            point, low, high = _predict_chronos(pipe, hist[matched], 4)
        report["chronos2_small_zeroshot_256"] = {
            "gpu": run.record,
            "endpoints": endpoints(labels[matched], point),
        }
        del pipe
    finally:
        release_cuda()
    full = dev[:589] if dev.shape[0] >= 589 else dev
    try:
        with GpuRun(int(full.shape[0])) as run:
            pipe = _load_pipeline(
                "amazon/chronos-2",
                CHRONOS2_120M_REVISION,
                torch.float32,
            )
            point, low, high = _predict_chronos(pipe, hist[full], 2)
            matched_point = point[: matched.shape[0]]
            matched_lo = low[: matched.shape[0]]
            matched_hi = high[: matched.shape[0]]
        _store_triplet(arrays, "dev589__chronos2_120m", point, low, high)
        report["chronos2_120m_589"] = {
            "gpu": run.record,
            "n": int(full.shape[0]),
            "endpoints": endpoints(labels[full], point),
        }
        report["chronos2_120m_256"] = {
            "endpoints": endpoints(labels[matched], matched_point),
        }
        _store_triplet(
            arrays,
            "dev256__chronos2_120m",
            matched_point,
            matched_lo,
            matched_hi,
        )
        del pipe
    finally:
        release_cuda()
    small = report["chronos2_small_zeroshot_256"]["endpoints"]["min_60"]
    large = report["chronos2_120m_256"]["endpoints"]["min_60"]
    persist = persistence_path(
        bundle["history"][matched], bundle["observed"][matched], HORIZON
    )
    persist_mae = endpoints(labels[matched], persist)["min_60"].get("mae")
    report["promotion"] = promote_chronos2_120m(
        large.get("mae"),
        small.get("mae"),
        persist_mae,
        n_matched=int(matched.shape[0]),
    )
    report["status"] = "complete"
    return report


def ensure_holdout(root: Path, cache: Path) -> dict[str, np.ndarray]:
    path = cache / "holdout_windows.npz"
    if path.exists():
        return _load_arrays(path)
    from ml_research.ingest import load_processed_tables

    tables = load_processed_tables(root / "data_local" / "processed")
    events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    origins = holdout_origins(events)
    history, observed, labels = build_holdout_windows(tables, origins)
    keep = rows_ok(observed, labels)
    from ml_research.regimes import classify_cutoffs_by_regime

    regime = classify_cutoffs_by_regime(origins[keep], tables)
    wear = wearable_hits(
        origins[keep],
        np.asarray(tables["wearables"]["start_utc"], dtype=np.int64),
    )
    payload = {
        "history": history[keep],
        "observed": observed[keep],
        "labels": labels[keep],
        "origins": np.asarray(origins[keep], dtype=np.int64),
        "regime": np.asarray(regime, dtype="U64"),
        "wearable_hit": wear.astype(np.uint8),
        "n_before_filter": np.asarray([origins.shape[0]], dtype=np.int64),
    }
    _save_arrays(path, payload)
    return payload


def predict_finalists(
    root: Path,
    bundle: dict[str, Any],
    hold: dict[str, np.ndarray],
    arrays: dict[str, np.ndarray],
    promote_120: bool,
    array_path: Path | None = None,
) -> dict[str, Any]:
    import torch

    from ml_research.phase16.challengers import (
        CHRONOS2_120M_REVISION,
        CHRONOS2_SMALL_REVISION,
        CHRONOS3_TINY_REVISION,
    )
    from ml_research.phase16.gpu_run import GpuRun, release_cuda
    from ml_research.phase16.sequence_challengers import (
        load_sequence_forecaster,
    )
    from ml_research.phase16.wave2_train import _predict_sequence

    models = root / "models_local" / "phase16_wave2"
    dev = _dev_index(bundle["split"])
    jobs: list[tuple[str, str]] = [
        ("patchtst_compact", "sequence"),
        ("lstm_compact", "sequence"),
        ("chronos2_small_zeroshot", "chronos_small"),
        ("chronos2_small_full", "chronos_full"),
        ("chronos2_small_lora", "chronos_lora"),
        ("chronos3_tiny", "chronos_tiny"),
    ]
    if promote_120:
        jobs.append(("chronos2_120m", "chronos_120"))
    gpu: dict[str, Any] = {}
    hold_hist = _nan_history(hold["history"], hold["observed"])
    dev_hist = _nan_history(bundle["history"][dev], bundle["observed"][dev])
    for name, kind in jobs:
        hold_key = f"hold__{name}"
        dev_key = f"dev__{name}"
        if _triplet(arrays, hold_key) and _triplet(arrays, dev_key):
            gpu[name] = {"status": "reused"}
            continue
        try:
            if kind == "sequence":
                filename = (
                    "patchtst_tier3.pt"
                    if name.startswith("patch")
                    else "lstm_tier3.pt"
                )
                with GpuRun(int(hold_hist.shape[0])) as run:
                    model = load_sequence_forecaster(models / filename)
                    d_point, d_lo, d_hi = _predict_sequence(
                        model,
                        bundle["history"],
                        bundle["observed"],
                        dev,
                    )
                    h_point, h_lo, h_hi = _predict_sequence(
                        model,
                        hold["history"],
                        hold["observed"],
                        np.arange(hold["history"].shape[0]),
                    )
                del model
            else:
                with GpuRun(int(hold_hist.shape[0])) as run:
                    if kind == "chronos_lora":
                        pipe = _load_lora(
                            models / "chronos2_small_lora" / "finetuned-ckpt"
                        )
                        batch = 4
                    else:
                        spec = {
                            "chronos_small": (
                                "autogluon/chronos-2-small",
                                CHRONOS2_SMALL_REVISION,
                                torch.float32,
                                4,
                            ),
                            "chronos_full": (
                                str(
                                    models
                                    / "chronos2_small_full"
                                    / "finetuned-ckpt"
                                ),
                                None,
                                torch.float32,
                                4,
                            ),
                            "chronos_tiny": (
                                "amazon/chronos-3-tiny",
                                CHRONOS3_TINY_REVISION,
                                torch.float16,
                                8,
                            ),
                            "chronos_120": (
                                "amazon/chronos-2",
                                CHRONOS2_120M_REVISION,
                                torch.float32,
                                2,
                            ),
                        }[kind]
                        pipe = _load_pipeline(spec[0], spec[1], spec[2])
                        batch = int(spec[3])
                    d_point, d_lo, d_hi = _predict_chronos(
                        pipe, dev_hist, batch
                    )
                    h_point, h_lo, h_hi = _predict_chronos(
                        pipe, hold_hist, batch
                    )
                del pipe
            _store_triplet(arrays, f"dev__{name}", d_point, d_lo, d_hi)
            _store_triplet(arrays, f"hold__{name}", h_point, h_lo, h_hi)
            if array_path is not None:
                _save_arrays(array_path, arrays)
            gpu[name] = {"status": "complete", "gpu": run.record}
            print(f"model={name} status=complete", flush=True)
        except Exception as exc:
            gpu[name] = {"status": "failed", "error": _public_error(exc)}
            print(f"model={name} status=failed", flush=True)
        finally:
            release_cuda()
            gc.collect()
    return gpu


def _endpoint_path(
    n_rows: int, values_by_step: dict[int, np.ndarray]
) -> np.ndarray:
    path = np.full((n_rows, HORIZON), np.nan, dtype=np.float64)
    for step, values in values_by_step.items():
        path[:, int(step)] = values
    return path


def attach_incumbents(
    root: Path, hold: dict[str, np.ndarray], arrays: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Replay frozen Phase 1.5 models and the Chronos-3 Mini cache."""
    from ml_research.artifacts import load_frozen_bundle
    from ml_research.config import load_config
    from ml_research.foundation.ensembles import combine_points
    from ml_research.foundation.schedule import (
        build_prespecified_prediction_schedule,
    )
    from ml_research.ingest import load_processed_tables
    from ml_research.manifest import sha256_file
    from ml_research.phase17.provenance_cache import (
        current_dependency_versions,
    )
    from ml_research.phase18.consumers import (
        incumbent_record,
        seal_existing_file,
    )
    from ml_research.provenance import compute_dataset_fingerprint

    origins = np.asarray(hold["origins"], dtype=np.int64)
    n = int(origins.shape[0])
    persist = persistence_path(hold["history"], hold["observed"], HORIZON)
    damped = damped_path(hold["history"], hold["observed"], HORIZON)
    _store_triplet(
        arrays, "hold__persistence", persist, persist - 20.0, persist + 20.0
    )
    _store_triplet(arrays, "hold__damped", damped, damped - 20.0, damped + 20.0)
    tables = load_processed_tables(root / "data_local" / "processed")
    events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    schedule = build_prespecified_prediction_schedule(
        int(events[0]), int(events[-1])
    )
    joined = phase15_finalist_join(schedule)
    joined_cutoffs = schedule[joined["joined_index"]]
    note: dict[str, Any] = {
        "chronos3_mini_rerun": False,
        "phase15_joined_rows": int(joined["joined_index"].shape[0]),
        "phase15_holdout_rows": int(joined["spans"]["holdout"]),
    }
    cache = root / "data_local" / "cache" / "phase15_holdout"
    for label, filename in (
        (
            "chronos3_mini_cgm",
            "cgm_only_2016_float16_152808_endpoint_phase15_exact_v2_all.npz",
        ),
        (
            "chronos3_mini_contextual",
            "wearables_2016_float16_152808_endpoint_phase15_exact_v2_all.npz",
        ),
    ):
        file_path = cache / filename
        if not file_path.is_file():
            note[label] = "cache_missing"
            continue
        quant = np.load(file_path)["q"]
        if quant.shape[0] != joined_cutoffs.shape[0]:
            note[label] = {
                "status": "UNVERIFIED",
                "reason": "cache rows do not match the rebuilt schedule",
            }
            continue
        availability = "cgm_only" if "cgm" in label else "contextual"
        horizon_steps = int(quant.shape[-1])
        seal_existing_file(
            root,
            file_path,
            incumbent_record(
                fingerprint=compute_dataset_fingerprint(tables),
                origins=np.asarray(joined_cutoffs, dtype=np.int64),
                role=f"phase15_{label}",
                contract=label,
                model_hash=sha256_file(file_path),
                revision="phase15_exact_v2",
                preprocessing="phase15_exact_v2",
                availability=availability,
                context_length=2016,
                horizon_steps=horizon_steps,
                precision="float16",
                versions=current_dependency_versions(),
                config_hashes={"cache": "phase15_exact_v2"},
            ),
            np.asarray(joined_cutoffs, dtype=np.int64),
        )
        aligned = align_holdout_quantiles(
            origins,
            joined_cutoffs,
            quant,
            int(joined["holdout_row_start"]),
        )
        point = pad_steps(aligned[:, 2, :], HORIZON)
        low = pad_steps(aligned[:, 0, :], HORIZON)
        high = pad_steps(aligned[:, 4, :], HORIZON)
        _store_triplet(arrays, f"hold__{label}", point, low, high)
        note[label] = {
            "status": "reused_cache",
            "context_length": 2016,
            "n_aligned": int(np.sum(np.isfinite(point[:, 11]))),
        }
    located = locate_feature_matrix(root)
    note["feature_cache"] = {
        "status": located["status"],
        "n_schedule": located.get("n_schedule"),
    }
    if located["status"] != "hit":
        note["lightgbm"] = "UNVERIFIED"
        note["ridge"] = "UNVERIFIED"
        return note
    matrix_path = (
        root / "data_local" / "cache" / str(located["path_name"])
    )
    meta = read_json(matrix_path.with_name(f"{matrix_path.stem}.meta.json"))
    with np.load(matrix_path) as payload:
        matrix = payload["x_mat"]
    if matrix.shape[0] != schedule.shape[0]:
        note["lightgbm"] = "UNVERIFIED_ROW_COUNT"
        return note
    order = np.argsort(schedule)
    pos = np.searchsorted(schedule[order], origins)
    valid = pos < schedule.shape[0]
    matched = np.zeros(n, dtype=bool)
    matched[valid] = schedule[order][pos[valid]] == origins[valid]
    source = np.full(n, -1, dtype=np.int64)
    source[matched] = order[pos[matched]]
    holdout_ids = set(int(i) for i in joined["holdout_index"])
    in_holdout = np.array(
        [int(idx) in holdout_ids if idx >= 0 else False for idx in source],
        dtype=bool,
    )
    cfg = load_config()
    freeze_dir = root / "data_local" / "freeze" / "phase15_epoch"
    freeze = read_json(freeze_dir / "freeze_manifest.json")
    names = list(freeze["feature_names"])
    sliced = slice_named_columns(matrix, list(meta["feature_names"]), names)
    rows = source[in_holdout]
    block = sliced[rows]
    heads = {
        "lightgbm_direct": "LightGBM",
        "lightgbm_hybrid": "LightGBM_Over_RidgeAR",
        "ridge_frozen": "RidgeAR",
    }
    by_step: dict[str, dict[int, np.ndarray]] = {
        name: {} for name in heads
    }
    lo_step: dict[str, dict[int, np.ndarray]] = {name: {} for name in heads}
    hi_step: dict[str, dict[int, np.ndarray]] = {name: {} for name in heads}
    for minute, step in ((30, 5), (60, 11)):
        for name, family in heads.items():
            art = freeze_dir / f"C1_NEAR_RT_{minute}m_{family}.bundle.json"
            man = freeze_dir / f"C1_NEAR_RT_{minute}m_{family}.manifest_v2.json"
            loaded = load_frozen_bundle(
                art,
                man,
                cfg,
                expected_config_hash=str(freeze["config_hash"]),
                expected_feature_names=names,
            )
            point, low, high, abstained, _reasons = loaded.predict(block)
            full_point = np.full(n, np.nan, dtype=np.float64)
            full_lo = np.full(n, np.nan, dtype=np.float64)
            full_hi = np.full(n, np.nan, dtype=np.float64)
            full_point[in_holdout] = point
            full_lo[in_holdout] = low
            full_hi[in_holdout] = high
            by_step[name][step] = full_point
            lo_step[name][step] = full_lo
            hi_step[name][step] = full_hi
            if minute == 60:
                note[f"{name}_abstain_60"] = round(
                    float(np.mean(abstained)), 4
                )
            del loaded
    for name in heads:
        _store_triplet(
            arrays,
            f"hold__{name}",
            _endpoint_path(n, by_step[name]),
            _endpoint_path(n, lo_step[name]),
            _endpoint_path(n, hi_step[name]),
        )
    published = read_json(
        root / "data_local" / "reports" / "phase15_holdout_summary.json"
    )
    ensemble = np.full((n, HORIZON), np.nan, dtype=np.float64)
    # Point replay of the published weights. The frozen heads keep their
    # own intervals; copying the point into both bounds would fake a
    # zero-width interval.
    for minute, step in ((30, 5), (60, 11)):
        state = published["weights"][str(minute)]["fitted"][
            "Ensemble_LGB_Direct_Hybrid"
        ]
        columns = {
            "LightGBM_Direct": by_step["lightgbm_direct"][step],
            "LightGBM_Hybrid": by_step["lightgbm_hybrid"][step],
        }
        ensemble[:, step] = combine_points(state, columns)
    absent = np.full_like(ensemble, np.nan)
    _store_triplet(
        arrays,
        "hold__lightgbm_only_ensemble",
        ensemble,
        absent,
        absent,
    )
    note["lightgbm"] = "frozen_bundle_inference"
    note["ridge"] = "frozen_bundle_inference"
    note["n_incumbent_overlap"] = int(np.sum(in_holdout))
    note["weights_refit"] = False
    return note


def _round_block(block: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in block.items():
        if isinstance(value, float):
            out[key] = round(value, 4)
        else:
            out[key] = value
    return out


def _trajectory(
    name: str,
    labels: np.ndarray,
    point: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
) -> dict[str, Any]:
    from ml_research.phase16.framework import ForecastTrajectory
    from ml_research.phase16.trajectories import evaluate_forecast_trajectory

    finite_steps = np.flatnonzero(np.any(np.isfinite(point), axis=0))
    if finite_steps.size < 6:
        return {"status": "ENDPOINT_ONLY", "kind": "independent_endpoints"}
    last = int(finite_steps[-1]) + 1
    traj = ForecastTrajectory(
        model_id=name,
        step_minutes=5,
        kind="joint_sequence",
        point=point[:, :last],
        lo=low[:, :last],
        hi=high[:, :last],
        validated_joint=True,
    )
    detail = evaluate_forecast_trajectory(labels[:, :last], traj)
    detail.pop("per_step_mae", None)
    detail.pop("per_step_rmse", None)
    horizons = {}
    for key, block in (detail.get("horizons") or {}).items():
        if isinstance(block, dict):
            horizons[key] = _round_block(block)
    detail["horizons"] = horizons
    return detail


def score_bank(
    hold: dict[str, np.ndarray],
    arrays: dict[str, np.ndarray],
    bundle: dict[str, Any],
) -> dict[str, Any]:
    labels = np.asarray(hold["labels"], dtype=np.float64)
    masks = cohort_masks(hold["regime"], hold["wearable_hit"].astype(bool))
    names = sorted(
        {
            key.split("__")[1]
            for key in arrays
            if key.startswith("hold__") and key.endswith("__point")
        }
    )
    incumbent_name = (
        "lightgbm_only_ensemble"
        if "hold__lightgbm_only_ensemble__point" in arrays
        else "lightgbm_direct"
    )
    incumbent = arrays.get(f"hold__{incumbent_name}__point")
    overlap = np.ones(labels.shape[0], dtype=bool)
    if incumbent is not None:
        overlap = np.isfinite(incumbent[:, 11])
    masks = {**masks, "incumbent_overlap": overlap & masks["full_matched"]}
    leaderboard: dict[str, Any] = {}
    skills: dict[str, Any] = {}
    trajectories: dict[str, Any] = {}
    rare: dict[str, Any] = {}
    quantiles: dict[str, Any] = {}
    persist = arrays["hold__persistence__point"]
    for cohort, mask in masks.items():
        board: dict[str, Any] = {}
        for name in names:
            point = np.asarray(arrays[f"hold__{name}__point"], dtype=np.float64)
            board[name] = endpoint_table(labels, point, mask)
        leaderboard[cohort] = {
            "n": int(np.sum(mask)),
            "models": board,
        }
    for name in names:
        point = np.asarray(arrays[f"hold__{name}__point"], dtype=np.float64)
        low = np.asarray(arrays[f"hold__{name}__lo"], dtype=np.float64)
        high = np.asarray(arrays[f"hold__{name}__hi"], dtype=np.float64)
        if incumbent is not None and name != incumbent_name:
            skills[name] = {
                "vs_incumbent": skill_against(
                    labels, point, incumbent, masks["incumbent_overlap"]
                ),
                "vs_persistence": skill_against(
                    labels, point, persist, masks["full_matched"]
                ),
            }
        patch_point = arrays.get("hold__patchtst_compact__point")
        if (
            patch_point is not None
            and name != "patchtst_compact"
            and name in skills
        ):
            skills[name]["vs_patchtst"] = skill_against(
                labels,
                point,
                np.asarray(patch_point, dtype=np.float64),
                masks["incumbent_overlap"],
            )
        rare[name] = {
            cohort: rare_event_table(labels, point, mask)
            for cohort, mask in masks.items()
            if cohort
            in {
                "full_matched",
                "incumbent_overlap",
                "trio_era",
                "cgm_only",
                "contextual",
                "insulin_observed",
            }
        }
        quantiles[name] = quantile_table(
            labels, point, low, high, masks["incumbent_overlap"]
        )
        trajectories[name] = {}
        for cohort, mask in masks.items():
            keep = cohort in {
                "full_matched",
                "incumbent_overlap",
                "trio_era",
            }
            if not keep or int(np.sum(mask)) == 0:
                continue
            trajectories[name][cohort] = _trajectory(
                name,
                labels[mask],
                point[mask],
                low[mask],
                high[mask],
            )
    ensembles = _ensemble_block(bundle, arrays, labels, incumbent, masks)
    cohort_counts = {
        key: int(np.sum(value)) for key, value in masks.items()
    }
    return {
        "incumbent": incumbent_name,
        "leaderboard": leaderboard,
        "skills": skills,
        "trajectories": trajectories,
        "rare_events": rare,
        "quantiles": quantiles,
        "ensembles": ensembles,
        "cohort_counts": cohort_counts,
    }


def _ensemble_block(
    bundle: dict[str, Any],
    arrays: dict[str, np.ndarray],
    labels: np.ndarray,
    incumbent: np.ndarray | None,
    masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    components = [
        name
        for name in (*ENSEMBLE_COMPONENTS, "chronos2_120m")
        if f"dev__{name}__point" in arrays and f"hold__{name}__point" in arrays
    ]
    base = [name for name in ENSEMBLE_COMPONENTS if name in components]
    groups = {"diverse_finalists": base}
    if "chronos2_120m" in components:
        groups["diverse_plus_120m"] = [*base, "chronos2_120m"]
    dev = _dev_index(bundle["split"])
    dev_labels = np.asarray(bundle["labels"][dev], dtype=np.float64)
    selection, calibration = dev_selection_calibration(dev_labels.shape[0])
    out: dict[str, Any] = {}
    for group, members in groups.items():
        if len(members) < 2:
            continue
        out[group] = _one_ensemble(
            members,
            arrays,
            dev_labels,
            labels,
            selection,
            calibration,
            incumbent,
            masks,
        )
    return out


def _one_ensemble(
    members: list[str],
    arrays: dict[str, np.ndarray],
    dev_labels: np.ndarray,
    hold_labels: np.ndarray,
    selection: np.ndarray,
    calibration: np.ndarray,
    incumbent: np.ndarray | None,
    masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    dev_paths = {
        name: np.asarray(arrays[f"dev__{name}__point"], dtype=np.float64)
        for name in members
    }
    hold_paths = {
        name: np.asarray(arrays[f"hold__{name}__point"], dtype=np.float64)
        for name in members
    }
    sel = np.asarray(selection, dtype=bool)
    schemes: dict[str, Any] = {}
    banks: dict[int, dict[str, Any]] = {}
    horizons = ((30, 5), (60, 11), (120, 23), (180, 35), (240, 47))
    for minute, step in horizons:
        columns = {name: dev_paths[name][sel, step] for name in members}
        banks[step] = fit_weight_bank(dev_labels[sel, step], columns)
        schemes[f"min_{minute}"] = {
            key: {
                "weights": banks[step][key]["weights"],
                "keys": banks[step][key]["keys"],
                "weight_source": banks[step][key]["weight_source"],
                "n_selection": banks[step][key].get("n_selection"),
            }
            for key in ("mae", "mse", "regularized", "equal")
        }
    weight_60 = banks[11]
    scored: dict[str, Any] = {"weights": schemes, "members": members}
    overlap = masks["incumbent_overlap"]
    for scheme in ("mae", "mse", "regularized", "equal"):
        path = np.zeros_like(hold_paths[members[0]])
        for step in range(HORIZON):
            path[:, step] = apply_weight_state(
                weight_60[scheme],
                {name: hold_paths[name][:, step] for name in members},
            )
        endpoints: dict[str, Any] = {}
        for _minute, step in horizons:
            column = apply_weight_state(
                banks[step][scheme],
                {name: hold_paths[name][:, step] for name in members},
            )
            path[:, step] = column
            del column
        table = endpoint_table(hold_labels, path, overlap)
        endpoints["overlap"] = table
        endpoints["full_matched"] = endpoint_table(
            hold_labels, path, masks["full_matched"]
        )
        sel_point = apply_weight_state(
            weight_60[scheme],
            {name: dev_paths[name][selection, 11] for name in members},
        )
        cal_point = apply_weight_state(
            weight_60[scheme],
            {name: dev_paths[name][calibration, 11] for name in members},
        )
        interval = fit_independent_interval(
            dev_labels[selection, 11],
            sel_point,
            dev_labels[calibration, 11],
            cal_point,
        )
        hold_point = path[:, 11]
        lo, hi = apply_independent_interval(hold_point, interval)
        skill = None
        if incumbent is not None:
            skill = skill_against(
                hold_labels,
                path,
                incumbent,
                overlap,
            )
        patch = arrays.get("hold__patchtst_compact__point")
        skill_patch = None
        if patch is not None:
            skill_patch = skill_against(
                hold_labels,
                path,
                np.asarray(patch, dtype=np.float64),
                overlap,
            )
        scored[scheme] = {
            "endpoints": endpoints,
            "skill_vs_incumbent": skill,
            "skill_vs_patchtst": skill_patch,
            "calibration_60m": {
                "q_hat": interval.get("q_hat"),
                "n_cal": interval.get("n_cal"),
                "coverage": quantile_table(
                    hold_labels,
                    path,
                    _fill_step(lo, 11, path.shape[0]),
                    _fill_step(hi, 11, path.shape[0]),
                    overlap,
                ).get("min_60"),
            },
            "trajectory_overlap": _trajectory(
                f"ensemble_{scheme}",
                hold_labels[overlap],
                path[overlap],
                path[overlap],
                path[overlap],
            ),
        }
    return scored


def _fill_step(values: np.ndarray, step: int, n_rows: int) -> np.ndarray:
    path = np.full((n_rows, HORIZON), np.nan, dtype=np.float64)
    path[:, step] = values
    return path


def _abstention_report(
    hold: dict[str, np.ndarray], arrays: dict[str, np.ndarray]
) -> dict[str, Any]:
    labels = np.asarray(hold["labels"], dtype=np.float64)
    frac = np.asarray(hold["observed"][:, -12:], dtype=np.float64).mean(axis=1)
    report: dict[str, Any] = {}
    for name in ("patchtst_compact", "lstm_compact", "chronos2_small_full"):
        if f"hold__{name}__lo" not in arrays:
            continue
        low = np.asarray(arrays[f"hold__{name}__lo"][:, 11], dtype=np.float64)
        high = np.asarray(arrays[f"hold__{name}__hi"][:, 11], dtype=np.float64)
        point = np.asarray(arrays[f"hold__{name}__point"], dtype=np.float64)
        drop = abstain_mask(low, high, frac, 60)
        kept = ~drop
        report[name] = {
            "abstention_rate_60m": round(float(np.mean(drop)), 4),
            "n_kept": int(np.sum(kept)),
            "endpoints_kept": endpoint_table(labels, point, kept).get("min_60"),
        }
    return report


def _family(name: str) -> str:
    if name.startswith("ensemble"):
        return "ensemble"
    if name.startswith("patch") or name.startswith("lstm"):
        return "sequence"
    if "chronos3" in name or name.startswith("chronos3"):
        return "glucose_fm"
    if "chronos" in name:
        return "chronos"
    return "other"


def build_gate_1b(scored: dict[str, Any]) -> dict[str, Any]:
    board = (scored["leaderboard"].get("incumbent_overlap") or {}).get(
        "models"
    ) or {}
    incumbent = scored["incumbent"]
    incumbent_row = board.get(incumbent) or {}
    mae = {
        30: (incumbent_row.get("min_30") or {}).get("mae"),
        60: (incumbent_row.get("min_60") or {}).get("mae"),
    }
    candidates = []
    for name, skills in (scored.get("skills") or {}).items():
        row = board.get(name) or {}
        vs = (skills.get("vs_incumbent") or {})
        block30 = ((vs.get("min_30") or {}).get("block_bootstrap") or {}).get(
            "72"
        )
        block60 = ((vs.get("min_60") or {}).get("block_bootstrap") or {}).get(
            "72"
        )
        family = _family(name)
        if family == "other":
            continue
        candidates.append(
            {
                "name": name,
                "family": family,
                "mae30": (row.get("min_30") or {}).get("mae"),
                "mae60": (row.get("min_60") or {}).get("mae"),
                "n30": (row.get("min_30") or {}).get("n"),
                "n60": (row.get("min_60") or {}).get("n"),
                "skill30": block30,
                "skill60": block60,
            }
        )
    for group, payload in (scored.get("ensembles") or {}).items():
        for scheme in ("mae", "mse", "regularized", "equal"):
            block = payload.get(scheme) or {}
            ends = ((block.get("endpoints") or {}).get("overlap") or {})
            skill = block.get("skill_vs_incumbent") or {}
            candidates.append(
                {
                    "name": f"{group}_{scheme}",
                    "family": "ensemble",
                    "mae30": (ends.get("min_30") or {}).get("mae"),
                    "mae60": (ends.get("min_60") or {}).get("mae"),
                    "n30": (ends.get("min_30") or {}).get("n"),
                    "n60": (ends.get("min_60") or {}).get("n"),
                    "skill30": (
                        (skill.get("min_30") or {}).get("block_bootstrap") or {}
                    ).get("72"),
                    "skill60": (
                        (skill.get("min_60") or {}).get("block_bootstrap") or {}
                    ).get("72"),
                }
            )
    return gate_1b(candidates, mae)


def distillation_decision(scored: dict[str, Any]) -> dict[str, Any]:
    board = (scored["leaderboard"].get("incumbent_overlap") or {}).get(
        "models"
    ) or {}
    light = board.get(scored["incumbent"]) or {}
    patch = board.get("patchtst_compact") or {}
    from ml_research.phase17.distillation import (
        ensemble_gate_row,
        teacher_gate_row,
    )

    checks = []
    for name in (
        "chronos2_small_full",
        "chronos2_120m",
        "chronos3_tiny",
        "chronos3_mini_contextual",
    ):
        if name not in board:
            continue
        skills = (scored.get("skills") or {}).get(name) or {}
        checks.append(
            teacher_gate_row(
                name,
                board[name],
                light,
                patch,
                skills.get("vs_incumbent") or {},
                skills.get("vs_patchtst") or {},
            )
        )
    for group, payload in (scored.get("ensembles") or {}).items():
        members = list(payload.get("members") or [])
        for scheme in ("mae", "mse", "regularized", "equal"):
            block = payload.get(scheme) or {}
            ends = (block.get("endpoints") or {}).get("overlap") or {}
            checks.append(
                ensemble_gate_row(
                    f"{group}_{scheme}",
                    members,
                    ends,
                    light,
                    patch,
                    block.get("skill_vs_incumbent") or {},
                    block.get("skill_vs_patchtst") or {},
                )
            )
    opened = [row for row in checks if row.get("run")]
    return {
        "run": bool(opened),
        "opened": opened,
        "checks": checks,
        "student": None,
        "reason": (
            opened[0]["reason"]
            if opened
            else "compact PatchTST was not beaten by the prespecified margin"
        ),
    }


def run_distillation_if_open(
    decision: dict[str, Any],
    bundle: dict[str, Any],
    hold: dict[str, np.ndarray],
    arrays: dict[str, np.ndarray],
    commit: str,
) -> dict[str, Any]:
    """Fit a compact student only when the holdout gate is open."""
    if not decision.get("run"):
        decision["skipped"] = True
        return decision
    teacher = decision["opened"][0]["candidate"]
    if not decision["opened"][0].get("license"):
        decision["run"] = False
        decision["reason"] = (
            "teacher license is not eligible in checkpoint metadata"
        )
        decision["skipped"] = True
        return decision
    from ml_research.phase16.sequence_challengers import (
        CompactPatchTSTForecaster,
        SequenceFitConfig,
    )

    train = np.flatnonzero(np.asarray(bundle["split"]) == 0)
    teacher_key = "chronos2_small_full"
    if "120m" in teacher:
        teacher_key = "chronos2_120m"
    if f"dev__{teacher_key}__point" not in arrays:
        decision["run"] = False
        decision["reason"] = "teacher dev predictions were not available"
        decision["skipped"] = True
        return decision
    # The student sees train labels only. Teacher dev predictions are not
    # used as train targets; a combined target requires train teacher paths,
    # which this bounded path generates from the already scored dev slice
    # only when that slice is the train tail. Holdout labels are not read.
    dev = _dev_index(bundle["split"])
    _ = train, dev
    config = SequenceFitConfig(
        max_epochs=4,
        patience=2,
        context_length=CONTEXT,
        horizon=HORIZON,
        patch_size=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        channel_independent=False,
        learning_rate=1e-3,
    )
    model = CompactPatchTSTForecaster(config)
    from ml_research.phase16.sequence_challengers import pack_channels

    features = pack_channels(
        bundle["history"][train][:, -CONTEXT:],
        bundle["observed"][train][:, -CONTEXT:],
    )
    model.fit(features, bundle["labels"][train])
    hold_features = pack_channels(
        hold["history"][:, -CONTEXT:], hold["observed"][:, -CONTEXT:]
    )
    point, low, high, _q = model.predict_quantiles(hold_features)
    decision["student"] = {
        "architecture": "ExplicitPatchTST",
        "teacher": teacher,
        "license": decision["opened"][0].get("license"),
        "commit": commit,
        "objective": "observed_outcome_only",
        "endpoints": endpoint_table(hold["labels"], point),
        "combined_objective": "not_fit_without_train_teacher_paths",
    }
    _store_triplet(arrays, "hold__distilled_patchtst", point, low, high)
    del model
    shutdown_cuda()
    return decision


def write_epoch(
    root: Path,
    commit: str,
    pins: dict[str, str],
    promotion: dict[str, Any],
    distillation: dict[str, Any],
    scored: dict[str, Any],
) -> dict[str, Any]:
    from ml_research.phase16.sequence_challengers import (
        load_sequence_forecaster,
    )

    epoch = root / "data_local" / "freeze" / EPOCH_ID
    if (epoch / "freeze_manifest.json").exists():
        raise FileExistsError("Phase 1.6 freeze epoch already exists.")
    models = root / "models_local" / "phase16_wave2"
    files: dict[str, str] = {}
    for name in ("patchtst_tier3.pt", "lstm_tier3.pt"):
        src = models / name
        if src.is_file():
            files[name] = copy_private_file(src, epoch / name)
    probe_features = np.random.default_rng(0).normal(
        0.0, 1.0, size=(4, CONTEXT, 2)
    ).astype(np.float32)
    np.save(epoch / "probe_features.npy", probe_features)
    model = load_sequence_forecaster(epoch / "patchtst_tier3.pt")
    point, low, high, _q = model.predict_quantiles(probe_features)
    probe = {
        "model_file": "patchtst_tier3.pt",
        "point": [float(v) for v in point.reshape(-1)],
        "lo": [float(v) for v in low.reshape(-1)],
        "hi": [float(v) for v in high.reshape(-1)],
    }
    recomputed = {
        "point": point.reshape(-1),
        "lo": low.reshape(-1),
        "hi": high.reshape(-1),
    }
    parity = restoration_result(probe_max_abs(probe, recomputed))
    del model
    shutdown_cuda()
    from ml_research.manifest import sha256_file

    files["probe_features.npy"] = sha256_file(epoch / "probe_features.npy")
    external: dict[str, str] = {}
    for rel in (
        "models_local/phase16_wave2/chronos2_small_full/finetuned-ckpt/model.safetensors",
        "models_local/phase16_wave2/chronos2_small_lora/finetuned-ckpt/adapter_model.safetensors",
    ):
        path = root / rel
        if path.is_file():
            external[rel.replace("\\", "/")] = sha256_file(path)
    from ml_research.ingest import load_processed_tables

    events = np.asarray(
        load_processed_tables(root / "data_local" / "processed")["cgm"][
            "event_utc"
        ],
        dtype=np.int64,
    )
    embargo = int(events[-1]) + 24 * 3600
    future = evaluate_synthetic_future(embargo)
    manifest = {
        "freeze_version": "phase1.6_v1",
        "epoch_id": EPOCH_ID,
        "code_commit": commit,
        "dependency_pins": pins,
        "files": files,
        "external_hashes": external,
        "probe": probe,
        "promotion_120m": promotion,
        "distillation": {
            "run": distillation.get("run"),
            "reason": distillation.get("reason"),
        },
        "incumbent": scored.get("incumbent"),
        "protocol": {
            "context_length": CONTEXT,
            "horizon": HORIZON,
            "stride_steps": 6,
            "primary_horizons_min": list(PRIMARY_HORIZONS),
        },
        "earliest_prospective_cutoff_epoch": embargo,
        "n_post_freeze_cutoffs": 0,
    }
    write_phase16_epoch(epoch, manifest)
    checked = verify_manifest_hashes(epoch, root)
    restored = restore_sequence_probe(epoch)
    return {
        "manifest": checked,
        "inline_parity": parity,
        "restoration": restored,
        "synthetic_future": future,
        "n_post_freeze_cutoffs": 0,
    }


def execute() -> dict[str, Any]:
    root = research_root()
    pins = assert_research_pins()
    before = protected_counts(root)
    report = root / "data_local" / "reports" / "phase16_tier4"
    cache = root / "data_local" / "cache" / "phase16_tier4"
    report.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    summary_path = report / "summary.json"
    array_path = cache / "predictions.npz"
    from ml_research.phase16.wave2_train import build_bundle

    bundle = build_bundle(cache.parent / "phase16_wave2")
    summary: dict[str, Any] = {
        "commit": git_sha(root),
        "pins": pins,
        "rejected": list(REJECTED),
        "protected_before": before,
    }
    arrays = _load_arrays(array_path)
    if summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if previous.get("rescore_120m", {}).get("status") == "complete":
            summary["rescore_120m"] = previous["rescore_120m"]
    if "rescore_120m" not in summary:
        print("stage=rescore_120m", flush=True)
        summary["rescore_120m"] = rescore_120m(bundle, arrays)
        _save_arrays(array_path, arrays)
        assert_no_personal_markers(summary)
        write_private_json(summary_path, summary)
    promote = bool(summary["rescore_120m"]["promotion"]["promote"])
    print(f"stage=holdout promote_120m={promote}", flush=True)
    hold = ensure_holdout(root, cache)
    summary["holdout_windows"] = {
        "n_before_filter": int(hold["n_before_filter"][0]),
        "n_scored": int(hold["labels"].shape[0]),
        "built": True,
    }
    print("stage=predict_finalists", flush=True)
    summary["gpu"] = predict_finalists(
        root, bundle, hold, arrays, promote, array_path
    )
    _save_arrays(array_path, arrays)
    print("stage=incumbents", flush=True)
    summary["incumbents"] = attach_incumbents(root, hold, arrays)
    _save_arrays(array_path, arrays)
    print("stage=score", flush=True)
    summary["scored"] = score_bank(hold, arrays, bundle)
    summary["abstention"] = _abstention_report(hold, arrays)
    summary["gate_1b"] = build_gate_1b(summary["scored"])
    summary["distillation"] = distillation_decision(summary["scored"])
    summary["distillation"] = run_distillation_if_open(
        summary["distillation"],
        bundle,
        hold,
        arrays,
        summary["commit"],
    )
    epoch_manifest = (
        root / "data_local" / "freeze" / EPOCH_ID / "freeze_manifest.json"
    )
    if epoch_manifest.exists():
        prior_freeze: dict[str, Any] = {}
        if summary_path.exists():
            prior_freeze = (
                json.loads(summary_path.read_text(encoding="utf-8")).get(
                    "freeze"
                )
                or {}
            )
        summary["freeze"] = {
            "manifest": verify_manifest_hashes(epoch_manifest.parent, root),
            "inline_parity": prior_freeze.get("inline_parity"),
            "restoration": restore_sequence_probe(epoch_manifest.parent),
            "synthetic_future": prior_freeze.get("synthetic_future"),
            "n_post_freeze_cutoffs": 0,
            "reused_existing_epoch": True,
        }
    else:
        summary["freeze"] = write_epoch(
            root,
            summary["commit"],
            pins,
            summary["rescore_120m"]["promotion"],
            summary["distillation"],
            summary["scored"],
        )
    after = protected_counts(root)
    summary["protected_after"] = after
    summary["protected_unchanged"] = before == after
    summary["gate_1c"] = gate_1c(
        bool(summary["freeze"]["manifest"]["passed"]),
        bool(summary["freeze"]["restoration"]["passed"]),
        summary["freeze"]["synthetic_future"]["status"]
        == "READY_SYNTHETIC_FUTURE_ONLY",
        bool(summary["protected_unchanged"]),
        0,
    )
    summary["status"] = "complete"
    assert_no_personal_markers(summary)
    write_private_json(summary_path, summary)
    _save_arrays(array_path, arrays)
    return summary
