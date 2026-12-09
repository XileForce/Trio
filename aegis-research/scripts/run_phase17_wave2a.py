"""Phase 1.7 Wave 2A Chronos-2 personalization screen.

GPU jobs run one at a time on the local RTX 4060. Personal arrays stay
under data_local and models_local. Printed JSON is aggregate only.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from ml_research.evaluation import make_chronological_splits  # noqa: E402
from ml_research.foundation.calibration import (  # noqa: E402
    ChronosPersonalCalibrator,
)
from ml_research.ingest import load_processed_tables  # noqa: E402
from ml_research.phase16.challengers import (  # noqa: E402
    CHRONOS2_120M_REVISION,
    CHRONOS2_SMALL_REVISION,
)
from ml_research.phase16.chronos2_causal import (  # noqa: E402
    CausalChronos2Task,
    predict_call_kwargs,
)
from ml_research.phase16.chronos2_fit import fit_locked_chronos2  # noqa: E402
from ml_research.phase16.gpu_run import GpuRun  # noqa: E402
from ml_research.phase16.screen_data import (  # noqa: E402
    build_cgm_windows,
    candidate_origins,
)
from ml_research.phase17.chronos_personalization import (  # noqa: E402
    ADAPTATION_MODE,
    CONTEXT_LADDER,
    CONTEXT_PROMOTION_MGDL,
    CONTROL_CONTEXT,
    CONTROL_STEPS,
    FULL_LR,
    HORIZON_STEPS,
    LORA_LR,
    PREPROCESSING_VERSION,
    RECENT_DAYS,
    SIZE_LADDER,
    STEP_LADDER,
    VAL_IMPROVEMENT_MGDL,
    LearningCurveCallback,
    atomic_json,
    choose_weight_winner,
    chronos2_library_support,
    chronos3_training_support,
    cleanup_cuda,
    config_hash,
    consumed_context_report,
    count_lora_ranks,
    coverage_report,
    fit_horizon_residual,
    forecast_provenance_fields,
    horizon_scores,
    improved,
    mae60,
    nested_stage_samples,
    promotion_size,
    read_json,
    recent_history,
    rows_ok,
    split_fit_validation,
    stage_is_complete,
    stratified_temporal_sample,
    trainer_controls,
    wave2a_protocol,
)
from ml_research.phase17.protocol import LabeledAbsoluteError  # noqa: E402
from ml_research.phase17.provenance_cache import (  # noqa: E402
    ProvenanceCache,
    ProvenanceRecord,
)
from ml_research.provenance import compute_dataset_fingerprint  # noqa: E402

EVAL_DEV = 256
EVAL_VAL = 256
TRAINER_VAL = 64
SCREEN_DEV = 128
BATCH = 4
SEED = 17


def _census(path: Path) -> dict[str, int | bool]:
    if not path.exists():
        return {"present": False, "files": 0, "bytes": 0, "max_mtime_ns": 0}
    files = [item for item in path.rglob("*") if item.is_file()]
    mtime = max((item.stat().st_mtime_ns for item in files), default=0)
    return {
        "present": True,
        "files": len(files),
        "bytes": int(sum(item.stat().st_size for item in files)),
        "max_mtime_ns": int(mtime),
    }


def _protected(root: Path) -> dict[str, dict[str, int | bool]]:
    relative = (
        "data_local/freeze",
        "data_local/cache/chronos3",
        "data_local/cache/phase15_dev",
        "data_local/cache/phase15_holdout",
        "data_local/cache/phase16_tier4",
        "data_local/cache/phase16_wave2",
        "models_local/frozen_phase1_3",
        "models_local/epochs",
        "models_local/chronos-3-mini",
    )
    return {name: _census(root / name) for name in relative}


def _public_error(exc: BaseException) -> str:
    text = str(exc).replace("\\", "/")
    lowered = text.lower()
    if "c:/users/" in lowered or "/users/" in lowered:
        return type(exc).__name__
    return text[:400]


def _is_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "cuda error: out of memory" in text


def _seed() -> None:
    import torch

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def _load_pipeline(repo: str, revision: str) -> Any:
    import torch
    from chronos import BaseChronosPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return BaseChronosPipeline.from_pretrained(
        repo,
        revision=revision,
        device_map=device,
        dtype=torch.float32,
    )


def _hash_module(model: Any) -> str:
    import hashlib

    import torch

    hasher = hashlib.sha256()
    with torch.no_grad():
        state = model.state_dict()
        for name in sorted(state):
            array = state[name].detach().float().cpu().contiguous().numpy()
            hasher.update(name.encode("utf-8"))
            hasher.update(array.tobytes())
    return hasher.hexdigest()


def _hash_checkpoint(path: Path) -> str:
    import hashlib

    hasher = hashlib.sha256()
    names = {
        "model.safetensors",
        "adapter_model.safetensors",
        "config.json",
        "adapter_config.json",
    }
    files = sorted(
        item
        for item in path.rglob("*")
        if item.is_file() and item.name in names
    )
    for item in files:
        hasher.update(item.name.encode("utf-8"))
        hasher.update(item.read_bytes())
    return hasher.hexdigest()


def _stack(q_list: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = []
    for quant in q_list:
        arr = quant.detach().cpu().float().numpy()
        if arr.ndim == 3:
            arr = arr[0]
        if arr.shape[0] == 3 and arr.shape[-1] != 3:
            arr = arr.T
        rows.append(np.sort(arr, axis=-1)[:, :HORIZON_STEPS])
    stacked = np.stack(rows, axis=0).astype(np.float32)
    return stacked[:, :, 1], stacked[:, :, 0], stacked[:, :, -1]


def _targets(
    history: np.ndarray,
    observed: np.ndarray,
    rows: np.ndarray,
    context: int,
) -> list[np.ndarray]:
    built: list[np.ndarray] = []
    for row in rows:
        series = np.array(
            history[int(row), -context:], dtype=np.float32, copy=True
        )
        series[observed[int(row), -context:] <= 0] = np.nan
        built.append(series)
    return built


def predict_rows(
    pipe: Any,
    history: np.ndarray,
    observed: np.ndarray,
    rows: np.ndarray,
    context: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Median and outer quantiles. Unobserved context stays missing."""
    selected = np.asarray(rows, dtype=np.int64)
    point = np.full((selected.size, HORIZON_STEPS), np.nan, dtype=np.float32)
    low = np.full_like(point, np.nan)
    high = np.full_like(point, np.nan)
    notes: list[str] = []
    for start in range(0, selected.size, 256):
        part = selected[start : start + 256]
        inputs = [
            {"target": row}
            for row in _targets(history, observed, part, context)
        ]
        kwargs = predict_call_kwargs(
            prediction_length=HORIZON_STEPS,
            batch_size=batch_size,
            context_length=context,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            quantiles, _mean = pipe.predict_quantiles(inputs, **kwargs)
        mid, lo, hi = _stack(quantiles)
        point[start : start + part.size] = mid
        low[start : start + part.size] = lo
        high[start : start + part.size] = hi
        for item in caught:
            text = str(item.message)
            if "Resetting context_length" in text or "Falling back" in text:
                notes.append(text[:240])
    return point, low, high, " ".join(notes)[:500]


def make_tasks(
    history: np.ndarray,
    observed: np.ndarray,
    labels: np.ndarray,
    rows: np.ndarray,
    partition: str,
    context: int,
) -> list[CausalChronos2Task]:
    tasks: list[CausalChronos2Task] = []
    for row in np.asarray(rows, dtype=np.int64):
        series = np.array(
            history[int(row), -context:], dtype=np.float32, copy=True
        )
        series[observed[int(row), -context:] <= 0] = np.nan
        tasks.append(
            CausalChronos2Task(
                origin_id=int(row),
                partition=partition,
                context_length=context,
                prediction_length=HORIZON_STEPS,
                history=series,
                labels=np.asarray(
                    labels[int(row), :HORIZON_STEPS], dtype=np.float32
                ),
                past_only={},
                known_future_history={},
                known_future_horizon={},
            )
        )
    return tasks


def _rows_for(universe: np.ndarray, selected: np.ndarray) -> np.ndarray:
    lookup = {int(value): index for index, value in enumerate(universe)}
    missing = [int(value) for value in selected if int(value) not in lookup]
    if missing:
        raise RuntimeError(
            f"{len(missing)} sampled origins are not in the split."
        )
    return np.array([lookup[int(value)] for value in selected], dtype=np.int64)


def _keep_windows(
    history: np.ndarray,
    observed: np.ndarray,
    labels: np.ndarray,
    origins: np.ndarray,
) -> dict[str, np.ndarray]:
    keep = rows_ok(observed, labels)
    return {
        "history": history[keep],
        "observed": observed[keep],
        "labels": labels[keep],
        "origins": np.asarray(origins[keep], dtype=np.int64),
    }


def _build_split(
    tables: dict[str, Any], origins: np.ndarray, context: int
) -> dict[str, np.ndarray]:
    history, observed, labels = build_cgm_windows(
        tables,
        origins,
        context_length=context,
        horizon=HORIZON_STEPS,
    )
    return _keep_windows(history, observed, labels, origins)


def load_windows(
    tables: dict[str, Any], cache: Path
) -> dict[str, dict[str, np.ndarray]]:
    """Causal CGM windows at the 24-hour control context. Holdout is not fit."""
    meta_path = cache.with_suffix(".json")
    expected = {
        "preprocessing_version": PREPROCESSING_VERSION,
        "context": CONTROL_CONTEXT,
        "horizon": HORIZON_STEPS,
        "stride": 6,
    }
    if cache.exists() and meta_path.exists():
        meta = read_json(meta_path) or {}
        if all(meta.get(key) == value for key, value in expected.items()):
            with np.load(cache) as stored:
                splits = {}
                for name in ("fit", "val", "dev", "holdout"):
                    splits[name] = {
                        "history": stored[f"{name}_history"],
                        "observed": stored[f"{name}_observed"],
                        "labels": stored[f"{name}_labels"],
                        "origins": stored[f"{name}_origins"],
                    }
                return splits
    events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    origins = candidate_origins(
        events,
        context_length=CONTROL_CONTEXT,
        horizon=HORIZON_STEPS,
        stride=6,
    )
    splits_raw = make_chronological_splits(
        origins,
        purge_gap_hours=30.0,
        max_lookback_hours=24.0,
        max_horizon_hours=4.0,
    )
    train = origins[splits_raw.train_mask]
    fit_origins, val_origins = split_fit_validation(train)
    groups = {
        "fit": fit_origins,
        "val": val_origins,
        "dev": origins[splits_raw.cal_mask],
        "holdout": origins[splits_raw.holdout_mask],
    }
    built = {
        name: _build_split(tables, values, CONTROL_CONTEXT)
        for name, values in groups.items()
    }
    payload: dict[str, np.ndarray] = {}
    for name, block in built.items():
        for key, values in block.items():
            payload[f"{name}_{key}"] = values
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f".{cache.name}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **payload)
    os.replace(tmp, cache)
    atomic_json(
        meta_path,
        {
            **expected,
            "n_fit": int(built["fit"]["origins"].size),
            "n_val": int(built["val"]["origins"].size),
            "n_dev": int(built["dev"]["origins"].size),
            "n_holdout": int(built["holdout"]["origins"].size),
            "n_train_before_purge": int(train.size),
            "n_candidate_origins": int(origins.size),
        },
    )
    return built


def _coverage(
    block: dict[str, np.ndarray], rows: np.ndarray, context: int
) -> dict[str, Any]:
    return coverage_report(
        block["origins"][rows],
        context_steps=context,
        observed=block["observed"][rows, -context:],
    )


def _scores(labels: np.ndarray, point: np.ndarray) -> dict[str, Any]:
    return horizon_scores(labels, point)


def _finished(path: Path, digest: str) -> dict[str, Any] | None:
    if not stage_is_complete(path, digest):
        body = read_json(path)
        if (
            body
            and body.get("config_hash") == digest
            and body.get("status") == "oom"
        ):
            return body
        return None
    return read_json(path)


def _publish(record: dict[str, Any]) -> dict[str, Any]:
    hidden = {
        "residual",
        "median_bias",
        "calibrator_snapshot",
        "logged_loss",
        "warnings",
    }
    return {key: value for key, value in record.items() if key not in hidden}


def run_predict_stage(
    pipe: Any,
    *,
    name: str,
    manifest: Path,
    history: np.ndarray,
    observed: np.ndarray,
    labels: np.ndarray,
    rows: np.ndarray,
    context: int,
    batch_size: int,
    model_context: int,
    extra: dict[str, Any],
) -> dict[str, Any]:
    digest = config_hash(
        {"name": name, "context": context, "batch": batch_size, **extra}
    )
    cached = _finished(manifest, digest)
    if cached is not None:
        print(f"resume {name}", flush=True)
        return cached
    print(f"start {name}", flush=True)
    started = time.perf_counter()
    try:
        with GpuRun(int(rows.size)) as run:
            point, low, high, note = predict_rows(
                pipe, history, observed, rows, context, batch_size
            )
        scores = _scores(labels[rows], point)
        record = {
            "status": "complete",
            "config_hash": digest,
            "name": name,
            "weight_update": False,
            "context_length": context,
            "batch_size": batch_size,
            "scores": scores,
            "mae_60": mae60(scores),
            "gpu": run.record,
            "seconds": round(time.perf_counter() - started, 3),
            "context_check": consumed_context_report(
                context, model_context, note
            ),
            "point": point,
            "low": low,
            "high": high,
        }
    except RuntimeError as exc:
        cleanup_cuda()
        if not _is_oom(exc):
            raise
        record = {
            "status": "oom",
            "config_hash": digest,
            "name": name,
            "error": _public_error(exc),
        }
    stored = {
        key: value
        for key, value in record.items()
        if key not in {"point", "low", "high"}
    }
    atomic_json(manifest, stored)
    cleanup_cuda()
    return record


def run_fit_stage(
    pipe: Any,
    *,
    name: str,
    manifest: Path,
    run_dir: Path,
    fit_block: dict[str, np.ndarray],
    fit_rows: np.ndarray,
    val_block: dict[str, np.ndarray],
    val_rows: np.ndarray,
    trainer_rows: np.ndarray,
    dev_block: dict[str, np.ndarray],
    dev_rows: np.ndarray,
    mode: str,
    steps: int,
    learning_rate: float,
    batch_size: int,
    context: int,
    model_context: int,
    family: str,
    weight_update: bool,
) -> dict[str, Any]:
    requested = {
        "name": name,
        "mode": mode,
        "steps": int(steps),
        "lr": learning_rate,
        "batch": batch_size,
        "context": context,
        "n_fit": int(fit_rows.size),
        "family": family,
    }
    digest = config_hash(requested)
    cached = _finished(manifest, digest)
    if cached is not None:
        print(f"resume {name}", flush=True)
        return cached
    print(
        f"start {name} n={fit_rows.size} steps={steps} mode={mode}",
        flush=True,
    )
    started = time.perf_counter()
    curve = LearningCurveCallback()
    from transformers.trainer_callback import EarlyStoppingCallback

    try:
        _seed()
        with GpuRun(int(fit_rows.size) + int(dev_rows.size)) as run:
            finetuned, info = fit_locked_chronos2(
                pipe,
                make_tasks(
                    fit_block["history"],
                    fit_block["observed"],
                    fit_block["labels"],
                    fit_rows,
                    "train",
                    context,
                ),
                make_tasks(
                    val_block["history"],
                    val_block["observed"],
                    val_block["labels"],
                    trainer_rows,
                    "val",
                    context,
                ),
                finetune_mode=mode,
                output_dir=run_dir,
                num_steps=int(steps),
                batch_size=batch_size,
                learning_rate=learning_rate,
                extra_callbacks=[
                    curve,
                    EarlyStoppingCallback(
                        early_stopping_patience=3,
                        early_stopping_threshold=0.0,
                    ),
                ],
                trainer_kwargs=trainer_controls(num_steps=int(steps)),
            )
            val_point, _vl, _vh, _vn = predict_rows(
                finetuned,
                val_block["history"],
                val_block["observed"],
                val_rows,
                context,
                batch_size,
            )
            dev_point, _dl, _dh, note = predict_rows(
                finetuned,
                dev_block["history"],
                dev_block["observed"],
                dev_rows,
                context,
                batch_size,
            )
            artifact = run_dir / "finetuned-ckpt"
            weight_hash = (
                _hash_checkpoint(artifact) if artifact.exists() else ""
            )
        val_scores = _scores(val_block["labels"][val_rows], val_point)
        dev_scores = _scores(dev_block["labels"][dev_rows], dev_point)
        export = curve.export_public()
        record: dict[str, Any] = {
            "status": "complete",
            "config_hash": digest,
            "name": name,
            "family": family,
            "mode": mode,
            "finetune_mode": mode,
            "weight_update": weight_update,
            "n_train": int(fit_rows.size),
            "n_train_requested": int(fit_rows.size),
            "steps_requested": int(steps),
            "steps_completed": int(export["steps_completed"]),
            "early_stopped": bool(export["early_stopped"]),
            "context_length": context,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "val": val_scores,
            "dev": dev_scores,
            "val_mae_60": mae60(val_scores),
            "dev_mae_60": mae60(dev_scores),
            "gpu": run.record,
            "seconds": round(time.perf_counter() - started, 3),
            "parameters": info.get("lora") or info.get("parameters"),
            "lora_config": info.get("lora_config"),
            "eval_curve": export["eval_curve"],
            "logged_loss_tail": [
                round(float(v), 6) for v in info["logged_loss"][-12:]
            ],
            "warnings": info.get("warnings") or [],
            "context_check": consumed_context_report(
                context, model_context, note
            ),
            "artifact": (
                f"models_local/phase17_wave2a/runs/{name}/finetuned-ckpt"
            ),
            "model_artifact_hash": weight_hash,
            "coverage": _coverage(fit_block, fit_rows, context),
            "scored_model": "best_eval_loss_checkpoint",
        }
        del finetuned
    except RuntimeError as exc:
        cleanup_cuda()
        if not _is_oom(exc):
            raise
        record = {
            "status": "oom",
            "config_hash": digest,
            "name": name,
            "family": family,
            "mode": mode,
            "weight_update": False,
            "error": _public_error(exc),
            "n_train": int(fit_rows.size),
            "steps_requested": int(steps),
            "context_length": context,
        }
    atomic_json(
        manifest, _publish(record) if record.get("logged_loss_tail") else record
    )
    cleanup_cuda()
    return record


def _strip_predictions(record: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in record.items()
        if key not in {"point", "low", "high"}
    }


def main() -> int:
    import torch

    started = time.perf_counter()
    before = _protected(ROOT)
    report_dir = ROOT / "data_local" / "reports" / "phase17_wave2a"
    manifest_dir = report_dir / "stages"
    run_root = ROOT / "models_local" / "phase17_wave2a" / "runs"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    run_root.mkdir(parents=True, exist_ok=True)
    stages: dict[str, float] = {}
    notes: list[str] = []

    tick = time.perf_counter()
    tables = load_processed_tables(ROOT / "data_local" / "processed")
    source_fingerprint = compute_dataset_fingerprint(tables)
    windows = load_windows(
        tables,
        ROOT
        / "data_local"
        / "cache"
        / "phase17_wave2a_windows"
        / "cgm_stride6_ctx288.npz",
    )
    stages["windows"] = round(time.perf_counter() - tick, 3)
    fit = windows["fit"]
    val = windows["val"]
    dev = windows["dev"]
    holdout = windows["holdout"]
    print(
        "windows",
        {name: int(windows[name]["origins"].size) for name in windows},
        flush=True,
    )

    dev_origins = stratified_temporal_sample(
        np.sort(dev["origins"]), min(EVAL_DEV, int(dev["origins"].size))
    )
    dev_rows = _rows_for(dev["origins"], dev_origins)
    val_origins = stratified_temporal_sample(
        np.sort(val["origins"]), min(EVAL_VAL, int(val["origins"].size))
    )
    val_rows = _rows_for(val["origins"], val_origins)
    trainer_origins = stratified_temporal_sample(
        np.sort(val_origins), min(TRAINER_VAL, int(val_origins.size))
    )
    trainer_rows = _rows_for(val["origins"], trainer_origins)
    screen_origins = stratified_temporal_sample(
        np.sort(dev_origins), min(SCREEN_DEV, int(dev_origins.size))
    )

    size_samples = nested_stage_samples(np.sort(fit["origins"]), SIZE_LADDER)
    size_rows = {
        size: _rows_for(fit["origins"], values)
        for size, values in size_samples.items()
    }

    protocol = wave2a_protocol(
        "phase17_wave2a_stride6_ctx288", "stratified_temporal_v1"
    )
    support = {
        "chronos2": chronos2_library_support(),
        "chronos3": chronos3_training_support(),
    }
    if support["chronos3"]["fit_supported"]:
        raise RuntimeError(
            "Chronos-3 fit started reporting support. Stop and review."
        )

    device = {
        "cuda": bool(torch.cuda.is_available()),
        "name": torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else "cpu",
        "total_vram_mb": (
            round(
                torch.cuda.get_device_properties(0).total_memory
                / (1024 * 1024),
                1,
            )
            if torch.cuda.is_available()
            else 0
        ),
    }

    # Profile the 120M checkpoint before any fine-tune allocates the card.
    tick = time.perf_counter()
    profile: dict[str, Any] = {"full_finetune": "not_attempted"}
    try:
        pipe_120 = _load_pipeline("amazon/chronos-2", CHRONOS2_120M_REVISION)
        model_context_120 = int(pipe_120.model_context_length)
        profile["revision"] = CHRONOS2_120M_REVISION
        profile["model_context_length"] = model_context_120
        profile["zero_shot_hash"] = _hash_module(pipe_120.model)
        for label, ctx, batch in (
            ("c144_b1", 144, 1),
            ("c288_b1", 288, 1),
            ("c288_b2", 288, 2),
        ):
            probed = run_predict_stage(
                pipe_120,
                name=f"profile_120m_{label}",
                manifest=manifest_dir / f"profile_120m_{label}.json",
                history=dev["history"],
                observed=dev["observed"],
                labels=dev["labels"],
                rows=dev_rows[:1],
                context=ctx,
                batch_size=batch,
                model_context=model_context_120,
                extra={"role": "vram_profile"},
            )
            profile[label] = _strip_predictions(probed)
            if probed.get("status") == "oom":
                break
        del pipe_120
    except RuntimeError as exc:
        cleanup_cuda()
        profile["status"] = "failed"
        profile["error"] = _public_error(exc)
    cleanup_cuda()
    stages["profile_120m"] = round(time.perf_counter() - tick, 3)
    reserved_288 = ((profile.get("c288_b1") or {}).get("gpu") or {}).get(
        "peak_reserved_mb"
    )
    allow_120_lora = (
        profile.get("c288_b1", {}).get("status") == "complete"
        and reserved_288 is not None
        and float(reserved_288) < 6500
    )
    profile["bounded_lora_permitted"] = allow_120_lora
    if not allow_120_lora:
        notes.append(
            "120M LoRA was not permitted by the 288-step batch-1 profile."
        )

    tick = time.perf_counter()
    pipe = _load_pipeline("autogluon/chronos-2-small", CHRONOS2_SMALL_REVISION)
    loaded = {"pipe": pipe}
    model_context = int(pipe.model_context_length)
    small_hash = _hash_module(pipe.model)
    rank_rows = count_lora_ranks(pipe.model)
    stages["lora_rank_counts"] = round(time.perf_counter() - tick, 3)
    cleanup_cuda()

    common = {
        "fit_block": fit,
        "val_block": val,
        "val_rows": val_rows,
        "trainer_rows": trainer_rows,
        "dev_block": dev,
        "dev_rows": dev_rows,
        "batch_size": BATCH,
        "context": CONTROL_CONTEXT,
        "model_context": model_context,
    }

    def fit_small(
        name: str,
        mode: str,
        steps: int,
        rows: np.ndarray,
        lr: float,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload = dict(common)
        payload.update(kwargs)
        return run_fit_stage(
            loaded["pipe"],
            name=name,
            manifest=manifest_dir / f"{name}.json",
            run_dir=run_root / name,
            fit_rows=rows,
            mode=mode,
            steps=steps,
            learning_rate=lr,
            family="chronos2_small",
            weight_update=True,
            **payload,
        )

    # Context screen on one paired dev subset. Fine-tunes stay at 24h
    # unless a longer fully consumed context wins by the promotion margin.
    context_rows: list[dict[str, Any]] = []
    tick = time.perf_counter()
    best_context = CONTROL_CONTEXT
    best_context_mae: float | None = None
    for label, steps_ctx in CONTEXT_LADDER:
        if steps_ctx > model_context:
            context_rows.append(
                {
                    "status": "skipped",
                    "label": label,
                    "context_length": steps_ctx,
                    "reason": "longer than the checkpoint context",
                }
            )
            continue
        built = _build_split(tables, screen_origins, steps_ctx)
        local_rows = np.arange(built["origins"].size, dtype=np.int64)
        probed = run_predict_stage(
            pipe,
            name=f"context_{label}",
            manifest=manifest_dir / f"context_{label}.json",
            history=built["history"],
            observed=built["observed"],
            labels=built["labels"],
            rows=local_rows,
            context=steps_ctx,
            batch_size=2 if steps_ctx >= 2016 else BATCH,
            model_context=model_context,
            extra={"role": "context_screen", "label": label},
        )
        published = _strip_predictions(probed)
        published["label"] = label
        published["coverage"] = coverage_report(
            built["origins"],
            context_steps=steps_ctx,
            observed=built["observed"],
        )
        context_rows.append(published)
        if probed.get("status") == "oom":
            notes.append(
                f"Context {label} ran out of memory. Longer lengths stopped."
            )
            break
        check = probed.get("context_check") or {}
        if not check.get("reportable_as_requested_context", False):
            notes.append(
                f"Context {label} was truncated and is not that length."
            )
            continue
        value = probed.get("mae_60")
        if best_context_mae is None or (
            value is not None and float(value) < best_context_mae
        ):
            best_context_mae = None if value is None else float(value)
            best_context = steps_ctx
    stages["context_screen"] = round(time.perf_counter() - tick, 3)
    context_24 = next(
        (
            row.get("mae_60")
            for row in context_rows
            if row.get("label") == "24h"
        ),
        None,
    )
    promote_context = (
        best_context != CONTROL_CONTEXT
        and best_context_mae is not None
        and context_24 is not None
        and improved(
            float(context_24), best_context_mae, CONTEXT_PROMOTION_MGDL
        )
    )
    if not promote_context:
        notes.append(
            "Fine-tunes stay at 288 steps. No longer context beat 24h "
            f"by {CONTEXT_PROMOTION_MGDL} mg/dL on the paired screen."
        )

    zero = run_predict_stage(
        pipe,
        name="zero_shot_dev_val",
        manifest=manifest_dir / "zero_shot_dev.json",
        history=dev["history"],
        observed=dev["observed"],
        labels=dev["labels"],
        rows=dev_rows,
        context=CONTROL_CONTEXT,
        batch_size=BATCH,
        model_context=model_context,
        extra={"role": "zero_shot", "split": "dev"},
    )
    zero_val = run_predict_stage(
        pipe,
        name="zero_shot_val",
        manifest=manifest_dir / "zero_shot_val.json",
        history=val["history"],
        observed=val["observed"],
        labels=val["labels"],
        rows=val_rows,
        context=CONTROL_CONTEXT,
        batch_size=BATCH,
        model_context=model_context,
        extra={"role": "zero_shot", "split": "val"},
    )
    zero_record = {
        "status": zero.get("status"),
        "name": "zero_shot",
        "family": "chronos2_small",
        "mode": "zero_shot",
        "weight_update": False,
        "context_length": CONTROL_CONTEXT,
        "consumed_context": min(CONTROL_CONTEXT, model_context),
        "dev": zero.get("scores"),
        "val": zero_val.get("scores"),
        "dev_mae_60": zero.get("mae_60"),
        "val_mae_60": zero_val.get("mae_60"),
        "gpu": zero.get("gpu"),
        "model_artifact_hash": small_hash,
        "revision": CHRONOS2_SMALL_REVISION,
        "context_check": zero.get("context_check"),
    }
    # Resume path does not keep the arrays. Refetch from a fresh predict
    # only when the arrays are missing and calibration still needs them.
    if "point" not in zero or "point" not in zero_val:
        zero = run_predict_stage(
            pipe,
            name="zero_shot_dev_val",
            manifest=manifest_dir / "zero_shot_dev_refresh.json",
            history=dev["history"],
            observed=dev["observed"],
            labels=dev["labels"],
            rows=dev_rows,
            context=CONTROL_CONTEXT,
            batch_size=BATCH,
            model_context=model_context,
            extra={"role": "zero_shot_refresh", "split": "dev"},
        )
        zero_val = run_predict_stage(
            pipe,
            name="zero_shot_val_refresh",
            manifest=manifest_dir / "zero_shot_val_refresh.json",
            history=val["history"],
            observed=val["observed"],
            labels=val["labels"],
            rows=val_rows,
            context=CONTROL_CONTEXT,
            batch_size=BATCH,
            model_context=model_context,
            extra={"role": "zero_shot_refresh", "split": "val"},
        )

    calibration: dict[str, Any]
    residual: dict[str, Any]
    if (
        zero.get("status") == "complete"
        and zero_val.get("status") == "complete"
    ):
        step = 11
        calibrator = ChronosPersonalCalibrator().fit(
            val["labels"][val_rows, step],
            zero_val["point"][:, step],
            zero_val["low"][:, step],
            zero_val["high"][:, step],
        )
        shifted = zero["point"] + np.float32(calibrator.median_bias)
        cal_scores = _scores(dev["labels"][dev_rows], shifted)
        calibration = {
            "status": "complete",
            "name": "personal_calibration",
            "family": "chronos2_small",
            "mode": "personal_calibration",
            "weight_update": False,
            "fit_on": "validation_60m",
            "dev": cal_scores,
            "dev_mae_60": mae60(cal_scores),
            "val_mae_60": None,
            "context_length": CONTROL_CONTEXT,
        }
        correction = fit_horizon_residual(
            val["labels"][val_rows], zero_val["point"]
        )
        corrected = zero["point"] + correction.astype(np.float32)
        res_scores = _scores(dev["labels"][dev_rows], corrected)
        residual = {
            "status": "complete",
            "name": "personal_residual",
            "family": "chronos2_small",
            "mode": "personal_residual",
            "weight_update": False,
            "fit_on": "validation_per_horizon_median",
            "dev": res_scores,
            "dev_mae_60": mae60(res_scores),
            "val_mae_60": None,
            "context_length": CONTROL_CONTEXT,
            "n_residual_steps": int(correction.size),
        }
        private_corrections = {
            "median_bias": calibrator.snapshot()["median_bias"],
            "q_hat": calibrator.snapshot()["q_hat"],
            "residual": [round(float(v), 6) for v in correction],
        }
        atomic_json(report_dir / "posthoc_private.json", private_corrections)
    else:
        calibration = {"status": "skipped", "mode": "personal_calibration"}
        residual = {"status": "skipped", "mode": "personal_residual"}

    size_results: list[dict[str, Any]] = []
    tick = time.perf_counter()
    for size in SIZE_LADDER:
        rows = size_rows[size]
        size_results.append(
            fit_small(
                f"chronos2_small_lora_n{size}_s{CONTROL_STEPS}",
                "lora",
                CONTROL_STEPS,
                rows,
                LORA_LR,
            )
        )
        if size == 256:
            size_results.append(
                fit_small(
                    f"chronos2_small_full_n{size}_s{CONTROL_STEPS}",
                    "full",
                    CONTROL_STEPS,
                    rows,
                    FULL_LR,
                )
            )
    stages["size_curve_100"] = round(time.perf_counter() - tick, 3)
    lora_size_rows = [
        row
        for row in size_results
        if row.get("finetune_mode") == "lora"
        and row.get("status") == "complete"
    ]
    promoted = promotion_size(lora_size_rows)
    if promoted is None:
        promoted = 256
        notes.append("No completed LoRA size stage. Budget curve stays at 256.")
    ordered_sizes = sorted(
        lora_size_rows, key=lambda item: int(item["n_train"])
    )
    run_all = False
    largest_mae = None
    if (
        len(ordered_sizes) >= 2
        and int(ordered_sizes[-1]["n_train"]) >= 16384
        and int(fit["origins"].size) > int(ordered_sizes[-1]["n_train"])
    ):
        largest_mae = ordered_sizes[-1].get("val_mae_60")
        previous_mae = ordered_sizes[-2].get("val_mae_60")
        run_all = (
            largest_mae is not None
            and previous_mae is not None
            and improved(
                float(previous_mae), float(largest_mae), VAL_IMPROVEMENT_MGDL
            )
        )
    if run_all:
        all_rows = np.arange(fit["origins"].size, dtype=np.int64)
        all_record = fit_small(
            f"chronos2_small_lora_all_s{CONTROL_STEPS}",
            "lora",
            CONTROL_STEPS,
            all_rows,
            LORA_LR,
        )
        size_results.append(all_record)
        if all_record.get("status") == "complete" and improved(
            largest_mae, all_record.get("val_mae_60"), VAL_IMPROVEMENT_MGDL
        ):
            promoted = int(all_record["n_train"])
            size_rows[promoted] = all_rows
    else:
        notes.append(
            "The all-eligible training stage was not justified by the "
            "16384 validation gain."
        )

    tick = time.perf_counter()
    base_matches = [
        row
        for row in size_results
        if row.get("finetune_mode") == "lora"
        and int(row.get("n_train") or -1) == int(promoted)
        and int(row.get("steps_requested") or -1) == CONTROL_STEPS
        and row.get("status") == "complete"
    ]
    budget_rows = list(base_matches[:1])
    previous = None if not budget_rows else budget_rows[0].get("val_mae_60")
    if not budget_rows:
        notes.append(
            "LoRA step ladder skipped; the 100-step stage did not finish."
        )
    for steps in STEP_LADDER[1:]:
        if not budget_rows:
            break
        if len(budget_rows) > 1 and not improved(
            budget_rows[-2].get("val_mae_60"), previous, VAL_IMPROVEMENT_MGDL
        ):
            budget_rows.append(
                {
                    "status": "skipped",
                    "name": f"lora_n{promoted}_s{steps}",
                    "reason": (
                        "validation MAE missed the improvement margin"
                    ),
                    "steps_requested": steps,
                    "weight_update": False,
                    "family": "chronos2_small",
                }
            )
            break
        record = fit_small(
            f"chronos2_small_lora_n{promoted}_s{steps}",
            "lora",
            steps,
            size_rows[int(promoted)],
            LORA_LR,
        )
        budget_rows.append(record)
        if record.get("status") != "complete":
            break
        current = record.get("val_mae_60")
        if not improved(previous, current, VAL_IMPROVEMENT_MGDL):
            notes.append(
                f"Stopped the LoRA step ladder after {steps} steps at "
                f"n={promoted}. Validation 60-minute MAE did not improve "
                f"by {VAL_IMPROVEMENT_MGDL} mg/dL."
            )
            break
        previous = current
    stages["budget_curve"] = round(time.perf_counter() - tick, 3)

    promoted_steps = CONTROL_STEPS
    for row in budget_rows:
        if row.get("status") == "complete" and row.get("steps_requested"):
            promoted_steps = int(row["steps_requested"])

    full_rows = [
        row for row in size_results if row.get("finetune_mode") == "full"
    ]
    if not (promoted == 256 and promoted_steps == CONTROL_STEPS):
        full_cap = min(int(promoted_steps), 1000)
        full_rows.append(
            fit_small(
                f"chronos2_small_full_n{promoted}_s{full_cap}",
                "full",
                full_cap,
                size_rows[int(promoted)],
                FULL_LR,
            )
        )
        full_1000 = full_rows[-1]
        control_full = next(
            (
                row.get("val_mae_60")
                for row in full_rows
                if int(row.get("n_train") or 0) == 256
            ),
            None,
        )
        if (
            int(promoted_steps) > 1000
            and full_1000.get("status") == "complete"
            and improved(
                control_full, full_1000.get("val_mae_60"), VAL_IMPROVEMENT_MGDL
            )
        ):
            full_rows.append(
                fit_small(
                    f"chronos2_small_full_n{promoted}_s3000",
                    "full",
                    3000,
                    size_rows[int(promoted)],
                    FULL_LR,
                )
            )
        elif int(promoted_steps) > 1000:
            notes.append(
                "Full fine-tuning stopped at 1000 steps. The 1000-step "
                "validation MAE did not beat the 256-window full control by "
                f"{VAL_IMPROVEMENT_MGDL} mg/dL."
            )

    recent_pool = recent_history(fit["origins"], days=RECENT_DAYS)
    recent_record: dict[str, Any]
    if recent_pool.size < 64:
        recent_record = {
            "status": "skipped",
            "mode": ADAPTATION_MODE,
            "reason": "fewer than 64 recent training windows",
            "weight_update": False,
        }
    else:
        recent_n = min(int(promoted), int(recent_pool.size))
        recent_sample = stratified_temporal_sample(recent_pool, recent_n)
        recent_record = fit_small(
            f"chronos2_small_recent{RECENT_DAYS}d_n{recent_n}_s{promoted_steps}",
            "lora",
            int(promoted_steps),
            _rows_for(fit["origins"], recent_sample),
            LORA_LR,
        )
        recent_record["mode"] = ADAPTATION_MODE
        recent_record["recent_days"] = RECENT_DAYS
        recent_record["coverage"] = coverage_report(
            recent_sample, context_steps=CONTROL_CONTEXT
        )

    context_promotion: dict[str, Any] = {"status": "not_run"}
    if promote_context:
        extra_seconds = max(0, int(best_context) - CONTROL_CONTEXT) * 300
        floor = int(np.min(fit["origins"])) + extra_seconds
        eligible = np.sort(fit["origins"][fit["origins"] >= floor])
        long_fit = stratified_temporal_sample(
            eligible, min(256, int(eligible.size))
        )
        long_built_fit = _build_split(tables, long_fit, best_context)
        long_val_origins = val["origins"][val_rows]
        long_built_val = _build_split(tables, long_val_origins, best_context)
        long_built_dev = _build_split(tables, dev_origins, best_context)
        long_trainer_rows = _rows_for(
            long_built_val["origins"], trainer_origins
        )
        context_promotion = run_fit_stage(
            pipe,
            name=f"chronos2_small_lora_ctx{best_context}_n256_s100",
            manifest=manifest_dir / f"context_promotion_{best_context}.json",
            run_dir=run_root / f"context_promotion_{best_context}",
            fit_block=long_built_fit,
            fit_rows=np.arange(long_built_fit["origins"].size),
            val_block=long_built_val,
            val_rows=np.arange(long_built_val["origins"].size),
            trainer_rows=long_trainer_rows,
            dev_block=long_built_dev,
            dev_rows=np.arange(long_built_dev["origins"].size),
            mode="lora",
            steps=CONTROL_STEPS,
            learning_rate=LORA_LR,
            batch_size=2 if best_context >= 2016 else BATCH,
            context=best_context,
            model_context=model_context,
            family="chronos2_small",
            weight_update=True,
        )

    small_weight_rows = [
        row
        for row in [
            *size_results,
            *budget_rows,
            *full_rows,
            recent_record,
            context_promotion,
        ]
        if isinstance(row, dict)
    ]
    winner = choose_weight_winner(small_weight_rows)
    loaded["pipe"] = None
    del pipe
    cleanup_cuda()

    lora_120: dict[str, Any] = {
        "status": "not_run",
        "full_finetune": "not_attempted",
        "reason": "vram profile did not permit a bounded LoRA",
    }
    if allow_120_lora:
        pipe_120 = _load_pipeline("amazon/chronos-2", CHRONOS2_120M_REVISION)
        ctx_120 = (
            288
            if profile.get("c288_b1", {}).get("status") == "complete"
            else 144
        )
        batch_120 = 1
        smoke = run_fit_stage(
            pipe_120,
            name="chronos2_120m_lora_smoke",
            manifest=manifest_dir / "chronos2_120m_lora_smoke.json",
            run_dir=run_root / "chronos2_120m_lora_smoke",
            fit_block=fit,
            fit_rows=size_rows[256][:32],
            val_block=val,
            val_rows=val_rows[:32],
            trainer_rows=trainer_rows[:16],
            dev_block=dev,
            dev_rows=dev_rows[:32],
            mode="lora",
            steps=10,
            learning_rate=LORA_LR,
            batch_size=batch_120,
            context=ctx_120,
            model_context=int(pipe_120.model_context_length),
            family="chronos2_120m",
            weight_update=False,
        )
        reserved = (smoke.get("gpu") or {}).get("peak_reserved_mb")
        if (
            smoke.get("status") == "complete"
            and reserved is not None
            and float(reserved) < 7000
        ):
            lora_120 = run_fit_stage(
                pipe_120,
                name="chronos2_120m_lora_n256_s100",
                manifest=manifest_dir / "chronos2_120m_lora_n256_s100.json",
                run_dir=run_root / "chronos2_120m_lora_n256_s100",
                fit_block=fit,
                fit_rows=size_rows[256],
                val_block=val,
                val_rows=val_rows,
                trainer_rows=trainer_rows,
                dev_block=dev,
                dev_rows=dev_rows,
                mode="lora",
                steps=CONTROL_STEPS,
                learning_rate=LORA_LR,
                batch_size=batch_120,
                context=ctx_120,
                model_context=int(pipe_120.model_context_length),
                family="chronos2_120m",
                weight_update=True,
            )
            lora_120["full_finetune"] = "not_attempted"
            lora_120["smoke_reserved_mb"] = reserved
        else:
            lora_120 = {
                "status": "skipped",
                "full_finetune": "not_attempted",
                "reason": "10-step smoke exceeded the reserved-memory cap",
                "smoke": _publish(smoke),
            }
        del pipe_120
        cleanup_cuda()

    cache = ProvenanceCache(ROOT / "data_local" / "cache" / "phase17_wave2a")
    cache_report = _write_winner_caches(
        cache=cache,
        source_fingerprint=source_fingerprint,
        winner=winner,
        zero_hash=small_hash,
        dev=dev,
        holdout=holdout,
        model_context=model_context,
        lora_120=lora_120,
        tables=tables,
    )

    after = _protected(ROOT)
    if before != after:
        raise RuntimeError("A protected freeze or Phase 1.5 cache changed.")
    cleanup_cuda()

    summary = {
        "protocol": protocol.as_dict(),
        "protocol_public": LabeledAbsoluteError(
            mae=float((winner or zero_record).get("dev_mae_60") or 0.0),
            n_eval=EVAL_DEV,
            label="wave2a_small",
            protocol=protocol,
        ).as_public_dict(),
        "not_comparable_with": [
            "phase15_exhaustive_historical",
            "phase16_stride6_historical",
            "phase16_first_256_contiguous_dev",
            "phase17_wave1_bounded_60d",
            "genuine_future_observations",
        ],
        "device": device,
        "library": support,
        "lora_ranks": rank_rows,
        "context_screen": [_strip_predictions(row) for row in context_rows],
        "context_promoted": promote_context,
        "zero_shot": _publish(zero_record),
        "personal_calibration": _publish(calibration),
        "personal_residual": _publish(residual),
        "size_curve": [_publish(row) for row in size_results],
        "budget_curve": [_publish(row) for row in budget_rows],
        "full_operating_point": [_publish(row) for row in full_rows],
        "recent_history": _publish(recent_record),
        "context_promotion": _publish(context_promotion),
        "winner_small": None if winner is None else _publish(winner),
        "promoted_size": promoted,
        "promoted_steps": promoted_steps,
        "profile_120m": profile,
        "lora_120m": _publish(lora_120),
        "forecast_caches": cache_report,
        "coverage_pools": {
            "fit": coverage_report(
                fit["origins"],
                context_steps=CONTROL_CONTEXT,
                observed=fit["observed"],
            ),
            "val": coverage_report(
                val["origins"],
                context_steps=CONTROL_CONTEXT,
                observed=val["observed"],
            ),
            "dev_eval": _coverage(dev, dev_rows, CONTROL_CONTEXT),
            "holdout": coverage_report(
                holdout["origins"],
                context_steps=CONTROL_CONTEXT,
                observed=holdout["observed"],
            ),
        },
        "stage_seconds": stages,
        "notes": notes,
        "protected_caches_unchanged": True,
        "sampler": "linspace_stratified_temporal_v1",
        "control": {
            "context": CONTROL_CONTEXT,
            "steps": CONTROL_STEPS,
            "batch_size": BATCH,
            "full_lr": FULL_LR,
            "lora_lr": LORA_LR,
            "sampling": "stratified across fit history",
        },
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    named = {key: value for key, value in stages.items()}
    summary["bottleneck_stage"] = (
        max(named, key=lambda name: named[name]) if named else ""
    )
    atomic_json(report_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _load_saved(repo: str, revision: str, artifact: Path | None) -> Any:
    """Load a base checkpoint, a full fine-tune, or a PEFT adapter."""
    import torch
    from chronos import BaseChronosPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if artifact is not None and (artifact / "adapter_config.json").exists():
        pipe = _load_pipeline(repo, revision)
        from peft import PeftModel

        pipe.model = PeftModel.from_pretrained(pipe.model, str(artifact))
        return pipe
    if artifact is not None and artifact.exists():
        return BaseChronosPipeline.from_pretrained(
            str(artifact), device_map=device, dtype=torch.float32
        )
    return _load_pipeline(repo, revision)


def _write_winner_caches(
    *,
    cache: ProvenanceCache,
    source_fingerprint: str,
    winner: dict[str, Any] | None,
    zero_hash: str,
    dev: dict[str, np.ndarray],
    holdout: dict[str, np.ndarray],
    model_context: int,
    lora_120: dict[str, Any] | None = None,
    tables: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dev and holdout forecasts for zero-shot and the winning adapter.

    Holdout rows are scored only after the winner is already chosen.
    """
    jobs: list[dict[str, Any]] = []
    specs: list[dict[str, Any]] = [
        {
            "name": "chronos2_small_zero_shot",
            "repo": "autogluon/chronos-2-small",
            "revision": CHRONOS2_SMALL_REVISION,
            "artifact": None,
            "weight_hash": zero_hash,
            "context": CONTROL_CONTEXT,
            "batch_size": BATCH,
        }
    ]
    if winner and winner.get("artifact") and winner.get("status") == "complete":
        specs.append(
            {
                "name": str(winner["name"]),
                "repo": "autogluon/chronos-2-small",
                "revision": CHRONOS2_SMALL_REVISION,
                "artifact": ROOT / str(winner["artifact"]),
                "weight_hash": str(winner.get("model_artifact_hash") or ""),
                "context": int(winner.get("context_length") or CONTROL_CONTEXT),
                "batch_size": int(winner.get("batch_size") or BATCH),
            }
        )
    if (
        lora_120
        and lora_120.get("artifact")
        and lora_120.get("status") == "complete"
        and lora_120.get("weight_update")
    ):
        specs.append(
            {
                "name": str(lora_120["name"]),
                "repo": "amazon/chronos-2",
                "revision": CHRONOS2_120M_REVISION,
                "artifact": ROOT / str(lora_120["artifact"]),
                "weight_hash": str(lora_120.get("model_artifact_hash") or ""),
                "context": int(
                    lora_120.get("context_length") or CONTROL_CONTEXT
                ),
                "batch_size": 1,
            }
        )
    for spec in specs:
        name = str(spec["name"])
        pipe = _load_saved(
            str(spec["repo"]),
            str(spec["revision"]),
            spec["artifact"],
        )
        weight_hash = str(spec["weight_hash"])
        for split_name, block in (("dev", dev), ("holdout", holdout)):
            context = int(spec["context"])
            if block["history"].shape[1] != context:
                if tables is None:
                    raise RuntimeError(
                        "Longer-context caches need the source tables."
                    )
                block = _build_split(tables, block["origins"], context)
            rows = np.arange(block["origins"].size, dtype=np.int64)
            fields = forecast_provenance_fields(
                source_fingerprint=source_fingerprint,
                origins=block["origins"],
                model_hash=weight_hash,
                revision=str(spec["revision"]),
                context_length=context,
                config={
                    "name": name,
                    "split": split_name,
                    "quantiles": [0.05, 0.5, 0.95],
                },
            )
            record = ProvenanceRecord(**fields, artifact_role="predictions")
            existing = cache.get_array(record)
            if existing is not None:
                low = np.asarray(existing[..., 0], dtype=np.float32)
                point = np.asarray(existing[..., 1], dtype=np.float32)
                high = np.asarray(existing[..., 2], dtype=np.float32)
                key = record.cache_key()
            else:
                point, low, high, _note = predict_rows(
                    pipe,
                    block["history"],
                    block["observed"],
                    rows,
                    context,
                    int(spec["batch_size"]),
                )
                stacked = np.stack([low, point, high], axis=-1).astype(
                    np.float32
                )
                key = cache.put_array(
                    record,
                    stacked,
                    immutable=True,
                    channel_names=("q05", "q50", "q95"),
                )
                del stacked
            scores = _scores(block["labels"], point)
            jobs.append(
                {
                    "name": name,
                    "split": split_name,
                    "cache_key": key,
                    "n": int(rows.size),
                    "mae_60": mae60(scores),
                    "context_check": consumed_context_report(
                        int(spec["context"]), model_context
                    ),
                }
            )
            del point, low, high, existing
            cleanup_cuda()
        del pipe
        cleanup_cuda()
    return {"entries": jobs, "holdout_used_for_selection": False}


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        cleanup_cuda()
