"""Phase 1.8C and 1.8D training on the Wave 1 tensors.

Histories change only the train-split rows. Calibration and the stride-1
holdout stay fixed. Checkpoints and predictions stay under models_local
and data_local. This module does not switch models in a live loop.
"""

from __future__ import annotations

import gc
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml_research.config import Phase1Config
from ml_research.ingest import load_processed_tables
from ml_research.manifest import sha256_file
from ml_research.phase16.gpu_run import GpuRun
from ml_research.phase16.screen_data import candidate_origins, recency_weights
from ml_research.phase17.lightgbm_trajectories import _save_models
from ml_research.phase17.neural_objectives import curve_diagnosis
from ml_research.phase17.neural_trainer import TrainConfig, amp_status
from ml_research.phase17.provenance_cache import (
    ProvenanceRecord,
    current_dependency_versions,
    hash_ordered_origins,
)
from ml_research.phase17.sequence_contract import channel_names_for
from ml_research.phase17.typed_channels import (
    build_model,
    parameter_count,
    roles_for,
)
from ml_research.phase18.artifacts import (
    load_checkpoint,
    save_checkpoint,
    write_prediction,
)
from ml_research.phase18.cache_contract import CorruptArtifactError
from ml_research.phase18.cohorts import (
    Cohort,
    cohort_from_origins,
    diversity,
    fixed_subsample,
    history_rows,
    inner_fit_validation,
    rows_overlap,
)
from ml_research.phase18.labels import trajectory_targets
from ml_research.phase18.lightgbm_broad import (
    blend_recent,
    fit_retained_ensemble,
    masked_feature_contracts,
)
from ml_research.phase18.masking import (
    SCENARIOS,
    apply_scenario,
    context_dropout,
)
from ml_research.phase18.materialize import write_chunked_sequences
from ml_research.phase18.metrics import (
    dropout_helps_missingness,
    endpoint_metrics,
    mae_of,
    mean_width,
    missing_width_correlation,
    path_metrics,
    promote_sensitivity,
    select_eligible,
)
from ml_research.phase18.plan import (
    epoch_budget,
    lightgbm_jobs,
    neural_jobs,
    patchtst_jobs,
)
from ml_research.phase18.public_report import public_summary, render_report
from ml_research.phase18.sequence_builder import IndexedSequenceBuilder
from ml_research.phase18.specs import SHORT_INDICES, spec_for
from ml_research.phase18.train_loop import (
    channel_stats_chunked,
    fit_windows,
    head_targets,
    predict_absolute,
)
from ml_research.privacy import assert_private_output_path, scan_staged_or_file
from ml_research.provenance import compute_dataset_fingerprint
from ml_research.regimes import classify_cutoffs_by_regime

DOC_NAME = "29_PHASE1_8CD_BROADER_TRAINING_AND_ROBUSTNESS.md"
REVISION = "phase18_wave2_v1"
OBS_NAMES = (
    "glucose_observed",
    "hr_observed",
    "steps_observed",
    "sleep_observed",
    "workout_observed",
    "active_energy_observed",
)


class Prep:
    """In-memory handles. Arrays stay on the private cache."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.tables: dict[str, Any] = {}
        self.origins = np.empty(0, dtype=np.int64)
        self.cohort: Cohort | None = None
        self.targets = np.empty((0, 48), dtype=np.float64)
        self.contextual: np.ndarray | None = None
        self.cgm: np.ndarray | None = None
        self.fingerprint = ""
        self.versions: dict[str, str] = {}
        self.origin_glucose: np.ndarray | None = None
        self.cal_subsample = np.empty(0, dtype=np.int64)
        self.hold_subsample = np.empty(0, dtype=np.int64)
        self.survey: dict[str, Any] = {}
        self.frames: dict[int, Any] = {}


def _log(message: str) -> None:
    print(message, flush=True)


def _clean(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    text = text.replace("\\", "/")
    text = re.sub(r"[A-Za-z]:/Users/[^/]+", "<user>", text)
    text = re.sub(r"/Users/[^/]+", "<user>", text)
    return text[:400]


def _digest(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _run_dir(root: Path, run_id: str) -> Path:
    dest = root / "models_local" / "phase18_wave2" / "runs" / run_id
    return assert_private_output_path(dest)


def _pred_dir(root: Path) -> Path:
    dest = root / "data_local" / "cache" / "phase18_wave2" / "predictions"
    return assert_private_output_path(dest)


def _label(job: dict[str, Any]) -> str:
    return (
        f"{job['family']} {job['strategy']} stride {job['stride']} "
        f"context {job['context_length']}"
    )


def prepare(root: Path) -> Prep:
    """Load Wave 1 tensors, verify them, and cache labels and surveys."""
    prep = Prep(root)
    _log("preparing cohort and labels")
    prep.tables = load_processed_tables(root / "data_local" / "processed")
    events = np.asarray(prep.tables["cgm"]["event_utc"], dtype=np.int64)
    prep.origins = candidate_origins(
        events, context_length=288, horizon=48, stride=1
    )
    prep.cohort = cohort_from_origins(prep.origins)
    prep.fingerprint = compute_dataset_fingerprint(prep.tables)
    prep.versions = current_dependency_versions()
    _verify_parent(root, prep)
    prep.targets = _load_targets(root, prep)
    prep.cal_subsample = fixed_subsample(
        prep.cohort.calibration_rows, 8192
    )
    prep.hold_subsample = fixed_subsample(prep.cohort.holdout_rows, 8192)
    prep.survey = _survey(root, prep)
    prep.survey["row_indexes"] = _save_split_indexes(prep)
    _log(
        "cohort train={t} cal={c} holdout={h}".format(
            t=int(prep.cohort.train_rows.size),
            c=int(prep.cohort.calibration_rows.size),
            h=int(prep.cohort.holdout_rows.size),
        )
    )
    return prep


def _verify_parent(root: Path, prep: Prep) -> None:
    cache = root / "data_local" / "cache" / "phase18_sequences"
    coverage = json.loads((cache / "coverage.json").read_text(encoding="utf-8"))
    for key, attr in (("parent", "contextual"), ("cgm_only", "cgm")):
        block = coverage[key]
        path = cache / str(block["relative_array"])
        manifest = json.loads(
            path.with_suffix(".manifest.json").read_text(encoding="utf-8")
        )
        if manifest["ordered_origins_sha256"] != hash_ordered_origins(
            prep.origins
        ):
            raise RuntimeError("Parent origins do not match the tensor.")
        _expect_sha(root, path, str(manifest["content_sha256"]))
        setattr(prep, attr, np.load(path, mmap_mode="r"))
    cohort = prep.cohort
    assert cohort is not None
    hold = np.load(cache / "regimes" / "holdout_5min.npy")
    dev = np.load(cache / "regimes" / "dev.npy")
    if not np.array_equal(hold, cohort.holdout_rows):
        raise RuntimeError("Holdout index drifted from the fixed split.")
    expected_dev = np.flatnonzero((cohort.split == 0) | (cohort.split == 1))
    if not np.array_equal(dev, expected_dev):
        raise RuntimeError("Development index drifted from the fixed split.")


def _expect_sha(root: Path, path: Path, expected: str) -> None:
    """Reuse a checksum when the file size and mtime are unchanged."""
    cache = assert_private_output_path(
        root / "data_local" / "cache" / "phase18_wave2" / "checksums.json"
    )
    stat = path.stat()
    stored: dict[str, Any] = {}
    if cache.exists():
        stored = json.loads(cache.read_text(encoding="utf-8"))
    row = stored.get(path.name)
    same = (
        isinstance(row, dict)
        and row.get("size") == stat.st_size
        and row.get("mtime_ns") == stat.st_mtime_ns
        and row.get("sha256") == expected
    )
    if same:
        _log(f"checksum cached {path.name}")
        return
    _log(f"checking {path.name} checksum")
    digest = sha256_file(path)
    if digest != expected:
        raise CorruptArtifactError("Wave 1 sequence checksum failed.")
    stored[path.name] = {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": digest,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(stored, sort_keys=True), encoding="utf-8")


def _save_split_indexes(prep: Prep) -> dict[str, str]:
    """Write the fixed row indexes once. Predictions follow this order."""
    cohort = prep.cohort
    assert cohort is not None
    keys: dict[str, str] = {}
    pairs = (
        ("calibration", cohort.calibration_rows),
        ("holdout", cohort.holdout_rows),
    )
    for name, rows in pairs:
        record = ProvenanceRecord(
            source_data_fingerprint=prep.fingerprint,
            ordered_origins_sha256=hash_ordered_origins(prep.origins[rows]),
            ordered_origins_count=int(rows.size),
            preprocessing_version="phase18_sequence_v1",
            availability_scenario=f"{name}_rows",
            input_feature_contract="contextual",
            model_artifact_hash="phase18-wave2-row-index",
            checkpoint_revision=REVISION,
            context_length=288,
            forecast_horizon_steps=48,
            forecast_horizon_minutes=240,
            numerical_precision="int64",
            dependency_versions=prep.versions,
            config_hashes={
                "run_id": f"row-index-{name}",
                "strategy": "fixed",
                "stride": "1",
                "seed": "0",
                "scenario": name,
                "role": "phase18_wave2_row_index",
            },
            artifact_role="phase18_wave2_row_index",
        )
        keys[name] = write_prediction(
            _pred_dir(prep.root), record, np.asarray(rows, dtype=np.int64)
        )
    return keys


def _load_targets(root: Path, prep: Prep) -> np.ndarray:
    dest = assert_private_output_path(
        root / "data_local" / "cache" / "phase18_wave2"
    )
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "targets.npy"
    meta = dest / "targets.json"
    origin_hash = hash_ordered_origins(prep.origins)
    if path.exists() and meta.exists():
        stored = json.loads(meta.read_text(encoding="utf-8"))
        if (
            stored.get("origin_hash") == origin_hash
            and stored.get("sha256") == sha256_file(path)
        ):
            return np.load(path)
    _log("building trajectory labels")
    values = np.asarray(
        prep.tables["cgm"]["glucose_mgdl"], dtype=np.float64
    )
    events = np.asarray(prep.tables["cgm"]["event_utc"], dtype=np.int64)
    targets = trajectory_targets(events, values, prep.origins)
    np.save(path, targets.astype(np.float32))
    meta.write_text(
        json.dumps(
            {"origin_hash": origin_hash, "sha256": sha256_file(path)},
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return targets


def _survey(root: Path, prep: Prep) -> dict[str, Any]:
    cohort = prep.cohort
    assert cohort is not None
    cache = root / "data_local" / "cache" / "phase18_sequences" / "regimes"
    overlap = {}
    for name in ("d60", "m3", "m6", "m12"):
        index = np.load(cache / f"{name}.npy")
        overlap[name] = rows_overlap(index, cohort.holdout_rows)
    diversity_table = {}
    for strategy in (
        "recent_60d",
        "recent_3m",
        "recent_6m",
        "recent_12m",
        "full",
        "pretrain_older_60d",
    ):
        for stride in (1, 3, 6):
            rows = history_rows(cohort, strategy, stride)
            item = diversity(prep.origins, rows)
            item["stride"] = stride
            diversity_table[f"{strategy}_s{stride}"] = item
    _log("classifying controller regimes")
    labels = classify_cutoffs_by_regime(prep.origins, prep.tables)
    regimes = _regime_counts(labels, cohort)
    _log("measuring channel availability")
    availability = _availability(prep)
    return {
        "trailing_overlap": overlap,
        "history_diversity": diversity_table,
        "regimes": regimes,
        "availability": availability,
        "n_parent": int(prep.origins.size),
        "n_train": int(cohort.train_rows.size),
        "n_calibration": int(cohort.calibration_rows.size),
        "n_holdout": int(cohort.holdout_rows.size),
    }


def _regime_counts(labels: np.ndarray, cohort: Cohort) -> dict[str, Any]:
    masks = _group_masks(cohort)
    out: dict[str, Any] = {}
    for name, mask in masks.items():
        chosen = labels[mask]
        keys, counts = np.unique(chosen, return_counts=True)
        out[name] = {
            str(key): int(count) for key, count in zip(keys, counts)
        }
    return out


def _group_masks(cohort: Cohort) -> dict[str, np.ndarray]:
    age = cohort.age_days
    train = cohort.split == 0
    return {
        "recent_60d": train & (age <= 60.0),
        "recent_3m": train & (age <= 91.0),
        "recent_6m": train & (age <= 182.0),
        "recent_12m": train & (age <= 365.0),
        "full_train": train,
        "calibration": cohort.split == 1,
        "holdout": cohort.split == 2,
    }


def _availability(prep: Prep) -> dict[str, Any]:
    cohort = prep.cohort
    source = prep.contextual
    assert cohort is not None and source is not None
    names = channel_names_for("contextual")
    columns = [names.index(name) for name in OBS_NAMES]
    masks = _group_masks(cohort)
    sums = {name: np.zeros(len(OBS_NAMES)) for name in masks}
    counts = {name: 0 for name in masks}
    for start in range(0, source.shape[0], 8192):
        stop = min(source.shape[0], start + 8192)
        block = np.asarray(source[start:stop][:, :, columns])
        origin = block[:, -1, :] > 0.5
        for name, mask in masks.items():
            local = mask[start:stop]
            if not np.any(local):
                continue
            sums[name] += origin[local].sum(axis=0)
            counts[name] += int(np.sum(local))
    table = {}
    keys = (
        "glucose_origin",
        "hr_origin",
        "steps_origin",
        "sleep_origin",
        "workout_origin",
        "active_energy_origin",
    )
    for name, count in counts.items():
        row: dict[str, Any] = {"n_windows": count}
        rates = sums[name] / max(count, 1)
        for key, rate in zip(keys, rates):
            row[key] = round(float(rate), 4)
        table[name] = row
    return table


def run_wave2(
    root: Path,
    *,
    stage: str = "all",
    doc_path: Path | None = None,
    handoff_path: Path | None = None,
    protected_unchanged: bool = False,
) -> dict[str, Any]:
    """Run the requested stage. Finished jobs are not refit."""
    started = time.perf_counter()
    prep = prepare(root)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp = amp_status(device)
    mode = str(amp["mode"])
    _log(f"device={device.type} amp={mode}")
    if stage in {"all", "neural"}:
        for job in neural_jobs():
            if int(job["context_length"]) != 288:
                continue
            _execute_neural(prep, job, device, mode)
    if stage in {"all", "context"}:
        _build_contexts(prep)
        for job in neural_jobs():
            if int(job["context_length"]) == 288:
                continue
            _execute_neural(prep, job, device, mode)
        for job in patchtst_jobs():
            _execute_neural(prep, job, device, mode)
        _score_context_match(prep, device, mode)
    if stage in {"all", "robust"}:
        _robustness(prep, device, mode)
    if stage in {"all", "lightgbm"}:
        _lightgbm(prep)
    summary = _assemble(prep, time.perf_counter() - started)
    summary["protected_unchanged"] = protected_unchanged
    _write_outputs(root, summary, doc_path, handoff_path)
    return summary


def _execute_neural(
    prep: Prep,
    job: dict[str, Any],
    device: torch.device,
    amp: str,
) -> None:
    dest = _run_dir(prep.root, job["run_id"])
    marker = dest / "complete.json"
    digest = _digest(job)
    if marker.exists():
        stored = json.loads(marker.read_text(encoding="utf-8"))
        resumed = (
            stored.get("config_sha256") == digest
            and stored.get("status") == "complete"
        )
        if resumed:
            _log(f"resume {job['run_id']}")
            return
    _log(f"start {job['run_id']}")
    try:
        if job.get("adaptation"):
            record = _run_adaptation(prep, job, device, amp, dest)
        else:
            record = _run_standard(prep, job, device, amp, dest)
        record["status"] = "complete"
        record["config_sha256"] = digest
    except ValueError as exc:
        record = _failure(job, exc, digest)
        if "too small" in record["error"] or "Purge removed" in record["error"]:
            record["status"] = "insufficient"
        _log(f"failed {job['run_id']} {record['error']}")
    except Exception as exc:
        record = _failure(job, exc, digest)
        _log(f"failed {job['run_id']} {record['error']}")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        json.dumps(_plain(record), sort_keys=True, default=_json),
        encoding="utf-8",
    )
    gc.collect()


def _failure(
    job: dict[str, Any], exc: BaseException, digest: str
) -> dict[str, Any]:
    return {
        "run_id": job["run_id"],
        "run_label": _label(job),
        "family": job["family"],
        "role": job["role"],
        "strategy": job["strategy"],
        "stride": job["stride"],
        "status": "error",
        "error": _clean(exc),
        "config_sha256": digest,
        "eligible": False,
    }


def _plain(record: dict[str, Any]) -> dict[str, Any]:
    hidden = {"net", "stats", "info", "frozen_target"}
    return {key: value for key, value in record.items() if key not in hidden}


def _frame_for(prep: Prep, job: dict[str, Any]) -> dict[str, Any]:
    context = int(job["context_length"])
    if context == 288:
        if job["contract"] == "contextual":
            source = prep.contextual
        else:
            source = prep.cgm
        if source is None:
            raise RuntimeError("Wave 1 tensor is not open.")
        return {
            "values": source,
            "targets": prep.targets,
            "locator": None,
        }
    frame = prep.frames.get(context)
    if frame is None:
        raise RuntimeError(f"Context {context} cache was not built.")
    return frame


def _local(frame: dict[str, Any], parent_rows: np.ndarray) -> np.ndarray:
    locator = frame["locator"]
    if locator is None:
        return np.asarray(parent_rows, dtype=np.int64)
    local = locator[np.asarray(parent_rows, dtype=np.int64)]
    if np.any(local < 0):
        raise RuntimeError("Context cache is missing an origin.")
    return local


def _eval_rows(
    prep: Prep, job: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    cohort = prep.cohort
    assert cohort is not None
    if job["role"] == "context_length":
        return prep.cal_subsample, prep.hold_subsample
    return cohort.calibration_rows, cohort.holdout_rows


def _run_standard(
    prep: Prep,
    job: dict[str, Any],
    device: torch.device,
    amp: str,
    dest: Path,
) -> dict[str, Any]:
    cohort = prep.cohort
    assert cohort is not None
    frame = _frame_for(prep, job)
    parent = history_rows(cohort, str(job["strategy"]), int(job["stride"]))
    fit_parent, val_parent = inner_fit_validation(parent, prep.origins)
    return _fit_and_score(
        prep,
        job,
        frame,
        fit_parent,
        val_parent,
        device,
        amp,
        dest,
        frozen_stats=None,
        frozen_target=None,
        net=None,
    )


def _run_adaptation(
    prep: Prep,
    job: dict[str, Any],
    device: torch.device,
    amp: str,
    dest: Path,
) -> dict[str, Any]:
    cohort = prep.cohort
    assert cohort is not None
    frame = _frame_for(prep, job)
    older = history_rows(cohort, "pretrain_older_60d", int(job["stride"]))
    recent = history_rows(cohort, "recent_60d", int(job["stride"]))
    fit_old, val_old = inner_fit_validation(older, prep.origins)
    fit_new, val_new = inner_fit_validation(recent, prep.origins)
    if rows_overlap(fit_old, fit_new):
        raise RuntimeError("Adaptation fit sets overlap.")
    pre_job = dict(job)
    pre_job["learning_rate"] = job["learning_rate"]
    pre = _fit_and_score(
        prep,
        pre_job,
        frame,
        fit_old,
        val_old,
        device,
        amp,
        dest / "pretrain",
        frozen_stats=None,
        frozen_target=None,
        net=None,
        score=False,
    )
    adapt_job = dict(job)
    adapt_job["learning_rate"] = float(job["learning_rate"]) * 0.3
    adapt_job["force_epochs"] = 4
    adapt_job["patience"] = 2
    record = _fit_and_score(
        prep,
        adapt_job,
        frame,
        fit_new,
        val_new,
        device,
        amp,
        dest,
        frozen_stats=pre["stats"],
        frozen_target=pre["frozen_target"],
        net=pre["net"],
    )
    record["pretrain_diversity"] = diversity(prep.origins, fit_old)
    record["adaptation_lr"] = adapt_job["learning_rate"]
    return record


def _fit_and_score(
    prep: Prep,
    job: dict[str, Any],
    frame: dict[str, Any],
    fit_parent: np.ndarray,
    val_parent: np.ndarray,
    device: torch.device,
    amp: str,
    dest: Path,
    *,
    frozen_stats: list[dict[str, Any]] | None,
    frozen_target: tuple[float, float] | None,
    net: torch.nn.Module | None,
    score: bool = True,
) -> dict[str, Any]:
    names = channel_names_for(str(job["contract"]))
    if int(job["context_length"]) != 288:
        names = channel_names_for("contextual")
    roles = roles_for(names)
    fit_local = _local(frame, fit_parent)
    val_local = _local(frame, val_parent)
    stats = frozen_stats or _cached_stats(
        prep, frame["values"], fit_local, roles, int(job["context_length"]), job
    )
    emitted = (
        SHORT_INDICES if job["target_mode"] == "delta" else tuple(range(48))
    )
    origin = None
    if job["target_mode"] == "delta":
        origin = _delta_origin(prep, frame)
    targets = head_targets(frame["targets"], emitted, origin=origin)
    spec = spec_for(str(job["architecture"]), int(job["context_length"]))
    if spec.horizon != len(emitted):
        raise RuntimeError("Head width does not match the emitted steps.")
    if net is None:
        model = build_model(spec)
    else:
        model = net
    max_epochs, patience = epoch_budget(int(fit_local.size), job)
    if job.get("patience") is not None:
        patience = int(job["patience"])
    config = TrainConfig(
        seed=int(job["seed"]),
        max_epochs=max_epochs,
        patience=patience,
        batch_size=int(job["batch_size"]),
        learning_rate=float(job["learning_rate"]),
        weight_decay=float(job["weight_decay"]),
        loss="pinball",
    )
    row_weights = _row_weights(prep, frame, job)
    augment = context_dropout if job.get("dropout_augment") else None
    with GpuRun(int(fit_local.size)) as gpu:
        model, info = fit_windows(
            model,
            frame["values"],
            names,
            roles,
            stats,
            targets,
            fit_local,
            val_local,
            config,
            np.ones(len(emitted), dtype=np.float32),
            int(job["context_length"]),
            device=device,
            amp=amp,
            row_weights=row_weights,
            augment=augment,
            frozen_target=frozen_target,
        )
    weight_hash = save_checkpoint(
        dest / "model.pt",
        model,
        _sidecar(job, spec, info, stats, names),
    )
    result: dict[str, Any] = {
        "net": model,
        "stats": stats,
        "frozen_target": (info["target_center"], info["target_scale"]),
        "info": info,
        "weight_sha256": weight_hash,
        "runtime_sec": gpu.record.get("runtime_sec"),
        "peak_allocated_mb": gpu.record.get("peak_allocated_mb"),
    }
    if not score:
        return result
    cal_rows, hold_rows = _eval_rows(prep, job)
    scored = _score_rows(
        prep,
        job,
        frame,
        model,
        names,
        roles,
        stats,
        info,
        emitted,
        fit_parent,
        cal_rows,
        hold_rows,
        device,
        weight_hash,
    )
    result.update(scored)
    result.update(_identity(job, spec, info, fit_parent, prep))
    result["weight_sha256"] = weight_hash
    result["runtime_sec"] = gpu.record.get("runtime_sec")
    result["peak_allocated_mb"] = gpu.record.get("peak_allocated_mb")
    return result


def _identity(
    job: dict[str, Any],
    spec: Any,
    info: dict[str, Any],
    fit_parent: np.ndarray,
    prep: Prep,
) -> dict[str, Any]:
    diagnosis = None
    train_mae = mae_of(info.get("train_subsample_score"))
    cal_mae = mae_of(info.get("calibration_score"))
    if train_mae is not None and cal_mae is not None:
        diagnosis = curve_diagnosis(
            info["curve"],
            train_mae,
            cal_mae,
            bool(info["stopped_early"]),
            int(info["epochs_ran"]),
            int(info["max_epochs"]),
        )
    return {
        "run_id": job["run_id"],
        "run_label": _label(job),
        "family": job["family"],
        "role": job["role"],
        "strategy": job["strategy"],
        "stride": int(job["stride"]),
        "context_length": int(job["context_length"]),
        "eligible": bool(job["eligible"]),
        "parameter_count": int(parameter_count(spec)),
        "epochs_ran": int(info["epochs_ran"]),
        "stopped_early": bool(info["stopped_early"]),
        "diversity": diversity(prep.origins, fit_parent),
        "fit_diagnosis": diagnosis,
        "augmented_batches": int(info.get("augmented_batches", 0)),
    }


def _score_rows(
    prep: Prep,
    job: dict[str, Any],
    frame: dict[str, Any],
    model: torch.nn.Module,
    names: tuple[str, ...],
    roles: tuple[Any, ...],
    stats: list[dict[str, Any]],
    info: dict[str, Any],
    emitted: tuple[int, ...],
    fit_parent: np.ndarray,
    cal_rows: np.ndarray,
    hold_rows: np.ndarray,
    device: torch.device,
    weight_hash: str,
) -> dict[str, Any]:
    sample = fixed_subsample(fit_parent, 2048)
    train_pred, _quant = _predict(
        model, frame, names, roles, stats, info, emitted, sample, device, job
    )
    train_score = _pack_score(prep.targets[sample], train_pred)
    cal_pred, _cal_q = _predict(
        model, frame, names, roles, stats, info, emitted, cal_rows, device, job
    )
    hold_pred, hold_q = _predict(
        model, frame, names, roles, stats, info, emitted, hold_rows, device, job
    )
    cal_score = _pack_score(prep.targets[cal_rows], cal_pred)
    hold_score = _pack_score(prep.targets[hold_rows], hold_pred)
    info["train_subsample_score"] = train_score
    info["calibration_score"] = cal_score
    paths = _store_split(
        prep, job, "calibration", cal_rows, cal_pred, weight_hash, None
    )
    paths.update(
        _store_split(
            prep,
            job,
            "holdout",
            hold_rows,
            hold_pred,
            weight_hash,
            hold_q if job.get("eligible") else None,
        )
    )
    return {
        "calibration": cal_score,
        "holdout": hold_score,
        "train_subsample": train_score,
        "paths": paths,
    }


def _predict(
    model: torch.nn.Module,
    frame: dict[str, Any],
    names: tuple[str, ...],
    roles: tuple[Any, ...],
    stats: list[dict[str, Any]],
    info: dict[str, Any],
    emitted: tuple[int, ...],
    parent_rows: np.ndarray,
    device: torch.device,
    job: dict[str, Any],
    transform: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    local = _local(frame, parent_rows)
    return predict_absolute(
        model,
        frame["values"],
        local,
        names,
        roles,
        stats,
        info,
        emitted,
        int(job["context_length"]),
        device=device,
        delta=job["target_mode"] == "delta",
        batch_size=max(64, int(job.get("batch_size") or 256)),
        transform=transform,
    )


def _pack_score(truth: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    return {
        "path": path_metrics(truth, pred),
        "endpoints": endpoint_metrics(truth, pred),
    }


def _store_split(
    prep: Prep,
    job: dict[str, Any],
    split_name: str,
    parent_rows: np.ndarray,
    values: np.ndarray,
    weight_hash: str,
    quantiles: np.ndarray | None,
) -> dict[str, str]:
    origins = prep.origins[parent_rows]
    record = _record(
        prep,
        job,
        origins,
        weight_hash,
        f"{split_name}_full",
        "phase18_wave2_prediction",
    )
    key = write_prediction(_pred_dir(prep.root), record, values)
    out = {f"{split_name}_prediction": key}
    if quantiles is not None:
        q_record = record.replace(
            artifact_role="phase18_wave2_quantiles",
            availability_scenario=f"{split_name}_quantiles",
        )
        out[f"{split_name}_quantiles"] = write_prediction(
            _pred_dir(prep.root), q_record, quantiles
        )
    return out


def _record(
    prep: Prep,
    job: dict[str, Any],
    origins: np.ndarray,
    weight_hash: str,
    scenario: str,
    role: str,
) -> ProvenanceRecord:
    return ProvenanceRecord(
        source_data_fingerprint=prep.fingerprint,
        ordered_origins_sha256=hash_ordered_origins(origins),
        ordered_origins_count=int(len(origins)),
        preprocessing_version="phase18_sequence_v1",
        availability_scenario=scenario,
        input_feature_contract=str(job["contract"]),
        model_artifact_hash=weight_hash,
        checkpoint_revision=REVISION,
        context_length=int(job["context_length"]),
        forecast_horizon_steps=48,
        forecast_horizon_minutes=240,
        numerical_precision="float32",
        dependency_versions=prep.versions,
        config_hashes={
            "run_id": str(job["run_id"]),
            "strategy": str(job["strategy"]),
            "stride": str(job["stride"]),
            "seed": str(job["seed"]),
            "scenario": scenario,
            "role": role,
        },
        artifact_role=role,
    )


def _sidecar(
    job: dict[str, Any],
    spec: Any,
    info: dict[str, Any],
    stats: list[dict[str, Any]],
    names: tuple[str, ...],
) -> dict[str, Any]:
    curve = [
        {
            "epoch": int(row["epoch"]),
            "train_loss": float(row["train_loss"]),
            "val_loss": float(row["val_loss"]),
        }
        for row in info["curve"]
    ]
    plain_stats = [
        {
            "center": float(row["center"]),
            "scale": float(row["scale"]),
            "method": str(row["method"]),
        }
        for row in stats
    ]
    return {
        "run_id": job["run_id"],
        "spec": spec.as_dict(),
        "names": list(names),
        "curve": curve,
        "channel_stats": plain_stats,
        "target_center": float(info["target_center"]),
        "target_scale": float(info["target_scale"]),
        "amp": str(info["amp"]),
        "epochs_ran": int(info["epochs_ran"]),
        "stopped_early": bool(info["stopped_early"]),
    }


def _cached_stats(
    prep: Prep,
    source: np.ndarray,
    rows: np.ndarray,
    roles: tuple[Any, ...],
    context: int,
    job: dict[str, Any],
) -> list[dict[str, Any]]:
    digest = hashlib.sha256(
        np.ascontiguousarray(rows, dtype=np.int64).tobytes()
    ).hexdigest()
    dest = assert_private_output_path(
        prep.root / "data_local" / "cache" / "phase18_wave2" / "stats"
    )
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{digest}_{context}_{job['contract']}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    stats = channel_stats_chunked(source, rows, roles, context)
    plain = [
        {
            "center": float(row["center"]),
            "scale": float(row["scale"]),
            "method": str(row["method"]),
        }
        for row in stats
    ]
    path.write_text(json.dumps(plain), encoding="utf-8")
    return plain


def _row_weights(
    prep: Prep, frame: dict[str, Any], job: dict[str, Any]
) -> np.ndarray | None:
    if job.get("loss_reduction") != "per_row":
        return None
    age = np.maximum(prep.cohort.age_days, 0.0) if prep.cohort else None
    if age is None:
        return None
    if job.get("row_weighting") == "recency":
        parent = recency_weights(age)
    else:
        parent = np.ones(prep.origins.shape[0], dtype=np.float32)
    if frame["locator"] is None:
        return parent.astype(np.float32)
    return parent[frame["parent"]].astype(np.float32)


def _delta_origin(prep: Prep, frame: dict[str, Any]) -> np.ndarray:
    if prep.origin_glucose is None:
        names = channel_names_for("contextual")
        assert prep.contextual is not None
        _log("locating origin glucose")
        prep.origin_glucose = _origin_glucose(prep.contextual, names)
    if frame["locator"] is None:
        return prep.origin_glucose
    return prep.origin_glucose[frame["parent"]]


def _origin_glucose(source: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    glucose_at = names.index("glucose")
    flag_at = names.index("glucose_observed")
    out = np.full(source.shape[0], np.nan, dtype=np.float64)
    for start in range(0, source.shape[0], 8192):
        stop = min(source.shape[0], start + 8192)
        block = np.asarray(source[start:stop][:, :, [glucose_at, flag_at]])
        glucose = block[:, :, 0]
        observed = (block[:, :, 1] > 0.5) & np.isfinite(glucose)
        reversed_obs = observed[:, ::-1]
        has = reversed_obs.any(axis=1)
        last = observed.shape[1] - 1 - np.argmax(reversed_obs, axis=1)
        rows = np.flatnonzero(has)
        out[start + rows] = glucose[rows, last[rows]]
    return out


def _build_contexts(prep: Prep) -> None:
    cohort = prep.cohort
    assert cohort is not None
    rows_96 = [cohort.calibration_rows, cohort.holdout_rows]
    for job in patchtst_jobs():
        rows_96.append(
            history_rows(cohort, str(job["strategy"]), int(job["stride"]))
        )
    rows_144 = [
        history_rows(cohort, "recent_60d", 1),
        prep.cal_subsample,
        prep.hold_subsample,
    ]
    builder = IndexedSequenceBuilder(prep.tables)
    prep.frames[96] = _materialize(prep, 96, _unique(rows_96), builder)
    prep.frames[144] = _materialize(prep, 144, _unique(rows_144), builder)


def _unique(parts: list[np.ndarray]) -> np.ndarray:
    return np.unique(np.concatenate(parts)).astype(np.int64)


def _materialize(
    prep: Prep,
    context: int,
    parent_rows: np.ndarray,
    builder: IndexedSequenceBuilder,
) -> dict[str, Any]:
    dest = assert_private_output_path(
        prep.root / "data_local" / "cache" / "phase18_wave2_context"
    )
    _log(f"materializing context {context} rows={parent_rows.size}")
    written = write_chunked_sequences(
        prep.tables,
        prep.origins[parent_rows],
        dest,
        contract="contextual",
        context_len=context,
        regime=f"wave2_context_{context}",
        chunk_rows=2048,
        builder=builder,
    )
    values = np.load(dest / f"{written['cache_key']}.mmap", mmap_mode="r")
    index_path = dest / f"{written['cache_key']}.parent.npy"
    if index_path.exists():
        saved = np.load(index_path)
        if not np.array_equal(saved, parent_rows):
            raise RuntimeError("Context parent index does not match.")
    else:
        np.save(index_path, parent_rows)
    locator = np.full(prep.origins.shape[0], -1, dtype=np.int64)
    locator[parent_rows] = np.arange(parent_rows.size)
    return {
        "values": values,
        "targets": prep.targets[parent_rows],
        "locator": locator,
        "parent": parent_rows,
        "cache_key": written["cache_key"],
    }


def _score_context_match(prep: Prep, device: torch.device, amp: str) -> None:
    """Score the trained 288-step 60-day model on the shared subsample."""
    del amp
    matches = [
        job
        for job in neural_jobs()
        if job["role"] == "history"
        and job["strategy"] == "recent_60d"
        and job["stride"] == 1
        and job["architecture"] == "lstm_contextual"
        and job["context_length"] == 288
        and not job["adaptation"]
        and not job["dropout_augment"]
    ]
    if not matches:
        return
    job = dict(matches[0])
    job["role"] = "context_length"
    job["run_id"] = job["run_id"] + "-subsample"
    dest = _run_dir(prep.root, matches[0]["run_id"])
    marker = _run_dir(prep.root, job["run_id"]) / "complete.json"
    if marker.exists():
        return
    checkpoint = dest / "model.pt"
    if not checkpoint.exists():
        return
    spec = spec_for("lstm_contextual", 288)
    model = build_model(spec)
    sidecar = load_checkpoint(checkpoint, model)
    frame = _frame_for(prep, matches[0])
    names = channel_names_for("contextual")
    roles = roles_for(names)
    info = {
        "target_center": sidecar["target_center"],
        "target_scale": sidecar["target_scale"],
        "amp": sidecar["amp"],
        "curve": sidecar["curve"],
        "epochs_ran": sidecar["epochs_ran"],
        "stopped_early": sidecar["stopped_early"],
        "max_epochs": sidecar["epochs_ran"],
    }
    fake = dict(job)
    fake["target_mode"] = "absolute"
    fake["context_length"] = 288
    fake["eligible"] = False
    cal_pred, _q = _predict(
        model,
        frame,
        names,
        roles,
        sidecar["channel_stats"],
        info,
        tuple(range(48)),
        prep.cal_subsample,
        device,
        fake,
    )
    hold_pred, _h = _predict(
        model,
        frame,
        names,
        roles,
        sidecar["channel_stats"],
        info,
        tuple(range(48)),
        prep.hold_subsample,
        device,
        fake,
    )
    record = _identity(fake, spec, info, prep.cal_subsample, prep)
    record["calibration"] = _pack_score(
        prep.targets[prep.cal_subsample], cal_pred
    )
    record["holdout"] = _pack_score(
        prep.targets[prep.hold_subsample], hold_pred
    )
    record["status"] = "complete"
    record["config_sha256"] = _digest(fake)
    record["note"] = "same 60-day weights, shared context subsample"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")


def _robustness(prep: Prep, device: torch.device, amp: str) -> None:
    del amp
    dest = assert_private_output_path(
        prep.root / "data_local" / "reports" / "phase18_wave2"
    )
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "robustness.json"
    if path.exists():
        _log("resume robustness")
        return
    strategy = _robust_strategy(prep.root)
    if strategy is None:
        _log("robustness skipped; contextual runs are missing")
        return
    _log(f"robustness on {strategy}")
    cohort = prep.cohort
    assert cohort is not None
    rows = np.concatenate(
        [cohort.calibration_rows, cohort.holdout_rows]
    )
    n_cal = int(cohort.calibration_rows.size)
    names = channel_names_for("contextual")
    block: dict[str, Any] = {
        "strategy": strategy,
        "scenarios": list(SCENARIOS),
        "calibration_mae": {},
        "holdout_mae": {},
        "width_60_calibration": {},
        "live_model_switching": False,
    }
    loaded = {
        "full_context": _load_named(
            prep, "lstm_contextual", strategy, False
        ),
        "context_dropout": _load_named(
            prep, "lstm_contextual_dropout", strategy, True
        ),
    }
    fractions: list[np.ndarray] = []
    for label, bundle in loaded.items():
        if bundle is None:
            continue
        mae_cal: dict[str, float | None] = {}
        mae_hold: dict[str, float | None] = {}
        for scenario in SCENARIOS:
            fractions.clear()

            def _transform(
                packed: np.ndarray,
                scenario: str = scenario,
            ) -> np.ndarray:
                masked = apply_scenario(packed, names, scenario)
                fractions.append(_wearable_gap(masked, names))
                return masked

            pred, quant = _predict(
                bundle["model"],
                bundle["frame"],
                names,
                bundle["roles"],
                bundle["stats"],
                bundle["info"],
                tuple(range(48)),
                rows,
                device,
                bundle["job"],
                transform=_transform,
            )
            cal_score = path_metrics(prep.targets[rows[:n_cal]], pred[:n_cal])
            hold_score = path_metrics(prep.targets[rows[n_cal:]], pred[n_cal:])
            mae_cal[scenario] = cal_score["mae"]
            mae_hold[scenario] = hold_score["mae"]
            width = mean_width(quant[:n_cal, 11, 0], quant[:n_cal, 11, 2])
            block["width_60_calibration"][f"{label}:{scenario}"] = (
                None if width is None else round(width, 3)
            )
            if scenario == "mixed_rows" and label == "full_context":
                gap = np.concatenate(fractions)[:n_cal]
                corr = missing_width_correlation(
                    gap, quant[:n_cal, 11, 2] - quant[:n_cal, 11, 0]
                )
                block["missing_width_correlation"] = (
                    None if corr is None else round(corr, 4)
                )
            _store_split(
                prep,
                bundle["job"],
                f"holdout_{scenario}",
                cohort.holdout_rows,
                pred[n_cal:],
                bundle["weight"],
                quant[n_cal:]
                if scenario
                in {
                    "full",
                    "cgm_only_input",
                    "missing_all_wearables",
                    "extended_gap_6h",
                }
                else None,
            )
        block["calibration_mae"][label] = mae_cal
        block["holdout_mae"][label] = mae_hold
    cgm = _load_named(prep, "lstm_cgm", strategy, False)
    if cgm is not None:
        pred, quant = _predict(
            cgm["model"],
            cgm["frame"],
            channel_names_for("cgm_only"),
            cgm["roles"],
            cgm["stats"],
            cgm["info"],
            tuple(range(48)),
            rows,
            device,
            cgm["job"],
        )
        native_cal = path_metrics(prep.targets[rows[:n_cal]], pred[:n_cal])
        native_hold = path_metrics(prep.targets[rows[n_cal:]], pred[n_cal:])
        cal_map = {name: native_cal["mae"] for name in SCENARIOS}
        hold_map = {name: native_hold["mae"] for name in SCENARIOS}
        cal_map["native"] = native_cal["mae"]
        hold_map["native"] = native_hold["mae"]
        block["calibration_mae"]["cgm_only"] = cal_map
        block["holdout_mae"]["cgm_only"] = hold_map
        width = mean_width(quant[:n_cal, 11, 0], quant[:n_cal, 11, 2])
        block["width_60_calibration"]["cgm_only"] = (
            None if width is None else round(width, 3)
        )
    full = block["calibration_mae"].get("full_context") or {}
    dropped = block["calibration_mae"].get("context_dropout") or {}
    block["dropout_helps_missingness"] = dropout_helps_missingness(
        full,
        dropped,
        full_context_full=full.get("full"),
        full_context_dropout=dropped.get("full"),
    )
    path.write_text(json.dumps(block, sort_keys=True), encoding="utf-8")


def _wearable_gap(packed: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    width = len(names)
    indexes = [
        names.index(name)
        for name in (
            "hr",
            "active_energy",
            "steps",
            "sleep",
            "workout_elapsed_min",
        )
        if name in names
    ]
    masks = packed[:, :, [width + index for index in indexes]]
    return 1.0 - masks.mean(axis=(1, 2))


def _robust_strategy(root: Path) -> str | None:
    for strategy in ("recent_6m", "recent_60d"):
        path = _find_run(
            root, "lstm_contextual", strategy, dropout=False
        )
        if path is not None:
            return strategy
    return None


def _find_run(
    root: Path, family: str, strategy: str, dropout: bool
) -> Path | None:
    base = root / "models_local" / "phase18_wave2" / "runs"
    if not base.exists():
        return None
    for marker in base.glob("*/complete.json"):
        row = json.loads(marker.read_text(encoding="utf-8"))
        if row.get("status") != "complete":
            continue
        if row.get("family") != family or row.get("strategy") != strategy:
            continue
        if int(row.get("stride", 0)) != 1:
            continue
        if int(row.get("context_length", 0)) != 288:
            continue
        if row.get("role") not in {"history", "robustness_train"}:
            continue
        run_id = str(row.get("run_id", ""))
        has_drop = "-drop-" in run_id
        if has_drop != dropout:
            continue
        checkpoint = marker.parent / "model.pt"
        if checkpoint.exists():
            return checkpoint
    return None


def _load_named(
    prep: Prep, family: str, strategy: str, dropout: bool
) -> dict[str, Any] | None:
    path = _find_run(prep.root, family, strategy, dropout)
    if path is None:
        return None
    architecture = "lstm_cgm" if family == "lstm_cgm" else "lstm_contextual"
    contract = "cgm_only" if family == "lstm_cgm" else "contextual"
    job = {
        "run_id": path.parent.name,
        "architecture": architecture,
        "family": family,
        "role": "robustness_eval",
        "strategy": strategy,
        "stride": 1,
        "context_length": 288,
        "contract": contract,
        "target_mode": "absolute",
        "seed": 42,
        "batch_size": 256,
        "eligible": False,
    }
    spec = spec_for(architecture, 288)
    model = build_model(spec)
    sidecar = load_checkpoint(path, model)
    frame = _frame_for(prep, job)
    names = channel_names_for(contract)
    return {
        "model": model,
        "frame": frame,
        "roles": roles_for(names),
        "stats": sidecar["channel_stats"],
        "info": {
            "target_center": sidecar["target_center"],
            "target_scale": sidecar["target_scale"],
            "amp": sidecar["amp"],
        },
        "job": job,
        "weight": str(sidecar.get("weight_sha256", "")),
    }


def _lightgbm(prep: Prep) -> None:
    cohort = prep.cohort
    assert cohort is not None
    jobs = [job for job in lightgbm_jobs() if not job.get("adaptation")]
    parts = [cohort.calibration_rows, cohort.holdout_rows]
    for job in jobs:
        parts.append(
            history_rows(cohort, str(job["strategy"]), int(job["stride"]))
        )
    union = _unique(parts)
    features, names, rates = _feature_cache(prep, union)
    locator = np.full(prep.origins.shape[0], -1, dtype=np.int64)
    locator[union] = np.arange(union.size)
    targets = prep.targets[union]
    stored: dict[str, np.ndarray] = {}
    for job in jobs:
        dest = _run_dir(prep.root, job["run_id"])
        dest.mkdir(parents=True, exist_ok=True)
        marker = dest / "complete.json"
        digest = _digest(job)
        if marker.exists():
            stored_row = json.loads(marker.read_text(encoding="utf-8"))
            pred_path = dest / "union_pred.npy"
            complete = (
                stored_row.get("config_sha256") == digest
                and stored_row.get("status") == "complete"
                and pred_path.exists()
            )
            if complete:
                stored[job["run_id"]] = np.load(pred_path)
                _log(f"resume {job['run_id']}")
                continue
        _log(f"start {job['run_id']}")
        try:
            parent = history_rows(
                cohort, str(job["strategy"]), int(job["stride"])
            )
            fit_parent, val_parent = inner_fit_validation(parent, prep.origins)
            if rows_overlap(fit_parent, val_parent):
                raise RuntimeError("LightGBM fit overlaps its weight rows.")
            started = time.perf_counter()
            fitted = fit_retained_ensemble(
                features[str(job["contract"])],
                targets,
                locator[fit_parent],
                locator[val_parent],
            )
            elapsed = time.perf_counter() - started
            pred = np.asarray(fitted["ensemble"], dtype=np.float32)
            np.save(dest / "union_pred.npy", pred)
            _save_models(
                dest / "models",
                "independent",
                fitted["models"]["independent"],
            )
            record = _lightgbm_record(
                prep, job, pred, locator, fit_parent, elapsed, rates
            )
            record["status"] = "complete"
            record["config_sha256"] = digest
            stored[job["run_id"]] = pred
        except Exception as exc:
            record = {
                "run_id": job["run_id"],
                "run_label": _label(job),
                "family": job["family"],
                "status": "error",
                "error": _clean(exc),
                "eligible": False,
                "config_sha256": digest,
            }
            _log(f"failed {job['run_id']} {record['error']}")
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
    _blend(prep, jobs, stored, locator, union, rates)


def _feature_cache(
    prep: Prep, union: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, list[str]], dict[str, float]]:
    dest = assert_private_output_path(
        prep.root / "data_local" / "cache" / "phase18_wave2" / "lightgbm"
    )
    dest.mkdir(parents=True, exist_ok=True)
    digest = hash_ordered_origins(prep.origins[union])
    marker = dest / "features.json"
    if marker.exists():
        meta = json.loads(marker.read_text(encoding="utf-8"))
        if meta.get("origin_hash") == digest:
            features = {
                "contextual": np.load(dest / "contextual.npy"),
                "cgm_only": np.load(dest / "cgm_only.npy"),
            }
            names = meta["names"]
            return features, names, meta["rates"]
    _log(f"building lightgbm features rows={union.size}")
    features, names, rates = masked_feature_contracts(
        prep.tables, prep.origins[union], Phase1Config()
    )
    np.save(dest / "contextual.npy", features["contextual"])
    np.save(dest / "cgm_only.npy", features["cgm_only"])
    np.save(dest / "union.npy", union)
    marker.write_text(
        json.dumps(
            {"origin_hash": digest, "names": names, "rates": rates},
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return features, names, rates


def _lightgbm_record(
    prep: Prep,
    job: dict[str, Any],
    pred: np.ndarray,
    locator: np.ndarray,
    fit_parent: np.ndarray,
    elapsed: float,
    rates: dict[str, float],
) -> dict[str, Any]:
    cohort = prep.cohort
    assert cohort is not None
    cal = pred[locator[cohort.calibration_rows]]
    hold = pred[locator[cohort.holdout_rows]]
    raw = np.ascontiguousarray(pred).tobytes()
    weight_hash = hashlib.sha256(raw).hexdigest()
    paths = _store_split(
        prep,
        job,
        "calibration",
        cohort.calibration_rows,
        cal,
        weight_hash,
        None,
    )
    paths.update(
        _store_split(
            prep, job, "holdout", cohort.holdout_rows, hold, weight_hash, None
        )
    )
    return {
        "run_id": job["run_id"],
        "run_label": _label(job),
        "family": job["family"],
        "role": job["role"],
        "strategy": job["strategy"],
        "stride": int(job["stride"]),
        "context_length": 0,
        "eligible": True,
        "parameter_count": None,
        "epochs_ran": None,
        "stopped_early": None,
        "runtime_sec": round(elapsed, 3),
        "peak_allocated_mb": 0.0,
        "diversity": diversity(prep.origins, fit_parent),
        "calibration": _pack_score(prep.targets[cohort.calibration_rows], cal),
        "holdout": _pack_score(prep.targets[cohort.holdout_rows], hold),
        "paths": paths,
        "treatment_mask": rates,
    }


def _blend(
    prep: Prep,
    jobs: list[dict[str, Any]],
    stored: dict[str, np.ndarray],
    locator: np.ndarray,
    union: np.ndarray,
    rates: dict[str, float],
) -> None:
    cohort = prep.cohort
    assert cohort is not None
    broad = _job_by(jobs, "lightgbm_contextual", "full", 6)
    recent = _job_by(jobs, "lightgbm_contextual", "recent_60d", 1)
    if broad is None or recent is None:
        return
    if broad["run_id"] not in stored or recent["run_id"] not in stored:
        return
    job = [
        item
        for item in lightgbm_jobs()
        if item.get("adaptation") and item["family"] == "lightgbm_contextual"
    ][0]
    dest = _run_dir(prep.root, job["run_id"])
    dest.mkdir(parents=True, exist_ok=True)
    digest = _digest(job)
    marker = dest / "complete.json"
    if marker.exists():
        stored_row = json.loads(marker.read_text(encoding="utf-8"))
        if (
            stored_row.get("status") == "complete"
            and stored_row.get("config_sha256") == digest
        ):
            _log("resume blend")
            return
    _recent_rows = history_rows(cohort, "recent_60d", 1)
    _fit_recent, val_recent = inner_fit_validation(_recent_rows, prep.origins)
    fit_broad, _val_broad = inner_fit_validation(
        history_rows(cohort, "full", 6), prep.origins
    )
    fit_recent, _val_again = inner_fit_validation(_recent_rows, prep.origins)
    overlaps_fit = rows_overlap(val_recent, fit_broad) or rows_overlap(
        val_recent, fit_recent
    )
    if overlaps_fit:
        _log("skip blend; inner validation overlaps a fit")
        return
    care = _unique(
        [val_recent, cohort.calibration_rows, cohort.holdout_rows]
    )
    broad_pred = stored[broad["run_id"]][locator[care]]
    recent_pred = stored[recent["run_id"]][locator[care]]
    mixed, weights, source = blend_recent(
        broad_pred,
        recent_pred,
        prep.targets[care],
        _positions(care, val_recent),
    )
    local = {int(row): pos for pos, row in enumerate(care)}
    cal_index = np.array([local[int(row)] for row in cohort.calibration_rows])
    hold_index = np.array([local[int(row)] for row in cohort.holdout_rows])
    record = _lightgbm_record(
        prep,
        job,
        _scatter(union, locator, care, mixed),
        locator,
        fit_recent,
        0.0,
        rates,
    )
    record["calibration"] = _pack_score(
        prep.targets[cohort.calibration_rows], mixed[cal_index]
    )
    record["holdout"] = _pack_score(
        prep.targets[cohort.holdout_rows], mixed[hold_index]
    )
    record["blend_source"] = source
    record["status"] = "complete"
    record["config_sha256"] = _digest(job)
    record["blend_weights_mean"] = round(float(np.mean(weights[:, 1])), 4)
    (dest / "complete.json").write_text(
        json.dumps(record, sort_keys=True), encoding="utf-8"
    )


def _scatter(
    union: np.ndarray,
    locator: np.ndarray,
    care: np.ndarray,
    mixed: np.ndarray,
) -> np.ndarray:
    """Place blend rows back into union order for the shared saver."""
    out = np.full((union.size, mixed.shape[1]), np.nan, dtype=np.float32)
    out[locator[care]] = mixed.astype(np.float32)
    return out


def _positions(care: np.ndarray, rows: np.ndarray) -> np.ndarray:
    lookup = {int(row): pos for pos, row in enumerate(care)}
    return np.array([lookup[int(row)] for row in rows], dtype=np.int64)


def _job_by(
    jobs: list[dict[str, Any]], family: str, strategy: str, stride: int
) -> dict[str, Any] | None:
    for job in jobs:
        if (
            job["family"] == family
            and job["strategy"] == strategy
            and int(job["stride"]) == stride
        ):
            return job
    return None


def _assemble(prep: Prep, wall: float) -> dict[str, Any]:
    runs = []
    base = prep.root / "models_local" / "phase18_wave2" / "runs"
    if base.exists():
        for marker in base.glob("*/complete.json"):
            runs.append(json.loads(marker.read_text(encoding="utf-8")))
        for marker in base.glob("*/*/complete.json"):
            row = json.loads(marker.read_text(encoding="utf-8"))
            if row.get("run_id"):
                runs.append(row)
    selected = {}
    promotions: dict[str, Any] = {}
    families = sorted(
        {
            str(row.get("family"))
            for row in runs
            if row.get("eligible") and row.get("status") == "complete"
        }
    )
    for family in families:
        best = select_eligible(runs, family)
        if best is None:
            continue
        selected[family] = best.get("run_label")
        promoted = promote_sensitivity(best, runs)
        if promoted.get("run_label") != best.get("run_label"):
            promotions[family] = promoted.get("run_label")
    robust_path = (
        prep.root
        / "data_local"
        / "reports"
        / "phase18_wave2"
        / "robustness.json"
    )
    robustness = None
    if robust_path.exists():
        robustness = json.loads(robust_path.read_text(encoding="utf-8"))
    treatment = None
    for row in runs:
        if row.get("treatment_mask"):
            treatment = row["treatment_mask"]
            break
    gpu = (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    )
    failed = sum(1 for row in runs if row.get("status") == "error")
    notes = [
        "The contextual LSTM control is hidden 64 and one layer, "
        "31,177 parameters. Context 288 adds no parameters. "
        "Contexts 96 and 144 were rebuilt and were not sliced "
        "from the 288-step tensor.",
        "PatchTST is the published 323,024-parameter challenger "
        "at context 96, patch 8, width 64, and 3 layers.",
        "The 2M-5M tier was not trained.",
        "LightGBM histories longer than 60 days use stride 6. "
        "The 60-day control is fit at strides 1, 3, and 6.",
        "One-layer LSTM dropout between recurrent layers is inactive. "
        "Regularization checks are weight decay and wearable "
        "context dropout.",
        "LightGBM ensemble weights and the broad-to-recent blend "
        "use the purged inner validation slice.",
        "Trailing d60, m3, m6, and m12 indexes overlap the holdout "
        "and were not training masks.",
        "No live fallback chooses a model from missing context.",
    ]
    if failed:
        notes.append(f"{failed} fits failed and are omitted from the tables.")
    summary = dict(prep.survey)
    summary.update(
        {
            "phase": "1.8C-1.8D",
            "runs": runs,
            "selected": selected,
            "sensitivity_promotion": promotions,
            "robustness": robustness,
            "treatment_mask": treatment,
            "gpu_name": gpu,
            "wall_seconds": round(wall, 3),
            "notes": notes,
            "holdout_used_for_selection": False,
            "live_model_switching": False,
        }
    )
    return summary


def publish(
    root: Path,
    summary: dict[str, Any],
    doc_path: Path | None = None,
    handoff_path: Path | None = None,
) -> None:
    """Rewrite the public note and the private handoff from ``summary``."""
    _write_outputs(root, summary, doc_path, handoff_path)


def _write_outputs(
    root: Path,
    summary: dict[str, Any],
    doc_path: Path | None,
    handoff_path: Path | None,
) -> None:
    private = assert_private_output_path(
        root / "data_local" / "reports" / "phase18_wave2"
    )
    private.mkdir(parents=True, exist_ok=True)
    (private / "summary.json").write_text(
        json.dumps(summary, sort_keys=True, default=_json),
        encoding="utf-8",
    )
    public = public_summary(summary)
    text = render_report(public)
    doc = doc_path or (root / "docs" / DOC_NAME)
    violations = scan_staged_or_file(
        "aegis-research/docs/" + DOC_NAME, text
    )
    if violations:
        raise RuntimeError("Public report failed the privacy scan.")
    doc.write_text(text, encoding="utf-8")
    if handoff_path is not None:
        handoff_path.parent.mkdir(parents=True, exist_ok=True)
        handoff_path.write_text(_handoff(summary), encoding="utf-8")


def _handoff(summary: dict[str, Any]) -> str:
    lines = [
        "---",
        "cursor:",
        '  subagentId: "bc-c5a5f8e4-74e7-5dcb-ad73-17cbeca8c498"',
        "---",
        "",
        "# Phase 1.8 Wave 2 handoff",
        "",
        "Personal arrays stay on the local disk. Paths below are the "
        "private caches. The public note is "
        "`aegis-research/docs/29_PHASE1_8CD_BROADER_TRAINING_AND_ROBUSTNESS.md`.",
        "",
        f"Wall seconds: {summary.get('wall_seconds')}.",
        f"GPU: {summary.get('gpu_name')}.",
        "",
        "## Selected dev candidates",
        "",
    ]
    for family, label in (summary.get("selected") or {}).items():
        lines.append(f"- {family}: {label}")
    promotions = summary.get("sensitivity_promotion") or {}
    if promotions:
        lines.extend(["", "## Sensitivity notes", ""])
        for family, label in promotions.items():
            lines.append(f"- {family}: {label}")
    indexes = summary.get("row_indexes") or {}
    if indexes:
        lines.extend(["", "## Fixed row indexes", ""])
        for name, key in indexes.items():
            lines.append(f"- {name}: `{key}`")
    lines.extend(["", "## Artifacts", ""])
    for row in summary.get("runs") or []:
        if row.get("status") != "complete":
            continue
        paths = row.get("paths") or {}
        if not paths:
            continue
        lines.append(f"### {row.get('run_label')}")
        lines.append("")
        lines.append(f"- run id: `{row.get('run_id')}`")
        if row.get("weight_sha256"):
            lines.append(f"- weight sha256: `{row.get('weight_sha256')}`")
        for key, value in paths.items():
            lines.append(f"- {key}: `{value}`")
        cal = mae_of(row.get("calibration") or {})
        hold = mae_of(row.get("holdout") or {})
        lines.append(f"- calibration path MAE: {cal}")
        lines.append(f"- holdout path MAE: {hold}")
        peak = row.get("peak_allocated_mb")
        runtime = row.get("runtime_sec")
        lines.append(f"- runtime seconds: {runtime}")
        lines.append(f"- peak allocated MB: {peak}")
        lines.append("")
    lines.append("Prediction files live under")
    lines.append(
        "`C:/Github/Trio/aegis-research/data_local/cache/phase18_wave2/predictions`."
    )
    lines.append("Checkpoints live under")
    lines.append(
        "`C:/Github/Trio/aegis-research/models_local/phase18_wave2/runs`."
    )
    lines.append("")
    return "\n".join(lines)


def _json(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        raise TypeError("Refusing to embed an array in the summary.")
    raise TypeError(f"Cannot serialize {type(value)}")
