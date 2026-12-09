"""Synthetic timings for the phase 1.10 leaderboard.

Nothing here reads a personal export or retrains a frozen epoch. LSTM
and LightGBM rows are measurement fixtures with their own weights.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from ml_research.phase17.neural_trainer import TrainConfig
from ml_research.phase17.typed_channels import TypedLSTM, roles_for
from ml_research.phase18.train_loop import pack_rows
from ml_research.phase19.events import match_onsets, match_onsets_reference
from ml_research.phase19.wave3_train import _run_loop
from ml_research.phase110.inference import (
    predict_matching_reference,
    predict_quantiles_reference,
)
from ml_research.phase110.normalized import materialize_packs
from ml_research.phase110.stats_fast import ScoreWorkspace
from ml_research.phase110.threads import (
    benchmark_worker_counts,
    recommend_threads,
)
from ml_research.phase110.transfers import measure_vram


def run_benchmark(root: Path) -> dict[str, Any]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    comparisons: dict[str, Any] = {}
    _time(rows, "events_reference", lambda: _events(match_onsets_reference))
    _time(rows, "events_indexed", lambda: _events(match_onsets))
    comparisons["events"] = _pair(rows, "events_reference", "events_indexed")
    _time(rows, "bootstrap_reference", _bootstrap_reference)
    _time(rows, "bootstrap_reused", _bootstrap_reused)
    comparisons["bootstrap"] = _pair(
        rows, "bootstrap_reference", "bootstrap_reused"
    )
    _time(rows, "hashing", _hashing)
    _time(rows, "serialization", lambda: _serialize(root))
    _time(rows, "report_json", lambda: _report(root))
    _time(rows, "ensemble", _ensemble)
    _time(rows, "calibration", _calibration)
    ingest_s, feature_s = _ingest_and_features(root)
    rows.append(_manual("ingestion", ingest_s))
    rows.append(_manual("features", feature_s))
    _time(rows, "lightgbm_train", _lightgbm)
    train_ref, train_fast, infer = _neural()
    rows.append(_manual("lstm_train_reference", train_ref))
    rows.append(_manual("lstm_train_indexed", train_fast))
    rows.append(_manual("batch_inference_reference", infer["reference_s"]))
    rows.append(_manual("batch_inference_fast", infer["fast_s"]))
    comparisons["lstm_train"] = {
        "before_s": train_ref,
        "after_s": train_fast,
        "speedup": _speedup(train_ref, train_fast),
    }
    comparisons["batch_inference"] = infer
    environment = _environment()
    board = leaderboard(rows)
    payload = {
        "environment": environment,
        "leaderboard": board,
        "comparisons": comparisons,
        "cache": _cache_counters(root),
        "workers": _workers(),
        "disk": _disk(root),
        "gpu_util": _gpu_util(),
        "note": "Synthetic fixtures. Frozen epochs were not retrained.",
    }
    (root / "leaderboard.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def leaderboard(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def _seconds(item: dict[str, Any]) -> float:
        return float(item["seconds"])

    ordered = sorted(rows, key=_seconds, reverse=True)
    total = sum(float(item["seconds"]) for item in ordered) or 1.0
    running = 0.0
    ranked: list[dict[str, Any]] = []
    for item in ordered:
        running += float(item["seconds"])
        ranked.append(
            {
                **item,
                "cumulative_seconds": round(running, 4),
                "cumulative_fraction": round(running / total, 4),
            }
        )
    return ranked


def _time(
    rows: list[dict[str, Any]], name: str, fn: Callable[[], None]
) -> None:
    fn()
    rss_before = _rss()
    started = time.perf_counter()
    cpu_started = time.process_time()
    fn()
    rows.append(
        {
            "stage": name,
            "seconds": round(time.perf_counter() - started, 4),
            "cpu_seconds": round(time.process_time() - cpu_started, 4),
            "rss_mb": _rss(),
            "rss_before_mb": rss_before,
        }
    )


def _manual(name: str, seconds: float) -> dict[str, Any]:
    return {
        "stage": name,
        "seconds": round(float(seconds), 4),
        "cpu_seconds": None,
        "rss_mb": _rss(),
        "rss_before_mb": None,
    }


def _pair(
    rows: list[dict[str, Any]], before: str, after: str
) -> dict[str, Any]:
    left = next(item["seconds"] for item in rows if item["stage"] == before)
    right = next(item["seconds"] for item in rows if item["stage"] == after)
    return {
        "before_s": left,
        "after_s": right,
        "speedup": _speedup(float(left), float(right)),
    }


def _speedup(before: float, after: float) -> float | None:
    if after <= 0:
        return None
    return round(before / after, 3)


def _events(fn: Callable[..., dict[str, Any]]) -> None:
    origins = np.arange(20000, dtype=np.int64) * 300
    positive = np.zeros(20000, dtype=bool)
    positive[::5] = True
    episodes = [
        {
            "start_utc": int(origins[index] + 900),
            "end_utc": int(origins[index] + 2400),
        }
        for index in range(0, 20000, 8)
    ]
    fn(origins, positive, episodes)


def _bootstrap_reference() -> None:
    truth, left, right, origins = _score_arrays()
    workspace = ScoreWorkspace(truth, origins, n_boot=200, seed=42)
    for offset in range(3):
        workspace.reference_paired(left + offset, right)


def _bootstrap_reused() -> None:
    truth, left, right, origins = _score_arrays()
    workspace = ScoreWorkspace(truth, origins, n_boot=200, seed=42)
    for offset in range(3):
        workspace.paired(f"c{offset}", "base", left + offset, right)


def _score_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    truth = rng.normal(120, 20, size=(4000, 48))
    left = truth + rng.normal(0, 8, size=truth.shape)
    right = truth + rng.normal(0, 9, size=truth.shape)
    origins = np.arange(4000, dtype=np.int64) * 300
    return truth, left, right, origins


def _hashing() -> None:
    values = np.arange(200_000, dtype=np.float32).tobytes()
    hashlib.sha256(values).hexdigest()


def _serialize(root: Path) -> None:
    values = np.arange(50_000, dtype=np.float32)
    path = root / "serial.npy"
    np.save(path, values)
    np.load(path)


def _report(root: Path) -> None:
    payload = {"tier": "A", "acceptance": "refused", "rows": 32}
    (root / "report.json").write_text(json.dumps(payload), encoding="utf-8")


def _ensemble() -> None:
    rng = np.random.default_rng(1)
    parts = [rng.normal(size=(8000, 48)) for _ in range(3)]
    weights = np.array([0.5, 0.25, 0.25])
    mixed = np.zeros_like(parts[0])
    for weight, part in zip(weights, parts, strict=True):
        mixed = mixed + weight * part
    if not np.isfinite(mixed).all():
        raise RuntimeError("Ensemble fixture was not finite.")


def _calibration() -> None:
    from ml_research.phase18.calibration48 import fit_residual_offsets

    rng = np.random.default_rng(2)
    truth = rng.normal(120, 15, size=(2000, 48))
    pred = truth + rng.normal(0, 6, size=truth.shape)
    fit_residual_offsets(truth, pred, np.arange(2000))


def _ingest_and_features(root: Path) -> tuple[float, float]:
    from ml_research.config import Phase1Config
    from ml_research.features import build_feature_matrix
    from ml_research.ingest import ingest_export, load_processed_tables
    from ml_research.synthetic import generate_synthetic_export_xml

    xml_path = root / "synthetic.xml"
    generate_synthetic_export_xml(xml_path, days=1, seed=1)
    started = time.perf_counter()
    ingest_export(xml_path, root / "processed", Phase1Config())
    ingest_s = time.perf_counter() - started
    tables = load_processed_tables(root / "processed")
    cutoffs = np.asarray(tables["cgm"]["event_utc"][:40], dtype=np.int64)
    started = time.perf_counter()
    build_feature_matrix(tables, cutoffs, Phase1Config())
    return ingest_s, time.perf_counter() - started


def _lightgbm() -> None:
    import lightgbm as lgb

    rng = np.random.default_rng(3)
    features = rng.normal(size=(2000, 16))
    labels = features[:, 0] + 0.1 * features[:, 1]
    lgb.train(
        {
            "objective": "regression",
            "verbosity": -1,
            "num_threads": recommend_threads(os_cpu())["lightgbm"],
            "num_leaves": 15,
        },
        lgb.Dataset(features, labels),
        num_boost_round=30,
    )


def _neural() -> tuple[float, float, dict[str, Any]]:
    names = (
        "glucose",
        "glucose_observed",
        "hr",
        "hr_observed",
        "steps",
        "steps_observed",
    )
    roles = roles_for(names)
    rng = np.random.default_rng(4)
    rows = 512
    context = 288
    source = rng.normal(size=(rows, context, len(names))).astype(np.float32)
    source[:, :, 1::2] = 1
    stats = [
        {"center": 0.0, "scale": 1.0, "method": "zscore"} for _ in names
    ]
    flags = torch.tensor(
        [1.0 if role.kind == "value" else 0.0 for role in roles]
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    targets = rng.normal(size=(rows, 48)).astype(np.float32)
    fit = np.arange(0, 384)
    val = np.arange(384, 512)
    config = TrainConfig(
        seed=4,
        max_epochs=2,
        patience=2,
        batch_size=256,
        learning_rate=1e-3,
        weight_decay=0.0,
        loss="pinball",
        use_bf16=True,
    )

    def _pack(chosen: np.ndarray) -> np.ndarray:
        return pack_rows(source, chosen, names, roles, stats, context)

    materialized = materialize_packs(
        source, np.arange(rows), names, roles, stats, context
    )
    if materialized is None:
        raise RuntimeError("The measurement pack did not fit in RAM.")
    torch.manual_seed(4)
    left = TypedLSTM(len(names), 64, 1, 48, 0.0, flags)
    right = TypedLSTM(len(names), 64, 1, 48, 0.0, flags.clone())
    right.load_state_dict(left.state_dict())
    _run_loop(
        left, device, config, fit[:256], val[:64], targets, 0.0, 1.0,
        "warm", _pack, lambda batch, _tab: left(batch),
    )
    started = time.perf_counter()
    _run_loop(
        left, device, config, fit, val, targets, 0.0, 1.0,
        "reference", _pack, lambda batch, _tab: left(batch),
    )
    reference_s = time.perf_counter() - started
    started = time.perf_counter()
    _run_loop(
        right, device, config, fit, val, targets, 0.0, 1.0,
        "indexed", materialized.take, lambda batch, _tab: right(batch),
    )
    indexed_s = time.perf_counter() - started
    packed = np.concatenate(
        [materialized.take(np.arange(rows))] * 16, axis=0
    )
    infer_model = TypedLSTM(len(names), 64, 1, 48, 0.0, flags.clone())
    infer_model.load_state_dict(left.state_dict())
    infer_model.to(device)
    infer_model.eval()
    measured = measure_vram(device)
    if device.type == "cuda":
        predict_quantiles_reference(
            infer_model, packed[:256], device, use_bf16=True, batch_size=256
        )
        torch.cuda.synchronize()
    started = time.perf_counter()
    predict_quantiles_reference(
        infer_model,
        packed,
        device,
        use_bf16=device.type == "cuda",
        batch_size=256,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    reference_infer = time.perf_counter() - started
    predict_matching_reference(
        infer_model,
        packed,
        device,
        use_bf16=device.type == "cuda",
        probe_key=id(infer_model),
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    _rows, chosen_batch, _measured = predict_matching_reference(
        infer_model,
        packed,
        device,
        use_bf16=device.type == "cuda",
        probe_key=id(infer_model),
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    fast_infer = time.perf_counter() - started
    return reference_s, indexed_s, {
        "reference_s": round(reference_infer, 4),
        "fast_s": round(fast_infer, 4),
        "speedup": _speedup(reference_infer, fast_infer),
        "rows": int(packed.shape[0]),
        "batch_reference": 256,
        "batch_fast": int(chosen_batch),
        "vram": measured,
        "device": device.type,
    }


def _environment() -> dict[str, Any]:
    import numpy
    import torch as torch_mod

    gpu = None
    if torch_mod.cuda.is_available():
        gpu = torch_mod.cuda.get_device_name(0)
    return {
        "os": platform.platform(),
        "cpu": platform.processor(),
        "cpu_count": os_cpu(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "torch": torch_mod.__version__,
        "gpu": gpu,
        "threads": recommend_threads(os_cpu()),
        "precision": "fp32 weights; bf16 only if amp_status accepts it",
    }


def _rss() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    return round(psutil.Process().memory_info().rss / (1024**2), 1)


def _cache_counters(root: Path) -> dict[str, int]:
    import shutil

    from ml_research.phase110.prediction_cache import (
        CorruptPredictionCache,
        PredictionCache,
        make_identity,
    )

    probe = root / "cache_probe"
    if probe.exists():
        shutil.rmtree(probe)
    cache = PredictionCache(probe)
    identity = make_identity(
        model_identity="probe",
        architecture="probe",
        ordered_contract=("a",),
        data_fingerprint="probe",
        preprocessing_id="probe",
        normalization="probe",
        ordered_origins=np.arange(4, dtype=np.int64),
        partition="dev",
        missing_context_scenario="complete",
        precision="float32",
        dependency_versions={"numpy": np.__version__},
        horizon=2,
        quantiles=(0.5,),
    )
    median = np.zeros((4, 2), dtype=np.float32)
    quantiles = median[:, :, None]
    cache.load(identity)
    cache.store(identity, median, quantiles)
    cache.load(identity)
    manifest_path = cache.root / identity.cache_key() / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["median_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    try:
        cache.load(identity)
    except CorruptPredictionCache:
        pass
    return {
        "hits": cache.hits,
        "misses": cache.misses,
        "invalidations": cache.invalidations,
    }


def _workers() -> list[dict[str, float | int]]:
    import torch as torch_mod

    def _work(count: int) -> None:
        torch_mod.set_num_threads(count)
        left = torch_mod.randn(512, 512)
        right = torch_mod.randn(512, 512)
        torch_mod.mm(left, right)

    return benchmark_worker_counts([1, 2, 4, 8], _work)


def _disk(root: Path) -> dict[str, int]:
    path = root / "serial.npy"
    return {"serial_bytes": path.stat().st_size if path.is_file() else 0}


def _gpu_util() -> dict[str, str] | None:
    import subprocess

    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,utilization.memory,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    parts = [item.strip() for item in completed.stdout.strip().split(",")]
    if len(parts) != 3:
        return None
    return {
        "utilization_gpu_pct": parts[0],
        "utilization_memory_pct": parts[1],
        "memory_used_mb": parts[2],
    }


def os_cpu() -> int:
    import os

    return int(os.cpu_count() or 1)
