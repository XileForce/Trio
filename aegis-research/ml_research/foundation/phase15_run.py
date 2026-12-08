"""Development-only Phase 1.5B through 1.5E runner.

The historical holdout is counted and then left untouched. Context
finalists use the prespecified rule in ``phase15_dev``. Private tables
and metrics stay under ``data_local/``.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.availability import (
    SCENARIO_C1_NEAR_RT,
    apply_availability_scenario,
)
from ml_research.cache import build_or_load_cached_features
from ml_research.config import Phase1Config
from ml_research.evaluation import make_chronological_splits
from ml_research.foundation.benchmark import (
    CHRONOS_GROUPS,
    _extract_horizon_quantiles,
    _fit_predict_tabular,
)
from ml_research.foundation.calibration import ChronosResidualForecaster
from ml_research.foundation.chronos3 import (
    Chronos3MiniForecaster,
    ChronosUnavailableError,
)
from ml_research.foundation.chronos_limits import (
    PHASE15_CONTEXT_STEPS,
    checkpoint_limits,
    describe_context_consumption,
)
from ml_research.foundation.context import (
    CONTEXT_EXPERIMENT_MODES,
    CONTEXT_PREPROCESSING_VERSION,
    build_chronos_batch,
)
from ml_research.foundation.ensembles import (
    FULL_CHRONOS_ENSEMBLE,
    combine_points,
    equal_weight_control,
    fit_convex_weights,
)
from ml_research.foundation.phase15_dev import (
    apply_regime_ensemble,
    audit_model_window,
    batch_size_for_context,
    circadian_bin,
    event_pass_plan,
    event_quantile_stem,
    event_report,
    fit_regime_ensemble,
    interval_outcomes,
    matched_interval_jobs,
    missingness_sensitivity,
    path_minimum,
    probabilistic_scores,
    residual_adaptation_conclusion,
    residual_correlations,
    roc_mgdl_per_min,
    select_context_finalists,
    select_event_batch,
    slice_mae,
    trim_future_covariates,
    window_regime_flags,
)
from ml_research.foundation.schedule import (
    build_prespecified_prediction_schedule,
    screening_indices,
    split_selection_and_calibration,
)
from ml_research.ingest import load_processed_tables
from ml_research.manifest import current_git_commit
from ml_research.privacy import assert_private_output_path
from ml_research.provenance import compute_dataset_fingerprint
from ml_research.regimes import classify_cutoffs_by_regime

HORIZONS = (15, 30, 60, 120)
EVENT_HORIZONS = (60, 120)
PRIMARY_HORIZON = 30
BROAD_RESIDUAL_ROWS = 1500
CHUNK = 128


def run_phase15_development(
    processed_dir: str | Path,
    models_dir: str | Path,
    report_dir: str | Path,
    config: Phase1Config,
    screening_windows: int = 400,
    iana_zone: str = "America/Los_Angeles",
) -> dict[str, Any]:
    """Run 1.5B-E on development partitions and write private reports."""
    report = assert_private_output_path(report_dir)
    report.mkdir(parents=True, exist_ok=True)
    cache_dir = assert_private_output_path(Path(processed_dir).parent / "cache")
    chronos_cache = cache_dir / "chronos3"
    quant_cache = cache_dir / "phase15_dev"
    quant_cache.mkdir(parents=True, exist_ok=True)
    checkpoint = report / "checkpoints"
    checkpoint.mkdir(parents=True, exist_ok=True)

    print("Loading processed tables", flush=True)
    raw_tables = load_processed_tables(processed_dir)
    fingerprint = compute_dataset_fingerprint(raw_tables)
    tables = apply_availability_scenario(raw_tables, SCENARIO_C1_NEAR_RT)
    cgm_ev = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    schedule = build_prespecified_prediction_schedule(
        int(cgm_ev[0]), int(cgm_ev[-1])
    )
    splits = make_chronological_splits(
        schedule,
        purge_gap_hours=config.splits.purge_gap_hours,
        train_frac=config.splits.train_frac,
        cal_frac=config.splits.cal_frac,
    )
    selection_mask, interval_mask = split_selection_and_calibration(
        schedule, splits.cal_mask
    )
    context_mask, weight_mask = split_selection_and_calibration(
        schedule, selection_mask
    )
    holdout_idx = np.flatnonzero(splits.holdout_mask)
    context_idx = screening_indices(
        np.flatnonzero(context_mask), screening_windows
    )
    weight_idx = screening_indices(
        np.flatnonzero(weight_mask), screening_windows
    )
    interval_idx = screening_indices(
        np.flatnonzero(interval_mask), screening_windows
    )
    event_idx = np.flatnonzero(interval_mask)
    train_idx = np.flatnonzero(splits.train_mask)
    broad_idx = screening_indices(train_idx, BROAD_RESIDUAL_ROWS)
    for name, idx in (
        ("context", context_idx),
        ("weight", weight_idx),
        ("interval", interval_idx),
        ("event", event_idx),
        ("broad", broad_idx),
    ):
        _assert_not_holdout(name, idx, splits.holdout_mask)

    chronos_dir = Path(models_dir) / "chronos-3-mini"
    limits = checkpoint_limits(chronos_dir)
    model_ctx = int(limits["context_length"])
    print(
        f"Schedule {len(schedule)} context-screen {len(context_idx)} "
        f"event-interval {len(event_idx)} holdout {len(holdout_idx)} "
        f"(holdout not scored)",
        flush=True,
    )
    outcomes = _schedule_outcomes(tables, schedule)
    try:
        forecaster = Chronos3MiniForecaster(
            model_dir=chronos_dir,
            device="cuda",
            dtype_name="float32",
        )
        forecaster._load()
    except ChronosUnavailableError as exc:
        raise RuntimeError(
            f"Chronos-3 Mini is required for Phase 1.5B: {exc}"
        ) from exc

    b_rows = _stage_context_screen(
        forecaster,
        tables,
        schedule,
        context_idx,
        outcomes,
        model_ctx,
        iana_zone,
        chronos_cache,
        checkpoint / "stage_b.jsonl",
    )
    finalists = select_context_finalists(b_rows)
    _write_json(report / "phase15b_finalists.json", finalists)
    lengths = _performance_lengths(finalists)
    if not lengths:
        raise RuntimeError(
            "No reportable context length produced a 30-minute MAE"
        )
    print(f"Performance context lengths {lengths}", flush=True)

    c_rows = _stage_ablation(
        forecaster,
        tables,
        schedule,
        context_idx,
        outcomes,
        lengths,
        iana_zone,
        chronos_cache,
        checkpoint / "stage_c.jsonl",
        b_rows,
    )
    e_rows, partial_sample = _stage_interval_minimum(
        forecaster,
        tables,
        schedule,
        event_idx,
        outcomes,
        finalists,
        iana_zone,
        chronos_cache,
        quant_cache,
        checkpoint / "stage_e.jsonl",
    )
    d_payload = _stage_complementary(
        forecaster,
        tables,
        schedule,
        outcomes,
        finalists,
        train_idx,
        weight_idx,
        interval_idx,
        broad_idx,
        event_idx,
        iana_zone,
        chronos_cache,
        cache_dir,
        fingerprint,
        config,
        checkpoint / "stage_d.json",
    )
    summary = _assemble_summary(
        fingerprint,
        screening_windows,
        iana_zone,
        len(schedule),
        len(holdout_idx),
        len(context_idx),
        len(weight_idx),
        len(interval_idx),
        len(event_idx),
        finalists,
        b_rows,
        c_rows,
        d_payload,
        e_rows,
    )
    summary["partial_performance_sample"] = partial_sample
    summary["wearables_event_batch"] = select_event_batch()
    _write_reports(
        report, summary, b_rows, c_rows, d_payload, e_rows, finalists
    )
    print(f"Private reports -> {report}", flush=True)
    return summary


def _assert_not_holdout(
    name: str, indices: np.ndarray, holdout_mask: np.ndarray
) -> None:
    if len(indices) and bool(np.any(holdout_mask[indices])):
        raise RuntimeError(f"{name} overlaps the historical holdout")


def _schedule_outcomes(
    tables: dict[str, dict[str, list[Any]]], schedule: np.ndarray
) -> dict[int, dict[str, np.ndarray]]:
    events = [int(v) for v in tables["cgm"]["event_utc"]]
    values = [float(v) for v in tables["cgm"]["glucose_mgdl"]]
    order = sorted(range(len(events)), key=lambda i: events[i])
    if order != list(range(len(events))):
        events = [events[i] for i in order]
        values = [values[i] for i in order]
    print("Building endpoint and interval-minimum labels", flush=True)
    t0 = time.perf_counter()
    out = {
        horizon: interval_outcomes(events, values, schedule, horizon)
        for horizon in HORIZONS
    }
    print(f"Labels ready in {time.perf_counter() - t0:.1f}s", flush=True)
    return out


def _stage_context_screen(
    forecaster: Chronos3MiniForecaster,
    tables: dict[str, dict[str, list[Any]]],
    schedule: np.ndarray,
    context_idx: np.ndarray,
    outcomes: dict[int, dict[str, np.ndarray]],
    model_ctx: int,
    iana_zone: str,
    cache_dir: Path,
    jsonl_path: Path,
) -> list[dict[str, Any]]:
    done = _load_jsonl(jsonl_path)
    rows = list(done)
    seen = {(row["label"], row["mode"]) for row in done}
    cutoffs = schedule[context_idx]
    for label, steps in PHASE15_CONTEXT_STEPS.items():
        consumption = describe_context_consumption(steps, model_ctx)
        for mode in ("cgm_only", "wearables"):
            if (label, mode) in seen:
                continue
            if consumption["truncated"]:
                row = {
                    "label": label,
                    "mode": mode,
                    "context_len": steps,
                    "truncated": True,
                    "mae_30m": None,
                    "status": "TRUNCATED_NOT_REPORTED",
                    **consumption,
                }
            else:
                print(f"1.5B {label} {mode} context {steps}", flush=True)
                row = _score_endpoint(
                    forecaster,
                    tables,
                    cutoffs,
                    outcomes,
                    context_idx,
                    steps,
                    mode,
                    iana_zone,
                    cache_dir,
                    profile=True,
                )
                row["label"] = label
            _append_jsonl(jsonl_path, row)
            rows.append(row)
    return rows


def _stage_ablation(
    forecaster: Chronos3MiniForecaster,
    tables: dict[str, dict[str, list[Any]]],
    schedule: np.ndarray,
    context_idx: np.ndarray,
    outcomes: dict[int, dict[str, np.ndarray]],
    lengths: list[int],
    iana_zone: str,
    cache_dir: Path,
    jsonl_path: Path,
    b_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    done = _load_jsonl(jsonl_path)
    rows = list(done)
    seen = {(int(row["context_len"]), row["mode"]) for row in done}
    reused = {
        (int(row["context_len"]), row["mode"]): row
        for row in b_rows
        if not row.get("truncated") and row.get("mae_30m") is not None
    }
    cutoffs = schedule[context_idx]
    for length in lengths:
        for mode in CONTEXT_EXPERIMENT_MODES:
            key = (length, mode)
            if key in seen:
                continue
            if key in reused:
                row = dict(reused[key])
                row["reused_from_context_screen"] = True
            else:
                print(f"1.5C {mode} context {length}", flush=True)
                row = _score_endpoint(
                    forecaster,
                    tables,
                    cutoffs,
                    outcomes,
                    context_idx,
                    length,
                    mode,
                    iana_zone,
                    cache_dir,
                    profile=True,
                )
                row["reused_from_context_screen"] = False
            if not row.get("audit_passed", False):
                raise RuntimeError(f"Context audit failed for {mode}")
            _append_jsonl(jsonl_path, row)
            rows.append(row)
            seen.add(key)
    return rows


def _score_endpoint(
    forecaster: Chronos3MiniForecaster,
    tables: dict[str, dict[str, list[Any]]],
    cutoffs: np.ndarray,
    outcomes: dict[int, dict[str, np.ndarray]],
    row_idx: np.ndarray,
    context_len: int,
    mode: str,
    iana_zone: str,
    cache_dir: Path,
    profile: bool,
) -> dict[str, Any]:
    built_at = time.perf_counter()
    windows = build_chronos_batch(
        tables,
        cutoffs,
        context_len=context_len,
        prediction_steps=24,
        covariate_mode=mode,
        iana_zone=iana_zone,
    )
    construction = time.perf_counter() - built_at
    audit = audit_model_window(windows[0], mode) if windows else {
        "passed": False,
        "future_leak_keys": ["empty"],
    }
    if not audit["passed"]:
        raise RuntimeError(
            f"{mode} leaked or dropped covariates: {audit}"
        )
    quant, meta = _forward(
        forecaster,
        windows,
        prediction_length=24,
        context_length=context_len,
        aggregation=None,
        cache_dir=cache_dir,
        profile=profile,
    )
    observed = np.array(
        [float(np.mean(np.isfinite(w["target"]))) for w in windows]
    )
    row: dict[str, Any] = {
        "mode": mode,
        "context_len": context_len,
        "truncated": False,
        "n_windows": len(windows),
        "construction_sec": round(construction, 3),
        "target_observed_frac": round(float(np.mean(observed)), 4),
        "future_calendar_frac": _future_calendar_frac(windows),
        "audit_passed": True,
        "future_leak_keys": [],
        "single_window_latency_sec": _round(
            meta.get("single_window_latency_sec"), 4
        ),
        "batched_throughput_per_sec": _round(
            meta.get("batched_throughput_per_sec"), 2
        ),
        "peak_rss_mb": _round(meta.get("peak_rss_mb"), 1),
        "peak_vram_mb": _round(meta.get("peak_vram_mb"), 1),
        "cache_hit": bool(meta.get("cache_hit")),
    }
    for horizon in HORIZONS:
        point, lo, hi = _extract_horizon_quantiles(quant, horizon)
        y = outcomes[horizon]["endpoint"][row_idx]
        scores = probabilistic_scores(y, lo, point, hi)
        row[f"mae_{horizon}m"] = scores.get("mae")
        row[f"prob_{horizon}m"] = scores
        if horizon == PRIMARY_HORIZON:
            row["missing_30m"] = missingness_sensitivity(observed, y, point)
    return row


def _stage_interval_minimum(
    forecaster: Chronos3MiniForecaster,
    tables: dict[str, dict[str, list[Any]]],
    schedule: np.ndarray,
    event_idx: np.ndarray,
    outcomes: dict[int, dict[str, np.ndarray]],
    finalists: dict[str, Any],
    iana_zone: str,
    cache_dir: Path,
    quant_cache: Path,
    jsonl_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    done = {
        (int(row["context_len"]), row["mode"]): row
        for row in _load_jsonl(jsonl_path)
    }
    rows: list[dict[str, Any]] = []
    jobs = event_pass_plan(finalists)
    cutoffs = schedule[event_idx]
    wearables = finalists.get("modes", {}).get("wearables", {})
    partial = _label_partial_wearables(
        quant_cache,
        len(cutoffs),
        int(wearables.get("performance_context_len", 0)),
    )
    special: Chronos3MiniForecaster | None = None
    try:
        for job in jobs:
            mode = str(job["mode"])
            length = int(job["context_len"])
            if (length, mode) in done:
                row = done[(length, mode)]
                row.setdefault("dtype", job["dtype_name"])
                row.setdefault("context_role", job["context_role"])
                row.setdefault("cross_learning", False)
                rows.append(row)
                continue
            use = forecaster
            if job["dtype_name"] != forecaster.dtype_name:
                if special is None:
                    _release_forecaster(forecaster)
                    special = Chronos3MiniForecaster(
                        model_dir=forecaster.model_dir,
                        device=forecaster.device,
                        dtype_name=str(job["dtype_name"]),
                        verify_weights_hash=forecaster.verify_weights_hash,
                    )
                    special._load()
                use = special
            print(
                f"1.5E {mode} context {length} {job['dtype_name']} "
                f"batch {job['batch_size']} on {len(cutoffs)} cutoffs",
                flush=True,
            )
            endpoint_q, min_q, timing = _predict_event_quantiles(
                use,
                tables,
                cutoffs,
                length,
                mode,
                iana_zone,
                cache_dir,
                quant_cache,
                dtype_name=str(job["dtype_name"]),
                batch_size=job["batch_size"],
                context_role=str(job["context_role"]),
            )
            row = _event_metrics(
                endpoint_q,
                min_q,
                outcomes,
                event_idx,
                schedule,
                timing,
                mode,
                length,
            )
            _append_jsonl(jsonl_path, row)
            rows.append(row)
    finally:
        if special is not None:
            _release_forecaster(special)
    return rows, partial


def _predict_event_quantiles(
    forecaster: Chronos3MiniForecaster,
    tables: dict[str, dict[str, list[Any]]],
    cutoffs: np.ndarray,
    context_len: int,
    mode: str,
    iana_zone: str,
    cache_dir: Path,
    quant_cache: Path,
    dtype_name: str = "float32",
    batch_size: int | None = None,
    context_role: str = "performance_finalist",
    endpoint_override: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[int, np.ndarray], dict[str, Any]]:
    stem = quant_cache / event_quantile_stem(
        mode, context_len, len(cutoffs), dtype_name
    )
    end_path = stem.with_name(stem.name + "_endpoint.npz")
    min_paths = {
        horizon: stem.with_name(stem.name + f"_min{horizon}.npz")
        for horizon in (30, 60, 120)
    }
    timing_path = stem.with_name(stem.name + "_timing.json")
    if end_path.exists() and all(path.exists() for path in min_paths.values()):
        endpoint = np.load(end_path)["q"]
        mins = {h: np.load(path)["q"] for h, path in min_paths.items()}
        timing = (
            json.loads(timing_path.read_text(encoding="utf-8"))
            if timing_path.exists()
            else {"construction_sec": None, "cache_hit": True}
        )
        timing.setdefault("dtype", dtype_name)
        timing.setdefault("batch_size", batch_size)
        timing.setdefault("cross_learning", False)
        timing.setdefault("context_role", context_role)
        return endpoint, mins, timing
    if endpoint_override is not None and len(endpoint_override) != len(
        cutoffs
    ):
        raise RuntimeError(
            "Reused endpoint forecasts do not match the calibration rows"
        )

    parts_end: list[np.ndarray] = []
    parts_min: dict[int, list[np.ndarray]] = {30: [], 60: [], 120: []}
    if timing_path.exists():
        timing = json.loads(timing_path.read_text(encoding="utf-8"))
    else:
        timing = {
            "construction_sec": 0.0,
            "forward_sec": 0.0,
            "n_timed": 0,
            "single_window_latency_sec": None,
            "peak_rss_mb": None,
            "peak_vram_mb": None,
            "n_cache_hit": 0,
            "dtype": dtype_name,
            "batch_size": batch_size,
            "cross_learning": False,
            "context_role": context_role,
        }
    timing["dtype"] = dtype_name
    timing["batch_size"] = batch_size
    timing["cross_learning"] = False
    timing["context_role"] = context_role
    profile = timing.get("single_window_latency_sec") is None
    for start in range(0, len(cutoffs), CHUNK):
        chunk_path = stem.with_name(f"{stem.name}_chunk_{start:06d}.npz")
        if chunk_path.exists():
            with np.load(chunk_path) as saved:
                parts_end.append(saved["end"])
                for horizon in (30, 60, 120):
                    parts_min[horizon].append(saved[f"min{horizon}"])
            continue
        chunk = cutoffs[start : start + CHUNK]
        t0 = time.perf_counter()
        windows = build_chronos_batch(
            tables,
            chunk,
            context_len=context_len,
            prediction_steps=24,
            covariate_mode=mode,
            iana_zone=iana_zone,
        )
        timing["construction_sec"] = float(timing["construction_sec"]) + (
            time.perf_counter() - t0
        )
        if start == 0:
            audit = audit_model_window(windows[0], mode)
            if not audit["passed"]:
                raise RuntimeError(f"Interval-min audit failed for {mode}")
        if endpoint_override is None:
            end_q, meta = _forward(
                forecaster,
                windows,
                prediction_length=24,
                context_length=context_len,
                aggregation=None,
                cache_dir=cache_dir,
                profile=profile,
                batch_size=batch_size,
            )
            _accumulate_timing(timing, meta, len(windows))
        else:
            end_q = np.asarray(
                endpoint_override[start : start + len(chunk)]
            )
            timing["endpoint_source"] = "holdout_calibration_slice"
        if timing["single_window_latency_sec"] is not None:
            profile = False
        mins_here: dict[int, np.ndarray] = {}
        for horizon, steps in ((30, 6), (60, 12), (120, 24)):
            min_q, min_meta = _forward(
                forecaster,
                windows,
                prediction_length=steps,
                context_length=context_len,
                aggregation="min",
                cache_dir=cache_dir,
                profile=profile,
                batch_size=batch_size,
            )
            _accumulate_timing(timing, min_meta, len(windows))
            if timing["single_window_latency_sec"] is not None:
                profile = False
            mins_here[horizon] = min_q
            parts_min[horizon].append(min_q)
        parts_end.append(end_q)
        np.savez_compressed(
            chunk_path,
            end=end_q.astype(np.float32),
            min30=mins_here[30].astype(np.float32),
            min60=mins_here[60].astype(np.float32),
            min120=mins_here[120].astype(np.float32),
        )
        _write_json(timing_path, timing)
        if (start // CHUNK) % 5 == 0:
            print(
                f"  {mode} {start + len(chunk)}/{len(cutoffs)} "
                f"build {float(timing['construction_sec']):.0f}s",
                flush=True,
            )
    endpoint = np.concatenate(parts_end)
    mins = {h: np.concatenate(parts) for h, parts in parts_min.items()}
    timed = int(timing["n_timed"])
    forward = float(timing["forward_sec"])
    timing["batched_throughput_per_sec"] = (
        round(timed / forward, 2) if forward > 0 and timed else None
    )
    timing["construction_sec"] = round(float(timing["construction_sec"]), 3)
    timing["cache_hit"] = timed == 0
    np.savez_compressed(end_path, q=endpoint.astype(np.float32))
    for horizon, values in mins.items():
        np.savez_compressed(min_paths[horizon], q=values.astype(np.float32))
    _write_json(timing_path, timing)
    return endpoint, mins, timing


def _event_metrics(
    endpoint_q: np.ndarray,
    min_q: dict[int, np.ndarray],
    outcomes: dict[int, dict[str, np.ndarray]],
    event_idx: np.ndarray,
    schedule: np.ndarray,
    timing: dict[str, Any],
    mode: str,
    context_len: int,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "mode": mode,
        "context_len": context_len,
        "context_role": timing.get("context_role"),
        "dtype": timing.get("dtype"),
        "batch_size": timing.get("batch_size"),
        "cross_learning": timing.get("cross_learning", False),
        "n_cutoffs": int(len(event_idx)),
        "estimands": {},
        "events": [],
        "timing": {
            "construction_sec": timing.get("construction_sec"),
            "single_window_latency_sec": timing.get(
                "single_window_latency_sec"
            ),
            "batched_throughput_per_sec": timing.get(
                "batched_throughput_per_sec"
            ),
            "peak_rss_mb": timing.get("peak_rss_mb"),
            "peak_vram_mb": timing.get("peak_vram_mb"),
            "cache_hit": timing.get("cache_hit"),
        },
    }
    medians = endpoint_q[:, 2, :]
    for horizon in (30, 60, 120):
        point, lo, hi = _extract_horizon_quantiles(endpoint_q, horizon)
        y_end = outcomes[horizon]["endpoint"][event_idx]
        y_min = outcomes[horizon]["interval_min"][event_idx]
        bg_now = outcomes[horizon]["bg_now"][event_idx]
        agg = min_q[horizon]
        if agg.ndim == 2:
            agg = agg[:, :, None]
        # Aggregation head returns one step. Do not index it as a horizon step.
        agg_point, agg_lo, agg_hi = agg[:, 2, 0], agg[:, 0, 0], agg[:, 4, 0]
        path = path_minimum(medians, horizon)
        row["estimands"][str(horizon)] = {
            "endpoint_vs_endpoint": probabilistic_scores(y_end, lo, point, hi),
            "aggregation_min_vs_interval_min": probabilistic_scores(
                y_min, agg_lo, agg_point, agg_hi
            ),
            "path_min_mae": _mae(y_min, path),
            "persistence_min_mae": _mae(y_min, bg_now),
        }
        if horizon not in EVENT_HORIZONS:
            continue
        cut = schedule[event_idx]
        for threshold, label_key in ((70.0, "hypo70"), (54.0, "hypo54")):
            labels = outcomes[horizon][label_key][event_idx]
            for estimand, pt, q_lo, q_hi in (
                ("interval_minimum", agg_point, agg_lo, agg_hi),
                ("endpoint_proxy", point, lo, hi),
                ("persistence_of_current_bg", bg_now, bg_now, bg_now),
            ):
                report = event_report(
                    cut,
                    bg_now,
                    labels,
                    pt,
                    q_lo,
                    q_hi,
                    horizon,
                    threshold,
                    estimand,
                )
                report["label"] = label_key
                report["horizon_min"] = horizon
                row["events"].append(_public_event(report))
    return row


def _public_event(report: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "status",
        "estimand",
        "label",
        "horizon_min",
        "bg_threshold",
        "threshold_policy",
        "n_episodes",
        "n_new_onset",
        "n_recurrent",
        "event_sensitivity",
        "sensitivity_ci95",
        "event_precision",
        "precision_ci95",
        "brier",
        "ece",
        "auroc",
        "auprc",
        "fp_events_per_day",
        "observed_exposure_days",
        "lead_p50_min",
        "missed_nadir_median",
        "tp_episodes",
        "fp_episodes",
        "model",
    )
    return {key: report[key] for key in keep if key in report}


def _stage_complementary(
    forecaster: Chronos3MiniForecaster,
    tables: dict[str, dict[str, list[Any]]],
    schedule: np.ndarray,
    outcomes: dict[int, dict[str, np.ndarray]],
    finalists: dict[str, Any],
    train_idx: np.ndarray,
    weight_idx: np.ndarray,
    interval_idx: np.ndarray,
    broad_idx: np.ndarray,
    event_idx: np.ndarray,
    iana_zone: str,
    chronos_cache: Path,
    cache_dir: Path,
    fingerprint: str,
    config: Phase1Config,
    state_path: Path,
) -> dict[str, Any]:
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    modes = finalists.get("modes", {})
    if "wearables" not in modes or "cgm_only" not in modes:
        raise RuntimeError("Complementary analysis needs both context modes")
    ctx_len = int(modes["wearables"]["performance_context_len"])
    cgm_len = int(modes["cgm_only"]["performance_context_len"])
    print("Building the feature matrix for tabular candidates", flush=True)
    t0 = time.perf_counter()
    x_mat, names, _groups, hit = build_or_load_cached_features(
        cache_dir,
        fingerprint,
        tables,
        schedule,
        config,
        SCENARIO_C1_NEAR_RT,
        CHRONOS_GROUPS,
    )
    print(
        f"Features {x_mat.shape} cache_hit={hit} "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    blocks = {
        "weight": weight_idx,
        "interval": interval_idx,
        "broad": broad_idx,
        "event": event_idx,
    }
    tabular: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    for horizon in HORIZONS:
        y = outcomes[horizon]["endpoint"]
        print(f"Fitting tabular models at {horizon}m", flush=True)
        tabular[horizon] = _fit_predict_tabular(x_mat, y, train_idx, blocks)

    def _chronos(
        idx: np.ndarray, mode: str, length: int
    ) -> tuple[np.ndarray, list[dict[str, bool]]]:
        print(f"Chronos {mode} {length} on {len(idx)} rows", flush=True)
        windows = build_chronos_batch(
            tables,
            schedule[idx],
            context_len=length,
            prediction_steps=24,
            covariate_mode=mode,
            iana_zone=iana_zone,
        )
        quant, _meta = _forward(
            forecaster,
            windows,
            prediction_length=24,
            context_length=length,
            aggregation=None,
            cache_dir=chronos_cache,
            profile=False,
        )
        flags = [_flags_for_window(window) for window in windows]
        return quant, flags

    weight_ctx, weight_flags = _chronos(weight_idx, "wearables", ctx_len)
    interval_ctx, interval_flags = _chronos(interval_idx, "wearables", ctx_len)
    weight_cgm, _ = _chronos(weight_idx, "cgm_only", cgm_len)
    interval_cgm, _ = _chronos(interval_idx, "cgm_only", cgm_len)
    broad_ctx, _ = _chronos(broad_idx, "wearables", ctx_len)

    hours = _local_hours(tables, schedule[interval_idx])
    trio = classify_cutoffs_by_regime(schedule[interval_idx], tables)
    relative: dict[str, Any] = {}
    correlations: dict[str, Any] = {}
    ensembles: dict[str, Any] = {}
    slices: dict[str, Any] = {}
    for horizon in HORIZONS:
        y_w = outcomes[horizon]["endpoint"][weight_idx]
        y_i = outcomes[horizon]["endpoint"][interval_idx]
        point_w = _component_points(
            tabular, horizon, "weight", weight_ctx, weight_cgm
        )
        point_i = _component_points(
            tabular, horizon, "interval", interval_ctx, interval_cgm
        )
        fitted = fit_convex_weights(y_w, {
            key: point_w[key]
            for key in (
                "LightGBM_Direct",
                "LightGBM_Hybrid",
                "Chronos3_Contextual",
            )
        })
        names = fitted["keys"]
        pred_i = combine_points(fitted, {key: point_i[key] for key in names})
        equal = equal_weight_control(names)
        equal_i = combine_points(equal, {key: point_i[key] for key in names})
        regime = np.array(
            [bool(flag["active_context"]) for flag in weight_flags]
        )
        regime_i = np.array(
            [bool(flag["active_context"]) for flag in interval_flags]
        )
        regime_fit = fit_regime_ensemble(
            y_w,
            {key: point_w[key] for key in names},
            regime,
        )
        regime_pred = apply_regime_ensemble(
            regime_fit,
            {key: point_i[key] for key in names},
            regime_i,
        )
        point_i[FULL_CHRONOS_ENSEMBLE] = pred_i
        point_i["equal_weight_control"] = equal_i
        point_i["context_dependent_ensemble"] = regime_pred
        relative[str(horizon)] = {
            name: _mae(y_i, pred) for name, pred in point_i.items()
        }
        if horizon == PRIMARY_HORIZON:
            residuals = {
                name: y_i - pred
                for name, pred in point_i.items()
                if name != "equal_weight_control"
            }
            correlations = residual_correlations(residuals)
            ensembles = {
                "fixed": fitted,
                "equal_weight_control": equal,
                "context_dependent": {
                    "n_regime_fit": regime_fit["n_regime"],
                    "n_complement_fit": regime_fit["n_complement"],
                    "regime_weight_source": (
                        None
                        if regime_fit["regime"] is None
                        else regime_fit["regime"]["weight_source"]
                    ),
                    "complement_weight_source": (
                        None
                        if regime_fit["complement"] is None
                        else regime_fit["complement"]["weight_source"]
                    ),
                    "pooled_weights": regime_fit["pooled"],
                },
            }
            slices = _regime_slices(
                y_i, point_i, interval_flags, hours, trio
            )
        del y_w
    tabular_events = _tabular_event_comparison(
        tabular, outcomes, schedule, event_idx
    )
    residual = _residual_study(
        x_mat,
        outcomes,
        weight_idx,
        interval_idx,
        broad_idx,
        weight_ctx,
        interval_ctx,
        broad_ctx,
    )
    payload = {
        "contextual_context_len": ctx_len,
        "cgm_context_len": cgm_len,
        "n_weight": int(len(weight_idx)),
        "n_interval": int(len(interval_idx)),
        "n_broad": int(len(broad_idx)),
        "feature_cache_hit": bool(hit),
        "n_features": int(x_mat.shape[1]),
        "relative_mae": relative,
        "residual_correlations_30m": correlations,
        "ensembles_30m": ensembles,
        "regime_slices_30m": slices,
        "personalized_residual": residual,
        "tabular_versus_interval": tabular_events,
        "trio_on_interval_screen": int(np.sum(trio == "TRIO_ERA")),
        "holdout_not_scored": True,
    }
    _write_json(state_path, payload)
    return payload


def _tabular_event_comparison(
    tabular: dict[int, dict[str, dict[str, np.ndarray]]],
    outcomes: dict[int, dict[str, np.ndarray]],
    schedule: np.ndarray,
    event_idx: np.ndarray,
) -> dict[str, Any]:
    """Score endpoint models without relabeling them as interval minimums."""
    comparison: dict[str, Any] = {"mae": {}, "events": []}
    cut = schedule[event_idx]
    for horizon in (30, 60, 120):
        y_end = outcomes[horizon]["endpoint"][event_idx]
        y_min = outcomes[horizon]["interval_min"][event_idx]
        bg_now = outcomes[horizon]["bg_now"][event_idx]
        comparison["mae"][str(horizon)] = {}
        for name in ("RidgeAR", "LightGBM_Direct", "LightGBM_Hybrid"):
            stacked = tabular.get(horizon, {}).get(name, {}).get("event")
            if stacked is None:
                continue
            point, lo, hi = stacked[0], stacked[1], stacked[2]
            comparison["mae"][str(horizon)][name] = {
                "endpoint_vs_endpoint": _mae(y_end, point),
                "endpoint_vs_interval_min": _mae(y_min, point),
            }
            if horizon not in EVENT_HORIZONS:
                continue
            for threshold, label_key in ((70.0, "hypo70"), (54.0, "hypo54")):
                report = event_report(
                    cut,
                    bg_now,
                    outcomes[horizon][label_key][event_idx],
                    point,
                    lo,
                    hi,
                    horizon,
                    threshold,
                    "endpoint_proxy",
                )
                report["model"] = name
                report["label"] = label_key
                report["horizon_min"] = horizon
                comparison["events"].append(_public_event(report))
    return comparison


def _component_points(
    tabular: dict[int, dict[str, dict[str, np.ndarray]]],
    horizon: int,
    block: str,
    ctx_q: np.ndarray,
    cgm_q: np.ndarray,
) -> dict[str, np.ndarray]:
    points: dict[str, np.ndarray] = {}
    for name in ("RidgeAR", "LightGBM_Direct", "LightGBM_Hybrid"):
        stacked = tabular[horizon].get(name, {}).get(block)
        if stacked is None:
            continue
        points[name] = stacked[0]
    ctx_point, _, _ = _extract_horizon_quantiles(ctx_q, horizon)
    cgm_point, _, _ = _extract_horizon_quantiles(cgm_q, horizon)
    points["Chronos3_Contextual"] = ctx_point
    points["Chronos3_CGM_Only"] = cgm_point
    return points


def _flags_for_window(window: dict[str, Any]) -> dict[str, bool]:
    return window_regime_flags(
        window, roc_mgdl_per_min(window["target"]), None
    )


def _local_hours(
    tables: dict[str, dict[str, list[Any]]], cutoffs: np.ndarray
) -> np.ndarray:
    cgm = tables.get("cgm_raw") or tables["cgm"]
    events = [int(v) for v in cgm.get("event_utc", [])]
    avails = [int(v) for v in cgm.get("available_utc", [])]
    offsets = cgm.get("utc_offset_min", [])
    hours = np.full(len(cutoffs), np.nan)
    if not offsets or len(events) != len(offsets):
        return hours
    offs = [int(v) if _finite_num(v) else None for v in offsets]
    order = sorted(range(len(events)), key=lambda i: events[i])
    if order != list(range(len(events))):
        events = [events[i] for i in order]
        avails = [avails[i] for i in order]
        offs = [offs[i] for i in order]
    for i, cutoff in enumerate(cutoffs):
        pos = int(np.searchsorted(events, int(cutoff), side="right")) - 1
        while pos >= 0 and (avails[pos] < 0 or avails[pos] > int(cutoff)):
            pos -= 1
        if pos < 0 or offs[pos] is None:
            continue
        zone = timezone(timedelta(minutes=int(offs[pos])))
        stamp = datetime.fromtimestamp(int(cutoff), tz=zone)
        hours[i] = stamp.hour + stamp.minute / 60.0
    return hours


def _regime_slices(
    y: np.ndarray,
    points: dict[str, np.ndarray],
    flags: list[dict[str, bool]],
    hours: np.ndarray,
    trio: np.ndarray,
) -> dict[str, Any]:
    masks: dict[str, np.ndarray] = {
        "rapidly_rising": _flag_mask(flags, "rapidly_rising"),
        "rapidly_falling": _flag_mask(flags, "rapidly_falling"),
        "exercise": _flag_mask(flags, "exercise"),
        "post_exercise": _flag_mask(flags, "post_exercise"),
        "missing_recent_hr": _flag_mask(flags, "missing_recent_hr"),
        "trio_era": trio == "TRIO_ERA",
    }
    for name in (
        "night_00_05",
        "morning_06_11",
        "afternoon_12_17",
        "evening_18_23",
    ):
        masks[name] = np.array(
            [circadian_bin(None if math.isnan(hour) else float(hour)) == name
             for hour in hours]
        )
    models = (
        "Chronos3_CGM_Only",
        "Chronos3_Contextual",
        "LightGBM_Hybrid",
        FULL_CHRONOS_ENSEMBLE,
    )
    out: dict[str, Any] = {}
    for slice_name, mask in masks.items():
        out[slice_name] = {
            model: slice_mae(y, points[model], mask)
            for model in models
            if model in points
        }
    return out


def _flag_mask(flags: list[dict[str, bool]], key: str) -> np.ndarray:
    return np.array([bool(flag.get(key)) for flag in flags])


def _residual_study(
    x_mat: np.ndarray,
    outcomes: dict[int, dict[str, np.ndarray]],
    weight_idx: np.ndarray,
    interval_idx: np.ndarray,
    broad_idx: np.ndarray,
    weight_ctx: np.ndarray,
    interval_ctx: np.ndarray,
    broad_ctx: np.ndarray,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for horizon in (PRIMARY_HORIZON, 60):
        y_w = outcomes[horizon]["endpoint"][weight_idx]
        y_i = outcomes[horizon]["endpoint"][interval_idx]
        y_b = outcomes[horizon]["endpoint"][broad_idx]
        pt_w, _, _ = _extract_horizon_quantiles(weight_ctx, horizon)
        pt_i, _, _ = _extract_horizon_quantiles(interval_ctx, horizon)
        pt_b, _, _ = _extract_horizon_quantiles(broad_ctx, horizon)
        small = ChronosResidualForecaster()
        small.fit(x_mat[weight_idx], pt_w, y_w)
        broad = ChronosResidualForecaster()
        broad.fit(x_mat[broad_idx], pt_b, y_b)
        small_pt, _, _ = small.predict_quantiles(x_mat[interval_idx], pt_i)
        broad_pt, _, _ = broad.predict_quantiles(x_mat[interval_idx], pt_i)
        small_mae = _mae(y_i, small_pt).get("mae")
        broad_mae = _mae(y_i, broad_pt).get("mae")
        chronos_mae = _mae(y_i, pt_i).get("mae")
        n_small = int(np.sum(np.isfinite(y_w) & np.isfinite(pt_w)))
        n_broad = int(np.sum(np.isfinite(y_b) & np.isfinite(pt_b)))
        out[str(horizon)] = residual_adaptation_conclusion(
            small_mae, broad_mae, chronos_mae, n_small, n_broad
        )
    return out


def _release_forecaster(forecaster: Chronos3MiniForecaster) -> None:
    """Drop loaded weights so the next precision can use the GPU."""
    forecaster._pipeline = None
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _label_partial_wearables(
    quant_cache: Path, n_cutoffs: int, performance_len: int
) -> dict[str, Any] | None:
    """Record interrupted 30-day wearables chunks without reading glucose."""
    if performance_len <= 0 or n_cutoffs <= 0:
        return None
    stem = event_quantile_stem(
        "wearables", performance_len, n_cutoffs, "float32"
    )
    chunks = sorted(quant_cache.glob(f"{stem}_chunk_*.npz"))
    if not chunks:
        return None
    starts = [int(path.stem.rsplit("_", 1)[1]) for path in chunks]
    with np.load(chunks[-1]) as saved:
        last_n = int(saved["end"].shape[0])
    expected = list(range(0, starts[-1] + CHUNK, CHUNK))
    label = {
        "role": "partial_performance_context_sample",
        "mode": "wearables",
        "context_len": performance_len,
        "dtype": "float32",
        "batch_size": batch_size_for_context(performance_len),
        "cross_learning": False,
        "n_windows_saved": int(starts[-1] + last_n),
        "n_windows_requested": int(n_cutoffs),
        "chunk_starts_contiguous": starts == expected,
        "horizons_in_each_chunk": ["endpoint", "min30", "min60", "min120"],
        "used_as_phase15e_result": False,
        "reason": (
            "Interrupted float32 30-day wearables pass. The reported "
            "wearables interval result uses the resource finalist."
        ),
    }
    _write_json(quant_cache / f"{stem}_PARTIAL.json", label)
    return label


def _forward(
    forecaster: Chronos3MiniForecaster,
    windows: list[dict[str, Any]],
    prediction_length: int,
    context_length: int,
    aggregation: str | None,
    cache_dir: Path,
    profile: bool,
    batch_size: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    batch = (
        int(batch_size)
        if batch_size is not None
        else batch_size_for_context(context_length)
    )
    windows = trim_future_covariates(windows, prediction_length)
    while True:
        try:
            return forecaster.predict_quantiles_batched(
                windows,
                prediction_length=prediction_length,
                context_length=context_length,
                aggregation=aggregation,
                batch_size=batch,
                cache_dir=cache_dir,
                cross_learning=False,
                profile_single_window=profile and batch > 1,
            )
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or batch <= 1:
                raise
            import torch

            torch.cuda.empty_cache()
            batch = max(1, batch // 2)
            print(f"CUDA OOM, retrying at batch {batch}", flush=True)


def _accumulate_timing(
    timing: dict[str, Any], meta: dict[str, Any], n_rows: int
) -> None:
    if meta.get("cache_hit"):
        timing["n_cache_hit"] = int(timing["n_cache_hit"]) + n_rows
        return
    timing["n_timed"] = int(timing["n_timed"]) + n_rows
    latency = meta.get("latency_sec")
    if latency is not None:
        timing["forward_sec"] = float(timing["forward_sec"]) + float(latency)
    single = meta.get("single_window_latency_sec")
    if single is not None and timing["single_window_latency_sec"] is None:
        timing["single_window_latency_sec"] = round(float(single), 4)
    for key in ("peak_rss_mb", "peak_vram_mb"):
        value = meta.get(key)
        if value is None:
            continue
        current = timing.get(key)
        timing[key] = (
            round(float(value), 1)
            if current is None
            else round(max(float(current), float(value)), 1)
        )


def _performance_lengths(finalists: dict[str, Any]) -> list[int]:
    lengths: list[int] = []
    for info in finalists.get("modes", {}).values():
        length = int(info["performance_context_len"])
        if length not in lengths:
            lengths.append(length)
    return lengths


def _future_calendar_frac(windows: list[dict[str, Any]]) -> float | None:
    present = []
    for window in windows:
        future = window.get("future_covariates") or {}
        series = future.get("tod_sin")
        if series is None:
            return None
        present.append(float(np.mean(np.isfinite(series))))
    if not present:
        return None
    return round(float(np.mean(present)), 4)


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(pred)
    n = int(np.sum(ok))
    if n < 30:
        return {"n": n, "status": "INSUFFICIENT_DATA", "mae": None}
    return {
        "n": n,
        "status": "OK",
        "mae": round(float(np.mean(np.abs(y[ok] - pred[ok]))), 3),
    }


def _finite_num(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _round(value: Any, digits: int) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_jsonable(row)) + "\n")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(payload), indent=2), encoding="utf-8"
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.floating):
        number = float(value)
        return None if not math.isfinite(number) else number
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _assemble_summary(
    fingerprint: str,
    screening_windows: int,
    iana_zone: str,
    n_schedule: int,
    n_holdout: int,
    n_context: int,
    n_weight: int,
    n_interval: int,
    n_event: int,
    finalists: dict[str, Any],
    b_rows: list[dict[str, Any]],
    c_rows: list[dict[str, Any]],
    d_payload: dict[str, Any],
    e_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": current_git_commit(),
        "dataset_fingerprint": fingerprint,
        "scenario": SCENARIO_C1_NEAR_RT.scenario_id,
        "iana_zone": iana_zone,
        "screening_windows": screening_windows,
        "holdout_scored": False,
        "n_schedule": n_schedule,
        "n_holdout_reserved": n_holdout,
        "n_context_screen": n_context,
        "n_weight_screen": n_weight,
        "n_interval_screen": n_interval,
        "n_event_interval": n_event,
        "finalists": finalists,
        "n_context_rows": len(b_rows),
        "n_ablation_rows": len(c_rows),
        "complementary": d_payload,
        "interval_minimum": e_rows,
    }


def _write_reports(
    report: Path,
    summary: dict[str, Any],
    b_rows: list[dict[str, Any]],
    c_rows: list[dict[str, Any]],
    d_payload: dict[str, Any],
    e_rows: list[dict[str, Any]],
    finalists: dict[str, Any],
) -> None:
    _write_json(report / "phase15_dev_summary.json", summary)
    (report / "05_PHASE15B_CONTEXT_PRIVATE.md").write_text(
        _markdown_b(summary, b_rows, finalists), encoding="utf-8"
    )
    (report / "05_PHASE15C_ABLATION_PRIVATE.md").write_text(
        _markdown_c(summary, c_rows), encoding="utf-8"
    )
    (report / "05_PHASE15D_COMPLEMENTARY_PRIVATE.md").write_text(
        _markdown_d(summary, d_payload), encoding="utf-8"
    )
    (report / "05_PHASE15E_INTERVAL_MIN_PRIVATE.md").write_text(
        _markdown_e(summary, e_rows), encoding="utf-8"
    )


def _header(summary: dict[str, Any], title: str) -> str:
    return "\n".join(
        [
            f"# {title}",
            "",
            "Development partitions only. "
            "The historical holdout was not scored.",
            "",
            f"- Generated: {summary['generated_at']} America/Los_Angeles",
            f"- Git commit: `{summary['git_commit']}`",
            f"- Scenario: `{summary['scenario']}`",
            f"- IANA zone passed to the builder: `{summary['iana_zone']}`",
            f"- Schedule cutoffs: {summary['n_schedule']}",
            f"- Context screen: {summary['n_context_screen']}",
            f"- Weight screen: {summary['n_weight_screen']}",
            f"- Interval screen: {summary['n_interval_screen']}",
            "- Dense interval-calibration cutoffs: "
            f"{summary['n_event_interval']}",
            f"- Reserved holdout cutoffs: {summary['n_holdout_reserved']}",
            "",
        ]
    )


def _markdown_b(
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
    finalists: dict[str, Any],
) -> str:
    lines = [_header(summary, "Phase 1.5B context screen"), "## Finalists", ""]
    longer = finalists.get("longer_context", {})
    lines.append(
        "Primary metric is 30-minute MAE. The resource finalist is the "
        "cheapest screened length inside max(0.5, 5%) mg/dL of that MAE. "
        "Truncated lengths are not reported as results."
    )
    lines.append("")
    lines.append(f"```json\n{json.dumps(_jsonable(finalists), indent=2)}\n```")
    lines.append("")
    lines.append(
        f"Longer-context agreement: `{json.dumps(_jsonable(longer))}`"
    )
    lines.append("")
    lines.append("## Screen")
    lines.append("")
    lines.append(
        "| Label | Mode | Steps | MAE15 | MAE30 | MAE60 | MAE120 | "
        "Cov30 | Pinball50 | VRAM MB | RAM MB | Single s | Windows/s | "
        "Build s | Sparse MAE |"
    )
    lines.append(
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | "
        "--- | --- | --- | --- | --- |"
    )
    for row in rows:
        prob = (row.get("prob_30m") or {}) if not row.get("truncated") else {}
        missing = (row.get("missing_30m") or {}).get("mae_increase_when_sparse")
        lines.append(
            "| {label} | {mode} | {steps} | {m15} | {m30} | {m60} | {m120} | "
            "{cov} | {pin} | {vram} | {ram} | {single} | {thru} | {build} | "
            "{sparse} |".format(
                label=row.get("label", ""),
                mode=row.get("mode", ""),
                steps=row.get("context_len", ""),
                m15=_cell(row.get("mae_15m")),
                m30=_cell(row.get("mae_30m")),
                m60=_cell(row.get("mae_60m")),
                m120=_cell(row.get("mae_120m")),
                cov=_cell(prob.get("coverage_90_pct")),
                pin=_cell(prob.get("pinball_q50")),
                vram=_cell(row.get("peak_vram_mb")),
                ram=_cell(row.get("peak_rss_mb")),
                single=_cell(row.get("single_window_latency_sec")),
                thru=_cell(row.get("batched_throughput_per_sec")),
                build=_cell(row.get("construction_sec")),
                sparse=_cell(missing),
            )
        )
    lines.append("")
    return "\n".join(lines)


def _markdown_c(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        _header(summary, "Phase 1.5C contextual ablation"),
        "Each mode is the declared covariate set only. Future covariates are",
        "calendar keys, and only when every verified historical offset matches",
        "the passed IANA zone. Interval totals use exclusive bins.",
        "",
        "| Mode | Steps | MAE15 | MAE30 | MAE60 | MAE120 | Build s | "
        "Future calendar | Audit | Reused |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| {mode} | {steps} | {m15} | {m30} | {m60} | {m120} | {build} | "
            "{cal} | {audit} | {reused} |".format(
                mode=row.get("mode"),
                steps=row.get("context_len"),
                m15=_cell(row.get("mae_15m")),
                m30=_cell(row.get("mae_30m")),
                m60=_cell(row.get("mae_60m")),
                m120=_cell(row.get("mae_120m")),
                build=_cell(row.get("construction_sec")),
                cal=_cell(row.get("future_calendar_frac")),
                audit=row.get("audit_passed"),
                reused=row.get("reused_from_context_screen"),
            )
        )
    lines.append("")
    return "\n".join(lines)


def _markdown_d(summary: dict[str, Any], payload: dict[str, Any]) -> str:
    lines = [
        _header(summary, "Phase 1.5D complementary intelligence"),
        "Weights are fit on the weight screen and scored on the later",
        "interval screen. The active regime is prespecified as a 15-minute",
        "glucose rate of at least 2 mg/dL per minute in either direction,",
        "an ongoing workout, or post-exercise recovery within 180 minutes.",
        "Chronos rows here use the performance context and float32, matching",
        "the context screen. The dense wearables interval pass is separate.",
        "",
        f"Contextual context length: {payload.get('contextual_context_len')}",
        f"CGM-only context length: {payload.get('cgm_context_len')}",
        "Trio-era rows on the interval screen: "
        f"{payload.get('trio_on_interval_screen')}",
        "",
        "Trio-era insulin in this export is recent. Rows that fall in the",
        "reserved holdout were not moved into this screen.",
        "",
        "## MAE by horizon on the interval screen",
        "",
        "```json",
        json.dumps(_jsonable(payload.get("relative_mae")), indent=2),
        "```",
        "",
        "## Residual correlations at 30 minutes",
        "",
        "```json",
        json.dumps(
            _jsonable(payload.get("residual_correlations_30m")), indent=2
        ),
        "```",
        "",
        "## Ensembles at 30 minutes",
        "",
        "```json",
        json.dumps(_jsonable(payload.get("ensembles_30m")), indent=2),
        "```",
        "",
        "## Regime slices at 30 minutes",
        "",
        "A slice with fewer than 30 finite rows is `INSUFFICIENT_DATA`.",
        "",
        "```json",
        json.dumps(_jsonable(payload.get("regime_slices_30m")), indent=2),
        "```",
        "",
        "## Personalized residual",
        "",
        "```json",
        json.dumps(_jsonable(payload.get("personalized_residual")), indent=2),
        "```",
        "",
    ]
    return "\n".join(lines)


def run_phase15e_matched(
    processed_dir: str | Path,
    models_dir: str | Path,
    report_dir: str | Path,
    config: Phase1Config,
    iana_zone: str = "America/Los_Angeles",
) -> dict[str, Any]:
    """Rescore 1.5E at the holdout finalist without rerunning 1.5B-D.

    Endpoint quantiles are the calibration slice of the clean holdout
    run when that file is present. Aggregation-minimum heads are fit
    on the same windows.
    """
    report = assert_private_output_path(report_dir)
    report.mkdir(parents=True, exist_ok=True)
    cache_dir = assert_private_output_path(Path(processed_dir).parent / "cache")
    quant_cache = cache_dir / "phase15_dev"
    holdout_cache = cache_dir / "phase15_holdout"
    quant_cache.mkdir(parents=True, exist_ok=True)
    raw_tables = load_processed_tables(processed_dir)
    tables = apply_availability_scenario(raw_tables, SCENARIO_C1_NEAR_RT)
    cgm_ev = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    schedule = build_prespecified_prediction_schedule(
        int(cgm_ev[0]), int(cgm_ev[-1])
    )
    splits = make_chronological_splits(
        schedule,
        purge_gap_hours=config.splits.purge_gap_hours,
        train_frac=config.splits.train_frac,
        cal_frac=config.splits.cal_frac,
    )
    selection_mask, interval_mask = split_selection_and_calibration(
        schedule, splits.cal_mask
    )
    _context_mask, weight_mask = split_selection_and_calibration(
        schedule, selection_mask
    )
    event_idx = np.flatnonzero(interval_mask)
    n_weight = int(np.sum(weight_mask))
    n_interval = int(len(event_idx))
    n_holdout = int(np.sum(splits.holdout_mask))
    outcomes = _schedule_outcomes(tables, schedule)
    prior_path = report / "phase15_dev_summary.json"
    prior = (
        json.loads(prior_path.read_text(encoding="utf-8"))
        if prior_path.exists()
        else {}
    )
    jobs = matched_interval_jobs()
    chronos_dir = Path(models_dir) / "chronos-3-mini"
    forecaster = Chronos3MiniForecaster(
        model_dir=chronos_dir,
        device="cuda",
        dtype_name="float16",
    )
    forecaster._load()
    reused_all = True
    rows: list[dict[str, Any]] = []
    try:
        for job in jobs:
            mode = str(job["mode"])
            length = int(job["context_len"])
            dtype_name = str(job["dtype_name"])
            override = _holdout_calibration_endpoints(
                holdout_cache,
                mode,
                length,
                dtype_name,
                n_weight,
                n_interval,
                n_holdout,
            )
            reused_all = reused_all and override is not None
            print(
                f"1.5E matched {mode} context {length} {dtype_name} "
                f"endpoints={'reused' if override is not None else 'forward'}",
                flush=True,
            )
            endpoint_q, min_q, timing = _predict_event_quantiles(
                forecaster,
                tables,
                schedule[event_idx],
                length,
                mode,
                iana_zone,
                cache_dir / "chronos3",
                quant_cache,
                dtype_name=dtype_name,
                batch_size=job["batch_size"],
                context_role=str(job["context_role"]),
                endpoint_override=override,
            )
            rows.append(
                _event_metrics(
                    endpoint_q,
                    min_q,
                    outcomes,
                    event_idx,
                    schedule,
                    timing,
                    mode,
                    length,
                )
            )
    finally:
        _release_forecaster(forecaster)
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": current_git_commit(),
        "scenario": SCENARIO_C1_NEAR_RT.scenario_id,
        "iana_zone": iana_zone,
        "n_schedule": int(len(schedule)),
        "n_holdout_reserved": n_holdout,
        "n_context_screen": prior.get("n_context_screen"),
        "n_weight_screen": prior.get("n_weight_screen"),
        "n_interval_screen": prior.get("n_interval_screen"),
        "n_event_interval": n_interval,
        "operating_point": "7d_2016_float16_batch64_both_modes",
        "endpoints_reused_from_holdout": reused_all,
        "complementary": prior.get("complementary"),
        "wearables_event_batch": select_event_batch(),
        "interval_minimum": rows,
    }
    _write_json(report / "phase15e_matched_summary.json", summary)
    (report / "05_PHASE15E_INTERVAL_MIN_PRIVATE.md").write_text(
        _markdown_e(summary, rows), encoding="utf-8"
    )
    print(f"Matched 1.5E report -> {report}", flush=True)
    return summary


def _holdout_calibration_endpoints(
    holdout_cache: Path,
    mode: str,
    context_len: int,
    dtype_name: str,
    n_weight: int,
    n_interval: int,
    n_holdout: int,
) -> np.ndarray | None:
    """Calibration rows of the joined finalist endpoint file, if present."""
    n_joined = n_weight + n_interval + n_holdout
    path = holdout_cache / (
        f"{mode}_{context_len}_{dtype_name}_{n_joined}_endpoint_"
        f"{CONTEXT_PREPROCESSING_VERSION}_all.npz"
    )
    if not path.exists():
        return None
    quant = np.load(path)["q"]
    sliced = quant[n_weight : n_weight + n_interval]
    if len(sliced) != n_interval:
        raise RuntimeError("Holdout calibration slice length drifted")
    return sliced


def _markdown_e(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        _header(summary, "Phase 1.5E interval minimum and low glucose"),
        "Endpoint forecasts, the Chronos aggregation-minimum head, the",
        "minimum of stepwise medians, and persistence are different estimands.",
        "Episode metrics use the canonical matcher. The alarm threshold stays",
        "at 0.20. Counts below the canonical minimum are not a tuning target.",
        "Each row below names its own context length, dtype, and batch.",
        "",
    ]
    partial = summary.get("partial_performance_sample")
    batch = summary.get("wearables_event_batch")
    if batch:
        lines.append(
            "Float16 batch sweep chose batch "
            f"{batch.get('batch_size')} "
            f"({batch.get('windows_per_sec')} windows/s, "
            f"reserved {batch.get('peak_reserved_mb')} MB, "
            f"max abs vs batch 1 = {batch.get('max_abs_vs_batch1')} mg/dL). "
            f"{batch.get('tie_break')}."
        )
        lines.append("")
    if partial:
        lines.append(
            "Partial performance sample: "
            f"{partial.get('n_windows_saved')} of "
            f"{partial.get('n_windows_requested')} "
            f"{partial.get('mode')} windows at context "
            f"{partial.get('context_len')} {partial.get('dtype')}. "
            "used_as_phase15e_result="
            f"{partial.get('used_as_phase15e_result')}."
        )
        lines.append("")
    for row in rows:
        for event in row.get("events", []):
            if event.get("status") == "OK":
                continue
            lines.append(
                "- {mode} {estimand} {label} {horizon}m: {status} "
                "({n} independent episodes). Not used for threshold search."
                .format(
                    mode=row.get("mode"),
                    estimand=event.get("estimand"),
                    label=event.get("label"),
                    horizon=event.get("horizon_min"),
                    status=event.get("status"),
                    n=event.get("n_episodes"),
                )
            )
    tabular = summary.get("complementary", {}).get("tabular_versus_interval")
    lines.extend(
        [
            "",
            "## Chronos estimands",
            "",
            "```json",
            json.dumps(_jsonable(rows), indent=2),
            "```",
            "",
            "## Statistical and gradient-boosted endpoint models",
            "",
            "These rows are endpoint forecasts. `endpoint_vs_interval_min`",
            "shows the error of treating that endpoint as an interval minimum.",
            "Episode rows are proxies, not interval-minimum forecasts.",
            "",
            "```json",
            json.dumps(_jsonable(tabular), indent=2),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _cell(value: Any) -> str:
    if value is None:
        return "—"
    return str(value)
