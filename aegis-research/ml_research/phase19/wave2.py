"""Phase 1.9F–1.9I feature build and development screening.

Selection uses the chronological calibration slice. The historical
holdout is materialized and then left untouched.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pyarrow.parquet as pq

from ml_research.foundation.context import (
    _HR_TYPE,
    _KCAL_TYPE,
    _SLEEP_TYPE,
    _STEPS_TYPE,
)
from ml_research.manifest import sha256_file
from ml_research.phase16.screen_data import candidate_origins
from ml_research.phase17.provenance_cache import hash_ordered_origins
from ml_research.phase18.cohorts import (
    cohort_from_origins,
    history_rows,
    inner_fit_validation,
)
from ml_research.phase18.freeze import FULL_RUN, RECENT_RUN
from ml_research.phase19.cache_identity import (
    feature_cache_key,
    preprocessing_code_fingerprint,
)
from ml_research.phase19.context_math import (
    CIRCADIAN_NAMES,
    CONTEXT_NAMES,
    WEARABLE_SLEEP_NAMES,
    apply_deviation,
    apply_ratio,
    circadian_features,
    fit_hour_baseline,
    fit_scalar_baseline,
    fit_scalar_median,
    heart_rate_recovery,
    interval_minutes,
    last_completed_duration,
    meal_elevation_minutes,
    point_window_stats,
    prorated_totals,
    prorated_totals_multi,
    sleep_regularity,
)
from ml_research.phase19.glucose_math import (
    family_of,
    glucose_names,
    profile_family_g,
    stack_glucose_features,
)
from ml_research.phase19.glucose_reference import reference_glucose
from ml_research.phase19.graph import (
    load_parent_graph,
    predict_executable,
    predict_graph,
)
from ml_research.phase19.parameters import (
    AVAILABILITY_SCENARIO,
    PRECISION,
    REGISTRY_VERSION,
)
from ml_research.phase19.parity import RELOAD_ATOL_MGDL, numerical_parity
from ml_research.phase19.registry import (
    build_registry,
    computation_version,
    registry_parameters,
)
from ml_research.phase19.reproduce import blend_parents, fit_parent_graph
from ml_research.phase19.screen import (
    assert_rows_disjoint,
    benjamini_hochberg,
    block_skill_test,
    decide_family,
    fold_stability,
    gain_and_split,
    max_abs_correlation,
    missingness,
    path_metrics,
    permute_block_columns,
    shap_mean_abs,
    skill_of,
)
from ml_research.privacy import assert_private_output_path

_HRV_TYPE = "HKQuantityTypeIdentifierHeartRateVariabilitySDNN"
_FAMILY_IDS = ("A", "B", "C", "D", "E", "F", "G")
_PERM_SEED = {
    "A": 11,
    "B": 12,
    "C": 13,
    "D": 14,
    "E": 15,
    "F": 16,
    "G": 17,
    "circadian": 18,
    "wearable_sleep": 19,
}


def _log(message: str) -> None:
    print(message, flush=True)


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024.0 * 1024.0)


def _local_clock(
    origins: np.ndarray, events: np.ndarray, offsets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    index = np.searchsorted(events, origins, side="right") - 1
    index = np.clip(index, 0, events.shape[0] - 1)
    offset = np.asarray(offsets, dtype=np.float64)[index]
    local = origins.astype(np.float64) + offset * 60.0
    hour = np.full(origins.shape[0], np.nan, dtype=np.float64)
    dow = np.full(origins.shape[0], -1, dtype=np.int64)
    ok = np.isfinite(offset)
    hour[ok] = np.mod(local[ok], 86400.0) / 3600.0
    dow[ok] = np.mod(np.floor(local[ok] / 86400.0) + 3.0, 7.0).astype(np.int64)
    return hour, dow


def _glucose_at(
    events: np.ndarray,
    available: np.ndarray,
    values: np.ndarray,
    origins: np.ndarray,
    when: np.ndarray,
) -> np.ndarray:
    """Nearest reading within 150 seconds that was already available."""
    out = np.full(origins.shape[0], np.nan, dtype=np.float64)
    pos = np.searchsorted(events, when, side="left")
    for shift in (0, -1):
        cand = pos + shift
        valid = (cand >= 0) & (cand < events.shape[0])
        rows = np.flatnonzero(valid)
        if rows.size == 0:
            continue
        chosen = cand[rows]
        close = np.abs(events[chosen] - when[rows]) <= 150
        ready = available[chosen] <= origins[rows]
        finite = np.isfinite(values[chosen])
        take = close & ready & finite
        need = rows[take]
        empty = ~np.isfinite(out[need])
        out[need[empty]] = values[chosen[take][empty]]
    return out


def _stream(table: dict[str, list[Any]], label: str) -> dict[str, list[Any]]:
    records = table["record_type"]
    keep = [index for index, item in enumerate(records) if item == label]

    def take(column: str) -> list[Any]:
        source = table[column]
        return [source[index] for index in keep]

    def as_float(item: Any) -> float:
        if item is None:
            return float("nan")
        return float(item)

    return {
        "start": [int(item) for item in take("start_utc")],
        "end": [int(item) for item in take("end_utc")],
        "avail": [int(item) for item in take("available_utc")],
        "value": [as_float(item) for item in take("value")],
        "category": [
            "" if item is None else str(item) for item in take("category")
        ],
    }


def _open_contextual_mmap(
    cache: Path, origin_sha256: str
) -> tuple[Path, list[str]]:
    for manifest_path in sorted(cache.glob("*.manifest.json")):
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if payload.get("input_feature_contract") != "contextual":
            continue
        if payload.get("ordered_origins_sha256") != origin_sha256:
            continue
        names = list(payload["channel_names"])
        mmap_path = manifest_path.with_name(
            manifest_path.name.replace(".manifest.json", ".mmap")
        )
        return mmap_path, names
    raise FileNotFoundError("Contextual sequence cache was not found.")


def _glucose_matrix(
    mmap_path: Path,
    union: np.ndarray,
    carb_minutes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    source = np.lib.format.open_memmap(mmap_path, mode="r")
    count = int(union.shape[0])
    width = len(glucose_names())
    glucose = np.empty((count, width), dtype=np.float32)
    now = np.empty(count, dtype=np.float64)
    meals = np.empty(count, dtype=np.float64)
    profile: dict[str, Any] = {}
    parity = 0.0
    for start in range(0, count, 4096):
        stop = min(count, start + 4096)
        rows = union[start:stop]
        windows = np.asarray(source[rows, :, 0], dtype=np.float64)
        if start == 0:
            profile = profile_family_g(windows[:256])
            named_vec = stack_glucose_features(windows[:4])[0]
            for index in range(min(4, windows.shape[0])):
                ref = reference_glucose(windows[index])
                for name_index, name in enumerate(glucose_names()):
                    left = float(named_vec[index, name_index])
                    right = float(ref[name])
                    if left == left and right == right:
                        parity = max(parity, abs(left - right))
                    elif left == left or right == right:
                        raise RuntimeError(f"Parity mask mismatch on {name}")
            if parity > 1e-5:
                raise RuntimeError(f"Glucose parity failed at {parity}")
        block, _names = stack_glucose_features(windows)
        glucose[start:stop] = block.astype(np.float32)
        now[start:stop] = windows[:, -1]
        meals[start:stop] = meal_elevation_minutes(
            windows, carb_minutes[start:stop]
        )
        del windows
        _log(f"glucose rows {stop}/{count}")
    del source
    profile["optimized_reference_max_abs"] = parity
    return glucose, now, meals, profile


def _activate(path: Path, probe: np.ndarray) -> dict[str, Any]:
    first = load_parent_graph(path)
    second = load_parent_graph(path)
    report = numerical_parity(
        predict_graph(first, probe),
        predict_graph(second, probe),
        atol=RELOAD_ATOL_MGDL,
    )
    if not report["equivalent"]:
        raise RuntimeError(f"Restored graph failed reload parity: {path.name}")
    second["export_verified"] = True
    return second


def _train(
    name: str,
    matrix: np.ndarray,
    names: list[str],
    targets: np.ndarray,
    fit_pos: np.ndarray,
    weight_pos: np.ndarray,
    eval_pos: np.ndarray,
    model_root: Path,
) -> tuple[dict[str, Any], np.ndarray, float]:
    from ml_research.phase19.export_gate import seal_exported_graph

    started = time.perf_counter()
    _log(f"train {name} cols={matrix.shape[1]} fit={fit_pos.size}")
    fitted = fit_parent_graph(matrix, targets, fit_pos, weight_pos, names)
    probe = np.asarray(matrix[fit_pos[:32]], dtype=np.float64)
    sealed = seal_exported_graph(fitted["graph"], model_root / name, probe)
    prediction = predict_executable(sealed, matrix[eval_pos])
    elapsed = time.perf_counter() - started
    _log(f"trained {name} sec={elapsed:.1f}")
    return sealed, prediction, elapsed


def _family_columns(family_id: str) -> list[str]:
    if family_id == "circadian":
        return list(CIRCADIAN_NAMES)
    if family_id == "wearable_sleep":
        return list(WEARABLE_SLEEP_NAMES)
    return [name for name in glucose_names() if family_of(name) == family_id]


def _assemble(baseline: np.ndarray, extra: np.ndarray | None) -> np.ndarray:
    if extra is None or extra.size == 0:
        return np.asarray(baseline, dtype=np.float64)
    return np.column_stack(
        [
            np.asarray(baseline, dtype=np.float64),
            np.asarray(extra, dtype=np.float64),
        ]
    )


def _write_split(dest: Path, name: str, matrix: np.ndarray) -> str:
    path = dest / f"{name}.mmap"
    store = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=matrix.shape
    )
    store[:] = np.asarray(matrix, dtype=np.float32)
    store.flush()
    del store
    return sha256_file(path)


def run_wave2(root: Path) -> dict[str, Any]:
    """Build features, screen on calibration, and export the selected set."""
    started = time.perf_counter()
    peak = _rss_mb()
    root = Path(root)
    feature_dir = root / "data_local" / "cache" / "phase18_wave2" / "lightgbm"
    meta = json.loads(
        (feature_dir / "features.json").read_text(encoding="utf-8")
    )
    contextual_names = list(meta["names"]["contextual"])
    cgm_names = list(meta["names"]["cgm_only"])
    union = np.load(feature_dir / "union.npy")
    contextual = np.load(feature_dir / "contextual.npy", mmap_mode="r")
    cgm_only = np.load(feature_dir / "cgm_only.npy", mmap_mode="r")
    events = pq.read_table(
        root / "data_local" / "processed" / "cgm.parquet",
        columns=[
            "event_utc",
            "utc_offset_min",
            "glucose_mgdl",
            "available_utc",
        ],
    )
    event_utc = events.column("event_utc").to_numpy()
    origins = candidate_origins(
        event_utc, context_length=288, horizon=48, stride=1
    )
    cohort = cohort_from_origins(origins)
    if hash_ordered_origins(origins[union]) != meta["origin_hash"]:
        raise RuntimeError("Feature cache origin identity does not match.")
    mmap_path, channels = _open_contextual_mmap(
        root / "data_local" / "cache" / "phase18_sequences",
        hash_ordered_origins(origins),
    )
    if channels[0] != "glucose":
        raise RuntimeError("Sequence channel 0 is not glucose.")
    source = np.lib.format.open_memmap(mmap_path, mode="r")
    if source.shape[0] != origins.shape[0]:
        raise RuntimeError("Sequence cache is not aligned to the origin grid.")
    del source
    targets_all = np.load(
        root / "data_local" / "cache" / "phase18_wave2" / "targets.npy",
        mmap_mode="r",
    )
    targets = np.asarray(targets_all[union], dtype=np.float64)
    del targets_all
    locator = np.full(origins.shape[0], -1, dtype=np.int64)
    locator[union] = np.arange(union.shape[0])

    def locate(rows: np.ndarray) -> np.ndarray:
        pos = locator[np.asarray(rows, dtype=np.int64)]
        if np.any(pos < 0):
            raise RuntimeError("Requested rows are outside the feature union.")
        return pos

    fit_rows, weight_rows = inner_fit_validation(
        history_rows(cohort, "full", 6), origins
    )
    _recent_fit, recent_weight = inner_fit_validation(
        history_rows(cohort, "recent_60d", 1), origins
    )
    eval_rows = cohort.calibration_rows
    hold_rows = cohort.holdout_rows
    for label, rows in (
        ("fit", fit_rows),
        ("weights", weight_rows),
        ("recent weights", recent_weight),
    ):
        assert_rows_disjoint(rows, hold_rows, label)
        assert_rows_disjoint(rows, eval_rows, label)
    fit_pos = locate(fit_rows)
    weight_pos = locate(weight_rows)
    eval_pos = locate(eval_rows)
    hold_pos = locate(hold_rows)
    dev_pos = locate(
        np.flatnonzero(cohort.split == 0)[
            np.isin(np.flatnonzero(cohort.split == 0), union)
        ]
    )
    cutoffs = origins[union]
    _log(
        f"rows union={union.size} fit={fit_pos.size} "
        f"eval={eval_pos.size} holdout={hold_pos.size}"
    )
    carb_index = contextual_names.index("mins_since_last_carb")
    carb_minutes = np.asarray(contextual[:, carb_index], dtype=np.float64)
    glucose, glucose_now, meal_elevation, profile = _glucose_matrix(
        mmap_path, union, carb_minutes
    )
    peak = max(peak, _rss_mb())
    offsets = events.column("utc_offset_min").to_numpy()
    available = events.column("available_utc").to_numpy()
    glucose_values = events.column("glucose_mgdl").to_numpy()
    hour, dow = _local_clock(cutoffs, event_utc, offsets)
    prev_day = _glucose_at(
        event_utc, available, glucose_values, cutoffs, cutoffs - 86400
    )
    del events
    hour_bins = np.full(hour.shape[0], -1, dtype=np.int64)
    known_hour = np.isfinite(hour)
    hour_bins[known_hour] = np.floor(hour[known_hour]).astype(np.int64)
    hour_mean, hour_std = fit_hour_baseline(
        hour_bins, glucose_now, fit_pos, hold_pos
    )
    clock = circadian_features(
        hour, dow, glucose_now, prev_day, hour_mean, hour_std
    )
    wear = pq.read_table(
        root / "data_local" / "processed" / "wearables.parquet",
        columns=[
            "record_type",
            "start_utc",
            "end_utc",
            "available_utc",
            "value",
            "category",
        ],
    ).to_pydict()
    sleep = _stream(wear, _SLEEP_TYPE)
    energy = _stream(wear, _KCAL_TYPE)
    steps = _stream(wear, _STEPS_TYPE)
    hr = _stream(wear, _HR_TYPE)
    hrv = _stream(wear, _HRV_TYPE)
    del wear
    workouts = pq.read_table(
        root / "data_local" / "processed" / "workouts.parquet",
        columns=["start_utc", "end_utc", "available_utc"],
    ).to_pydict()
    context: dict[str, np.ndarray] = dict(clock)
    context["meal_elevation_min"] = meal_elevation
    context["sl_mins_24h"] = interval_minutes(
        sleep["start"],
        sleep["end"],
        sleep["avail"],
        sleep["category"],
        cutoffs,
        86400,
    )
    context["sl_core_min_24h"] = interval_minutes(
        sleep["start"],
        sleep["end"],
        sleep["avail"],
        sleep["category"],
        cutoffs,
        86400,
        stage="Core",
    )
    context["sl_deep_min_24h"] = interval_minutes(
        sleep["start"],
        sleep["end"],
        sleep["avail"],
        sleep["category"],
        cutoffs,
        86400,
        stage="Deep",
    )
    context["sl_rem_min_24h"] = interval_minutes(
        sleep["start"],
        sleep["end"],
        sleep["avail"],
        sleep["category"],
        cutoffs,
        86400,
        stage="REM",
    )
    origin_sleep = interval_minutes(
        sleep["start"],
        sleep["end"],
        sleep["avail"],
        sleep["category"],
        cutoffs,
        300,
    )
    completed, _since = last_completed_duration(
        sleep["start"], sleep["end"], sleep["avail"], sleep["category"], cutoffs
    )
    context["sl_last_completed_min"] = completed
    sleep_hours = _local_clock(
        np.asarray(sleep["start"], dtype=np.int64), event_utc, offsets
    )[0].tolist()
    context["sl_regularity_7d"] = sleep_regularity(
        sleep["start"],
        sleep["end"],
        sleep["avail"],
        sleep["category"],
        sleep_hours,
        cutoffs,
    )
    context["sl_dev_baseline"] = apply_deviation(
        context["sl_mins_24h"],
        fit_scalar_baseline(context["sl_mins_24h"], fit_pos, hold_pos),
    )
    energy = _dedupe_numeric(energy)
    steps = _dedupe_numeric(steps)
    _log("activity windows")
    kcal_6, kcal_12, kcal_24, kcal_2 = prorated_totals_multi(
        energy["start"],
        energy["end"],
        energy["avail"],
        energy["value"],
        cutoffs,
        [6 * 3600, 12 * 3600, 24 * 3600, 2 * 3600],
    )
    step_6, step_12, step_24 = prorated_totals_multi(
        steps["start"],
        steps["end"],
        steps["avail"],
        steps["value"],
        cutoffs,
        [6 * 3600, 12 * 3600, 24 * 3600],
    )
    context["ex_kcal_6h"] = kcal_6
    context["ex_kcal_12h"] = kcal_12
    context["ex_kcal_24h"] = kcal_24
    context["ex_steps_6h"] = step_6
    context["ex_steps_12h"] = step_12
    context["ex_steps_24h"] = step_24
    duration_values = [
        max(end - start, 0) / 60.0
        for start, end in zip(workouts["start_utc"], workouts["end_utc"])
    ]
    context["ex_duration_24h_min"] = prorated_totals(
        [int(item) for item in workouts["start_utc"]],
        [int(item) for item in workouts["end_utc"]],
        [int(item) for item in workouts["available_utc"]],
        duration_values,
        cutoffs,
        86400,
    )
    context["ex_rel_kcal_24h"] = apply_ratio(
        context["ex_kcal_24h"],
        fit_scalar_median(context["ex_kcal_24h"], fit_pos, hold_pos),
    )
    kcal_2h = kcal_2
    roc = glucose[:, glucose_names().index("a_roc_30m")].astype(np.float64)
    interaction = np.full(cutoffs.shape[0], np.nan, dtype=np.float64)
    both = np.isfinite(roc) & np.isfinite(kcal_2h)
    interaction[both] = roc[both] * kcal_2h[both]
    context["ex_roc30_x_kcal_2h"] = interaction
    hr_stats = point_window_stats(
        np.asarray(hr["start"]),
        np.asarray(hr["avail"]),
        np.asarray(hr["value"]),
        cutoffs,
        mean_sec=3600,
        delta_sec=1800,
        coverage_sec=6 * 3600,
    )
    context["hr_mean_60m"] = hr_stats["mean"]
    context["hr_delta_30m"] = hr_stats["delta"]
    context["hr_age_min"] = hr_stats["age_min"]
    context["hr_coverage_6h"] = hr_stats["coverage"]
    context["hr_dev_baseline"] = apply_deviation(
        hr_stats["mean"],
        fit_scalar_baseline(hr_stats["mean"], fit_pos, hold_pos),
    )
    hrv_stats = point_window_stats(
        np.asarray(hrv["start"]),
        np.asarray(hrv["avail"]),
        np.asarray(hrv["value"]),
        cutoffs,
        mean_sec=86400,
        delta_sec=86400,
        coverage_sec=86400,
    )
    context["hrv_dev_baseline"] = apply_deviation(
        hrv_stats["latest"],
        fit_scalar_baseline(hrv_stats["latest"], fit_pos, hold_pos),
    )
    context["hr_recovery_delta"] = heart_rate_recovery(
        hr["start"],
        hr["avail"],
        hr["value"],
        [int(item) for item in workouts["start_utc"]],
        [int(item) for item in workouts["end_utc"]],
        [int(item) for item in workouts["available_utc"]],
        cutoffs,
    )
    missing_context = [name for name in CONTEXT_NAMES if name not in context]
    if missing_context:
        raise RuntimeError(f"Context features missing {missing_context}")
    columns = {
        name: glucose[:, index] for index, name in enumerate(glucose_names())
    }
    columns.update(context)
    peak = max(peak, _rss_mb())
    _log("features assembled")
    model_root = assert_private_output_path(
        root / "models_local" / "phase19_wave2"
    )
    cache_root = assert_private_output_path(
        root / "data_local" / "cache" / "phase19_wave2"
    )
    model_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_root / "circadian_baseline.npz",
        hour_mean=hour_mean,
        hour_std=hour_std,
    )
    runs = root / "models_local" / "phase18_wave2" / "runs"
    broad_dir = root / "models_local" / "phase19_wave1" / "broad_full_s6"
    recent_dir = root / "models_local" / "phase19_wave1" / "recent_60d_s1"
    probe = np.asarray(contextual[fit_pos[:32]], dtype=np.float64)
    broad = _activate(broad_dir, probe)
    recent = _activate(recent_dir, probe)
    need = np.unique(np.concatenate([recent_weight, eval_rows]))
    need_pos = locate(need)
    local = {int(row): index for index, row in enumerate(need)}
    blend = blend_parents(
        predict_executable(broad, contextual[need_pos]),
        predict_executable(recent, contextual[need_pos]),
        targets[need_pos],
        np.asarray([local[int(row)] for row in recent_weight], dtype=np.int64),
    )
    restored = blend["prediction"][
        np.asarray([local[int(row)] for row in eval_rows], dtype=np.int64)
    ]
    truth = targets[eval_pos]
    controls: list[dict[str, Any]] = []
    predictions: dict[str, np.ndarray] = {
        "restored_baseline_lightgbm": restored
    }
    sealed_models: dict[str, dict[str, Any]] = {}
    base_metrics = path_metrics(truth, restored)
    controls.append(
        _row(
            "restored_baseline_lightgbm",
            "reference",
            base_metrics,
            0.0,
            0.0,
            0.0,
            float("nan"),
            float("nan"),
            1.0,
            0,
            0.0,
        )
    )
    jobs: list[tuple[str, str, list[str]]] = [
        ("baseline_cgm_only", "cgm", []),
        ("baseline_contextual", "contextual", []),
    ]
    for family_id in _FAMILY_IDS:
        jobs.append(
            (
                f"baseline_plus_{family_id}",
                "contextual",
                _family_columns(family_id),
            )
        )
    jobs.append(
        ("baseline_plus_circadian", "contextual", list(CIRCADIAN_NAMES))
    )
    jobs.append(
        (
            "baseline_plus_wearable_sleep",
            "contextual",
            list(WEARABLE_SLEEP_NAMES),
        )
    )
    baseline_eval = np.asarray(contextual[eval_pos], dtype=np.float64)
    for name, kind, added in jobs:
        if kind == "cgm":
            matrix = np.asarray(cgm_only, dtype=np.float64)
            names = list(cgm_names)
            added_block = matrix[eval_pos][:, :0]
        else:
            extra = None
            if added:
                extra = np.column_stack([columns[item] for item in added])
            matrix = _assemble(np.asarray(contextual, dtype=np.float64), extra)
            names = contextual_names + added
            width = len(contextual_names)
            added_block = matrix[eval_pos][:, width:]
        sealed, prediction, elapsed = _train(
            name,
            matrix,
            names,
            targets,
            fit_pos,
            weight_pos,
            eval_pos,
            model_root,
        )
        sealed_models[name] = sealed
        predictions[name] = prediction
        metrics = path_metrics(truth, prediction)
        redundancy = (
            max_abs_correlation(added_block, baseline_eval, max_rows=1500)
            if added
            else float("nan")
        )
        missing = (
            missingness(added_block) if added else missingness(matrix[eval_pos])
        )
        controls.append(
            {
                "_pending": name,
                "metrics": metrics,
                "elapsed": elapsed,
                "missing": missing,
                "redundancy": redundancy,
                "n_added": len(added),
            }
        )
        del matrix
        gc.collect()
        peak = max(peak, _rss_mb())
    contextual_pred = predictions["baseline_contextual"]
    contextual_mae = path_metrics(truth, contextual_pred)["mae"]
    family_rows = []
    p_values = []
    for pending in controls:
        if "_pending" not in pending:
            continue
        name = pending["_pending"]
        test = block_skill_test(truth, contextual_pred, predictions[name])
        stable = fold_stability(truth, contextual_pred, predictions[name])
        skill = skill_of(contextual_mae, pending["metrics"]["mae"])
        family_id = _control_family(name)
        p_values.append(test["p_value"] if family_id else float("nan"))
        family_rows.append((pending, test, stable, skill, family_id))
    adjusted = benjamini_hochberg(np.asarray(p_values, dtype=np.float64))
    finished: list[dict[str, Any]] = [controls[0]]
    simple_names = ["a_roc_30m", "d_zscore_60m", "d_range_pos_60m"]
    simple_block = np.column_stack(
        [columns[name][eval_pos] for name in simple_names]
    )
    for index, (pending, test, stable, skill, family_id) in enumerate(
        family_rows
    ):
        name = pending["_pending"]
        raw_p = adjusted[index]
        p_adj = (
            float(raw_p) if family_id and np.isfinite(raw_p) else float("nan")
        )
        decision = "reference"
        if name == "baseline_cgm_only":
            decision = "control"
        elif name == "baseline_contextual":
            decision = "control"
        elif family_id:
            decision = decide_family(
                skill=skill,
                adjusted_p=p_adj,
                missing=pending["missing"],
                redundancy=pending["redundancy"],
                stable=bool(stable["stable"]),
                n_rows=pending["metrics"]["n_rows"],
                family_id=family_id,
            )
            if family_id == "F":
                osc = np.column_stack(
                    [
                        columns[item][eval_pos]
                        for item in (
                            "f_rsi_14",
                            "f_wt1",
                            "f_wt2",
                            "f_stoch_60m",
                        )
                    ]
                )
                simple_corr = max_abs_correlation(osc, simple_block)
                if skill <= 0.0 or (
                    np.isfinite(simple_corr)
                    and simple_corr >= 0.90
                    and skill < 0.15
                ):
                    decision = "reject"
                pending["redundancy"] = max(
                    pending["redundancy"]
                    if np.isfinite(pending["redundancy"])
                    else 0.0,
                    simple_corr if np.isfinite(simple_corr) else 0.0,
                )
        finished.append(
            _row(
                name,
                decision,
                pending["metrics"],
                skill if name != "baseline_contextual" else 0.0,
                p_adj,
                pending["missing"],
                pending["redundancy"],
                stable["positive_folds"],
                stable["stable"],
                pending["n_added"],
                pending["elapsed"],
            )
        )
    retained = [
        row["name"].replace("baseline_plus_", "")
        for row in finished
        if row["decision"] == "retain"
    ]
    added_names: list[str] = []
    for family_id in retained:
        added_names.extend(_family_columns(family_id))
    if added_names:
        matrix = _assemble(
            np.asarray(contextual, dtype=np.float64),
            np.column_stack([columns[name] for name in added_names]),
        )
        names = contextual_names + added_names
        sealed, prediction, elapsed = _train(
            "selected_combined",
            matrix,
            names,
            targets,
            fit_pos,
            weight_pos,
            eval_pos,
            model_root,
        )
        sealed_models["selected_combined"] = sealed
        predictions["selected_combined"] = prediction
        metrics = path_metrics(truth, prediction)
        test = block_skill_test(truth, contextual_pred, prediction)
        stable = fold_stability(truth, contextual_pred, prediction)
        finished.append(
            _row(
                "selected_combined",
                "selected",
                metrics,
                skill_of(contextual_mae, metrics["mae"]),
                test["p_value"],
                missingness(matrix[eval_pos][:, len(contextual_names) :]),
                max_abs_correlation(
                    matrix[eval_pos][:, len(contextual_names) :],
                    np.asarray(contextual[eval_pos]),
                ),
                stable["positive_folds"],
                stable["stable"],
                len(added_names),
                elapsed,
            )
        )
    else:
        names = list(contextual_names)
        matrix = np.asarray(contextual, dtype=np.float64)
        prediction = predictions["baseline_contextual"]
        finished.append(
            _row(
                "selected_combined",
                "selected",
                path_metrics(truth, prediction),
                0.0,
                float("nan"),
                missingness(matrix[eval_pos]),
                float("nan"),
                4.0,
                1.0,
                0,
                0.0,
            )
        )
    selected_model = sealed_models.get(
        "selected_combined", sealed_models["baseline_contextual"]
    )
    gain = gain_and_split(selected_model["independent"])
    shap = shap_mean_abs(selected_model["independent"][11], matrix[eval_pos])
    ablation = _ablation(
        selected_model,
        matrix,
        names,
        contextual_names,
        truth,
        eval_pos,
        added_names,
    )
    perm = _permutation(
        selected_model,
        matrix,
        names,
        contextual_names,
        truth,
        eval_pos,
        added_names,
    )
    selected_matrix = matrix[:, : len(names)]
    # Selected columns only, split by partition. Holdout is not scored.
    hashes = {
        "dev": _write_split(cache_root, "dev", selected_matrix[dev_pos]),
        "cal": _write_split(cache_root, "cal", selected_matrix[eval_pos]),
        "holdout": _write_split(
            cache_root, "holdout", selected_matrix[hold_pos]
        ),
    }
    np.save(cache_root / "dev_rows.npy", np.asarray(dev_pos, dtype=np.int64))
    np.save(cache_root / "cal_rows.npy", np.asarray(eval_pos, dtype=np.int64))
    np.save(
        cache_root / "holdout_rows.npy", np.asarray(hold_pos, dtype=np.int64)
    )
    code = preprocessing_code_fingerprint()
    manifest = {
        "version": computation_version(code).as_dict(),
        "registry_families": [family.family_id for family in build_registry()],
        "selected_names": names,
        "retained_families": retained,
        "rejected_families": [
            row["name"].replace("baseline_plus_", "")
            for row in finished
            if row["decision"] == "reject"
        ],
        "holdout_used_for_selection": False,
        "evaluation_partition": "chronological_calibration",
        "fit_partition": "train_stride6_inner_purged",
        "cache_key": feature_cache_key(
            registry_version=REGISTRY_VERSION,
            feature_names=names,
            parameters=registry_parameters(),
            input_schema="phase18_contextual_plus_phase19_wave2",
            availability_scenario=AVAILABILITY_SCENARIO,
            source_fingerprint=meta["origin_hash"],
            origin_identity=meta["origin_hash"],
            preprocessing_code=code,
            numerical_precision=PRECISION,
        ),
        "split_sha256": hashes,
        "parameters": registry_parameters(),
    }
    (cache_root / "selected_contract.json").write_text(
        json.dumps(_json_ready(manifest), sort_keys=True), encoding="utf-8"
    )
    sleep_eval = origin_sleep[eval_pos]
    summary = {
        "controls": finished,
        "retained_families": retained,
        "selected_names": names,
        "sleep": {
            "origin_bin_finite_fraction": _finite_fraction(
                origin_sleep[eval_pos]
            ),
            "mins_24h_finite_fraction": _finite_fraction(
                context["sl_mins_24h"][eval_pos]
            ),
            "numeric_value_finite_fraction": _finite_fraction(
                np.asarray(sleep["value"], dtype=np.float64)
            ),
            "n_eval": int(sleep_eval.shape[0]),
        },
        "family_g_profile": profile,
        "gain_top": _top_names(names, gain["gain"], 8),
        "split_top": _top_names(names, gain["split"], 8),
        "shap_top": _top_names(names, shap, 8),
        "ablation_mae_increase": ablation,
        "permutation_mae_increase": perm,
        "dev_contextual_mae": contextual_mae,
        "restored_dev_mae": base_metrics["mae"],
        "wall_clock_sec": round(time.perf_counter() - started, 3),
        "peak_rss_mb": round(max(peak, _rss_mb()), 1),
        "split_sha256": hashes,
        "model_sha256": {
            name: sha256_file(model_root / name / "graph.json")
            for name in sealed_models
        },
        "holdout_used_for_selection": False,
        "unused_run_dirs_present": (runs / FULL_RUN).is_dir()
        and (runs / RECENT_RUN).is_dir(),
    }
    (cache_root / "summary.json").write_text(
        json.dumps(_json_ready(summary), sort_keys=True), encoding="utf-8"
    )
    _log(f"wave2 done sec={summary['wall_clock_sec']} retained={retained}")
    return summary


def _dedupe_numeric(stream: dict[str, list[Any]]) -> dict[str, list[Any]]:
    """Drop exact duplicate numeric intervals. A new value stays."""
    seen: set[tuple[int, int, int, float]] = set()
    out: dict[str, list[Any]] = {
        "start": [],
        "end": [],
        "avail": [],
        "value": [],
        "category": [],
    }
    rows = zip(
        stream["start"],
        stream["end"],
        stream["avail"],
        stream["value"],
        stream["category"],
    )
    for start, end, avail, value, category in rows:
        key = (int(start), int(end), int(avail), float(value))
        if key in seen:
            continue
        seen.add(key)
        out["start"].append(int(start))
        out["end"].append(int(end))
        out["avail"].append(int(avail))
        out["value"].append(float(value))
        out["category"].append(category)
    return out


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _finite_fraction(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return float("nan")
    return round(float(np.mean(np.isfinite(array))), 6)


def _control_family(name: str) -> str:
    if name.startswith("baseline_plus_") and name[-1] in _FAMILY_IDS:
        return name[-1]
    if name == "baseline_plus_circadian":
        return "circadian"
    if name == "baseline_plus_wearable_sleep":
        return "wearable_sleep"
    return ""


def _row(
    name: str,
    decision: str,
    metrics: dict[str, float],
    skill: float,
    adjusted_p: float,
    missing: float,
    redundancy: float,
    positive_folds: float,
    stable: float,
    n_added: int,
    elapsed: float,
) -> dict[str, Any]:
    return {
        "name": name,
        "decision": decision,
        "dev_mae": None
        if metrics["mae"] != metrics["mae"]
        else round(metrics["mae"], 4),
        "skill": None if skill != skill else round(float(skill), 4),
        "p90": None
        if metrics["p90"] != metrics["p90"]
        else round(metrics["p90"], 4),
        "p95": None
        if metrics["p95"] != metrics["p95"]
        else round(metrics["p95"], 4),
        "adjusted_p": None
        if adjusted_p != adjusted_p
        else round(float(adjusted_p), 4),
        "missingness": None if missing != missing else round(float(missing), 4),
        "redundancy": None
        if redundancy != redundancy
        else round(float(redundancy), 4),
        "positive_folds": positive_folds,
        "stable": stable,
        "n_added": int(n_added),
        "runtime_sec": round(float(elapsed), 3),
        "n_rows": metrics["n_rows"],
    }


def _top_names(
    names: list[str], scores: list[float], limit: int
) -> list[dict[str, float | str]]:
    if not scores:
        return []
    order = np.argsort(np.asarray(scores, dtype=np.float64))[::-1]
    rows = []
    for index in order[:limit]:
        if index >= len(names):
            continue
        rows.append(
            {
                "name": names[int(index)],
                "score": round(float(scores[int(index)]), 4),
            }
        )
    return rows


def _ablation(
    model: dict[str, Any],
    matrix: np.ndarray,
    names: list[str],
    baseline_names: list[str],
    truth: np.ndarray,
    eval_pos: np.ndarray,
    added: list[str],
) -> dict[str, float]:
    if not added:
        return {}
    base = path_metrics(truth, predict_executable(model, matrix[eval_pos]))[
        "mae"
    ]
    out: dict[str, float] = {}
    groups = {
        family: _family_columns(family)
        for family in (*_FAMILY_IDS, "circadian", "wearable_sleep")
    }
    for family, members in groups.items():
        present = [name for name in members if name in names]
        if not present:
            continue
        blocked = np.array(matrix[eval_pos], copy=True)
        for name in present:
            blocked[:, names.index(name)] = np.nan
        mae = path_metrics(truth, predict_executable(model, blocked))["mae"]
        out[family] = round(float(mae - base), 4)
    del baseline_names
    return out


def _permutation(
    model: dict[str, Any],
    matrix: np.ndarray,
    names: list[str],
    baseline_names: list[str],
    truth: np.ndarray,
    eval_pos: np.ndarray,
    added: list[str],
) -> dict[str, float]:
    del baseline_names, added
    base = path_metrics(truth, predict_executable(model, matrix[eval_pos]))[
        "mae"
    ]
    out: dict[str, float] = {}
    groups = {
        family: _family_columns(family)
        for family in (*_FAMILY_IDS, "circadian", "wearable_sleep")
    }
    eval_matrix = np.asarray(matrix[eval_pos], dtype=np.float64)
    for family, members in groups.items():
        present = [names.index(name) for name in members if name in names]
        if not present:
            continue
        shuffled = permute_block_columns(
            eval_matrix,
            np.asarray(present, dtype=np.int64),
            n_blocks=8,
            seed=_PERM_SEED[family],
        )
        mae = path_metrics(truth, predict_executable(model, shuffled))["mae"]
        out[family] = round(float(mae - base), 4)
    return out
