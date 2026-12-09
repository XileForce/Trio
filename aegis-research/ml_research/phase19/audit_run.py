"""Phase 1.9A–1.9E audit on the local Phase 1.8 artifacts.

Personal arrays stay under ``data_local`` and ``models_local``. The
returned ``public`` dict is safe to render into the repository report.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from ml_research.evaluation import make_chronological_splits
from ml_research.manifest import sha256_file
from ml_research.phase16.screen_data import candidate_origins
from ml_research.phase17.lightgbm_trajectories import select_bounded_origins
from ml_research.phase17.provenance_cache import hash_ordered_origins
from ml_research.phase17.sequence_contract import channel_names_for
from ml_research.phase17.typed_channels import build_model, roles_for
from ml_research.phase18.artifacts import load_checkpoint
from ml_research.phase18.calibration48 import (
    apply_residual_offsets,
    apply_symmetric_interval,
)
from ml_research.phase18.cohorts import (
    PURGE_SECONDS,
    cohort_from_origins,
    history_rows,
    inner_fit_validation,
)
from ml_research.phase18.freeze import FULL_RUN, LSTM_RUN, RECENT_RUN
from ml_research.phase18.specs import spec_for
from ml_research.phase18.train_loop import predict_absolute
from ml_research.phase18.wave3 import (
    PHASE17_LGBM_LSTM,
    WAVE2_LGBM_HOLDOUT,
    WAVE2_LSTM_CAL,
    WAVE2_LSTM_HOLDOUT,
    _blend_fixed,
)
from ml_research.phase19.baseline import (
    apply_abstention,
    common_emitted_report,
    control_card,
    coverage_card,
    endpoint_block,
    fit_executable_calibration,
    paired_against,
    subset_mae,
)
from ml_research.phase19.export_gate import seal_exported_graph
from ml_research.phase19.feature_audit import (
    LIGHTGBM_NAMES,
    apply_coverage,
    column_coverage,
    lightgbm_catalog,
    lstm_catalog,
)
from ml_research.phase19.graph import (
    load_independent_texts,
    load_parent_graph,
    predict_blend,
    predict_components,
    predict_executable,
)
from ml_research.phase19.independence import (
    corrected_rows,
    evidence_mode,
    observation_overlap,
    outcome_overlap,
    protocol_record,
    range_summary,
)
from ml_research.phase19.parity import (
    FLOAT32_ROUNDTRIP_ATOL_MGDL,
    MATERIAL_MODEL_ATOL_MGDL,
    RELOAD_ATOL_MGDL,
    hide_columns,
    numerical_parity,
)
from ml_research.phase19.report import render_public_report
from ml_research.phase19.reproduce import (
    assert_disjoint,
    blend_parents,
    fit_parent_graph,
)
from ml_research.phase19.sleep_audit import (
    ASLEEP_TOKEN,
    AWAKE_TOKEN,
    IN_BED_TOKEN,
    diagnose_sleep_stream,
)
from ml_research.privacy import assert_private_output_path
from ml_research.regimes import classify_cutoffs_by_regime

WEARABLE_COLUMNS = (
    "hr_latest",
    "hr_mean_30m",
    "hr_mean_2h",
    "active_kcal_30m",
    "active_kcal_2h",
    "steps_1h",
    "steps_3h",
    "workout_active_flag",
    "workout_elapsed_min",
    "workout_kcal_so_far",
    "mins_since_last_workout_end",
    "hrv_latest_ms",
    "rhr_latest_bpm",
    "exercise_mins_30m",
    "sleep_mins_last_24h",
    "hours_since_sleep_end",
    "sleep_available_flag",
    "watch_worn_flag",
)
_SLEEP_TYPE = "HKCategoryTypeIdentifierSleepAnalysis"
_TYPE_NAMES = {
    "HKQuantityTypeIdentifierHeartRate": "heart_rate",
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": "hrv",
    "HKQuantityTypeIdentifierRestingHeartRate": "resting_heart_rate",
    "HKQuantityTypeIdentifierActiveEnergyBurned": "active_energy",
    "HKQuantityTypeIdentifierBasalEnergyBurned": "basal_energy",
    "HKQuantityTypeIdentifierStepCount": "steps",
    "HKQuantityTypeIdentifierAppleExerciseTime": "exercise_minutes",
    _SLEEP_TYPE: "sleep",
}


def _log(message: str) -> None:
    print(f"[phase19-wave1] {message}", flush=True)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _checked_npy(path: Path) -> np.ndarray:
    stamp = path.with_suffix(".sha256")
    if stamp.is_file():
        expected = stamp.read_text(encoding="utf-8").strip()
        if expected != sha256_file(path):
            raise RuntimeError(f"Checksum failed for {path.name}.")
    manifest = path.with_suffix(".manifest.json")
    if manifest.is_file():
        body = _read_json(manifest)
        if body.get("content_sha256") not in (None, sha256_file(path)):
            raise RuntimeError(f"Manifest checksum failed for {path.name}.")
    return np.load(path)


def _tree_sha256(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _max_abs(report: dict[str, Any]) -> float | None:
    value = report.get("max_abs_mgdl")
    return None if value is None else float(value)


def _parent_graph(
    dest: Path,
    features: np.ndarray,
    targets: np.ndarray,
    fit_rows: np.ndarray,
    weight_rows: np.ndarray,
    names: list[str],
    texts: list[str | None],
    probe: np.ndarray,
) -> dict[str, Any]:
    dest = assert_private_output_path(dest)
    if (dest / "graph.json").is_file():
        _log(f"reload {dest.name}")
        graph = load_parent_graph(dest)
    else:
        _log(f"fit {dest.name}")
        fitted = fit_parent_graph(
            features,
            targets,
            fit_rows,
            weight_rows,
            names,
            recovered_independent=texts,
        )
        graph = fitted["graph"]
    return seal_exported_graph(graph, dest, probe)


def _require_texts(texts: list[str | None]) -> list[str | None]:
    missing = [step for step, text in enumerate(texts) if text is None]
    if missing:
        raise RuntimeError(
            "Persisted independent boosters are missing at steps "
            + ", ".join(str(step) for step in missing)
        )
    return texts


def _lstm_runtime_probe(
    root: Path, hold_rows: np.ndarray, stored_hold: np.ndarray
) -> dict[str, Any]:
    """32-row CPU replay of the persisted contextual LSTM versus its cache."""
    run = (
        root
        / "models_local"
        / "phase18_wave2"
        / "runs"
        / LSTM_RUN
    )
    spec = spec_for("lstm_contextual", 288)
    model = build_model(spec)
    sidecar = load_checkpoint(run / "model.pt", model)
    coverage = _read_json(
        root / "data_local" / "cache" / "phase18_sequences" / "coverage.json"
    )
    parent = coverage["parent"]
    source = np.load(
        root
        / "data_local"
        / "cache"
        / "phase18_sequences"
        / parent["relative_array"],
        mmap_mode="r",
    )
    names = channel_names_for("contextual")
    rows = np.asarray(hold_rows[:32], dtype=np.int64)
    info = {
        "target_center": sidecar["target_center"],
        "target_scale": sidecar["target_scale"],
        "amp": sidecar.get("amp"),
    }
    predicted, _quantiles = predict_absolute(
        model,
        source,
        rows,
        names,
        roles_for(names),
        sidecar["channel_stats"],
        info,
        tuple(range(48)),
        288,
        device=torch.device("cpu"),
        delta=False,
        batch_size=32,
    )
    # The cached trajectories were produced with CUDA bfloat16. CPU
    # float32 is the comparison path, so the tolerance is half a mg/dL
    # rather than a float32 round trip.
    atol = 0.5 if sidecar.get("amp") == "bf16" else FLOAT32_ROUNDTRIP_ATOL_MGDL
    report = numerical_parity(predicted, stored_hold[:32], atol=atol)
    return {
        "max_abs_mgdl": report["max_abs_mgdl"],
        "n_mask_mismatch": report["n_mask_mismatch"],
        "equivalent": report["equivalent"],
        "atol_mgdl": atol,
        "device": "cpu",
        "amp": sidecar.get("amp"),
        "n_rows": int(rows.size),
    }


def _time_overlap(
    evaluation: np.ndarray, other: np.ndarray, horizon: int
) -> dict[str, int]:
    """Exact matches, span overlap, and outcome reach. Times stay here."""
    left = np.asarray(evaluation, dtype=np.int64)
    right = np.sort(np.asarray(other, dtype=np.int64))
    if left.size == 0 or right.size == 0:
        return {
            "exact_timestamps": 0,
            "inside_other_span": 0,
            "outcomes_reaching_evaluation": 0,
        }
    exact = int(np.isin(left, right).sum())
    inside = int(np.sum((left >= right[0]) & (left <= right[-1])))
    previous = np.searchsorted(right, left, side="left") - 1
    valid = previous >= 0
    delta = np.zeros(left.shape[0], dtype=np.int64)
    delta[valid] = left[valid] - right[previous[valid]]
    reaching = int(np.sum(valid & (delta > 0) & (delta <= int(horizon))))
    return {
        "exact_timestamps": exact,
        "inside_other_span": inside,
        "outcomes_reaching_evaluation": reaching,
    }


def _channel_rates(
    mmap_path: Path, shape: tuple[int, int, int]
) -> dict[str, float]:
    """Fraction of bins whose observation flag is on. Chunked.

    The file is a NumPy array. A raw memmap would skip the header and
    rotate the channels.
    """
    array = np.load(mmap_path, mmap_mode="r")
    if tuple(int(item) for item in array.shape) != tuple(shape):
        raise RuntimeError("Sequence cache shape drifted.")
    names = (
        "hr_observed",
        "active_energy_observed",
        "steps_observed",
        "sleep_observed",
        "workout_observed",
    )
    indexes = {
        "hr_observed": 5,
        "active_energy_observed": 7,
        "steps_observed": 9,
        "sleep_observed": 11,
        "workout_observed": 13,
    }
    totals = {name: 0.0 for name in names}
    origin_hits = {name: 0.0 for name in names}
    count = 0
    origins = 0
    for start in range(0, shape[0], 4096):
        stop = min(shape[0], start + 4096)
        block = np.asarray(array[start:stop], dtype=np.float32)
        count += int(block.shape[0] * block.shape[1])
        origins += int(block.shape[0])
        for name, index in indexes.items():
            flag = block[:, :, index] > 0.5
            totals[name] += float(np.sum(flag))
            origin_hits[name] += float(np.sum(flag[:, -1]))
    del array
    rates = {}
    for name in names:
        rates[name] = round(totals[name] / max(count, 1), 6)
        rates[name + "_at_origin"] = round(
            origin_hits[name] / max(origins, 1), 6
        )
    return rates


def _stream_counts(processed: Path) -> dict[str, int]:
    wear = pq.read_table(
        processed / "wearables.parquet",
        columns=["record_type", "value", "category"],
    )
    labels = wear.column("record_type").to_pylist()
    values = wear.column("value").to_pylist()
    categories = wear.column("category").to_pylist()
    counts = {name: 0 for name in _TYPE_NAMES.values()}
    sleep_asleep = 0
    sleep_awake = 0
    sleep_inbed = 0
    sleep_value_missing = 0
    sleep_records = 0
    for label, value, category in zip(labels, values, categories):
        short = _TYPE_NAMES.get(str(label))
        if short is None:
            continue
        counts[short] += 1
        if short != "sleep":
            continue
        sleep_records += 1
        text = str(category)
        if ASLEEP_TOKEN in text:
            sleep_asleep += 1
        if AWAKE_TOKEN in text and ASLEEP_TOKEN not in text:
            sleep_awake += 1
        if IN_BED_TOKEN in text:
            sleep_inbed += 1
        try:
            missing = not np.isfinite(float(value))
        except (TypeError, ValueError):
            missing = True
        if missing:
            sleep_value_missing += 1
    insulin_n = pq.read_table(
        processed / "insulin.parquet", columns=["start_utc"]
    ).num_rows
    meals_n = pq.read_table(
        processed / "meals.parquet", columns=["event_utc"]
    ).num_rows
    manual_n = pq.read_table(
        processed / "manual_context.parquet", columns=["event_utc"]
    ).num_rows
    workouts_n = pq.read_table(
        processed / "workouts.parquet", columns=["start_utc"]
    ).num_rows
    counts.update(
        {
            "sleep_asleep_category": sleep_asleep,
            "sleep_awake_category": sleep_awake,
            "sleep_in_bed_category": sleep_inbed,
            "sleep_numeric_value_missing": sleep_value_missing,
            "sleep_records": sleep_records,
            "insulin_records": int(insulin_n),
            "meal_records": int(meals_n),
            "manual_records": int(manual_n),
            "workout_records": int(workouts_n),
        }
    )
    return counts


def _interval_pick(intervals: dict[str, Any], kind: str, index: int) -> str:
    row = intervals[kind][index]
    return f"{row.get('mean')} [{row.get('ci95_lo')}, {row.get('ci95_hi')}]"


def run_wave1(root: Path) -> dict[str, Any]:
    """Recover the graph, score the six controls, and write both reports."""
    root = Path(root)
    _log("loading fixed cohort")
    events = pq.read_table(
        root / "data_local" / "processed" / "cgm.parquet",
        columns=["event_utc"],
    ).column("event_utc").to_numpy()
    origins = candidate_origins(
        events, context_length=288, horizon=48, stride=1
    )
    target_meta = _read_json(
        root / "data_local" / "cache" / "phase18_wave2" / "targets.json"
    )
    if hash_ordered_origins(origins) != target_meta["origin_hash"]:
        raise RuntimeError("Origin vector does not match the target cache.")
    cohort = cohort_from_origins(origins)
    hold_rows = cohort.holdout_rows
    cal_rows = cohort.calibration_rows
    feature_dir = root / "data_local" / "cache" / "phase18_wave2" / "lightgbm"
    feature_meta = _read_json(feature_dir / "features.json")
    names = list(feature_meta["names"]["contextual"])
    if names != list(LIGHTGBM_NAMES):
        raise RuntimeError(
            "Contextual feature names drifted from the contract."
        )
    union = np.load(feature_dir / "union.npy")
    features = np.load(feature_dir / "contextual.npy")
    targets_all = np.load(
        root / "data_local" / "cache" / "phase18_wave2" / "targets.npy"
    )
    if features.shape != (union.shape[0], 72):
        raise RuntimeError("Feature cache shape drifted.")
    if targets_all.shape[0] != origins.shape[0]:
        raise RuntimeError("Target cache is not aligned to the origin vector.")
    targets = np.asarray(targets_all[union], dtype=np.float64)
    locator = np.full(origins.shape[0], -1, dtype=np.int64)
    locator[union] = np.arange(union.shape[0])

    def locate(rows: np.ndarray) -> np.ndarray:
        pos = locator[np.asarray(rows, dtype=np.int64)]
        if np.any(pos < 0):
            raise RuntimeError(
                "A required row is missing from the feature cache."
            )
        return pos

    full_history = history_rows(cohort, "full", 6)
    recent_history = history_rows(cohort, "recent_60d", 1)
    fit_full, val_full = inner_fit_validation(full_history, origins)
    fit_recent, val_recent = inner_fit_validation(recent_history, origins)
    for label, rows in (
        ("full fit", fit_full),
        ("full weights", val_full),
        ("recent fit", fit_recent),
        ("recent weights", val_recent),
    ):
        assert_disjoint(rows, hold_rows, label + " versus holdout")
        assert_disjoint(rows, cal_rows, label + " versus calibration")
    probe = features[locate(cal_rows[:32])]
    runs = root / "models_local" / "phase18_wave2" / "runs"
    out_root = assert_private_output_path(
        root / "models_local" / "phase19_wave1"
    )
    out_root.mkdir(parents=True, exist_ok=True)
    pred_dir = root / "data_local" / "cache" / "phase18_wave2" / "predictions"
    _log("lstm runtime probe")
    stored_lstm_hold = _checked_npy(pred_dir / f"{WAVE2_LSTM_HOLDOUT}.npy")
    lstm_gap = _lstm_runtime_probe(root, hold_rows, stored_lstm_hold)
    broad = _parent_graph(
        out_root / "broad_full_s6",
        features,
        targets,
        locate(fit_full),
        locate(val_full),
        names,
        _require_texts(load_independent_texts(runs / FULL_RUN / "models")),
        probe,
    )
    recent = _parent_graph(
        out_root / "recent_60d_s1",
        features,
        targets,
        locate(fit_recent),
        locate(val_recent),
        names,
        _require_texts(load_independent_texts(runs / RECENT_RUN / "models")),
        probe,
    )
    _log("predicting restored parents")
    if not broad.get("export_verified") or not recent.get("export_verified"):
        raise RuntimeError("Refusing to score a graph that was not sealed.")
    broad_parts = predict_components(broad, features)
    broad_pred = broad_parts["ensemble"]
    recent_pred = predict_executable(recent, features)
    stored_broad = np.load(runs / FULL_RUN / "union_pred.npy")
    stored_recent = np.load(runs / RECENT_RUN / "union_pred.npy")
    broad_gap = numerical_parity(
        broad_pred, stored_broad, atol=MATERIAL_MODEL_ATOL_MGDL
    )
    recent_gap = numerical_parity(
        recent_pred, stored_recent, atol=MATERIAL_MODEL_ATOL_MGDL
    )
    care = np.unique(
        np.concatenate([val_recent, cal_rows, hold_rows])
    )
    care_pos = locate(care)
    local = {int(row): index for index, row in enumerate(care)}
    weight_pos = np.array(
        [local[int(row)] for row in val_recent], dtype=np.int64
    )
    restored_blend = blend_parents(
        broad_pred[care_pos],
        recent_pred[care_pos],
        targets[care_pos],
        weight_pos,
    )
    stored_blend_info = blend_parents(
        np.asarray(stored_broad, dtype=np.float64)[care_pos],
        np.asarray(stored_recent, dtype=np.float64)[care_pos],
        targets[care_pos],
        weight_pos,
    )
    stored_lgb_hold = _checked_npy(pred_dir / f"{WAVE2_LGBM_HOLDOUT}.npy")
    hold_local = np.array(
        [local[int(row)] for row in hold_rows], dtype=np.int64
    )
    blend_gap = numerical_parity(
        restored_blend["prediction"][hold_local],
        stored_lgb_hold,
        atol=MATERIAL_MODEL_ATOL_MGDL,
    )
    stored_regen = numerical_parity(
        stored_blend_info["replay"][hold_local],
        stored_lgb_hold,
        atol=FLOAT32_ROUNDTRIP_ATOL_MGDL,
    )
    matches = bool(
        broad_gap["equivalent"]
        and recent_gap["equivalent"]
        and blend_gap["equivalent"]
    )
    identity_name = (
        "phase18_contextual_lightgbm_blend_restored"
        if matches
        else "phase19_reproduced_contextual_lightgbm_v1"
    )
    _log(f"identity {identity_name}")
    y_hold = np.asarray(targets_all[hold_rows], dtype=np.float64)
    hold_origins = origins[hold_rows]
    lgb_hold = restored_blend["prediction"][hold_local]
    cache = root / "data_local" / "cache" / "phase18_wave3"
    incumbent = _checked_npy(cache / "incumbent_holdout.npy")
    phase17_lgb = _checked_npy(cache / "phase17_lightgbm_holdout.npy")
    phase17_lstm = _checked_npy(cache / "phase17_lstm_holdout.npy")
    phase17_blend = _blend_fixed(
        phase17_lgb, phase17_lstm, PHASE17_LGBM_LSTM
    )
    equal = _blend_fixed(lgb_hold, stored_lstm_hold, (0.5, 0.5))
    independent_hold = broad_parts["independent"][locate(hold_rows)]
    substituted = _blend_fixed(
        independent_hold, stored_lstm_hold, (0.5, 0.5)
    )
    cards = [
        control_card(
            "short_horizon_lightgbm",
            y_hold,
            incumbent,
            identity="phase15_short_horizon_lightgbm",
            evidence_mode="historical_holdout",
        ),
        control_card(
            "phase17_fixed_lightgbm_lstm",
            y_hold,
            phase17_blend,
            identity="phase17_fixed_blend_previously_inspected",
            evidence_mode="previously_inspected_holdout",
        ),
        control_card(
            "phase18_contextual_lstm",
            y_hold,
            stored_lstm_hold,
            identity="phase18_wave2_contextual_lstm",
            evidence_mode="historical_holdout",
        ),
        control_card(
            "phase18_contextual_lightgbm",
            y_hold,
            lgb_hold,
            identity=identity_name,
            evidence_mode="historical_holdout",
        ),
        control_card(
            "phase18_equal_ensemble",
            y_hold,
            equal,
            identity=identity_name + "_equal_lstm",
            evidence_mode="historical_holdout",
        ),
        control_card(
            "independent_lightgbm_plus_lstm",
            y_hold,
            substituted,
            identity="phase18_independent_full_s6_plus_lstm",
            evidence_mode="historical_holdout",
        ),
    ]
    _log("calibrating the executable equal-weight baseline")
    cal_order = np.argsort(origins[cal_rows], kind="mergesort")
    cal_sorted = cal_rows[cal_order]
    cal_local = np.array(
        [local[int(row)] for row in cal_sorted], dtype=np.int64
    )
    lgb_cal = restored_blend["prediction"][cal_local]
    lstm_cal = _checked_npy(pred_dir / f"{WAVE2_LSTM_CAL}.npy")[cal_order]
    equal_cal = _blend_fixed(lgb_cal, lstm_cal, (0.5, 0.5))
    y_cal = np.asarray(targets_all[cal_sorted], dtype=np.float64)
    fitted_cal = fit_executable_calibration(y_cal, equal_cal)
    hold_raw_equal = equal
    hold_shifted = apply_residual_offsets(hold_raw_equal, fitted_cal["offsets"])
    hold_low, hold_high = apply_symmetric_interval(
        hold_shifted, fitted_cal["pads"]
    )
    abstained = apply_abstention(hold_shifted, hold_low, hold_high)
    common = common_emitted_report(
        y_hold, hold_raw_equal, abstained["point"]
    )
    coverage = coverage_card(
        y_hold,
        hold_low,
        hold_high,
        np.flatnonzero(np.any(abstained["emitted"], axis=1)),
    )
    paired = paired_against(
        y_hold, equal, incumbent, hold_origins, n_boot=400
    )
    _log("regimes and missing context")
    insulin = pq.read_table(
        root / "data_local" / "processed" / "insulin.parquet",
        columns=["start_utc", "source_name"],
    ).to_pydict()
    cgm = pq.read_table(
        root / "data_local" / "processed" / "cgm.parquet",
        columns=["event_utc", "source_name"],
    ).to_pydict()
    labels = classify_cutoffs_by_regime(
        hold_origins, {"insulin": insulin, "cgm": cgm}
    )
    trio_rows = np.flatnonzero(labels == "TRIO_ERA")
    trio = subset_mae(y_hold, equal, trio_rows)
    wearable_index = np.array(
        [names.index(name) for name in WEARABLE_COLUMNS], dtype=np.int64
    )
    hidden = hide_columns(features[locate(hold_rows)], wearable_index)
    # Missing context is scored from the sealed parents on the holdout
    # batch. The blend weights stay the ones fit on full context.
    hidden_broad = predict_executable(broad, hidden)
    hidden_recent = predict_executable(recent, hidden)
    hidden_blend = predict_blend(
        hidden_broad, hidden_recent, restored_blend["weights"]
    )
    hidden_equal = _blend_fixed(hidden_blend, stored_lstm_hold, (0.5, 0.5))
    missing = endpoint_block(y_hold, hidden_equal)
    _log("independence")
    bounded = select_bounded_origins(events, span_days=60, stride_steps=6)
    bounded_splits = make_chronological_splits(bounded)
    phase17_train = bounded[bounded_splits.train_mask]
    phase17_dev = bounded[bounded_splits.cal_mask]
    phase17_hold = bounded[bounded_splits.holdout_mask]
    phase17_vs_hold = _time_overlap(hold_origins, phase17_train, 48 * 300)
    corrected = _time_overlap(hold_origins, phase17_hold, 48 * 300)
    train_grid = int(np.isin((phase17_train // 300) * 300, hold_origins).sum())
    hold_grid = int(np.isin((phase17_hold // 300) * 300, hold_origins).sum())
    dev_grid = int(np.isin((phase17_dev // 300) * 300, hold_origins).sum())
    matched_origins = np.intersect1d((phase17_hold // 300) * 300, hold_origins)
    matched_pos = np.flatnonzero(np.isin(hold_origins, matched_origins))
    corrected_baseline = subset_mae(y_hold, equal, matched_pos)
    corrected_phase17 = subset_mae(y_hold, phase17_blend, matched_pos)
    protocols = [
        protocol_record(
            "phase18_contextual_lightgbm",
            origins=origins,
            train_rows=np.concatenate([fit_full, fit_recent]),
            dev_rows=np.concatenate([val_full, val_recent]),
            evaluation_rows=hold_rows,
            lookback_steps=288,
            horizon_steps=48,
            purge_seconds=PURGE_SECONDS,
            embargo_steps=48,
            selection_rows=val_full,
            calibration_rows=cal_rows,
        )
    ]
    _log("features and sleep")
    coverage_cols = column_coverage(features[::20], names)
    catalog = apply_coverage(lightgbm_catalog(), coverage_cols)
    sequence_meta = _read_json(
        root / "data_local" / "cache" / "phase18_sequences" / "coverage.json"
    )
    parent = sequence_meta["parent"]
    channel_rates = _channel_rates(
        root
        / "data_local"
        / "cache"
        / "phase18_sequences"
        / parent["relative_array"],
        tuple(parent["shape"]),
    )
    streams = _stream_counts(root / "data_local" / "processed")
    sleep_tabular = coverage_cols["sleep_mins_last_24h"]["finite_fraction"]
    sleep = diagnose_sleep_stream(
        n_records=streams["sleep_records"],
        n_asleep_category=streams["sleep_asleep_category"],
        n_awake_category=streams["sleep_awake_category"],
        n_in_bed_category=streams["sleep_in_bed_category"],
        n_numeric_value_missing=streams["sleep_numeric_value_missing"],
        sequence_observed_fraction=channel_rates["sleep_observed"],
        tabular_finite_fraction=sleep_tabular,
    )
    active = sum(1 for row in catalog if row["status"] == "actively used")
    constant = sum(1 for row in catalog if row["status"] == "constant")
    missing_n = sum(1 for row in catalog if row["status"] == "missing")
    missing_names = [
        row["name"] for row in catalog if row["status"] == "missing"
    ]
    constant_names = [
        row["name"] for row in catalog if row["status"] == "constant"
    ]
    feature_note = (
        f"LightGBM contract is 72 columns. On a stride-20 sample of the "
        f"feature cache, {active} are actively used, {constant} are "
        f"constant ({', '.join(constant_names)}), and {missing_n} are "
        f"missing ({', '.join(missing_names)}). LSTM contract is "
        f"{len(lstm_catalog())} channels. Sleep observation at the origin "
        f"is {channel_rates['sleep_observed_at_origin']}. Heart-rate "
        f"origin coverage is {channel_rates['hr_observed_at_origin']}. "
        f"Steps origin coverage is "
        f"{channel_rates['steps_observed_at_origin']}. "
        f"Active-energy origin coverage is "
        f"{channel_rates['active_energy_observed_at_origin']}. "
        f"Workout-flag origin coverage is "
        f"{channel_rates['workout_observed_at_origin']}, which turns on "
        f"when minutes since the last workout are known."
    )
    independence_note = (
        f"Phase 1.8 training rows do not intersect the holdout "
        f"({protocols[0]['observation_overlap_train_eval']} shared origins; "
        f"outcome reach "
        f"{protocols[0]['outcome_overlap_train_eval']['left_origins_reaching_right']}"
        f"). "
        f"Phase 1.8 holdout origins inside the Phase 1.7 training span: "
        f"{phase17_vs_hold['inside_other_span']}. "
        f"Exact shared timestamps: {phase17_vs_hold['exact_timestamps']}. "
        f"Phase 1.8 holdout origins inside the Phase 1.7 own-holdout "
        f"span: {corrected['inside_other_span']}. "
        f"Five-minute-grid matches inside the Phase 1.8 holdout: "
        f"Phase 1.7 train {train_grid} of {int(phase17_train.size)}, "
        f"dev {dev_grid} of {int(phase17_dev.size)}, "
        f"own holdout {hold_grid} of {int(phase17_hold.size)}. "
        f"On that common grid the executable baseline path MAE is "
        f"{(corrected_baseline.get('path') or {}).get('mae')} and the "
        f"Phase 1.7 blend path MAE is "
        f"{(corrected_phase17.get('path') or {}).get('mae')}. "
        f"Those rows are previously inspected for Phase 1.7 and "
        f"historical holdout for Phase 1.8. "
        f"No genuine prospective rows are in this historical protocol."
    )
    reload_abs = max(
        value
        for value in (
            _max_abs(broad.get("export_parity", {}).get("ensemble", {})),
            _max_abs(recent.get("export_parity", {}).get("ensemble", {})),
        )
        if value is not None
    )
    public = {
        "identity": {
            "name": identity_name,
            "matches_stored_blend": matches,
            "stored_parents_regenerate_blend": bool(
                stored_regen["equivalent"]
            ),
            "graph_sha256": _tree_sha256(out_root / "broad_full_s6"),
            "recent_graph_sha256": _tree_sha256(out_root / "recent_60d_s1"),
        },
        "parity": {
            "full_vs_stored_max_abs_mgdl": broad_gap.get("max_abs_mgdl"),
            "recent_vs_stored_max_abs_mgdl": recent_gap.get("max_abs_mgdl"),
            "blend_vs_stored_holdout_max_abs_mgdl": blend_gap.get(
                "max_abs_mgdl"
            ),
            "stored_parent_regen_max_abs_mgdl": stored_regen.get(
                "max_abs_mgdl"
            ),
            "reload_max_abs_mgdl": reload_abs,
            "reload_atol_mgdl": RELOAD_ATOL_MGDL,
            "material_atol_mgdl": MATERIAL_MODEL_ATOL_MGDL,
            "lstm_probe_max_abs_mgdl": lstm_gap["max_abs_mgdl"],
            "lstm_probe_mask_mismatch": lstm_gap["n_mask_mismatch"],
            "lstm_probe_equivalent": lstm_gap["equivalent"],
            "lstm_probe_atol_mgdl": lstm_gap["atol_mgdl"],
            "lstm_probe_device": lstm_gap["device"],
            "full_mask_mismatch": broad_gap.get("n_mask_mismatch"),
            "recent_mask_mismatch": recent_gap.get("n_mask_mismatch"),
            "blend_mask_mismatch": blend_gap.get("n_mask_mismatch"),
        },
        "controls": cards,
        "baseline": {
            "path_mae": cards[4]["metrics"]["path"]["mae"],
            "path_bias": cards[4]["metrics"]["path"].get("bias"),
            "path_p90": cards[4]["metrics"]["path"].get("p90_ae"),
            "path_p95": cards[4]["metrics"]["path"].get("p95_ae"),
            "path_p99": cards[4]["metrics"]["path"].get("p99_ae"),
            "coverage_30": _coverage_minute(coverage, 30),
            "coverage_60": _coverage_minute(coverage, 60),
            "simultaneous_coverage": (
                coverage.get("simultaneous") or {}
            ).get("simultaneous_coverage"),
            "raw_common_path_mae": common["raw"]["path"]["mae"],
            "calibrated_common_path_mae": common["calibrated"]["path"]["mae"],
            "holdout_used_for_fit": False,
            "trio_path_mae": (trio.get("path") or {}).get("mae"),
            "missing_context_path_mae": missing["path"]["mae"],
            "paired_vs_incumbent_48": _interval_pick(
                paired["intervals"], "observation_blocks", 2
            ),
            "paired_vs_incumbent_6h": _interval_pick(
                paired["intervals"], "elapsed_blocks", 1
            ),
            "n_calibration_rows": fitted_cal["n_calibration_rows"],
        },
        "independence_note": independence_note,
        "sleep": sleep,
        "feature_note": feature_note,
    }
    # The trio expression above is clumsy if path is nested. Normalize.
    public["baseline"]["trio_path_mae"] = (trio.get("path") or {}).get("mae")
    text = render_public_report(public)
    report_path = (
        root / "docs" / "34_PHASE1_9ABCDE_BASELINE_PARITY_AND_AUDIT.md"
    )
    report_path.write_text(text, encoding="utf-8")
    private_dir = assert_private_output_path(
        root / "data_local" / "reports" / "phase19_wave1"
    )
    private_dir.mkdir(parents=True, exist_ok=True)
    private = {
        "identity": identity_name,
        "matches_stored_blend": matches,
        "parity": public["parity"],
        "protocols": protocols,
        "phase17_holdout_time_overlap": phase17_vs_hold,
        "phase17_own_holdout_inside_phase18_holdout": corrected,
        "phase17_dev_inside_phase18_holdout": _time_overlap(
            hold_origins, phase17_dev, 48 * 300
        ),
        "sleep": sleep,
        "stream_counts": streams,
        "channel_rates": channel_rates,
        "feature_status_counts": {
            "actively_used": active,
            "constant": constant,
            "missing": missing_n,
        },
        "holdout_range": range_summary(origins, hold_rows),
        "calibration_range": range_summary(origins, cal_rows),
        "corrected_phase17_holdout_count": int(
            corrected_rows(
                hold_rows,
                np.array([], dtype=np.int64),
            ).size
        ),
        "evidence_example": evidence_mode(
            in_training=False,
            in_dev=False,
            in_prior_holdout=True,
            after_freeze=False,
            forecast_recorded_before_outcome=False,
        ),
        "observation_overlap_train_holdout": observation_overlap(
            fit_full, hold_rows
        ),
        "outcome_overlap_train_holdout": outcome_overlap(
            origins, fit_full, hold_rows
        ),
        "coverage_horizons_status": "computed",
        "n_trio_holdout": int(trio_rows.size),
    }
    (private_dir / "summary.json").write_text(
        json.dumps(private, indent=2, default=_json_default),
        encoding="utf-8",
    )
    _log("wrote public report")
    return {
        "public": public,
        "private_summary": str(private_dir / "summary.json"),
    }


def _coverage_minute(coverage: dict[str, Any], minute: int) -> Any:
    horizons = coverage.get("horizons") or {}
    rows = horizons.get("horizons") or []
    for row in rows:
        if row.get("minute") == minute:
            return row.get("coverage")
    return None


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value)}")
