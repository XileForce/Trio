"""Phase 1.7 Wave 3 runner.

Ensembles, rare-event reconciliation, matched historical cohorts,
the distillation gate, and the phase17 freeze. Personal arrays stay
under data_local and models_local.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml_research.config import Phase1Config
from ml_research.ingest import load_processed_tables
from ml_research.phase16.screen_data import (
    assert_no_personal_markers,
    candidate_origins,
)
from ml_research.phase16.tier4_data import cohort_masks as phase16_cohorts
from ml_research.phase16.tier4_metrics import (
    endpoint_table,
    quantile_table,
    skill_against,
)
from ml_research.phase17.distillation import (
    closed_gate,
    fit_dev_students,
    teacher_gate_row,
)
from ml_research.phase17.e2e_restoration import (
    run_frozen_e2e,
    write_restoration_files,
)
from ml_research.phase17.ensembles import (
    apply_calibration,
    apply_horizon_weights,
    apply_scheme,
    calibrate_on_dev,
    fit_schemes,
    horizon_specific_weights,
    leave_one_out_names,
    path_mae,
    retention_decision,
    score_split,
    select_scheme,
)
from ml_research.phase17.freeze import (
    EPOCH_ID,
    canonical_config_hash,
    hash_tree,
    prospective_status,
    verify_phase17_manifest,
    write_phase17_epoch,
)
from ml_research.phase17.historical_eval import (
    assert_cgm_only_nonempty,
    cohort_masks,
    common_matched_mask,
    coverage_record,
    mask_context_channels,
    score_cohorts,
    shift_delayed_context,
)
from ml_research.phase17.lightgbm_trajectories import (
    prepare_feature_contracts,
    select_bounded_origins,
    trajectory_targets,
)
from ml_research.phase17.neural_data import (
    apply_channel_stats,
    observation_mask,
    pack_typed,
    slice_context,
)
from ml_research.phase17.neural_trainer import predict_path, release_gpu
from ml_research.phase17.provenance_cache import (
    ProvenanceCache,
    current_dependency_versions,
    hash_ordered_origins,
)
from ml_research.phase17.rare_events import (
    reconcile_low_windows,
    trajectory_event_report,
)
from ml_research.phase17.sequence_contract import (
    build_or_load_shared_sequence_cache,
)
from ml_research.phase17.typed_channels import ModelSpec, build_model
from ml_research.phase17.wave2b import WAVE_VERSION
from ml_research.regimes import classify_cutoffs_by_regime

CONTEXT = 288
HORIZON = 48
_NEW_MODELS = (
    "patchtst",
    "lstm",
    "chronos2_14d_lora",
    "chronos3_mini",
)


def _now() -> float:
    return time.perf_counter()


def census(path: Path) -> dict[str, int | bool]:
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


def protected_census(root: Path) -> dict[str, dict[str, int | bool]]:
    relative = (
        "data_local/freeze/phase16_epoch",
        "data_local/freeze/phase15_epoch",
        "data_local/cache/chronos3",
        "data_local/cache/phase15_dev",
        "data_local/cache/phase15_holdout",
        "data_local/cache/phase16_tier4",
        "data_local/cache/phase16_wave2",
        "data_local/cache/phase17_wave1",
        "data_local/cache/phase17_wave2a",
        "models_local/frozen_phase1_3",
        "models_local/epochs/phase1_4_selected_research_candidates",
        "models_local/chronos-3-mini",
    )
    return {name: census(root / name) for name in relative}


CHRONOS_REVISION = "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a"


def _load_chronos_median(
    cache_dir: Path, origins_vec: np.ndarray
) -> np.ndarray | None:
    """Median of the 14-day LoRA cache whose origins match exactly."""
    digest = hash_ordered_origins(origins_vec)
    for manifest_path in cache_dir.glob("*.manifest.json"):
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        if doc.get("context_length") != 4032:
            continue
        if doc.get("checkpoint_revision") != CHRONOS_REVISION:
            continue
        if doc.get("ordered_origins_sha256") != digest:
            continue
        array = np.load(cache_dir / f"{doc['cache_key']}.npy")
        return np.asarray(array[:, :, 1], dtype=np.float64)
    return None


def _load_bounded_chronos(
    root: Path, origin_hash: str, n_rows: int
) -> np.ndarray | None:
    """Reload an unmatched-lattice 14-day forecast saved by this wave."""
    path = (
        root
        / "data_local"
        / "cache"
        / "phase17_wave3"
        / "chronos2_14d_bounded.npy"
    )
    meta = path.with_suffix(".json")
    if not path.is_file() or not meta.is_file():
        return None
    doc = json.loads(meta.read_text(encoding="utf-8"))
    if doc.get("ordered_origins_sha256") != origin_hash:
        return None
    array = np.asarray(np.load(path), dtype=np.float64)
    if array.shape[0] != n_rows:
        return None
    return array


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.floating):
        number = float(value)
        return None if not np.isfinite(number) else number
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _compact_cohorts(scored: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, row in scored.items():
        endpoint = (row.get("endpoints") or {}).get("min_60") or {}
        skill = (
            ((row.get("skill_vs_baseline") or {}).get("min_60") or {})
            .get("block_bootstrap", {})
            .get("72", {})
        )
        out[name] = {
            "n_cohort": row.get("n_cohort"),
            "n_model_eligible": row.get("n_model_eligible"),
            "mae_60": endpoint.get("mae"),
            "n_60": endpoint.get("n"),
            "status_60": endpoint.get("status"),
            "skill_72_pct": skill.get("skill_pct"),
            "skill_72_lo": skill.get("ci95_lo_pct"),
            "skill_72_hi": skill.get("ci95_hi_pct"),
        }
    return out


def _load_role(
    cache_dir: Path, origin_hash: str, role: str, contract: str
) -> np.ndarray | None:
    for manifest_path in cache_dir.glob("*.manifest.json"):
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        if doc.get("ordered_origins_sha256") != origin_hash:
            continue
        if doc.get("artifact_role") != role:
            continue
        if doc.get("input_feature_contract") != contract:
            continue
        array = np.load(cache_dir / f"{doc['cache_key']}.npy")
        return np.asarray(array, dtype=np.float64)
    return None


def _align(
    source_origins: np.ndarray,
    values: np.ndarray,
    query: np.ndarray,
) -> tuple[np.ndarray, int]:
    index = {int(origin): row for row, origin in enumerate(source_origins)}
    out = np.full((len(query), values.shape[1]), np.nan, dtype=np.float64)
    hits = 0
    for row, origin in enumerate(query):
        found = index.get(int(origin))
        if found is None:
            continue
        out[row] = values[found]
        hits += 1
    return out, hits


def _predict_finalist(
    model_dir: Path, values: np.ndarray, names: tuple[str, ...]
) -> np.ndarray:
    contract = json.loads(
        (model_dir / "contract.json").read_text(encoding="utf-8")
    )
    if list(names) != list(contract["channel_names"]):
        raise RuntimeError(f"Channel contract mismatch in {model_dir.name}")
    blob = torch.load(
        model_dir / "model.pt", map_location="cpu", weights_only=False
    )
    spec = ModelSpec.from_dict(blob["spec"])
    net = build_model(spec)
    net.load_state_dict(blob["state_dict"])
    net.eval()
    roles_names = tuple(contract["channel_names"])
    from ml_research.phase17.typed_channels import roles_for

    roles = roles_for(roles_names)
    window = slice_context(values, spec.context_length)
    observed = observation_mask(window, roles)
    scaled = apply_channel_stats(
        window, observed, roles, contract["standardization"]
    )
    packed = pack_typed(scaled, observed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    try:
        return predict_path(
            net,
            packed,
            {
                "amp": "fp32",
                "target_center": float(contract["target_center"]),
                "target_scale": float(contract["target_scale"]),
            },
            tuple(range(int(spec.horizon))),
            device=device,
        )
    finally:
        del net
        release_gpu()


def _finite_rows(path: np.ndarray, mask: np.ndarray, step: int = 11) -> int:
    use = np.asarray(mask, dtype=bool)
    return int(np.sum(use & np.isfinite(path[:, step])))


def _evaluate_group(
    names: list[str],
    paths: dict[str, np.ndarray],
    targets: np.ndarray,
    dev: np.ndarray,
    hold: np.ndarray,
) -> dict[str, Any]:
    dev_counts = {
        name: _finite_rows(paths[name], dev) for name in names
    }
    if any(count < 30 for count in dev_counts.values()):
        return {
            "status": "INSUFFICIENT_DATA",
            "dev_finite_60m": dev_counts,
            "components": names,
        }
    flat_y = targets[dev].reshape(-1)
    flat = {
        name: paths[name][dev].reshape(-1) for name in names
    }
    schemes = fit_schemes(flat_y, flat, np.ones(flat_y.shape[0], dtype=bool))
    dev_mae: dict[str, float | None] = {}
    hold_scores: dict[str, Any] = {}
    dev_scores: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}
    for scheme in ("equal", "regularized", "mse"):
        pred = np.empty_like(targets)
        for step in range(targets.shape[1]):
            step_columns = {
                name: paths[name][:, step] for name in names
            }
            pred[:, step] = apply_scheme(schemes, scheme, step_columns)
        predictions[scheme] = pred
        dev_score = path_mae(targets, pred, dev)
        dev_mae[scheme] = dev_score["mae"]
        dev_scores[scheme] = score_split(targets, pred, dev)
        hold_scores[scheme] = score_split(targets, pred, hold)
    chosen = select_scheme(dev_mae)
    return {
        "status": "SCORED",
        "components": names,
        "weights": {
            scheme: schemes[scheme]["weights"]
            for scheme in ("equal", "regularized", "mse")
        },
        "weight_source": {
            scheme: schemes[scheme]["weight_source"]
            for scheme in ("equal", "regularized", "mse")
        },
        "selected_scheme": chosen,
        "selection_split": "development",
        "holdout_used_for_weights": False,
        "dev": dev_scores,
        "holdout": hold_scores,
        "prediction": predictions[chosen],
    }


def _public_split(scored: dict[str, Any]) -> dict[str, Any]:
    if scored.get("status") != "SCORED":
        return scored
    kept = {
        "status": "SCORED",
        "components": scored["components"],
        "selected_scheme": scored["selected_scheme"],
        "weights": scored["weights"],
        "weight_source": scored["weight_source"],
        "holdout_used_for_weights": False,
        "dev_path_mae": {
            scheme: (scored["dev"][scheme]["path"]["mae"])
            for scheme in ("equal", "regularized", "mse")
        },
        "holdout_path_mae": {
            scheme: (scored["holdout"][scheme]["path"]["mae"])
            for scheme in ("equal", "regularized", "mse")
        },
        "dev_endpoints": scored["dev"][scored["selected_scheme"]][
            "endpoints"
        ],
        "holdout_endpoints": scored["holdout"][scored["selected_scheme"]][
            "endpoints"
        ],
    }
    return kept


def _distillation_checks(
    labels: np.ndarray,
    teachers: dict[str, np.ndarray],
    lightgbm: np.ndarray,
    patchtst: np.ndarray,
) -> list[dict[str, Any]]:
    light = endpoint_table(labels, lightgbm)
    patch = endpoint_table(labels, patchtst)
    checks = []
    for name, path in teachers.items():
        challenger = endpoint_table(labels, path)
        checks.append(
            teacher_gate_row(
                name,
                challenger,
                light,
                patch,
                skill_against(labels, path, lightgbm, n_boot=400),
                skill_against(labels, path, patchtst, n_boot=400),
            )
        )
    return checks


def _hash_relative(root: Path, relative: str) -> dict[str, str]:
    base = root / relative
    hashes: dict[str, str] = {}
    if not base.exists():
        return hashes
    for path in sorted(item for item in base.rglob("*") if item.is_file()):
        rel = path.relative_to(root).as_posix()
        from ml_research.manifest import sha256_file

        hashes[rel] = sha256_file(path)
    return hashes


def execute(root: Path) -> dict[str, Any]:
    """Run Wave 3 and return the public aggregate summary."""
    stages: dict[str, float] = {}
    before = protected_census(root)
    report_dir = root / "data_local" / "reports" / "phase17_wave3"
    report_dir.mkdir(parents=True, exist_ok=True)
    tick = _now()
    tables = load_processed_tables(root / "data_local" / "processed")
    stages["load_tables"] = round(_now() - tick, 4)
    events = tables["cgm"]["event_utc"]
    origins = select_bounded_origins(events)
    origin_hash = hash_ordered_origins(origins)
    targets = trajectory_targets(
        events, tables["cgm"]["glucose_mgdl"], origins
    )
    from ml_research.evaluation import make_chronological_splits

    splits = make_chronological_splits(origins)
    finite = np.any(np.isfinite(targets), axis=1)
    dev = splits.cal_mask & finite
    hold = splits.holdout_mask & finite
    eligible_stride1 = candidate_origins(
        np.asarray(events, dtype=np.int64),
        context_length=CONTEXT,
        horizon=HORIZON,
        stride=1,
    )
    n_eligible = int(eligible_stride1.size)

    tick = _now()
    cache_dir = root / "data_local" / "cache" / "phase17_wave1"
    lightgbm = {
        "contextual": _load_role(
            cache_dir,
            origin_hash,
            "lightgbm_multi_horizon_ensemble",
            "contextual",
        ),
        "cgm_only": _load_role(
            cache_dir,
            origin_hash,
            "lightgbm_multi_horizon_ensemble",
            "cgm_only",
        ),
    }
    if lightgbm["contextual"] is None or lightgbm["cgm_only"] is None:
        raise RuntimeError("Wave 1 LightGBM trajectory cache was not found.")
    stages["load_lightgbm_cache"] = round(_now() - tick, 4)

    tick = _now()
    seq_cache = ProvenanceCache(
        root / "data_local" / "cache" / "phase17_wave2b"
    )
    versions = current_dependency_versions()
    sequences: dict[str, Any] = {}
    hits: dict[str, bool] = {}
    for contract in ("contextual", "cgm_only"):
        batch, hit = build_or_load_shared_sequence_cache(
            seq_cache,
            tables,
            origins,
            contract=contract,
            context_len=CONTEXT,
            availability_scenario="causal_cutoff",
            dependency_versions=versions,
            config_hashes={
                "wave": WAVE_VERSION,
                "context": "288",
                "role": "sequence_features",
            },
        )
        sequences[contract] = batch
        hits[contract] = hit
    finalist_root = root / "models_local" / "phase17_wave2b" / "finalists"
    neural: dict[str, dict[str, np.ndarray]] = {}
    for family in ("lstm", "patchtst"):
        neural[family] = {}
        for contract in ("contextual", "cgm_only"):
            neural[family][contract] = _predict_finalist(
                finalist_root / family / contract,
                sequences[contract].values,
                sequences[contract].channel_names,
            )
    stages["neural_inference"] = round(_now() - tick, 4)

    tick = _now()
    holdout_path = (
        root / "data_local" / "cache" / "phase16_tier4" / "holdout_windows.npz"
    )
    pred_path = (
        root / "data_local" / "cache" / "phase16_tier4" / "predictions.npz"
    )
    with np.load(holdout_path) as windows:
        holdout_origins = np.asarray(windows["origins"], dtype=np.int64)
        holdout_labels = np.asarray(windows["labels"], dtype=np.float64)
        holdout_regime = np.asarray(windows["regime"])
        holdout_wear = np.asarray(windows["wearable_hit"]).astype(bool)
    with np.load(pred_path) as preds:
        phase16 = {
            key: np.asarray(preds[key], dtype=np.float64)
            for key in preds.files
            if key.endswith("__point")
        }
    wave2a = root / "data_local" / "cache" / "phase17_wave2a"
    chronos_median = _load_chronos_median(wave2a, holdout_origins)
    if chronos_median is None:
        raise RuntimeError("14-day Chronos holdout cache was not found.")
    window_cache = (
        root
        / "data_local"
        / "cache"
        / "phase17_wave2a_windows"
        / "cgm_stride6_ctx288.npz"
    )
    with np.load(window_cache) as stored:
        dev_chronos_origins = np.asarray(
            stored["dev_origins"], dtype=np.int64
        )
    chronos_dev = _load_chronos_median(wave2a, dev_chronos_origins)
    chronos_on_slice, _hold_hits = _align(
        holdout_origins, chronos_median, origins
    )
    if chronos_dev is not None:
        dev_aligned, _dev_hits = _align(
            dev_chronos_origins, chronos_dev, origins
        )
        missing = ~np.isfinite(chronos_on_slice[:, 11])
        chronos_on_slice[missing] = dev_aligned[missing]
    chronos_hits = int(np.sum(np.isfinite(chronos_on_slice[:, 11])))
    if chronos_hits < 30:
        filled = _load_bounded_chronos(root, origin_hash, len(origins))
        if filled is not None:
            chronos_on_slice = filled
            chronos_hits = int(np.sum(np.isfinite(chronos_on_slice[:, 11])))
    mini = phase16["hold__chronos3_mini_contextual__point"]
    mini_on_slice, mini_hits = _align(holdout_origins, mini, origins)
    stages["join_foundation_caches"] = round(_now() - tick, 4)

    paths = {
        "lightgbm": lightgbm["contextual"],
        "patchtst": neural["patchtst"]["contextual"],
        "lstm": neural["lstm"]["contextual"],
        "chronos2_14d_lora": chronos_on_slice,
        "chronos3_mini": mini_on_slice,
    }
    tick = _now()
    groups = {
        "lightgbm_only": ["lightgbm"],
        "lightgbm_patchtst": ["lightgbm", "patchtst"],
        "lightgbm_lstm": ["lightgbm", "lstm"],
        "lightgbm_chronos2": ["lightgbm", "chronos2_14d_lora"],
        "lightgbm_chronos3": ["lightgbm", "chronos3_mini"],
        "diverse": [
            name
            for name in paths
            if _finite_rows(paths[name], dev) >= 30
        ],
    }
    ensemble_raw = {
        name: _evaluate_group(members, paths, targets, dev, hold)
        for name, members in groups.items()
    }
    diverse = ensemble_raw["diverse"]
    horizon_state = None
    horizon_hold = None
    if diverse.get("status") == "SCORED":
        horizon_state = horizon_specific_weights(
            targets,
            {name: paths[name] for name in diverse["components"]},
            dev,
            steps=(2, 5, 11, 23, 35, 47),
        )
        horizon_pred = apply_horizon_weights(
            horizon_state,
            {name: paths[name] for name in diverse["components"]},
            diverse["selected_scheme"],
        )
        horizon_hold = score_split(targets, horizon_pred, hold)
        horizon_dev = score_split(targets, horizon_pred, dev)
    else:
        horizon_dev = None
    loo = {}
    if diverse.get("status") == "SCORED":
        for dropped in _NEW_MODELS:
            if dropped not in diverse["components"]:
                continue
            kept = leave_one_out_names(list(diverse["components"]), dropped)
            loo[dropped] = _public_split(
                _evaluate_group(kept, paths, targets, dev, hold)
            )
    retention = []
    if diverse.get("status") == "SCORED":
        full_mae = diverse["dev"][diverse["selected_scheme"]]["path"]["mae"]
        for dropped, row in loo.items():
            if row.get("status") != "SCORED":
                continue
            without = row["dev_path_mae"][row["selected_scheme"]]
            retention.append(
                retention_decision(float(full_mae), float(without), dropped)
            )
    incremental = []
    base_row = ensemble_raw["lightgbm_only"]
    pairwise = {
        "patchtst": "lightgbm_patchtst",
        "lstm": "lightgbm_lstm",
        "chronos2_14d_lora": "lightgbm_chronos2",
        "chronos3_mini": "lightgbm_chronos3",
    }
    if base_row.get("status") == "SCORED":
        base_mae = base_row["dev"][base_row["selected_scheme"]]["path"]["mae"]
        for component, group_name in pairwise.items():
            row = ensemble_raw[group_name]
            if row.get("status") != "SCORED":
                incremental.append(
                    {
                        "component": component,
                        "status": row.get("status"),
                        "retain": False,
                        "reason": "component was not scored on development",
                        "selection_split": "development",
                    }
                )
                continue
            combined = row["dev"][row["selected_scheme"]]["path"]["mae"]
            incremental.append(
                retention_decision(
                    float(combined), float(base_mae), component
                )
            )
    ranked = sorted(
        [row for row in incremental if row.get("gain_mgdl") is not None],
        key=lambda row: (-float(row["gain_mgdl"]), row["component"]),
    )
    retained = ["lightgbm"]
    current_mae = None
    if base_row.get("status") == "SCORED":
        current_mae = float(base_mae)
    sequential: list[dict[str, Any]] = []
    for row in ranked:
        if current_mae is None:
            break
        trial_names = retained + [row["component"]]
        trial = _evaluate_group(trial_names, paths, targets, dev, hold)
        if trial.get("status") != "SCORED":
            sequential.append(
                {
                    "component": row["component"],
                    "retain": False,
                    "reason": "sequential ensemble was not scored",
                    "selection_split": "development",
                }
            )
            continue
        trial_mae = trial["dev"][trial["selected_scheme"]]["path"]["mae"]
        decision = retention_decision(
            float(trial_mae), float(current_mae), row["component"]
        )
        decision["compared_with"] = list(retained)
        sequential.append(decision)
        if decision["retain"]:
            retained = trial_names
            current_mae = float(trial_mae)
    portfolio = _evaluate_group(retained, paths, targets, dev, hold)
    if portfolio.get("status") != "SCORED":
        portfolio = ensemble_raw["lightgbm_only"]
        retained = ["lightgbm"]
    selected_pred = portfolio.get("prediction")
    calibration = None
    holdout_interval = None
    if selected_pred is not None:
        point60 = selected_pred[:, 11]
        calibration = calibrate_on_dev(targets[:, 11], point60, dev)
        if calibration.get("status") == "FIT":
            lo, hi = apply_calibration(point60, calibration["params"])
            holdout_interval = quantile_table(
                targets,
                selected_pred,
                np.repeat(lo[:, None], targets.shape[1], axis=1),
                np.repeat(hi[:, None], targets.shape[1], axis=1),
                hold,
            )
    stages["ensembles"] = round(_now() - tick, 4)

    tick = _now()
    cgm_times = np.asarray(events, dtype=np.int64)
    cgm_values = np.asarray(tables["cgm"]["glucose_mgdl"], dtype=np.float64)
    rare = reconcile_low_windows(
        holdout_origins,
        holdout_labels,
        cgm_times,
        cgm_values,
        reported_positive_windows=32,
    )
    rare_models = {
        "phase16_lightgbm": trajectory_event_report(
            holdout_labels,
            phase16["hold__lightgbm_only_ensemble__point"],
        ),
        "chronos2_14d_lora": trajectory_event_report(
            holdout_labels, chronos_median
        ),
        "chronos3_mini": trajectory_event_report(holdout_labels, mini),
    }
    if selected_pred is not None:
        rare_models["selected_ensemble_bounded_holdout"] = (
            trajectory_event_report(targets, selected_pred, hold)
        )
    stages["rare_events"] = round(_now() - tick, 4)

    tick = _now()
    from ml_research.phase17.sequence_contract import (
        build_causal_sequences,
    )

    probe_n = min(200, n_eligible)
    probe_tick = _now()
    prepare_feature_contracts(
        tables, eligible_stride1[:probe_n], Phase1Config()
    )
    feature_seconds = _now() - probe_tick
    seq_tick = _now()
    build_causal_sequences(
        tables,
        origins[:8],
        contract="contextual",
        context_len=CONTEXT,
    )
    sequence_each = (_now() - seq_tick) / 8.0
    sampling_decision = {
        "sampling": "sampled",
        "described_as_exhaustive": False,
        "n_eligible_stride1": n_eligible,
        "feature_probe_origins": probe_n,
        "feature_probe_seconds": round(feature_seconds, 3),
        "estimated_stride1_feature_seconds": round(
            feature_seconds / max(probe_n, 1) * n_eligible, 1
        ),
        "sequence_seconds_per_origin": round(sequence_each, 4),
        "estimated_stride1_sequence_hours": round(
            sequence_each * n_eligible / 3600.0, 2
        ),
        "reason": (
            "Selected neural and Chronos finalists were scored on the "
            "bounded stride-6 slice and, where a cache matched, the "
            "Phase 1.6 stride-6 holdout. Measured sequence construction "
            "puts a stride-1 pass over every eligible origin outside this "
            "wave. Stride 6 is not exhaustive."
        ),
    }
    regime = classify_cutoffs_by_regime(origins, tables)
    contextual_rows = sequences["contextual"].contextual_mask
    cgm_rows = sequences["cgm_only"].cgm_only_mask
    if int(np.sum(cgm_rows)) <= 0:
        cgm_rows = np.ones(len(origins), dtype=bool)
    delayed_values = shift_delayed_context(
        sequences["contextual"].values,
        sequences["contextual"].channel_names,
        delay_steps=6,
    )
    missing_values = mask_context_channels(
        sequences["contextual"].values,
        sequences["contextual"].channel_names,
    )
    delayed_pred = _predict_finalist(
        finalist_root / "lstm" / "contextual",
        delayed_values,
        sequences["contextual"].channel_names,
    )
    missing_pred = _predict_finalist(
        finalist_root / "lstm" / "contextual",
        missing_values,
        sequences["contextual"].channel_names,
    )
    blank = np.zeros(len(origins), dtype=bool)
    filled = np.ones(len(origins), dtype=bool)
    base_masks = cohort_masks(
        regime,
        contextual=contextual_rows,
        cgm_only_inputs=blank,
        missing_context=blank,
        delayed_input=blank,
    )
    cgm_masks = cohort_masks(
        regime,
        contextual=blank,
        cgm_only_inputs=filled,
        missing_context=blank,
        delayed_input=blank,
    )
    assert_cgm_only_nonempty(cgm_masks)
    missing_masks = cohort_masks(
        regime,
        contextual=blank,
        cgm_only_inputs=blank,
        missing_context=filled,
        delayed_input=blank,
    )
    delayed_masks = cohort_masks(
        regime,
        contextual=blank,
        cgm_only_inputs=blank,
        missing_context=blank,
        delayed_input=filled,
    )
    historical_bounded = {
        "coverage": coverage_record(
            n_eligible_stride1=n_eligible,
            n_scored=int(len(origins)),
            stride_steps=6,
            protocol_id="previously_inspected_development",
        ),
        "sampling_decision": sampling_decision,
        "lightgbm_contextual": _compact_cohorts(
            score_cohorts(
                targets,
                lightgbm["contextual"],
                lightgbm["cgm_only"],
                base_masks,
                n_boot=80,
            )
        ),
        "lstm_contextual": _compact_cohorts(
            score_cohorts(
                targets,
                neural["lstm"]["contextual"],
                lightgbm["contextual"],
                base_masks,
                n_boot=80,
            )
        ),
        "patchtst_contextual": _compact_cohorts(
            score_cohorts(
                targets,
                neural["patchtst"]["contextual"],
                lightgbm["contextual"],
                base_masks,
                n_boot=80,
            )
        ),
        "lstm_cgm_only": _compact_cohorts(
            score_cohorts(
                targets,
                neural["lstm"]["cgm_only"],
                lightgbm["cgm_only"],
                cgm_masks,
                model_eligibility=filled,
                n_boot=80,
            )
        ),
        "patchtst_cgm_only": _compact_cohorts(
            score_cohorts(
                targets,
                neural["patchtst"]["cgm_only"],
                lightgbm["cgm_only"],
                cgm_masks,
                model_eligibility=filled,
                n_boot=80,
            )
        ),
        "missing_context_lstm": _compact_cohorts(
            score_cohorts(
                targets,
                missing_pred,
                lightgbm["contextual"],
                missing_masks,
                n_boot=80,
            )
        ),
        "delayed_input_lstm": _compact_cohorts(
            score_cohorts(
                targets,
                delayed_pred,
                lightgbm["contextual"],
                delayed_masks,
                n_boot=80,
            )
        ),
        "cohort_counts": {
            "historical": int(len(origins)),
            "trio_era": int(np.sum(base_masks["trio_era"])),
            "contextual_inputs": int(np.sum(contextual_rows)),
            "cgm_only_inputs": int(len(origins)),
            "insulin_observed": int(np.sum(base_masks["insulin_observed"])),
            "missing_context": int(len(origins)),
            "delayed_input": int(len(origins)),
            "cgm_only_glucose_observed": int(np.sum(cgm_rows)),
        },
    }
    phase16_masks = phase16_cohorts(holdout_regime, holdout_wear)
    historical_phase16 = {
        "coverage": coverage_record(
            n_eligible_stride1=n_eligible,
            n_scored=int(len(holdout_origins)),
            stride_steps=6,
            protocol_id="phase16_stride6_historical",
        ),
        "cgm_only_input_note": (
            "The Phase 1.6 complement of wearable and insulin rows is a "
            "different cohort from the CGM-only input configuration. "
            "The input configuration is scored on the bounded slice."
        ),
        "phase16_cgm_only_complement_n": int(
            np.sum(phase16_masks["cgm_only"])
        ),
        "lightgbm": endpoint_table(
            holdout_labels, phase16["hold__lightgbm_only_ensemble__point"]
        ),
        "chronos2_14d_lora": endpoint_table(holdout_labels, chronos_median),
        "chronos3_mini": endpoint_table(holdout_labels, mini),
        "chronos3_tiny": endpoint_table(
            holdout_labels, phase16["hold__chronos3_tiny__point"]
        ),
        "patchtst_compact": endpoint_table(
            holdout_labels, phase16["hold__patchtst_compact__point"]
        ),
        "trio_era_n": int(np.sum(phase16_masks["trio_era"])),
        "insulin_observed_n": int(np.sum(phase16_masks["insulin_observed"])),
        "contextual_n": int(np.sum(phase16_masks["contextual"])),
        "trio_era_lightgbm_60m": endpoint_table(
            holdout_labels,
            phase16["hold__lightgbm_only_ensemble__point"],
            phase16_masks["trio_era"],
        ),
        "insulin_lightgbm_60m": endpoint_table(
            holdout_labels,
            phase16["hold__lightgbm_only_ensemble__point"],
            phase16_masks["insulin_observed"],
        ),
    }
    historical_phase16["chronos3_equal_weight"] = _equal_endpoint_blend(
        holdout_labels,
        phase16["hold__lightgbm_only_ensemble__point"],
        mini,
    )
    historical_phase16["chronos3_equal_weight"]["fitted_weights"] = "NOT_FIT"
    historical_phase16["chronos3_equal_weight"]["reason"] = (
        "No full development cache of the Chronos-3 incumbent shares "
        "this lattice, so fitted weights were not estimated. Equal "
        "weights are the prespecified control."
    )
    finite_models = {
        name: np.isfinite(paths[name][:, 11]) for name in paths
    }
    scored_models = [
        mask for mask in finite_models.values() if int(np.sum(mask)) > 0
    ]
    matched = common_matched_mask(scored_models)
    historical_bounded["common_matched_n"] = int(np.sum(matched))
    historical_bounded["common_matched_including_unjoined_n"] = int(
        np.sum(common_matched_mask(list(finite_models.values())))
    )
    historical_bounded["model_specific_n"] = {
        name: int(np.sum(mask)) for name, mask in finite_models.items()
    }
    stages["historical"] = round(_now() - tick, 4)

    tick = _now()
    checks = _distillation_checks(
        holdout_labels,
        {
            "chronos2_14d_lora": chronos_median,
            "chronos2_small_full": phase16["hold__chronos2_small_full__point"],
            "chronos3_tiny": phase16["hold__chronos3_tiny__point"],
            "chronos3_mini_contextual": mini,
        },
        phase16["hold__lightgbm_only_ensemble__point"],
        phase16["hold__patchtst_compact__point"],
    )
    opened = [row for row in checks if row.get("run")]
    if opened and chronos_dev is not None and opened[0]["candidate"] == (
        "chronos2_14d_lora"
    ):
        with np.load(window_cache) as stored:
            dev_labels = np.asarray(stored["dev_labels"], dtype=np.float64)
            dev_last = np.asarray(
                stored["dev_history"][:, -1], dtype=np.float64
            )
            hold_last = np.asarray(
                stored["holdout_history"][:, -1], dtype=np.float64
            )
        students = fit_dev_students(
            np.concatenate([dev_last, hold_last])[:, None],
            np.concatenate(
                [dev_labels[:, 11], holdout_labels[:, 11]]
            ),
            np.concatenate(
                [chronos_dev[:, 11], chronos_median[:, 11]]
            ),
            np.concatenate(
                [
                    np.ones(len(dev_last), dtype=bool),
                    np.zeros(len(hold_last), dtype=bool),
                ]
            ),
            np.concatenate(
                [
                    np.zeros(len(dev_last), dtype=bool),
                    np.ones(len(hold_last), dtype=bool),
                ]
            ),
        )
        distillation = {
            "run": True,
            "reason": opened[0]["reason"],
            "checks": checks,
            "students": students,
        }
    elif opened:
        distillation = {
            "run": False,
            "skipped": True,
            "reason": (
                "the gate opened but that teacher has no development "
                "cache, so no student was fit on holdout"
            ),
            "checks": checks,
            "students": None,
        }
    else:
        distillation = closed_gate(
            "no license-eligible teacher cleared the 1 mg/dL historical gate",
            checks,
        )
    stages["distillation"] = round(_now() - tick, 4)

    tick = _now()
    epoch = root / "data_local" / "freeze" / EPOCH_ID
    if (epoch / "freeze_manifest.json").exists():
        raise FileExistsError("phase17_epoch already exists.")
    restoration = write_restoration_files(epoch)
    portfolio_dirs = (
        "models_local/phase17_wave1/contextual",
        "models_local/phase17_wave1/cgm_only",
        "models_local/phase17_wave2b/finalists",
        "models_local/phase17_wave2a/runs/context_promotion_4032/finetuned-ckpt",
        "models_local/chronos-3-mini",
    )
    external: dict[str, str] = {}
    for relative in portfolio_dirs:
        external.update(_hash_relative(root, relative))
    copied = {}
    for family in ("lstm", "patchtst"):
        for contract in ("contextual", "cgm_only"):
            src = finalist_root / family / contract
            dest = epoch / "portfolio" / family / contract
            dest.mkdir(parents=True, exist_ok=True)
            for name in ("model.pt", "contract.json", "record.json"):
                target = dest / name
                target.write_bytes((src / name).read_bytes())
                copied[f"{family}/{contract}/{name}"] = True
    weight_src = (
        root
        / "models_local"
        / "phase17_wave1"
        / "contextual"
        / "multi_horizon_ensemble"
        / "weights.json"
    )
    if weight_src.is_file():
        dest = epoch / "portfolio" / "lightgbm_contextual_weights.json"
        dest.write_bytes(weight_src.read_bytes())
    files = hash_tree(epoch)
    dev_index = np.flatnonzero(dev)
    last_dev = int(origins[dev_index[-1]]) if dev_index.size else 0
    import hashlib

    last_hash = hashlib.sha256(
        np.asarray([last_dev], dtype=np.int64).tobytes()
    ).hexdigest()
    status = prospective_status(
        engineering_ready=True,
        synthetic_e2e_ready=False,
        historical_replay_available=True,
        n_post_freeze_cutoffs=0,
    )
    manifest = {
        "epoch_id": EPOCH_ID,
        "freeze_version": "phase1.7_v1",
        "files": files,
        "external_hashes": external,
        "config_hashes": {
            "restoration_contract": restoration["config_hash"],
            "sequence_channels": canonical_config_hash(
                {
                    "contextual": list(
                        sequences["contextual"].channel_names
                    ),
                    "cgm_only": list(sequences["cgm_only"].channel_names),
                }
            ),
            "retained_components": canonical_config_hash(
                {"retained": retained}
            ),
        },
        "restoration": {
            "seed": 17,
            "inference": "frozen_forward",
            "n_holdout": restoration["n_holdout"],
        },
        "portfolio": {
            "retained_components": retained,
            "incremental_vs_lightgbm": incremental,
            "sequential_retention": sequential,
            "leave_one_out_retention": retention,
            "selected_scheme": diverse.get("selected_scheme"),
            "copied_finalists": copied,
            "chronos2_context_steps": 4032,
            "chronos2_mode": "lora",
        },
        "calibration": {
            "status": (
                None
                if calibration is None
                else calibration.get("status")
            ),
            "holdout_used": False,
        },
        "eligibility": {
            "cgm_only_nonempty": True,
            "abstention": "phase16_width_and_missingness",
        },
        "provenance": {
            "preprocessing": "phase17_sequence_v1",
            "lightgbm_preprocessing": "phase17_lightgbm_trajectory_v1",
            "bounded_origin_sha256": origin_hash,
            "last_development_cutoff_sha256": last_hash,
            "n_train_bounded": int(np.sum(splits.train_mask & finite)),
            "n_dev_bounded": int(np.sum(dev)),
            "n_holdout_bounded": int(np.sum(hold)),
            "dependency_versions": versions,
        },
        "n_post_freeze_cutoffs": 0,
        "prospective": status,
        "prohibited_for_treatment": True,
    }
    write_phase17_epoch(epoch, manifest)
    verification = verify_phase17_manifest(epoch, root)
    e2e = run_frozen_e2e(epoch)
    status = prospective_status(
        engineering_ready=bool(verification["passed"]),
        synthetic_e2e_ready=bool(e2e["passed"]),
        historical_replay_available=True,
        n_post_freeze_cutoffs=0,
    )
    stages["freeze_and_e2e"] = round(_now() - tick, 4)
    after = protected_census(root)
    protected_ok = before == after
    bottleneck = max(stages, key=lambda name: stages[name])
    architectures = [
        {
            "family": "lightgbm",
            "architecture_id": "lightgbm_multi_horizon_ensemble",
            "input_contract": "contextual",
            "retained_in_ensemble": True,
        }
    ]
    for family in ("lstm", "patchtst"):
        for contract_name in ("contextual", "cgm_only"):
            src = finalist_root / family / contract_name
            doc = json.loads(
                (src / "contract.json").read_text(encoding="utf-8")
            )
            rec = json.loads(
                (src / "record.json").read_text(encoding="utf-8")
            )
            architectures.append(
                {
                    "family": family,
                    "input_contract": contract_name,
                    "architecture_id": doc.get("architecture_id"),
                    "context_length": doc.get("context_length"),
                    "feature_width": doc.get("feature_width"),
                    "weight_sha256": rec.get("weight_sha256"),
                    "retained_in_ensemble": (
                        family in retained and contract_name == "contextual"
                    ),
                    "role": (
                        "ensemble_member"
                        if contract_name == "contextual"
                        else "cgm_only_input_cohort"
                    ),
                }
            )
    architectures.append(
        {
            "family": "chronos2_small",
            "architecture_id": "chronos2_small_lora_ctx4032",
            "context_length": 4032,
            "revision": CHRONOS_REVISION,
            "mode": "lora",
            "retained_in_ensemble": "chronos2_14d_lora" in retained,
        }
    )
    architectures.append(
        {
            "family": "chronos3_mini",
            "architecture_id": "chronos3_mini_contextual",
            "retained_in_ensemble": "chronos3_mini" in retained,
        }
    )
    summary = {
        "protocol_id": "previously_inspected_development",
        "window_id": "bounded_recent_60d_stride_6",
        "not_exhaustive": True,
        "sampling_decision": sampling_decision,
        "bounded_fraction_inside_phase16_holdout": round(
            float(np.mean(np.isin(origins, holdout_origins))), 4
        ),
        "weight_selection": (
            "development rows of the bounded slice only; "
            "phase16 holdout scores did not choose weights"
        ),
        "n_eligible_stride1": n_eligible,
        "n_bounded": int(len(origins)),
        "n_dev": int(np.sum(dev)),
        "n_holdout": int(np.sum(hold)),
        "sequence_cache_hits": hits,
        "chronos_join_n": int(chronos_hits),
        "chronos3_join_n": int(mini_hits),
        "ensembles": {
            name: _public_split(row) for name, row in ensemble_raw.items()
        },
        "horizon_specific_dev_path_mae": (
            None if horizon_dev is None else horizon_dev["path"]["mae"]
        ),
        "horizon_specific_holdout_path_mae": (
            None if horizon_hold is None else horizon_hold["path"]["mae"]
        ),
        "leave_one_out": loo,
        "leave_one_out_retention": retention,
        "incremental_vs_lightgbm": incremental,
        "sequential_retention": sequential,
        "retained_components": retained,
        "selected_portfolio": _public_split(portfolio),
        "architectures": architectures,
        "calibration_status": (
            None if calibration is None else calibration.get("status")
        ),
        "holdout_interval_60m": (
            None
            if holdout_interval is None
            else holdout_interval.get("min_60")
        ),
        "rare_events": rare,
        "rare_event_models": rare_models,
        "historical_bounded": historical_bounded,
        "historical_phase16": historical_phase16,
        "distillation": distillation,
        "freeze": {
            "epoch_id": EPOCH_ID,
            "manifest_passed": verification["passed"],
            "manifest_checked": verification["checked"],
            "mismatches": verification["mismatches"],
            "e2e": e2e,
            "prospective": status,
            "external_file_count": len(external),
        },
        "protected_caches_unchanged": protected_ok,
        "stage_seconds": stages,
        "bottleneck_stage": bottleneck,
        "holdout_used_for_weights": False,
    }
    summary = _jsonable(summary)
    assert_no_personal_markers(summary)
    (report_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    gc.collect()
    return summary


def _equal_endpoint_blend(
    labels: np.ndarray, left: np.ndarray, right: np.ndarray
) -> dict[str, Any]:
    """Prespecified equal weights. No coefficient is fit."""
    blend = 0.5 * np.asarray(left) + 0.5 * np.asarray(right)
    either_missing = ~np.isfinite(left) | ~np.isfinite(right)
    blend = np.array(blend, copy=True)
    blend[either_missing] = np.nan
    return {
        "scheme": "equal",
        "weight_source": "equal_weight_control",
        "holdout_used_for_weights": False,
        "endpoints": endpoint_table(labels, blend),
        "lightgbm_endpoints": endpoint_table(labels, left),
        "chronos_endpoints": endpoint_table(labels, right),
    }


def score_chronos_controls(root: Path) -> dict[str, Any]:
    """Score Chronos where the bounded lattice missed the cached origins.

    The 14-day adapter is predicted on the unmatched bounded origins.
    Chronos-3 keeps the cached historical arrays. Its equal-weight blend
    is prespecified. A fitted weight is not estimated on the holdout.
    """
    import importlib.util

    started = _now()
    tables = load_processed_tables(root / "data_local" / "processed")
    origins = select_bounded_origins(tables["cgm"]["event_utc"])
    origin_hash = hash_ordered_origins(origins)
    targets = trajectory_targets(
        tables["cgm"]["event_utc"],
        tables["cgm"]["glucose_mgdl"],
        origins,
    )
    from ml_research.evaluation import make_chronological_splits

    splits = make_chronological_splits(origins)
    finite = np.any(np.isfinite(targets), axis=1)
    dev = splits.cal_mask & finite
    hold = splits.holdout_mask & finite
    cache_dir = root / "data_local" / "cache" / "phase17_wave1"
    lightgbm = _load_role(
        cache_dir,
        origin_hash,
        "lightgbm_multi_horizon_ensemble",
        "contextual",
    )
    if lightgbm is None:
        raise RuntimeError("Wave 1 LightGBM cache was not found.")
    out_dir = root / "data_local" / "cache" / "phase17_wave3"
    out_dir.mkdir(parents=True, exist_ok=True)
    cached_path = out_dir / "chronos2_14d_bounded.npy"
    if cached_path.is_file():
        chronos = np.load(cached_path)
    else:
        from ml_research.phase16.screen_data import build_cgm_windows

        history, observed, _labels = build_cgm_windows(
            tables, origins, context_length=4032, horizon=HORIZON
        )
        module_path = root / "scripts" / "run_phase17_wave2a.py"
        spec = importlib.util.spec_from_file_location(
            "phase17_wave2a_runner", module_path
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load the Chronos runner.")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        artifact = (
            root
            / "models_local"
            / "phase17_wave2a"
            / "runs"
            / "context_promotion_4032"
            / "finetuned-ckpt"
        )
        pipe = runner._load_saved(
            "autogluon/chronos-2-small", CHRONOS_REVISION, artifact
        )
        try:
            point, _low, _high, note = runner.predict_rows(
                pipe,
                history,
                observed,
                np.arange(len(origins)),
                4032,
                2,
            )
        finally:
            del pipe
            release_gpu()
            gc.collect()
        chronos = np.asarray(point, dtype=np.float64)
        np.save(cached_path, chronos.astype(np.float32))
        (out_dir / "chronos2_14d_bounded.json").write_text(
            json.dumps(
                {
                    "ordered_origins_sha256": origin_hash,
                    "n": int(len(origins)),
                    "context_length": 4032,
                    "revision": CHRONOS_REVISION,
                    "note": note,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    paths = {"lightgbm": lightgbm, "chronos2_14d_lora": chronos}
    scored = _evaluate_group(
        ["lightgbm", "chronos2_14d_lora"], paths, targets, dev, hold
    )
    light_only = _evaluate_group(["lightgbm"], paths, targets, dev, hold)
    decision = None
    if (
        scored.get("status") == "SCORED"
        and light_only.get("status") == "SCORED"
    ):
        combined = scored["dev"][scored["selected_scheme"]]["path"]["mae"]
        base = light_only["dev"][light_only["selected_scheme"]]["path"]["mae"]
        decision = retention_decision(
            float(combined), float(base), "chronos2_14d_lora"
        )
    holdout_path = (
        root / "data_local" / "cache" / "phase16_tier4" / "holdout_windows.npz"
    )
    pred_path = (
        root / "data_local" / "cache" / "phase16_tier4" / "predictions.npz"
    )
    with np.load(holdout_path) as windows:
        labels = np.asarray(windows["labels"], dtype=np.float64)
    with np.load(pred_path) as preds:
        mini = np.asarray(
            preds["hold__chronos3_mini_contextual__point"], dtype=np.float64
        )
        incumbent = np.asarray(
            preds["hold__lightgbm_only_ensemble__point"], dtype=np.float64
        )
    chronos3 = _equal_endpoint_blend(labels, incumbent, mini)
    chronos3["fitted_weights"] = "NOT_FIT"
    chronos3["reason"] = (
        "Chronos-3 incumbent cache has no full development split, "
        "and the bounded origins are a different lattice, so no "
        "weight was fit on the holdout"
    )
    report = root / "data_local" / "reports" / "phase17_wave3" / "summary.json"
    summary = json.loads(report.read_text(encoding="utf-8"))
    public = _public_split(scored)
    summary["ensembles"]["lightgbm_chronos2"] = public
    summary["chronos_join_n"] = int(np.sum(np.isfinite(chronos[:, 11])))
    summary["chronos2_protocol_note"] = (
        "Bounded origins fall inside the Phase 1.6 holdout calendar but "
        "not on its stride lattice, so the 14-day adapter was predicted "
        "for those origins. Weights still use only the bounded development "
        "mask. Phase 1.6 holdout scores did not choose them."
    )
    summary["chronos3_equal_weight_historical"] = chronos3
    if decision is not None:
        summary["incremental_vs_lightgbm"] = [
            row
            for row in summary.get("incremental_vs_lightgbm", [])
            if row.get("component") != "chronos2_14d_lora"
        ] + [decision]
        if decision["retain"]:
            summary["chronos2_retention_after_seal"] = decision
        for row in summary.get("architectures", []):
            if row.get("family") == "chronos2_small":
                row["retained_in_ensemble"] = bool(decision["retain"])
            if row.get("input_contract") == "cgm_only":
                row["retained_in_ensemble"] = False
                row["role"] = "cgm_only_input_cohort"
    summary["stage_seconds"]["chronos_unmatched"] = round(_now() - started, 4)
    summary = _jsonable(summary)
    assert_no_personal_markers(summary)
    report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    gc.collect()
    return {
        "chronos2": public,
        "retention": decision,
        "chronos3_equal_60m": (chronos3["endpoints"].get("min_60")),
        "seconds": summary["stage_seconds"]["chronos_unmatched"],
    }


def score_diverse_with_chronos(root: Path) -> dict[str, Any]:
    """Leave-one-out once the 14-day forecasts exist on this lattice."""
    tables = load_processed_tables(root / "data_local" / "processed")
    origins = select_bounded_origins(tables["cgm"]["event_utc"])
    origin_hash = hash_ordered_origins(origins)
    targets = trajectory_targets(
        tables["cgm"]["event_utc"],
        tables["cgm"]["glucose_mgdl"],
        origins,
    )
    from ml_research.evaluation import make_chronological_splits

    splits = make_chronological_splits(origins)
    finite = np.any(np.isfinite(targets), axis=1)
    dev = splits.cal_mask & finite
    hold = splits.holdout_mask & finite
    lightgbm = _load_role(
        root / "data_local" / "cache" / "phase17_wave1",
        origin_hash,
        "lightgbm_multi_horizon_ensemble",
        "contextual",
    )
    chronos = np.load(
        root
        / "data_local"
        / "cache"
        / "phase17_wave3"
        / "chronos2_14d_bounded.npy"
    )
    seq_cache = ProvenanceCache(
        root / "data_local" / "cache" / "phase17_wave2b"
    )
    batch, hit = build_or_load_shared_sequence_cache(
        seq_cache,
        tables,
        origins,
        contract="contextual",
        context_len=CONTEXT,
        availability_scenario="causal_cutoff",
        dependency_versions=current_dependency_versions(),
        config_hashes={
            "wave": WAVE_VERSION,
            "context": "288",
            "role": "sequence_features",
        },
    )
    finalists = root / "models_local" / "phase17_wave2b" / "finalists"
    paths = {
        "lightgbm": lightgbm,
        "patchtst": _predict_finalist(
            finalists / "patchtst" / "contextual",
            batch.values,
            batch.channel_names,
        ),
        "lstm": _predict_finalist(
            finalists / "lstm" / "contextual",
            batch.values,
            batch.channel_names,
        ),
        "chronos2_14d_lora": np.asarray(chronos, dtype=np.float64),
    }
    names = list(paths)
    diverse = _public_split(
        _evaluate_group(names, paths, targets, dev, hold)
    )
    loo = {}
    for dropped in ("patchtst", "lstm", "chronos2_14d_lora"):
        kept = leave_one_out_names(names, dropped)
        loo[dropped] = _public_split(
            _evaluate_group(kept, paths, targets, dev, hold)
        )
    report = root / "data_local" / "reports" / "phase17_wave3" / "summary.json"
    summary = json.loads(report.read_text(encoding="utf-8"))
    summary["ensembles"]["diverse_with_chronos2"] = diverse
    summary["leave_one_out_with_chronos2"] = loo
    summary["sequence_cache_hits"]["diverse_recompute"] = bool(hit)
    summary = _jsonable(summary)
    assert_no_personal_markers(summary)
    report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    release_gpu()
    gc.collect()
    return {"diverse": diverse, "leave_one_out": loo}
