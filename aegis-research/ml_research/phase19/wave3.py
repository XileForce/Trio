"""Phase 1.9J–1.9N neural finalists, ensembles, and calibration.

Architecture choice, ensemble weights, and interval parameters see only
the calibration partition. The stride-1 historical holdout is scored
after those artifacts are reloaded.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from ml_research.hypo_research import cluster_clinical_episodes
from ml_research.manifest import sha256_file
from ml_research.phase16.tier4_metrics import HYPO_MGDL
from ml_research.phase17.provenance_cache import hash_ordered_origins
from ml_research.phase17.rare_events import MIN_EPISODES, positive_window_mask
from ml_research.phase18.calibration48 import (
    apply_residual_offsets,
    apply_symmetric_interval,
    selection_calibration_split,
)
from ml_research.phase18.cohorts import (
    history_rows,
    inner_fit_validation,
    rows_overlap,
)
from ml_research.phase18.ensemble_select import (
    apply_fixed_scheme,
    fit_fixed_schemes,
)
from ml_research.phase18.paired import error_summary
from ml_research.phase18.wave2 import prepare
from ml_research.phase18.wave3 import PHASE17_LGBM_LSTM
from ml_research.phase19.audit_run import WEARABLE_COLUMNS
from ml_research.phase19.events import assert_partition_isolated, match_onsets
from ml_research.phase19.export_gate import ExportBeforeEvaluationError
from ml_research.phase19.feature_series import materialize_engineered
from ml_research.phase19.graph import load_parent_graph, predict_components
from ml_research.phase19.hybrid import architecture_card
from ml_research.phase19.parity import RELOAD_ATOL_MGDL, numerical_parity
from ml_research.phase19.reproduce import blend_parents
from ml_research.phase19.sequence_channels import (
    ContemporaneousWindows,
    engineered_names,
)
from ml_research.phase19.wave3_metrics import (
    calibration_report,
    error_overlap,
    feature_intelligence_gate,
    fit_calibrator,
    masked_mae,
    paired_block,
    range_shrinkage,
    residual_correlation,
    score_path,
    subgroup_masks,
)
from ml_research.phase19.wave3_train import (
    predict_feature_lstm,
    predict_hybrid,
    train_feature_lstm,
    train_hybrid,
)
from ml_research.privacy import assert_private_output_path
from ml_research.regimes import classify_cutoffs_by_regime

PUBLISHED_LIGHTGBM_MAE = 28.6078
PUBLISHED_ENSEMBLE_MAE = 27.4101
PUBLISHED_SHORT_MAE = 18.4492
LSTM_HOLDOUT_KEY = (
    "961ecc9508824c7d1a6944097614a49626d824af5b0bd7c5ef90ece8a3da92de"
)
LSTM_CAL_KEY = (
    "4c4ec800089e64ed9517221daa65f4f51f1b32dfee71deb76463ba082a2245de"
)
LSTM_RUN = (
    "lstm_contextual-history-full_then_recent_60d-s1-c288-"
    "seed42-lr0p001-wd0p0001-uniform-nodrop-absolute-adapt"
)
SCHEME_NAMES = ("equal", "regularized", "horizon_regularized")
SANITY_ATOL = 0.05


def _log(message: str) -> None:
    print(f"[phase19-wave3] {message}", flush=True)


def run_wave3(root: Path) -> dict[str, Any]:
    """Train, seal, and score. Returns the sanitized public summary."""
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    root = Path(root)
    prep = prepare(root)
    cohort = prep.cohort
    assert cohort is not None and prep.contextual is not None
    assert prep.cgm is not None
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    _log(f"device {device.type}")
    series = materialize_engineered(
        root,
        prep.origins,
        prep.contextual,
        prep.tables["cgm"],
        cohort.calibration_rows,
    )
    tabular, selected = _tabular_matrix(root, int(prep.origins.shape[0]))
    present = np.isfinite(tabular).any(axis=1)
    bundles = _train(root, prep, series, tabular, selected, present, device)
    cal_rows = cohort.calibration_rows
    hold_rows = cohort.holdout_rows
    selection, calibration = selection_calibration_split(cal_rows.size, 48)
    assert_partition_isolated(
        cal_rows[selection], hold_rows, "ensemble weights"
    )
    assert_partition_isolated(
        cal_rows[calibration], hold_rows, "interval calibration"
    )
    graphs = _seal_lightgbm(root, tabular, selected, cal_rows)
    parent_w = _parent_weights(root, prep, graphs, tabular, selected)
    cal_pred = _predictions(
        root, prep, bundles, tabular, selected, graphs, parent_w,
        cal_rows, device, "cal",
    )
    primary = _choose_primary(cal_pred, prep.targets[cal_rows], selection)
    _log(f"primary feature LSTM {primary} on the selection half")
    weights = _fit_ensembles(
        prep.targets[cal_rows], cal_pred, selection, primary
    )
    _save_json(root, "ensembles/weights.json", weights)
    cal_missing = _missing(
        root, prep, bundles, tabular, selected, graphs, cal_rows,
        device, primary, "cal",
    )
    states = _fit_calibrators(
        root, prep.targets, cal_pred, cal_missing, cal_rows, calibration,
        hold_rows, weights, primary,
    )
    hold_pred = _predictions(
        root, prep, bundles, tabular, selected, graphs, parent_w,
        hold_rows, device, "holdout",
    )
    hold_missing = _missing(
        root, prep, bundles, tabular, selected, graphs, hold_rows,
        device, primary, "holdout",
    )
    quantiles = _load_quantiles(root, f"{primary}_holdout", hold_rows.size)
    latency = _latency(bundles, primary, hold_rows, device)
    public = _assemble(
        root, prep, bundles, hold_pred, hold_missing, quantiles, weights,
        states, primary, selection, calibration,
        time.perf_counter() - started, latency,
    )
    _write_private(root, public)
    if not public["baseline_sanity"]["ok"]:
        raise RuntimeError(
            "Restored Phase 1.8 controls do not match the published path MAE."
        )
    _persist_epochs(root, graphs, primary, public)
    return public


def _train(
    root: Path,
    prep: Any,
    series: np.ndarray,
    tabular: np.ndarray,
    selected: list[str],
    present: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    cohort = prep.cohort
    pre = history_rows(cohort, "pretrain_older_60d", 1)
    recent = history_rows(cohort, "recent_60d", 1)
    pre_fit, pre_val = inner_fit_validation(pre, prep.origins)
    rec_fit, rec_val = inner_fit_validation(recent, prep.origins)
    if rows_overlap(pre_fit, rec_fit):
        raise RuntimeError("Adaptation fit rows overlap the broad fit.")
    for label, rows in (("pretrain", pre_fit), ("adapt", rec_fit)):
        assert_partition_isolated(rows, cohort.holdout_rows, label)
        assert_partition_isolated(rows, cohort.calibration_rows, label)
    bundles: dict[str, Any] = {}
    for contract, source in (
        ("contextual", prep.contextual),
        ("cgm_only", prep.cgm),
    ):
        name = "b_contextual" if contract == "contextual" else "b_cgm"
        windows = ContemporaneousWindows(source, series, prep.origins)
        _log(f"train {name}")
        bundles[name] = train_feature_lstm(
            root, name, contract, windows, prep.targets,
            pre_fit, pre_val, rec_fit, rec_val, device,
        )
        bundles[name]["windows"] = windows
        bundles[name]["contract"] = contract
    hybrid_pre = pre[present[pre]]
    hybrid_recent = recent[present[recent]]
    _log(
        f"hybrid rows pretrain={hybrid_pre.size} recent={hybrid_recent.size}"
    )
    h_fit, h_val = inner_fit_validation(hybrid_pre, prep.origins)
    skip = int(hybrid_recent.size) < 80
    if skip:
        a_fit, a_val = h_fit[:1], h_val[:1]
    else:
        a_fit, a_val = inner_fit_validation(hybrid_recent, prep.origins)
    bundles["hybrid"] = train_hybrid(
        root, prep.contextual, tabular, selected, prep.targets,
        h_fit, h_val, a_fit, a_val, device, skip_adapt=skip,
    )
    bundles["hybrid"]["adaptation_skipped"] = skip
    return bundles


def _tabular_matrix(root: Path, n_rows: int) -> tuple[np.ndarray, list[str]]:
    cache = root / "data_local" / "cache" / "phase19_wave2"
    contract = json.loads(
        (cache / "selected_contract.json").read_text(encoding="utf-8")
    )
    names = list(contract["selected_names"])
    dest = assert_private_output_path(
        root / "data_local" / "cache" / "phase19_wave3" / "tabular.mmap"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    union = np.load(
        root
        / "data_local"
        / "cache"
        / "phase18_wave2"
        / "lightgbm"
        / "union.npy"
    )
    if dest.is_file():
        existing = np.lib.format.open_memmap(dest, mode="r")
        if existing.shape == (n_rows, len(names)):
            return existing, names
        del existing
    store = np.lib.format.open_memmap(
        dest, mode="w+", dtype=np.float32, shape=(n_rows, len(names))
    )
    store[:] = np.nan
    for split in ("dev", "cal", "holdout"):
        pos = np.load(cache / f"{split}_rows.npy")
        matrix = np.load(cache / f"{split}.mmap", mmap_mode="r")
        store[union[pos]] = np.asarray(matrix, dtype=np.float32)
        del matrix
    store.flush()
    del store
    return np.lib.format.open_memmap(dest, mode="r"), names


def _predictions(
    root: Path,
    prep: Any,
    bundles: dict[str, Any],
    tabular: np.ndarray,
    names: list[str],
    graphs: dict[str, Any],
    parent_w: np.ndarray,
    rows: np.ndarray,
    device: torch.device,
    split: str,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for key in ("b_contextual", "b_cgm"):
        out[key] = _cached_neural(
            root, f"{key}_{split}", rows.size,
            lambda key=key: predict_feature_lstm(
                bundles[key]["model"], bundles[key]["windows"], rows,
                bundles[key]["sidecar"], bundles[key]["contract"], device,
            ),
        )
    out["hybrid"] = _cached_neural(
        root, f"hybrid_{split}", rows.size,
        lambda: predict_hybrid(
            bundles["hybrid"]["model"], prep.contextual, tabular, rows,
            bundles["hybrid"]["sidecar"], device,
        ),
    )
    out.update(
        _lightgbm(root, graphs, tabular, names, parent_w, rows, split)
    )
    cache_key = LSTM_CAL_KEY if split == "cal" else LSTM_HOLDOUT_KEY
    out["baseline_lstm"] = _cached_lstm(
        root, prep.origins[rows], cache_key, rows.size
    )
    return out


def _missing(
    root: Path,
    prep: Any,
    bundles: dict[str, Any],
    tabular: np.ndarray,
    names: list[str],
    graphs: dict[str, Any],
    rows: np.ndarray,
    device: torch.device,
    primary: str,
    split: str,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    out[primary] = _cached_neural(
        root, f"{primary}_{split}_hidden", rows.size,
        lambda: predict_feature_lstm(
            bundles[primary]["model"], bundles[primary]["windows"], rows,
            bundles[primary]["sidecar"], bundles[primary]["contract"],
            device, hide_wearables=True,
        ),
    )
    out["hybrid"] = _cached_neural(
        root, f"hybrid_{split}_hidden", rows.size,
        lambda: predict_hybrid(
            bundles["hybrid"]["model"], prep.contextual, tabular, rows,
            bundles["hybrid"]["sidecar"], device, hide_wearables=True,
        ),
    )
    features = _columns(tabular[rows], names, graphs["enhanced_names"])
    hidden = features.copy()
    for name in WEARABLE_COLUMNS:
        if name in graphs["enhanced_names"]:
            hidden[:, graphs["enhanced_names"].index(name)] = np.nan
    out["enhanced_lightgbm"] = _cached_array(
        root, f"enhanced_lgbm_{split}_hidden", (rows.size, 48),
        lambda: _chunk(graphs["enhanced"], hidden, ("ensemble",))["ensemble"],
    )
    base = _columns(tabular[rows], names, graphs["baseline_names"])
    base_hidden = base.copy()
    for name in WEARABLE_COLUMNS:
        if name in graphs["baseline_names"]:
            base_hidden[:, graphs["baseline_names"].index(name)] = np.nan
    out["baseline_lightgbm"] = _cached_array(
        root, f"baseline_lgbm_{split}_hidden", (rows.size, 48),
        lambda: _blend_hidden(graphs, base_hidden, root),
    )
    lstm_name = (
        "lstm_calibration_wearables_hidden"
        if split == "cal"
        else "lstm_holdout_wearables_hidden"
    )
    cached = (
        root / "data_local" / "cache" / "phase18_wave3" / f"{lstm_name}.npy"
    )
    loaded = _load_checked(cached, (rows.size, 48))
    if loaded is not None:
        out["baseline_lstm"] = loaded
    return out


def _blend_hidden(
    graphs: dict[str, Any], features: np.ndarray, root: Path
) -> np.ndarray:
    weights = np.load(
        root / "models_local" / "phase19_wave3" / "baseline_blend_weights.npy"
    )
    broad = _chunk(graphs["broad"], features, ("ensemble",))["ensemble"]
    recent = _chunk(graphs["recent"], features, ("ensemble",))["ensemble"]
    from ml_research.phase19.graph import predict_blend

    return predict_blend(broad, recent, weights).astype(np.float32)


def _lightgbm(
    root: Path,
    graphs: dict[str, Any],
    tabular: np.ndarray,
    names: list[str],
    parent_w: np.ndarray,
    rows: np.ndarray,
    split: str,
) -> dict[str, np.ndarray]:
    enhanced_x = _columns(tabular[rows], names, graphs["enhanced_names"])
    baseline_x = _columns(tabular[rows], names, graphs["baseline_names"])
    enhanced = _cached_array(
        root, f"enhanced_lgbm_{split}", (rows.size, 48),
        lambda: _chunk(graphs["enhanced"], enhanced_x, ("ensemble",))[
            "ensemble"
        ],
    )
    broad = _cached_array(
        root, f"broad_lgbm_{split}", (rows.size, 48),
        lambda: _chunk(graphs["broad"], baseline_x, ("ensemble",))["ensemble"],
    )
    recent = _cached_array(
        root, f"recent_lgbm_{split}", (rows.size, 48),
        lambda: _chunk(graphs["recent"], baseline_x, ("ensemble",))["ensemble"],
    )
    independent = _cached_array(
        root, f"broad_independent_{split}", (rows.size, 48),
        lambda: _chunk(graphs["broad"], baseline_x, ("independent",))[
            "independent"
        ],
    )
    from ml_research.phase19.graph import predict_blend

    parent = predict_blend(broad, recent, parent_w).astype(np.float32)
    return {
        "enhanced_lightgbm": enhanced,
        "baseline_lightgbm": parent,
        "broad_independent": independent,
    }


def _chunk(
    graph: dict[str, Any], features: np.ndarray, keys: tuple[str, ...]
) -> dict[str, np.ndarray]:
    out = {
        key: np.empty((features.shape[0], 48), dtype=np.float64) for key in keys
    }
    for start in range(0, features.shape[0], 8192):
        stop = min(features.shape[0], start + 8192)
        parts = predict_components(graph, features[start:stop])
        for key in keys:
            out[key][start:stop] = parts[key]
    return out


def _columns(
    matrix: np.ndarray, matrix_names: list[str], wanted: list[str]
) -> np.ndarray:
    index = [matrix_names.index(name) for name in wanted]
    return np.asarray(matrix[:, index], dtype=np.float64)


def _seal_lightgbm(
    root: Path,
    tabular: np.ndarray,
    names: list[str],
    cal_rows: np.ndarray,
) -> dict[str, Any]:
    enhanced_dir = root / "models_local" / "phase19_wave2" / "selected_combined"
    broad_dir = root / "models_local" / "phase19_wave1" / "broad_full_s6"
    recent_dir = root / "models_local" / "phase19_wave1" / "recent_60d_s1"
    probe = np.asarray(tabular[cal_rows[:32]], dtype=np.float64)
    enhanced_names = _graph_names(enhanced_dir)
    baseline_names = _graph_names(broad_dir)
    enhanced = _seal_graph(enhanced_dir, _columns(probe, names, enhanced_names))
    baseline_probe = _columns(probe, names, baseline_names)
    broad = _seal_graph(broad_dir, baseline_probe)
    recent = _seal_graph(recent_dir, baseline_probe)
    return {
        "enhanced": enhanced,
        "broad": broad,
        "recent": recent,
        "enhanced_names": enhanced_names,
        "baseline_names": baseline_names,
        "enhanced_dir": enhanced_dir,
        "broad_dir": broad_dir,
        "recent_dir": recent_dir,
    }


def _graph_names(directory: Path) -> list[str]:
    payload = json.loads((directory / "graph.json").read_text(encoding="utf-8"))
    return list(payload["feature_names"])


def _seal_graph(directory: Path, probe: np.ndarray) -> dict[str, Any]:
    first = load_parent_graph(directory)
    second = load_parent_graph(directory)
    left = predict_components(first, probe)["ensemble"]
    right = predict_components(second, probe)["ensemble"]
    report = numerical_parity(left, right, atol=RELOAD_ATOL_MGDL)
    if not report["equivalent"]:
        raise ExportBeforeEvaluationError(
            f"Reloaded LightGBM graph failed parity: {directory.name}"
        )
    second["export_verified"] = True
    return second


def _parent_weights(
    root: Path,
    prep: Any,
    graphs: dict[str, Any],
    tabular: np.ndarray,
    names: list[str],
) -> np.ndarray:
    path = assert_private_output_path(
        root / "models_local" / "phase19_wave3" / "baseline_blend_weights.npy"
    )
    if path.is_file():
        weights = np.load(path)
        if weights.shape == (48, 2):
            _log("reuse parent blend weights")
            return np.asarray(weights, dtype=np.float64)
    cohort = prep.cohort
    # The restored Phase 1.8 blend is fit on the recent-60d inner
    # validation, the same rows the parent graphs were adapted against.
    _fit, weight_rows = inner_fit_validation(
        history_rows(cohort, "recent_60d", 1), prep.origins
    )
    assert_partition_isolated(weight_rows, cohort.holdout_rows, "parent blend")
    assert_partition_isolated(
        weight_rows, cohort.calibration_rows, "parent blend"
    )
    features = _columns(tabular[weight_rows], names, graphs["baseline_names"])
    broad = _chunk(graphs["broad"], features, ("ensemble",))["ensemble"]
    recent = _chunk(graphs["recent"], features, ("ensemble",))["ensemble"]
    blended = blend_parents(
        broad, recent, prep.targets[weight_rows],
        np.arange(weight_rows.size, dtype=np.int64),
    )
    np.save(path, np.asarray(blended["weights"], dtype=np.float64))
    return np.asarray(blended["weights"], dtype=np.float64)


def _cached_lstm(
    root: Path, origins: np.ndarray, key: str, n_rows: int
) -> np.ndarray:
    path = (
        root / "data_local" / "cache" / "phase18_wave2" / "predictions"
        / f"{key}.npy"
    )
    manifest = json.loads(
        path.with_suffix(".manifest.json").read_text(encoding="utf-8")
    )
    if manifest.get("ordered_origins_sha256") != hash_ordered_origins(origins):
        raise RuntimeError("Baseline LSTM cache is not this split.")
    if int(manifest["shape"][0]) != int(n_rows):
        raise RuntimeError("Baseline LSTM cache length changed.")
    if manifest.get("content_sha256") != sha256_file(path):
        raise RuntimeError("Baseline LSTM cache checksum failed.")
    return np.asarray(np.load(path), dtype=np.float32)


def _choose_primary(
    preds: dict[str, np.ndarray],
    targets: np.ndarray,
    selection: np.ndarray,
) -> str:
    contextual = error_summary(
        targets[selection], preds["b_contextual"][selection]
    )["mae"]
    cgm = error_summary(targets[selection], preds["b_cgm"][selection])["mae"]
    _log(f"selection MAE contextual {contextual} cgm {cgm}")
    if cgm is not None and contextual is not None and cgm + 1e-9 < contextual:
        return "b_cgm"
    return "b_contextual"


def _fit_ensembles(
    targets: np.ndarray,
    preds: dict[str, np.ndarray],
    selection: np.ndarray,
    primary: str,
) -> dict[str, Any]:
    stored: dict[str, Any] = {
        "primary": primary,
        "holdout_used_for_weights": False,
    }
    for name, members in _pairs(preds, primary).items():
        if len(members) == 1:
            pred = next(iter(members.values()))
            mae = error_summary(targets[selection], pred[selection])["mae"]
            stored[name] = {
                "kind": "single",
                "members": list(members),
                "selection_mae": mae,
            }
            continue
        fixed = fit_fixed_schemes(targets, members, selection)
        paths = {
            "equal": apply_fixed_scheme(fixed, "equal", members),
            "regularized": apply_fixed_scheme(fixed, "regularized", members),
        }
        from ml_research.phase17.ensembles import (
            apply_horizon_weights,
            horizon_specific_weights,
        )

        mask = np.zeros(targets.shape[0], dtype=bool)
        mask[selection] = True
        horizon = horizon_specific_weights(targets, members, mask)
        paths["horizon_regularized"] = apply_horizon_weights(
            horizon, members, "regularized"
        )
        maes = {
            scheme: error_summary(targets[selection], pred[selection])["mae"]
            for scheme, pred in paths.items()
        }
        chosen = min(maes, key=lambda item: (maes[item] or 1e9, item))
        stored[name] = {
            "kind": "ensemble",
            "members": list(members),
            "selected_scheme": chosen,
            "selection_mae": maes,
            "fixed": {
                scheme: {
                    "weights": fixed[scheme]["weights"],
                    "keys": list(fixed[scheme]["keys"]),
                    "weight_source": fixed[scheme]["weight_source"],
                }
                for scheme in ("equal", "regularized")
            },
            "horizon_regularized": {
                "keys": list(horizon["components"]),
                "steps": {
                    str(step): horizon["banks"][str(step)]["regularized"][
                        "weights"
                    ]
                    for step in horizon["steps"]
                },
            },
        }
        _log(f"weights {name} {chosen} selection MAE {maes[chosen]}")
    return stored


def _pairs(
    preds: dict[str, np.ndarray], primary: str
) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}

    def _take(name: str, keys: tuple[str, ...]) -> None:
        if all(key in preds for key in keys):
            out[name] = {key: preds[key] for key in keys}

    _take("enhanced_lightgbm", ("enhanced_lightgbm",))
    if primary in preds:
        out["feature_lstm"] = {primary: preds[primary]}
    _take("hybrid_lstm", ("hybrid",))
    if "baseline_lightgbm" in preds and primary in preds:
        out["baseline_lgbm_plus_feature_lstm"] = {
            "baseline_lightgbm": preds["baseline_lightgbm"],
            primary: preds[primary],
        }
    _take(
        "baseline_lgbm_plus_hybrid",
        ("baseline_lightgbm", "hybrid"),
    )
    _take(
        "enhanced_lgbm_plus_baseline_lstm",
        ("enhanced_lightgbm", "baseline_lstm"),
    )
    if "enhanced_lightgbm" in preds and primary in preds:
        out["enhanced_lgbm_plus_feature_lstm"] = {
            "enhanced_lightgbm": preds["enhanced_lightgbm"],
            primary: preds[primary],
        }
    _take(
        "enhanced_lgbm_plus_hybrid",
        ("enhanced_lightgbm", "hybrid"),
    )
    return out


def _replay(
    item: dict[str, Any], members: dict[str, np.ndarray], scheme: str
) -> np.ndarray:
    count = next(iter(members.values())).shape
    out = np.empty(count, dtype=np.float64)
    if scheme == "horizon_regularized":
        spec = item["horizon_regularized"]
        for step in range(count[1]):
            out[:, step] = _mix(
                spec["steps"][str(step)], spec["keys"], members, step
            )
        return out
    spec = item["fixed"][scheme]
    for step in range(count[1]):
        out[:, step] = _mix(spec["weights"], spec["keys"], members, step)
    return out


def _mix(
    weights: list[float],
    keys: list[str],
    members: dict[str, np.ndarray],
    step: int,
) -> np.ndarray:
    acc = None
    for key, weight in zip(keys, weights):
        column = np.asarray(members[key][:, step], dtype=np.float64)
        term = float(weight) * column
        acc = term if acc is None else acc + term
    if acc is None:
        raise RuntimeError("Ensemble has no members.")
    return acc


def _fit_calibrators(
    root: Path,
    targets: np.ndarray,
    cal_pred: dict[str, np.ndarray],
    cal_missing: dict[str, np.ndarray],
    cal_rows: np.ndarray,
    calibration: np.ndarray,
    hold_rows: np.ndarray,
    weights: dict[str, Any],
    primary: str,
) -> dict[str, Any]:
    n_rows = int(targets.shape[0])
    names = _calibrator_names(weights, primary)
    states: dict[str, Any] = {}
    fit_rows = cal_rows[calibration]
    for name in names:
        pred = _component(name, cal_pred, weights, primary)
        placed = _place(n_rows, cal_rows, pred)
        missing = None
        hidden = _component(name, cal_missing, weights, primary, required=False)
        if hidden is not None:
            missing = _place(n_rows, cal_rows, hidden)
        state = fit_calibrator(
            targets, placed, fit_rows, hold_rows,
            label=name, missing_pred=missing,
        )
        states[name] = state
        _write_calibrator(root, name, state)
    return states


def _calibrator_names(weights: dict[str, Any], primary: str) -> list[str]:
    names = [
        "enhanced_lightgbm",
        "feature_lstm",
        "hybrid_lstm",
        "equal_weight_baseline",
        _candidate_name(weights),
    ]
    ordered: list[str] = []
    for name in names:
        if name not in ordered:
            ordered.append(name)
    return ordered


def _component(
    name: str,
    preds: dict[str, np.ndarray],
    weights: dict[str, Any],
    primary: str,
    *,
    required: bool = True,
) -> np.ndarray | None:
    if name in preds:
        return np.asarray(preds[name], dtype=np.float64)
    if name == "equal_weight_baseline":
        if "baseline_lightgbm" not in preds or "baseline_lstm" not in preds:
            if required:
                raise KeyError(name)
            return None
        return 0.5 * (
            np.asarray(preds["baseline_lightgbm"], dtype=np.float64)
            + np.asarray(preds["baseline_lstm"], dtype=np.float64)
        )
    item = weights.get(name)
    if isinstance(item, dict) and item.get("kind") == "ensemble":
        members = _pairs(preds, primary)[name]
        return _replay(item, members, str(item["selected_scheme"]))
    if name == "feature_lstm" and primary in preds:
        return np.asarray(preds[primary], dtype=np.float64)
    if name == "hybrid_lstm" and "hybrid" in preds:
        return np.asarray(preds["hybrid"], dtype=np.float64)
    if required:
        raise KeyError(name)
    return None


def _place(n_rows: int, rows: np.ndarray, values: np.ndarray) -> np.ndarray:
    out = np.full((n_rows, values.shape[1]), np.nan, dtype=np.float64)
    out[np.asarray(rows, dtype=np.int64)] = values
    return out


def _write_calibrator(root: Path, name: str, state: dict[str, Any]) -> None:
    dest = assert_private_output_path(
        root / "models_local" / "phase19_wave3" / "calibration" / f"{name}.npz"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        dest,
        offsets=state["offsets"],
        pads=state["pads"],
        floor=state["floor"],
        trajectory_pad=np.asarray([state["trajectory_pad"]]),
    )


def _assemble(
    root: Path,
    prep: Any,
    bundles: dict[str, Any],
    hold_pred: dict[str, np.ndarray],
    hold_missing: dict[str, np.ndarray],
    quantiles: np.ndarray | None,
    weights: dict[str, Any],
    states: dict[str, Any],
    primary: str,
    selection: np.ndarray,
    calibration: np.ndarray,
    elapsed: float,
    latency_ms: float | None,
) -> dict[str, Any]:
    truth = np.asarray(prep.targets[prep.cohort.holdout_rows], dtype=np.float64)
    origins = prep.origins[prep.cohort.holdout_rows]
    board = _board(hold_pred, weights, primary)
    _add_controls(root, board, truth)
    scores = {name: score_path(truth, pred) for name, pred in board.items()}
    sanity = _sanity(scores)
    baseline = board["equal_weight_baseline"]
    paired = {
        name: paired_block(truth, pred, baseline, origins)
        for name, pred in board.items()
        if name != "equal_weight_baseline"
    }
    candidate_name = _candidate_name(weights)
    candidate = board[candidate_name]
    masks = _masks(root, prep, truth)
    subgroups = _subgroups(truth, board, masks, candidate_name)
    rapid = masks["rapidly_rising"] | masks["rapidly_falling"]
    missing_board = _missing_board(hold_missing, weights, primary)
    gate = _gate(
        scores, paired, candidate_name, truth, baseline, candidate,
        missing_board, rapid,
    )
    public = {
        "runtime_sec": round(elapsed, 4),
        "peak_rss_mb": _rss_mb(),
        "peak_vram_mb": _vram_mb(),
        "holdout_n": int(prep.cohort.holdout_rows.size),
        "n_selection": int(selection.size),
        "n_calibration": int(calibration.size),
        "holdout_used_for_selection": False,
        "holdout_used_for_weights": False,
        "holdout_used_for_calibration": False,
        "primary_feature_lstm": primary,
        "hybrid_adaptation_skipped": bool(
            bundles["hybrid"].get("adaptation_skipped")
        ),
        "candidate": candidate_name,
        "development_selection": _development(weights),
        "architectures": architecture_card("contextual", 125),
        "leaderboard": scores,
        "scheme_holdout_mae": _scheme_maes(truth, hold_pred, weights, primary),
        "paired": paired,
        "complementarity": _complementarity(truth, board, candidate),
        "subgroups": subgroups,
        "trio_era": _trio(prep, truth, board, candidate_name),
        "missing_context": {
            name: error_summary(truth, pred)
            for name, pred in missing_board.items()
        },
        "rare_events": _rare(
            prep,
            truth,
            origins,
            candidate,
            quantiles,
            states.get(candidate_name),
        ),
        "calibration": _calibration_public(truth, board, states),
        "gate": gate,
        "mobile_candidate_features": (
            list(engineered_names()) if gate["adopted"] else []
        ),
        "screened_families": ["B", "C", "D", "circadian"],
        "cost": _cost(root, bundles, primary, latency_ms),
        "baseline_sanity": sanity,
        "thresholds_tuned_on_inspected_episodes": False,
    }
    _log(f"gate {gate['verdict']} candidate {candidate_name}")
    _log(f"runtime {elapsed:.1f}s")
    return _jsonable(public)


def _board(
    preds: dict[str, np.ndarray], weights: dict[str, Any], primary: str
) -> dict[str, np.ndarray]:
    board = {
        "b_contextual": np.asarray(preds["b_contextual"], dtype=np.float64),
        "b_cgm": np.asarray(preds["b_cgm"], dtype=np.float64),
        "hybrid_lstm": np.asarray(preds["hybrid"], dtype=np.float64),
        "enhanced_lightgbm": np.asarray(
            preds["enhanced_lightgbm"], dtype=np.float64
        ),
        "baseline_lightgbm": np.asarray(
            preds["baseline_lightgbm"], dtype=np.float64
        ),
        "baseline_lstm": np.asarray(preds["baseline_lstm"], dtype=np.float64),
        "feature_lstm": np.asarray(preds[primary], dtype=np.float64),
    }
    board["equal_weight_baseline"] = 0.5 * (
        board["baseline_lightgbm"] + board["baseline_lstm"]
    )
    board["independent_plus_lstm"] = 0.5 * (
        np.asarray(preds["broad_independent"], dtype=np.float64)
        + board["baseline_lstm"]
    )
    for name, members in _pairs(preds, primary).items():
        item = weights.get(name)
        if isinstance(item, dict) and item.get("kind") == "ensemble":
            board[name] = _replay(item, members, str(item["selected_scheme"]))
    return board


def _add_controls(
    root: Path, board: dict[str, np.ndarray], truth: np.ndarray
) -> None:
    cache = root / "data_local" / "cache" / "phase18_wave3"
    phase17_lgb = _load_checked(
        cache / "phase17_lightgbm_holdout.npy", truth.shape
    )
    phase17_lstm = _load_checked(
        cache / "phase17_lstm_holdout.npy", truth.shape
    )
    if phase17_lgb is not None and phase17_lstm is not None:
        board["phase17_fixed_blend"] = (
            PHASE17_LGBM_LSTM[0] * phase17_lgb
            + PHASE17_LGBM_LSTM[1] * phase17_lstm
        )
    incumbent = _load_checked(cache / "incumbent_holdout.npy", None)
    if incumbent is not None and incumbent.shape[0] == truth.shape[0]:
        board["short_horizon_lightgbm"] = incumbent


def _missing_board(
    preds: dict[str, np.ndarray], weights: dict[str, Any], primary: str
) -> dict[str, np.ndarray]:
    board: dict[str, np.ndarray] = {}
    for key in ("enhanced_lightgbm", "hybrid", primary, "baseline_lightgbm"):
        if key in preds:
            board[key] = np.asarray(preds[key], dtype=np.float64)
    if "baseline_lightgbm" in preds and "baseline_lstm" in preds:
        board["equal_weight_baseline"] = 0.5 * (
            np.asarray(preds["baseline_lightgbm"], dtype=np.float64)
            + np.asarray(preds["baseline_lstm"], dtype=np.float64)
        )
    candidate = _candidate_name(weights)
    item = weights.get(candidate)
    if isinstance(item, dict) and item.get("kind") == "ensemble":
        members = {}
        for key in item["members"]:
            source = preds.get(key)
            if source is None and key == primary:
                source = preds.get(primary)
            if source is None:
                members = {}
                break
            members[key] = source
        if members:
            board[candidate] = _replay(
                item, members, str(item["selected_scheme"])
            )
    return board


def _sanity(scores: dict[str, Any]) -> dict[str, Any]:
    lgbm = scores["baseline_lightgbm"]["path"]["mae"]
    ensemble = scores["equal_weight_baseline"]["path"]["mae"]
    short = scores.get("short_horizon_lightgbm", {}).get("path", {}).get("mae")
    lgbm_ok = lgbm is not None and abs(
        float(lgbm) - PUBLISHED_LIGHTGBM_MAE
    ) <= SANITY_ATOL
    ensemble_ok = ensemble is not None and abs(
        float(ensemble) - PUBLISHED_ENSEMBLE_MAE
    ) <= SANITY_ATOL
    return {
        "lightgbm_mae": lgbm,
        "ensemble_mae": ensemble,
        "short_horizon_mae": short,
        "published_lightgbm_mae": PUBLISHED_LIGHTGBM_MAE,
        "published_ensemble_mae": PUBLISHED_ENSEMBLE_MAE,
        "published_short_mae": PUBLISHED_SHORT_MAE,
        "ok": bool(lgbm_ok and ensemble_ok),
    }


def _candidate_name(weights: dict[str, Any]) -> str:
    best_name = "enhanced_lightgbm"
    best_mae = float("inf")
    for name, item in weights.items():
        if not isinstance(item, dict) or "kind" not in item:
            continue
        if item["kind"] == "single":
            mae = item.get("selection_mae")
        else:
            chosen = item.get("selected_scheme")
            mae = (item.get("selection_mae") or {}).get(chosen)
        if mae is None:
            continue
        if float(mae) < best_mae:
            best_mae = float(mae)
            best_name = name
    return best_name


def _development(weights: dict[str, Any]) -> dict[str, Any]:
    rows = {}
    for name, item in weights.items():
        if not isinstance(item, dict) or "kind" not in item:
            continue
        if item["kind"] == "single":
            rows[name] = {"selection_mae": item.get("selection_mae")}
        else:
            rows[name] = {
                "selected_scheme": item.get("selected_scheme"),
                "selection_mae": item.get("selection_mae"),
            }
    return rows


def _scheme_maes(
    truth: np.ndarray,
    preds: dict[str, np.ndarray],
    weights: dict[str, Any],
    primary: str,
) -> dict[str, Any]:
    out = {}
    for name, members in _pairs(preds, primary).items():
        item = weights.get(name)
        if not isinstance(item, dict) or item.get("kind") != "ensemble":
            continue
        out[name] = {}
        for scheme in SCHEME_NAMES:
            pred = _replay(item, members, scheme)
            out[name][scheme] = error_summary(truth, pred)["mae"]
    return out


def _masks(root: Path, prep: Any, truth: np.ndarray) -> dict[str, np.ndarray]:
    from ml_research.phase17.sequence_contract import CONTEXTUAL_CHANNELS

    rows = prep.cohort.holdout_rows
    source = prep.contextual
    glucose_at = CONTEXTUAL_CHANNELS.index("glucose")
    observed_at = CONTEXTUAL_CHANNELS.index("glucose_observed")
    glucose = np.asarray(source[rows, -1, glucose_at], dtype=np.float64)
    observed = np.asarray(source[rows, -1, observed_at], dtype=np.float64)
    glucose = np.where(observed > 0.5, glucose, np.nan)
    # The sequence workout flag is true whenever any workout timestamp
    # exists, so it covers the whole holdout. Recent exercise uses the
    # tabular minutes column instead.
    exercise = _exercise_mask(root, rows)
    return subgroup_masks(truth, glucose, exercise)


def _exercise_mask(root: Path, rows: np.ndarray) -> np.ndarray:
    cache = root / "data_local" / "cache" / "phase19_wave2"
    contract = json.loads(
        (cache / "selected_contract.json").read_text(encoding="utf-8")
    )
    names = list(contract["selected_names"])
    if "exercise_mins_30m" not in names:
        return np.zeros(rows.size, dtype=bool)
    tabular = np.load(
        root / "data_local" / "cache" / "phase19_wave3" / "tabular.mmap",
        mmap_mode="r",
    )
    column = np.asarray(
        tabular[rows, names.index("exercise_mins_30m")], dtype=np.float64
    )
    return column > 0.0


def _subgroups(
    truth: np.ndarray,
    board: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    candidate: str,
) -> dict[str, Any]:
    names = [
        "equal_weight_baseline",
        candidate,
        "feature_lstm",
        "hybrid_lstm",
        "enhanced_lightgbm",
    ]
    out: dict[str, Any] = {}
    for label, mask in masks.items():
        out[label] = {
            name: masked_mae(truth, board[name], mask)
            for name in names
            if name in board
        }
    return out


def _trio(
    prep: Any,
    truth: np.ndarray,
    board: dict[str, np.ndarray],
    candidate: str,
) -> dict[str, Any]:
    labels = classify_cutoffs_by_regime(
        prep.origins[prep.cohort.holdout_rows], prep.tables
    )
    mask = labels == "TRIO_ERA"
    names = ["equal_weight_baseline", candidate, "feature_lstm", "hybrid_lstm"]
    return {
        "n": int(np.sum(mask)),
        "scores": {
            name: masked_mae(truth, board[name], mask)
            for name in names
            if name in board
        },
    }


def _complementarity(
    truth: np.ndarray,
    board: dict[str, np.ndarray],
    candidate: np.ndarray,
) -> dict[str, Any]:
    left = board["enhanced_lightgbm"]
    right = board["feature_lstm"]
    return {
        "enhanced_vs_feature_lstm": residual_correlation(truth, left, right),
        "error_overlap": error_overlap(truth, left, right),
        "range_shrinkage": range_shrinkage(
            truth, candidate, [left, right, board["hybrid_lstm"]]
        ),
        "baseline_range_shrinkage": range_shrinkage(
            truth,
            board["equal_weight_baseline"],
            [board["baseline_lightgbm"], board["baseline_lstm"]],
        ),
    }


def _gate(
    scores: dict[str, Any],
    paired: dict[str, Any],
    candidate: str,
    truth: np.ndarray,
    baseline: np.ndarray,
    candidate_pred: np.ndarray,
    missing: dict[str, np.ndarray],
    rapid: np.ndarray,
) -> dict[str, Any]:
    base = scores["equal_weight_baseline"]["path"]
    cand = scores[candidate]["path"]
    six = (paired.get(candidate) or {}).get("elapsed_6h") or {}
    base_missing = missing.get("equal_weight_baseline")
    cand_missing = missing.get(candidate)
    return feature_intelligence_gate(
        baseline_mae=base.get("mae"),
        candidate_mae=cand.get("mae"),
        improvement_low=None if not six else six.get("ci95_lo"),
        improvement_high=None if not six else six.get("ci95_hi"),
        baseline_p99=base.get("p99_ae"),
        candidate_p99=cand.get("p99_ae"),
        baseline_missing=_mae(truth, base_missing),
        candidate_missing=_mae(truth, cand_missing),
        baseline_rapid=masked_mae(truth, baseline, rapid).get("mae"),
        candidate_rapid=masked_mae(truth, candidate_pred, rapid).get("mae"),
    )


def _mae(truth: np.ndarray, pred: np.ndarray | None) -> float | None:
    if pred is None:
        return None
    return error_summary(truth, pred).get("mae")


def _rare(
    prep: Any,
    truth: np.ndarray,
    origins: np.ndarray,
    candidate: np.ndarray,
    quantiles: np.ndarray | None,
    state: dict[str, Any] | None,
) -> dict[str, Any]:
    episodes = _episodes(prep, origins)
    status = (
        "INSUFFICIENT_EVIDENCE" if len(episodes) < MIN_EPISODES else "SCORED"
    )
    point = _low_mask(candidate)
    out = {
        "status": status,
        "thresholds_tuned": False,
        "point": match_onsets(origins, point, episodes),
        "truth_windows": int(np.sum(positive_window_mask(truth))),
    }
    if quantiles is not None:
        out["quantile_min"] = match_onsets(
            origins, _low_mask(quantiles[:, :, 0]), episodes
        )
    if state is not None:
        shifted = apply_residual_offsets(candidate, state["offsets"])
        low, _high = apply_symmetric_interval(shifted, state["floor"])
        out["conformal_min"] = match_onsets(origins, _low_mask(low), episodes)
    return out


def _low_mask(values: np.ndarray) -> np.ndarray:
    block = np.asarray(values, dtype=np.float64)[:, :12]
    finite = np.any(np.isfinite(block), axis=1)
    safe = np.where(np.isfinite(block), block, np.inf)
    return finite & (safe.min(axis=1) < HYPO_MGDL)


def _episodes(prep: Any, origins: np.ndarray) -> list[dict[str, Any]]:
    cgm = prep.tables["cgm"]
    times = np.asarray(cgm["event_utc"], dtype=np.int64)
    values = np.asarray(cgm["glucose_mgdl"], dtype=np.float64)
    start = int(np.min(origins))
    end = int(np.max(origins)) + 48 * 300
    keep = (times >= start) & (times <= end)
    sl_t = times[keep]
    sl_v = values[keep]
    order = np.argsort(sl_t, kind="mergesort")
    sl_t = sl_t[order]
    sl_v = sl_v[order]
    low = (sl_v < HYPO_MGDL).astype(np.float64)
    return cluster_clinical_episodes(sl_t, low, sl_v)


def _calibration_public(
    truth: np.ndarray,
    board: dict[str, np.ndarray],
    states: dict[str, Any],
) -> dict[str, Any]:
    rows = np.arange(truth.shape[0], dtype=np.int64)
    out = {}
    for name, state in states.items():
        pred = board.get(name)
        if pred is None and name in board:
            pred = board[name]
        if pred is None:
            continue
        out[name] = calibration_report(truth, pred, state, rows)
    return out


def _cost(
    root: Path,
    bundles: dict[str, Any],
    primary: str,
    latency_ms: float | None,
) -> dict[str, Any]:
    paths = {
        "feature_lstm": bundles[primary]["directory"] / "model.pt",
        "hybrid": bundles["hybrid"]["directory"] / "model.pt",
        "enhanced_graph": (
            root / "models_local" / "phase19_wave2" / "selected_combined"
            / "graph.json"
        ),
    }
    sizes = {
        name: int(path.stat().st_size) if path.is_file() else None
        for name, path in paths.items()
    }
    return {
        "artifact_bytes": sizes,
        "latency_ms_per_origin": latency_ms,
    }


def _persist_epochs(
    root: Path,
    graphs: dict[str, Any],
    primary: str,
    public: dict[str, Any],
) -> None:
    dest = assert_private_output_path(
        root / "models_local" / "phase19_wave3" / "epoch_inputs"
    )
    dest.mkdir(parents=True, exist_ok=True)
    copies = {
        "broad_full_s6": graphs["broad_dir"],
        "recent_60d_s1": graphs["recent_dir"],
        "selected_combined": graphs["enhanced_dir"],
    }
    recorded = {}
    for name, source in copies.items():
        target = dest / name
        if not target.exists():
            shutil.copytree(source, target)
        recorded[name] = {
            "path": str(target),
            "graph_sha256": sha256_file(target / "graph.json"),
        }
    lstm_src = (
        root / "models_local" / "phase18_wave2" / "runs" / LSTM_RUN / "model.pt"
    )
    lstm_dest = dest / "baseline_lstm"
    lstm_dest.mkdir(parents=True, exist_ok=True)
    if lstm_src.is_file() and not (lstm_dest / "model.pt").is_file():
        shutil.copy2(lstm_src, lstm_dest / "model.pt")
        sidecar = lstm_src.with_suffix(".sidecar.json")
        if sidecar.is_file():
            shutil.copy2(sidecar, lstm_dest / "model.sidecar.json")
    if (lstm_dest / "model.pt").is_file():
        recorded["baseline_lstm"] = {
            "path": str(lstm_dest / "model.pt"),
            "sha256": sha256_file(lstm_dest / "model.pt"),
        }
    manifest = {
        "phase19_baseline_epoch": recorded,
        "phase19_candidate_epoch": {
            "candidate": public["candidate"],
            "primary_feature_lstm": primary,
            "gate": public["gate"]["verdict"],
            "adopted": public["gate"]["adopted"],
            "models": {
                "feature_lstm": str(
                    root / "models_local" / "phase19_wave3" / primary
                ),
                "hybrid": str(
                    root / "models_local" / "phase19_wave3" / "hybrid_c"
                ),
                "enhanced_lightgbm": str(dest / "selected_combined"),
            },
            "ensemble_weights": str(
                root / "models_local" / "phase19_wave3" / "ensembles"
                / "weights.json"
            ),
            "calibration_dir": str(
                root / "models_local" / "phase19_wave3" / "calibration"
            ),
            "mobile_candidate_features": public["mobile_candidate_features"],
        },
        "holdout_used_for_fit": False,
    }
    _save_json(root, "epoch_manifest.json", manifest)
    _save_json(
        root,
        "eligibility.json",
        {
            "holdout_used_for_feature_selection": False,
            "holdout_used_for_architecture": False,
            "holdout_used_for_hyperparameters": False,
            "holdout_used_for_weights": False,
            "holdout_used_for_calibration": False,
            "n_selection": public["n_selection"],
            "n_calibration": public["n_calibration"],
            "n_holdout": public["holdout_n"],
            "architecture_chosen_on": "calibration_selection_half",
        },
    )
    names = {
        "registry": "phase19_wave2_feature_registry_v1",
        "selected_role": "origin_vector",
        "engineered_role": "contemporaneous_sequence",
        "engineered_names": list(engineered_names()),
        "mobile_candidate_features": public["mobile_candidate_features"],
    }
    _save_json(root, "feature_manifest.json", names)


def _cached_neural(
    root: Path,
    name: str,
    n_rows: int,
    producer: Callable[[], tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    def _produce() -> np.ndarray:
        median, quantiles = producer()
        q_path = _pred_path(root, f"{name}_quantiles")
        np.save(q_path, np.asarray(quantiles, dtype=np.float32))
        q_path.with_suffix(".sha256").write_text(
            sha256_file(q_path) + "\n", encoding="utf-8"
        )
        return median

    return _cached_array(root, name, (n_rows, 48), _produce)


def _load_quantiles(root: Path, name: str, n_rows: int) -> np.ndarray | None:
    path = _pred_path(root, f"{name}_quantiles")
    loaded = _load_checked(path, (n_rows, 48, 3))
    return loaded


def _cached_array(
    root: Path,
    name: str,
    shape: tuple[int, ...],
    producer: Callable[[], np.ndarray],
) -> np.ndarray:
    dest = _pred_path(root, name)
    loaded = _load_checked(dest, shape)
    if loaded is not None:
        _log(f"reuse {name}")
        return loaded
    _log(f"score {name}")
    values = np.asarray(producer(), dtype=np.float32)
    if tuple(values.shape) != shape:
        raise RuntimeError(f"{name} produced shape {values.shape}")
    np.save(dest, values)
    dest.with_suffix(".sha256").write_text(
        sha256_file(dest) + "\n", encoding="utf-8"
    )
    return values


def _pred_path(root: Path, name: str) -> Path:
    dest = assert_private_output_path(
        root / "data_local" / "cache" / "phase19_wave3" / "predictions"
        / f"{name}.npy"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def _load_checked(
    path: Path, shape: tuple[int, ...] | None
) -> np.ndarray | None:
    if not path.is_file():
        return None
    stamp = path.with_suffix(".sha256")
    digest = ""
    if stamp.is_file():
        digest = stamp.read_text(encoding="utf-8").strip()
    if digest and digest != sha256_file(path):
        raise RuntimeError(f"Checksum failed for {path.name}.")
    values = np.load(path)
    if shape is not None and tuple(values.shape) != tuple(shape):
        return None
    return values


def _save_json(root: Path, relative: str, payload: dict[str, Any]) -> None:
    dest = assert_private_output_path(
        root / "models_local" / "phase19_wave3" / relative
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(_jsonable(payload), indent=2), encoding="utf-8"
    )


def _write_private(root: Path, public: dict[str, Any]) -> None:
    dest = assert_private_output_path(
        root / "data_local" / "reports" / "phase19_wave3" / "summary.json"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(_jsonable(public), indent=2), encoding="utf-8")


def _rss_mb() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", info.rss)
    return round(peak / (1024 * 1024), 1)


def _vram_mb() -> float | None:
    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)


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
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _latency(
    bundles: dict[str, Any],
    primary: str,
    rows: np.ndarray,
    device: torch.device,
) -> float | None:
    probe = np.asarray(rows[:32], dtype=np.int64)
    if probe.size == 0:
        return None
    started = time.perf_counter()
    predict_feature_lstm(
        bundles[primary]["model"],
        bundles[primary]["windows"],
        probe,
        bundles[primary]["sidecar"],
        bundles[primary]["contract"],
        device,
    )
    elapsed = time.perf_counter() - started
    return round(1000.0 * elapsed / int(probe.size), 4)
