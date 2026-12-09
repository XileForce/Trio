"""Actual personalized Aegis research pipeline adapter (Wave 2 & Wave 3).

Wires StageGraph(mode="research") to real processed Apple Health Parquet
tables, sealed phase19_baseline_epoch weights (without retraining),
PredictionCache, ScoreWorkspace, and matched new-window evaluation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.ingest import load_processed_tables
from ml_research.phase16.screen_data import candidate_origins
from ml_research.phase17.freeze import hash_tree
from ml_research.phase18.calibration48 import (
    apply_residual_offsets,
    apply_symmetric_interval,
)
from ml_research.phase18.labels import trajectory_targets
from ml_research.phase18.paired import time_block_ci
from ml_research.phase18.restoration import (
    _windows_for,
    blend_equal,
    predict_lstm,
    preprocess_lightgbm,
)
from ml_research.phase19.epochs import EpochContractError, _calibration_json
from ml_research.phase19.graph import (
    load_parent_graph,
    predict_blend,
    predict_components,
)
from ml_research.phase110.prediction_cache import (
    PredictionCache,
    make_identity,
)
from ml_research.phase110.stages import StageGraph
from ml_research.phase112.incremental_ingest import sha256_file

_PREPROCESS = "phase18_masked_feature_matrix_v1"
_HORIZON = 48


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, payload: Any) -> dict[str, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    tmp.replace(path)
    return {"path": str(path), "sha256": sha256_file(path)}


def _write_npz(path: Path, **arrays: np.ndarray) -> dict[str, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as handle:
        np.savez(handle, **arrays)
    tmp.replace(path)
    return {"path": str(path), "sha256": sha256_file(path)}


def verify_sealed_epoch(epoch_dir: Path) -> dict[str, Any]:
    """Verify sealed epoch manifest and full artifact tree checksums."""
    root = Path(epoch_dir).resolve()
    manifest_path = root / "freeze_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Frozen epoch manifest missing: {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recorded = manifest.get("files")
    if isinstance(recorded, dict):
        actual = hash_tree(root)
        actual.pop("freeze_manifest.json", None)
        expected = dict(recorded)
        expected.pop("freeze_manifest.json", None)
        if actual != expected:
            raise EpochContractError(
                "Sealed epoch artifact tree failed integrity verification."
            )
    return manifest


def load_baseline_portfolio(epoch_dir: Path) -> dict[str, Any]:
    """Load sealed phase19_baseline_epoch components without retraining."""
    root = Path(epoch_dir).resolve()
    manifest = verify_sealed_epoch(root)
    broad = load_parent_graph(root / "lightgbm" / "broad_full_s6")
    recent = load_parent_graph(root / "lightgbm" / "recent_60d_s1")
    names = list(broad["feature_names"])
    if list(recent["feature_names"]) != names:
        raise EpochContractError("Parent graphs disagree on feature_names.")
    sidecar = json.loads(
        (root / "lstm" / "model.sidecar.json").read_text(encoding="utf-8")
    )
    cal = _calibration_json(root / "calibration" / "equal_weight_baseline.npz")
    weights = np.load(root / "ensemble" / "parent_blend_weights.npy")
    return {
        "root": root,
        "manifest": manifest,
        "broad": broad,
        "recent": recent,
        "names": names,
        "weights": weights,
        "checkpoint": root / "lstm" / "model.pt",
        "sidecar": sidecar,
        "offsets": np.asarray(cal["offsets"], dtype=np.float64),
        "floor": np.asarray(cal["floor"], dtype=np.float64),
        "epoch_sha256": sha256_file(root / "freeze_manifest.json"),
    }


def align_targets_from_cgm(
    tables: dict[str, Any], origins: np.ndarray, horizon: int = _HORIZON
) -> np.ndarray:
    """Map canonical CGM observations to (N, horizon) targets with tolerance."""
    events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    vals = np.asarray(tables["cgm"]["glucose_mgdl"], dtype=np.float64)
    return trajectory_targets(events, vals, origins, horizon=horizon).astype(
        np.float32
    )


def persistence_baseline(
    tables: dict[str, Any], origins: np.ndarray, horizon: int = _HORIZON
) -> np.ndarray:
    """Last observed canonical CGM at or within 10 min before origin."""
    events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    vals = np.asarray(tables["cgm"]["glucose_mgdl"], dtype=np.float64)
    idx = np.searchsorted(events, origins, side="right") - 1
    out = np.full((origins.size, horizon), np.nan, dtype=np.float32)
    for i, pos in enumerate(idx):
        if pos >= 0 and (int(origins[i]) - int(events[pos])) <= 600:
            out[i, :] = np.float32(vals[pos])
    return out


def score_forecast_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    origins: np.ndarray,
    *,
    low: np.ndarray | None = None,
    high: np.ndarray | None = None,
    n_boot: int = 200,
) -> dict[str, Any]:
    """Compute matched-cell metrics, per-horizon MAEs, coverage, block CI."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    valid = np.isfinite(yt) & np.isfinite(yp)
    n_cells = int(np.sum(valid))
    if n_cells == 0:
        return {"n_cells": 0, "mae": None, "rmse": None, "bias": None}
    err = yp[valid] - yt[valid]
    abs_err = np.abs(err)

    horizons: dict[str, Any] = {}
    for label, step in (("30m", 5), ("60m", 11), ("120m", 23), ("240m", 47)):
        if step < yt.shape[1]:
            m_h = np.isfinite(yt[:, step]) & np.isfinite(yp[:, step])
            if np.any(m_h):
                e_h = yp[m_h, step] - yt[m_h, step]
                horizons[label] = {
                    "n": int(np.sum(m_h)),
                    "mae": round(float(np.mean(np.abs(e_h))), 4),
                    "rmse": round(float(np.sqrt(np.mean(e_h**2))), 4),
                    "bias": round(float(np.mean(e_h)), 4),
                }
            else:
                horizons[label] = {"n": 0, "mae": None}

    cov = None
    width = None
    if low is not None and high is not None:
        lo = np.asarray(low, dtype=np.float64)
        hi = np.asarray(high, dtype=np.float64)
        iv_ok = valid & np.isfinite(lo) & np.isfinite(hi)
        if np.any(iv_ok):
            inside = (yt[iv_ok] >= lo[iv_ok]) & (yt[iv_ok] <= hi[iv_ok])
            cov = round(float(np.mean(inside)), 4)
            width = round(float(np.mean(hi[iv_ok] - lo[iv_ok])), 4)

    row_mae = np.full(yt.shape[0], np.nan, dtype=np.float64)
    for i in range(yt.shape[0]):
        if np.any(valid[i]):
            row_mae[i] = float(
                np.mean(np.abs(yp[i, valid[i]] - yt[i, valid[i]]))
            )
    ok_rows = np.isfinite(row_mae)
    ci_info = time_block_ci(
        row_mae[ok_rows], origins[ok_rows], 6 * 3600, n_boot=n_boot, seed=42
    )
    span_days = (
        round(float((origins[-1] - origins[0]) / 86400.0), 3)
        if origins.size >= 2
        else 0.0
    )
    return {
        "n_origins_with_truth": int(np.sum(ok_rows)),
        "n_cells": n_cells,
        "span_days": span_days,
        "mae": round(float(np.mean(abs_err)), 4),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 4),
        "bias": round(float(np.mean(err)), 4),
        "p95_abs": round(float(np.percentile(abs_err, 95)), 4),
        "p99_abs": round(float(np.percentile(abs_err, 99)), 4),
        "mae_block_ci95": ci_info,
        "interval_coverage": cov,
        "interval_width": width,
        "nonfinite_preds": int(np.sum(~np.isfinite(yp))),
        "horizons": horizons,
        "short_duration_insufficient_for_tight_ci": span_days < 14.0,
    }


@dataclass
class PersonalizedCounters:
    incumbent_trains: int = 0
    lgbm_inferences: int = 0
    lstm_inferences: int = 0
    cache_hits: int = 0
    cache_misses: int = 0


@dataclass
class PersonalizedAegisHooks:
    """Real personalized Aegis adapter for StageGraph(mode='research')."""

    root: Path
    processed_dir: Path
    epoch_dir: Path
    counters: PersonalizedCounters = field(
        default_factory=PersonalizedCounters
    )

    def __post_init__(self) -> None:
        self.root = Path(self.root).resolve()
        self.processed_dir = Path(self.processed_dir).resolve()
        self.epoch_dir = Path(self.epoch_dir).resolve()
        if not (self.processed_dir / "cgm.parquet").is_file():
            raise FileNotFoundError(
                f"Real processed dataset missing: {self.processed_dir}"
            )
        if not (self.epoch_dir / "freeze_manifest.json").is_file():
            raise FileNotFoundError(f"Sealed epoch missing: {self.epoch_dir}")
        self.artifacts_dir = self.root / "artifacts"
        self.cache = PredictionCache(self.root / "prediction_cache")

    def __call__(
        self, stage: str, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        return getattr(self, f"_stage_{stage}")(actions, config)

    def _stage_source_snapshot(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del actions, config
        hashes = {
            p.name: sha256_file(p)
            for p in sorted(self.processed_dir.glob("*.parquet"))
        }
        art = _write_json(
            self.artifacts_dir / "source_snapshot.json",
            {"processed_dir": str(self.processed_dir), "table_hashes": hashes},
        )
        return {
            "body": {
                "schema": "aegis.real_snapshot.v1",
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        }

    def _stage_causal_prep(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del actions
        tables = load_processed_tables(self.processed_dir)
        manifest = verify_sealed_epoch(self.epoch_dir)
        boundary = int(manifest["last_inspected_boundary"]["last_origin_utc"])
        events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
        all_origins = candidate_origins(
            events, context_length=288, horizon=_HORIZON, stride=1
        )
        window_mode = str(
            (config.get("causal") or {}).get("window", "new_only")
        )
        if window_mode == "new_only":
            origins = all_origins[all_origins > boundary]
        else:
            origins = all_origins
        targets = align_targets_from_cgm(tables, origins, _HORIZON)
        art = _write_npz(
            self.artifacts_dir / "causal_prep.npz",
            origins=origins,
            targets=targets,
        )
        return {
            "body": {
                "schema": "aegis.real_causal_prep.v1",
                "origin_count": int(origins.size),
                "ordered_origins_sha256": _sha256_bytes(origins.tobytes()),
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        }

    def _stage_features_sequences(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del actions, config
        prep = np.load(self.artifacts_dir / "causal_prep.npz")
        origins = prep["origins"]
        tables = load_processed_tables(self.processed_dir)
        side = load_baseline_portfolio(self.epoch_dir)
        features = preprocess_lightgbm(
            tables, origins, side["names"], _PREPROCESS
        )
        sidecar = side["sidecar"]
        identity = {
            "preprocessing": {"lstm": "phase17_sequence_v1"},
            "lstm": {"context_length": int(sidecar["spec"]["context_length"])},
        }
        windows = _windows_for(
            tables, origins, identity, list(sidecar["names"])
        )
        art = _write_npz(
            self.artifacts_dir / "features_sequences.npz",
            origins=origins,
            features=features.astype(np.float32),
            windows=windows.astype(np.float32),
        )
        return {
            "body": {
                "schema": "aegis.real_features_seq.v1",
                "origin_count": int(origins.size),
                "ordered_origins_sha256": _sha256_bytes(origins.tobytes()),
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        }

    def _stage_partitions(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del actions, config
        prep = np.load(self.artifacts_dir / "causal_prep.npz")
        origins = prep["origins"]
        eval_idx = np.arange(origins.size, dtype=np.int64)
        art = _write_npz(
            self.artifacts_dir / "partitions.npz",
            eval_idx=eval_idx,
        )
        return {
            "body": {
                "schema": "aegis.real_partitions.v1",
                "origin_count": int(eval_idx.size),
                "ordered_origins_sha256": _sha256_bytes(origins.tobytes()),
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        }

    def _stage_training(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del config
        out: dict[str, Any] = {}
        if actions.get("incumbent") == "run":
            # Frozen incumbent loading only: zero training calls
            manifest = verify_sealed_epoch(self.epoch_dir)
            art = _write_json(
                self.artifacts_dir / "incumbent_frozen_ref.json",
                {
                    "epoch_id": manifest.get("epoch_id"),
                    "freeze_sha256": sha256_file(
                        self.epoch_dir / "freeze_manifest.json"
                    ),
                    "retrained": False,
                },
            )
            out["incumbent"] = {
                "schema": "aegis.frozen_epoch_ref.v1",
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        if actions.get("challenger") == "run":
            art = _write_json(
                self.artifacts_dir / "challenger_ref.json",
                {"status": "not_promoted", "retrained": False},
            )
            out["challenger"] = {
                "schema": "aegis.challenger_ref.v1",
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        return out

    def _stage_predictions(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del config
        feat_npz = np.load(self.artifacts_dir / "features_sequences.npz")
        origins = feat_npz["origins"]
        features = feat_npz["features"]
        windows = feat_npz["windows"]
        data_fp = sha256_file(self.artifacts_dir / "features_sequences.npz")
        side = load_baseline_portfolio(self.epoch_dir)
        out: dict[str, Any] = {}
        if actions.get("incumbent") == "run":
            identity = make_identity(
                model_identity=f"phase19_baseline_epoch:{side['epoch_sha256']}",
                architecture="lgbm_lstm_equal_v1",
                ordered_contract=tuple(side["names"]),
                data_fingerprint=data_fp,
                preprocessing_id=_PREPROCESS,
                normalization="sealed_epoch_sidecar",
                ordered_origins=origins,
                partition="new_window",
                missing_context_scenario="observed_actual",
                precision="float32",
                dependency_versions={"numpy": np.__version__},
                horizon=_HORIZON,
                quantiles=(0.05, 0.5, 0.95),
                allow_missing=True,
                median_is_calibrated_point=True,
            )
            loaded = self.cache.load(identity)
            if loaded is not None:
                self.counters.cache_hits += 1
            else:
                self.counters.cache_misses += 1
                self.counters.lgbm_inferences += 1
                self.counters.lstm_inferences += 1
                broad_p = predict_components(side["broad"], features)
                recent_p = predict_components(side["recent"], features)
                parent = predict_blend(
                    broad_p["ensemble"], recent_p["ensemble"], side["weights"]
                )
                neural = predict_lstm(
                    side["checkpoint"],
                    windows,
                    side["sidecar"]["names"],
                    side["sidecar"],
                )
                blended = blend_equal(parent, neural)
                lo = blended - side["floor"][None, :]
                hi = blended + side["floor"][None, :]
                q_arr = np.stack([lo, blended, hi], axis=-1).astype(np.float32)
                self.cache.store(identity, blended.astype(np.float32), q_arr)
                _write_npz(
                    self.artifacts_dir / "incumbent_components.npz",
                    broad=broad_p["ensemble"].astype(np.float32),
                    recent=recent_p["ensemble"].astype(np.float32),
                    parent=parent.astype(np.float32),
                    lstm=neural.astype(np.float32),
                    ensemble=blended.astype(np.float32),
                )
            art = _write_json(
                self.artifacts_dir / "predictions_incumbent.json",
                {
                    "cache_key": identity.cache_key(),
                    "origin_count": int(origins.size),
                    "ordered_origins_sha256": identity.ordered_origins_sha256,
                },
            )
            out["incumbent"] = {
                "schema": "aegis.real_pred_ref.v1",
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        if actions.get("challenger") == "run":
            art = _write_json(
                self.artifacts_dir / "predictions_challenger.json",
                {"status": "not_promoted"},
            )
            out["challenger"] = {
                "schema": "aegis.real_pred_ref.v1",
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        return out

    def _stage_ensemble(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del actions, config
        comp = np.load(self.artifacts_dir / "incumbent_components.npz")
        art = _write_npz(
            self.artifacts_dir / "ensemble.npz",
            ensemble=comp["ensemble"],
        )
        return {
            "body": {
                "schema": "aegis.real_ensemble.v1",
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        }

    def _stage_calibration(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del actions, config
        ens = np.load(self.artifacts_dir / "ensemble.npz")["ensemble"]
        side = load_baseline_portfolio(self.epoch_dir)
        corrected = apply_residual_offsets(ens, side["offsets"])
        lo, hi = apply_symmetric_interval(corrected, side["floor"])
        art = _write_npz(
            self.artifacts_dir / "calibrated.npz",
            point=corrected.astype(np.float32),
            low=lo.astype(np.float32),
            high=hi.astype(np.float32),
        )
        return {
            "body": {
                "schema": "aegis.real_calibration.v1",
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        }

    def _stage_evaluation(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del config
        out: dict[str, Any] = {}
        if actions.get("metrics") == "run":
            prep = np.load(self.artifacts_dir / "causal_prep.npz")
            origins = prep["origins"]
            y_true = prep["targets"]
            comp = np.load(self.artifacts_dir / "incumbent_components.npz")
            cal = np.load(self.artifacts_dir / "calibrated.npz")
            tables = load_processed_tables(self.processed_dir)
            pers = persistence_baseline(tables, origins, _HORIZON)
            metrics = {
                "n_origins": int(origins.size),
                "persistence": score_forecast_matrix(y_true, pers, origins),
                "lgbm_broad": score_forecast_matrix(
                    y_true, comp["broad"], origins
                ),
                "lgbm_recent": score_forecast_matrix(
                    y_true, comp["recent"], origins
                ),
                "lgbm_parent": score_forecast_matrix(
                    y_true, comp["parent"], origins
                ),
                "contextual_lstm": score_forecast_matrix(
                    y_true, comp["lstm"], origins
                ),
                "equal_ensemble": score_forecast_matrix(
                    y_true, comp["ensemble"], origins
                ),
                "calibrated_ensemble": score_forecast_matrix(
                    y_true,
                    cal["point"],
                    origins,
                    low=cal["low"],
                    high=cal["high"],
                ),
            }
            art = _write_json(self.artifacts_dir / "metrics.json", metrics)
            out["metrics"] = {
                "schema": "aegis.real_metrics.v1",
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        if actions.get("report") == "run":
            metrics = json.loads(
                (self.artifacts_dir / "metrics.json").read_text(
                    encoding="utf-8"
                )
            )
            lines = [
                "# Aegis Personalized Frozen Evaluation",
                "",
                f"- Origins: {metrics['n_origins']}",
                f"- Persistence MAE: {metrics['persistence']['mae']}",
                f"- LightGBM Parent MAE: {metrics['lgbm_parent']['mae']}",
                f"- Contextual LSTM MAE: {metrics['contextual_lstm']['mae']}",
                (
                    "- Calibrated Ensemble MAE: "
                    f"{metrics['calibrated_ensemble']['mae']}"
                ),
            ]
            rep_path = self.artifacts_dir / "report.md"
            rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            art = {"path": str(rep_path), "sha256": sha256_file(rep_path)}
            out["report"] = {
                "schema": "aegis.real_report.v1",
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        return out

    def _stage_acceptance(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del actions, config
        from ml_research.phase16.gate1a import execute_gate1a

        gate = execute_gate1a()
        art = _write_json(self.artifacts_dir / "acceptance.json", gate)
        return {
            "body": {
                "schema": "aegis.real_acceptance.v1",
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        }


def build_personalized_graph(
    root: Path,
    config: dict[str, Any],
    *,
    processed_dir: Path,
    epoch_dir: Path,
    allow_acceptance: bool = False,
) -> tuple[StageGraph, PersonalizedAegisHooks]:
    """Create a real personalized research StageGraph."""
    hooks = PersonalizedAegisHooks(
        Path(root), processed_dir=processed_dir, epoch_dir=epoch_dir
    )
    graph = StageGraph(
        Path(root),
        config,
        hooks=hooks,
        allow_acceptance=allow_acceptance,
        mode="research",
    )
    return graph, hooks
