"""Actual personalized Aegis research pipeline adapter (Phase 1.12 / 1.13).

Wires StageGraph(mode="research") to real processed Apple Health Parquet
tables, sealed phase19_baseline_epoch weights (without retraining),
component-level strict PredictionCache, optional short-horizon LightGBM,
and matched new-window evaluation.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import pyarrow as pa
import sklearn
import torch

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
from ml_research.phase19.epochs import (
    BLEND_SHA256,
    BROAD_GRAPH_SHA256,
    LSTM_FILE_SHA256,
    RECENT_GRAPH_SHA256,
    EpochContractError,
    _calibration_json,
)
from ml_research.phase19.graph import (
    load_parent_graph,
    predict_blend,
    predict_components,
)
from ml_research.phase110.prediction_cache import (
    PredictionCache,
    PredictionIdentity,
    make_identity,
)
from ml_research.phase110.stages import StageGraph
from ml_research.phase112.incremental_ingest import sha256_file

_PREPROCESS = "phase18_masked_feature_matrix_v1"
_HORIZON = 48
_REQUIRED_EPOCH_FILES = (
    "portfolio_identity.json",
    "feature_schema.json",
    "calibration.json",
    "eligibility.json",
    "ensemble/parent_blend_weights.npy",
    "lstm/model.pt",
    "lstm/model.sidecar.json",
    "lightgbm/broad_full_s6/graph.json",
    "lightgbm/recent_60d_s1/graph.json",
)


def _dependency_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "polars": pl.__version__,
        "pyarrow": pa.__version__,
        "lightgbm": lgb.__version__,
        "scikit-learn": sklearn.__version__,
        "torch": torch.__version__,
    }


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
    """Fail-closed verification of sealed epoch manifest, contracts, tree."""
    root = Path(epoch_dir).resolve()
    manifest_path = root / "freeze_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Frozen epoch manifest missing: {manifest_path}"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EpochContractError(
            "Frozen epoch manifest is malformed."
        ) from exc

    if manifest.get("epoch_id") != "phase19_baseline_epoch":
        raise EpochContractError("Unexpected frozen epoch_id.")
    if manifest.get("retained_portfolio") is not True:
        raise EpochContractError(
            "Epoch is not marked retained_portfolio=True."
        )
    if manifest.get("prohibited_for_treatment") is not True:
        raise EpochContractError(
            "Epoch missing prohibited_for_treatment=True."
        )

    recorded = manifest.get("files")
    if not isinstance(recorded, dict) or not recorded:
        raise EpochContractError(
            "Sealed epoch manifest is missing non-empty files inventory."
        )
    for req in _REQUIRED_EPOCH_FILES:
        if req not in recorded or not (root / req).is_file():
            raise EpochContractError(
                f"Sealed epoch missing required file: {req}"
            )

    actual = hash_tree(root)
    actual.pop("freeze_manifest.json", None)
    expected = dict(recorded)
    expected.pop("freeze_manifest.json", None)
    if actual != expected:
        raise EpochContractError(
            "Sealed epoch artifact tree failed integrity verification."
        )

    sidecar = json.loads(
        (root / "lstm" / "model.sidecar.json").read_text(encoding="utf-8")
    )
    if int((sidecar.get("spec") or {}).get("context_length", 0)) != 288:
        raise EpochContractError("LSTM context_length contract must be 288.")

    if manifest.get("weight_class") == "actual_personalized":
        checks = (
            ("lightgbm/broad_full_s6/graph.json", BROAD_GRAPH_SHA256),
            ("lightgbm/recent_60d_s1/graph.json", RECENT_GRAPH_SHA256),
            ("lstm/model.pt", LSTM_FILE_SHA256),
            ("ensemble/parent_blend_weights.npy", BLEND_SHA256),
        )
        for rel, pinned in checks:
            if actual.get(rel) != pinned:
                raise EpochContractError(
                    f"Sealed epoch pinned hash mismatch for {rel}."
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
        "component_hashes": {
            "broad": sha256_file(
                root / "lightgbm" / "broad_full_s6" / "graph.json"
            ),
            "recent": sha256_file(
                root / "lightgbm" / "recent_60d_s1" / "graph.json"
            ),
            "parent_blend": sha256_file(
                root / "ensemble" / "parent_blend_weights.npy"
            ),
            "lstm": sha256_file(root / "lstm" / "model.pt"),
            "calibration": sha256_file(
                root / "calibration" / "equal_weight_baseline.npz"
            ),
        },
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


def _evaluate_short_horizon_bundles(
    short_dir: Path,
    tables: dict[str, Any],
    origins: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, Any]:
    """Evaluate dedicated 30m and 60m LightGBM bundles only on emitted steps."""
    from ml_research.artifacts import load_frozen_bundle
    from ml_research.config import Phase1Config
    from ml_research.features import build_feature_matrix

    cfg = Phase1Config()
    out: dict[str, Any] = {}
    step_map = (
        ("30m", 5, "C1_NEAR_RT_30m_LightGBM"),
        ("60m", 11, "C1_NEAR_RT_60m_LightGBM"),
    )
    for label, step_idx, stem in step_map:
        art = short_dir / f"{stem}.bundle.json"
        man = short_dir / f"{stem}.manifest_v2.json"
        if not art.is_file() or not man.is_file():
            continue
        bundle = load_frozen_bundle(art, man, cfg)
        manifest = json.loads(man.read_text(encoding="utf-8"))
        x_full, feat_names, _ = build_feature_matrix(tables, origins, cfg)
        name_map = {n: i for i, n in enumerate(feat_names)}
        if not all(c in name_map for c in bundle.feature_names):
            out[label] = {"status": "SCHEMA_MISMATCH"}
            continue
        x = x_full[:, [name_map[c] for c in bundle.feature_names]]
        pt, lo, hi, abstain, _ = bundle.predict(x)
        yt = y_true[:, step_idx].astype(np.float64)
        ok = (~abstain) & np.isfinite(yt) & np.isfinite(pt)
        if not np.any(ok):
            out[label] = {"status": "NO_ELIGIBLE_CELLS", "n": 0}
            continue
        err = pt[ok] - yt[ok]
        cov = float(np.mean((yt[ok] >= lo[ok]) & (yt[ok] <= hi[ok])))
        out[label] = {
            "model_id": manifest.get("model_id"),
            "n": int(np.sum(ok)),
            "mae": round(float(np.mean(np.abs(err))), 4),
            "rmse": round(float(np.sqrt(np.mean(err**2))), 4),
            "bias": round(float(np.mean(err)), 4),
            "interval_coverage": round(cov, 4),
            "abstain_rate": round(float(np.mean(abstain)), 4),
        }
    return out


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
    short_horizon_dir: Path | None = None
    counters: PersonalizedCounters = field(
        default_factory=PersonalizedCounters
    )

    def __post_init__(self) -> None:
        self.root = Path(self.root).resolve()
        self.processed_dir = Path(self.processed_dir).resolve()
        self.epoch_dir = Path(self.epoch_dir).resolve()
        if self.short_horizon_dir is not None:
            self.short_horizon_dir = Path(self.short_horizon_dir).resolve()
        if not (self.processed_dir / "cgm.parquet").is_file():
            raise FileNotFoundError(
                f"Real processed dataset missing: {self.processed_dir}"
            )
        if not (self.epoch_dir / "freeze_manifest.json").is_file():
            raise FileNotFoundError(f"Sealed epoch missing: {self.epoch_dir}")
        self.artifacts_dir = self.root / "artifacts"
        self.cache = PredictionCache(self.root / "prediction_cache")
        self._tables_cache: dict[str, Any] | None = None
        self._side_cache: dict[str, Any] | None = None

    def _tables(self) -> dict[str, Any]:
        if self._tables_cache is None:
            self._tables_cache = load_processed_tables(self.processed_dir)
        return self._tables_cache

    def _side(self) -> dict[str, Any]:
        if self._side_cache is None:
            self._side_cache = load_baseline_portfolio(self.epoch_dir)
        return self._side_cache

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
        tables = self._tables()
        manifest = self._side()["manifest"]
        boundary = int(manifest["last_inspected_boundary"]["last_origin_utc"])
        events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
        all_origins = candidate_origins(
            events, context_length=288, horizon=_HORIZON, stride=1
        )
        window_mode = str(
            (config.get("causal") or {}).get("window", "new_only")
        )
        origins = (
            all_origins[all_origins > boundary]
            if window_mode == "new_only"
            else all_origins
        )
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
        tables = self._tables()
        side = self._side()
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
            self.artifacts_dir / "partitions.npz", eval_idx=eval_idx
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
            side = self._side()
            art = _write_json(
                self.artifacts_dir / "incumbent_frozen_ref.json",
                {
                    "epoch_id": side["manifest"].get("epoch_id"),
                    "freeze_sha256": side["epoch_sha256"],
                    "component_hashes": side["component_hashes"],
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

    def _comp_identity(
        self,
        comp_name: str,
        model_hash: str,
        arch: str,
        contract: tuple[str, ...],
        data_fp: str,
        origins: np.ndarray,
    ) -> PredictionIdentity:
        return make_identity(
            model_identity=f"phase19_baseline_epoch:{comp_name}:{model_hash}",
            architecture=arch,
            ordered_contract=contract,
            data_fingerprint=data_fp,
            preprocessing_id=_PREPROCESS,
            normalization="sealed_epoch_sidecar",
            ordered_origins=origins,
            partition="new_window",
            missing_context_scenario="observed_actual",
            precision="float32",
            dependency_versions=_dependency_versions(),
            horizon=_HORIZON,
            quantiles=(0.05, 0.5, 0.95),
            allow_missing=True,
            median_is_calibrated_point=True,
        )

    def _store_component(
        self,
        identity: PredictionIdentity,
        point: np.ndarray,
        floor: np.ndarray,
    ) -> list[dict[str, str]]:
        pt32 = point.astype(np.float32)
        lo = pt32 - floor[None, :].astype(np.float32)
        hi = pt32 + floor[None, :].astype(np.float32)
        q_arr = np.stack([lo, pt32, hi], axis=-1).astype(np.float32)
        self.cache.store(identity, pt32, q_arr)
        bdir = self.cache.root / identity.cache_key()
        return [
            {"path": str(bdir / fn), "sha256": sha256_file(bdir / fn)}
            for fn in ("median.npy", "quantiles.npy", "manifest.json")
        ]

    def _stage_predictions(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del config
        feat_npz = np.load(self.artifacts_dir / "features_sequences.npz")
        origins = feat_npz["origins"]
        features = feat_npz["features"]
        windows = feat_npz["windows"]
        data_fp = sha256_file(self.artifacts_dir / "features_sequences.npz")
        side = self._side()
        out: dict[str, Any] = {}
        if actions.get("incumbent") == "run":
            ch = side["component_hashes"]
            lgbm_names = tuple(side["names"])
            lstm_names = tuple(side["sidecar"]["names"])
            ids = {
                "broad": self._comp_identity(
                    "lgbm_broad",
                    ch["broad"],
                    "lgbm_parent_v1",
                    lgbm_names,
                    data_fp,
                    origins,
                ),
                "recent": self._comp_identity(
                    "lgbm_recent",
                    ch["recent"],
                    "lgbm_parent_v1",
                    lgbm_names,
                    data_fp,
                    origins,
                ),
                "parent": self._comp_identity(
                    "lgbm_parent",
                    ch["parent_blend"],
                    "lgbm_blend_v1",
                    lgbm_names,
                    data_fp,
                    origins,
                ),
                "lstm": self._comp_identity(
                    "contextual_lstm",
                    ch["lstm"],
                    "lstm_typed_step_v1",
                    lstm_names,
                    data_fp,
                    origins,
                ),
                "ensemble": self._comp_identity(
                    "equal_ensemble",
                    side["epoch_sha256"],
                    "lgbm_lstm_equal_v1",
                    lgbm_names + lstm_names,
                    data_fp,
                    origins,
                ),
            }
            loaded = {k: self.cache.load(ident) for k, ident in ids.items()}
            artifacts: list[dict[str, str]] = []
            if all(v is not None for v in loaded.values()):
                self.counters.cache_hits += len(loaded)
                arrays = {k: loaded[k].median for k in ids}  # type: ignore[union-attr]
                for ident in ids.values():
                    bdir = self.cache.root / ident.cache_key()
                    for fn in ("median.npy", "quantiles.npy", "manifest.json"):
                        artifacts.append(
                            {
                                "path": str(bdir / fn),
                                "sha256": sha256_file(bdir / fn),
                            }
                        )
            else:
                self.counters.cache_misses += 1
                self.counters.lgbm_inferences += 1
                self.counters.lstm_inferences += 1
                broad_p = predict_components(side["broad"], features)[
                    "ensemble"
                ]
                recent_p = predict_components(side["recent"], features)[
                    "ensemble"
                ]
                parent = predict_blend(broad_p, recent_p, side["weights"])
                neural = predict_lstm(
                    side["checkpoint"],
                    windows,
                    side["sidecar"]["names"],
                    side["sidecar"],
                )
                blended = blend_equal(parent, neural)
                arrays = {
                    "broad": broad_p,
                    "recent": recent_p,
                    "parent": parent,
                    "lstm": neural,
                    "ensemble": blended,
                }
                for k, ident in ids.items():
                    artifacts.extend(
                        self._store_component(ident, arrays[k], side["floor"])
                    )
            ref_art = _write_json(
                self.artifacts_dir / "predictions_incumbent.json",
                {
                    "cache_keys": {
                        k: ident.cache_key() for k, ident in ids.items()
                    },
                    "origin_count": int(origins.size),
                    "ordered_origins_sha256": ids[
                        "ensemble"
                    ].ordered_origins_sha256,
                },
            )
            artifacts.append(ref_art)
            out["incumbent"] = {
                "schema": "aegis.real_pred_ref.v2",
                "origin_count": int(origins.size),
                "ordered_origins_sha256": ids[
                    "ensemble"
                ].ordered_origins_sha256,
                "content_sha256": ref_art["sha256"],
                "artifacts": artifacts,
            }
        if actions.get("challenger") == "run":
            art = _write_json(
                self.artifacts_dir / "predictions_challenger.json",
                {"status": "not_promoted"},
            )
            out["challenger"] = {
                "schema": "aegis.real_pred_ref.v2",
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        return out

    def _load_cached_components(self) -> dict[str, np.ndarray]:
        ref = json.loads(
            (self.artifacts_dir / "predictions_incumbent.json").read_text(
                encoding="utf-8"
            )
        )
        out: dict[str, np.ndarray] = {}
        for k, key in ref["cache_keys"].items():
            bdir = self.cache.root / key
            out[k] = np.load(bdir / "median.npy", allow_pickle=False)
        return out

    def _stage_ensemble(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del actions, config
        comp = self._load_cached_components()
        art = _write_npz(
            self.artifacts_dir / "ensemble.npz", ensemble=comp["ensemble"]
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
        side = self._side()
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
            comp = self._load_cached_components()
            cal = np.load(self.artifacts_dir / "calibrated.npz")
            tables = self._tables()
            pers = persistence_baseline(tables, origins, _HORIZON)
            metrics: dict[str, Any] = {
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
            if (
                self.short_horizon_dir is not None
                and self.short_horizon_dir.is_dir()
            ):
                metrics["short_horizon_lightgbm"] = (
                    _evaluate_short_horizon_bundles(
                        self.short_horizon_dir, tables, origins, y_true
                    )
                )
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
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip()
        except Exception:
            commit = "unknown"
        snap_ref = json.loads(
            (self.artifacts_dir / "source_snapshot.json").read_text(
                encoding="utf-8"
            )
        )
        payload = {
            **gate,
            "git_commit": commit,
            "source_table_hashes": snap_ref["table_hashes"],
            "epoch_sha256": self._side()["epoch_sha256"],
        }
        art = _write_json(self.artifacts_dir / "acceptance.json", payload)
        if gate.get("overall_status") != "PASS":
            raise RuntimeError(
                f"Gate 1A failed with status={gate.get('overall_status')}."
            )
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
    short_horizon_dir: Path | None = None,
    allow_acceptance: bool = False,
) -> tuple[StageGraph, PersonalizedAegisHooks]:
    """Create a content-addressed personalized research StageGraph."""
    proc_p = Path(processed_dir).resolve()
    epoch_p = Path(epoch_dir).resolve()
    hooks = PersonalizedAegisHooks(
        Path(root),
        processed_dir=proc_p,
        epoch_dir=epoch_p,
        short_horizon_dir=short_horizon_dir,
    )
    table_hashes = {
        p.name: sha256_file(p) for p in sorted(proc_p.glob("*.parquet"))
    }
    epoch_sha = sha256_file(epoch_p / "freeze_manifest.json")
    bound_cfg = dict(config)
    bound_cfg["snapshot"] = {
        **dict(config.get("snapshot") or {}),
        "table_hashes": table_hashes,
    }
    bound_cfg["incumbent"] = {
        **dict(config.get("incumbent") or {}),
        "epoch_sha256": epoch_sha,
    }
    bound_cfg["predictions"] = {
        **dict(config.get("predictions") or {}),
        "dependency_versions": _dependency_versions(),
        "preprocessing_id": _PREPROCESS,
    }
    graph = StageGraph(
        Path(root),
        bound_cfg,
        hooks=hooks,
        allow_acceptance=allow_acceptance,
        mode="research",
    )
    return graph, hooks
