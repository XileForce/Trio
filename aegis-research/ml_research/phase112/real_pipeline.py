"""Actual personalized Aegis research pipeline adapter (Phase 1.12–1.14).

Wires StageGraph(mode="research") to real processed Apple Health Parquet
tables, sealed phase19_baseline_epoch weights (without retraining),
dependency-specific component PredictionCache recovery, dedicated
short-horizon LightGBM caching, and incremental origin reuse.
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
    CALIBRATION_SHA256,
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
    CorruptPredictionCache,
    IncompletePredictionCache,
    PredictionCache,
    PredictionIdentity,
    make_identity,
)
from ml_research.phase110.stages import StageGraph
from ml_research.phase112.incremental_ingest import (
    incremental_reuse_arrays,
    sha256_file,
)

_PREPROCESS = "phase18_masked_feature_matrix_v1"
_HORIZON = 48
TRUSTED_EPOCH_MANIFEST_SHA256 = (
    "938bf13e802ed0c4b0cdea12f30369b4e004240c936ea033b0af81ff1d75fbd1"
)
_REQUIRED_EPOCH_FILES = (
    "portfolio_identity.json",
    "feature_schema.json",
    "calibration.json",
    "eligibility.json",
    "calibration/equal_weight_baseline.npz",
    "ensemble/parent_blend_weights.npy",
    "lstm/model.pt",
    "lstm/model.sidecar.json",
    "lightgbm/broad_full_s6/graph.json",
    "lightgbm/recent_60d_s1/graph.json",
)
_SHORT_STEMS = (
    ("short_30m", "30m", 5, "C1_NEAR_RT_30m_LightGBM"),
    ("short_60m", "60m", 11, "C1_NEAR_RT_60m_LightGBM"),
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


def verify_sealed_epoch(
    epoch_dir: Path,
    *,
    allow_synthetic: bool = False,
    trusted_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail-closed verification of sealed epoch manifest, contracts, tree."""
    root = Path(epoch_dir).resolve()
    manifest_path = root / "freeze_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Frozen epoch manifest missing: {manifest_path}"
        )
    manifest_bytes = manifest_path.read_bytes()
    actual_manifest_sha = _sha256_bytes(manifest_bytes)
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EpochContractError("Frozen epoch manifest is malformed.") from exc

    if manifest.get("epoch_id") != "phase19_baseline_epoch":
        raise EpochContractError("Unexpected frozen epoch_id.")
    if manifest.get("retained_portfolio") is not True:
        raise EpochContractError("Epoch is not marked retained_portfolio=True.")
    if manifest.get("prohibited_for_treatment") is not True:
        raise EpochContractError("Epoch missing prohibited_for_treatment=True.")

    w_class = manifest.get("weight_class")
    if not allow_synthetic and w_class != "actual_personalized":
        raise EpochContractError(
            "Non-personalized weight_class requires explicit allow_synthetic."
        )
    if not allow_synthetic:
        expected_manifest_sha = (
            trusted_manifest_sha256 or TRUSTED_EPOCH_MANIFEST_SHA256
        )
        if actual_manifest_sha != expected_manifest_sha:
            raise EpochContractError(
                "Sealed epoch manifest digest does not match "
                "independently trusted receipt."
            )
    elif (
        trusted_manifest_sha256 is not None
        and actual_manifest_sha != trusted_manifest_sha256
    ):
        raise EpochContractError(
            "Sealed epoch manifest digest does not match "
            "provided trusted receipt."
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

    if w_class == "actual_personalized":
        checks = (
            ("lightgbm/broad_full_s6/graph.json", BROAD_GRAPH_SHA256),
            ("lightgbm/recent_60d_s1/graph.json", RECENT_GRAPH_SHA256),
            ("lstm/model.pt", LSTM_FILE_SHA256),
            ("ensemble/parent_blend_weights.npy", BLEND_SHA256),
            ("calibration/equal_weight_baseline.npz", CALIBRATION_SHA256),
        )
        for rel, pinned in checks:
            if actual.get(rel) != pinned:
                raise EpochContractError(
                    f"Sealed epoch pinned hash mismatch for {rel}."
                )
    return manifest


def load_baseline_portfolio(
    epoch_dir: Path, *, allow_synthetic: bool = False
) -> dict[str, Any]:
    """Load sealed phase19_baseline_epoch components without retraining."""
    root = Path(epoch_dir).resolve()
    manifest = verify_sealed_epoch(root, allow_synthetic=allow_synthetic)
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


def _short_horizon_hashes(short_dir: Path | None) -> dict[str, str]:
    if short_dir is None or not Path(short_dir).is_dir():
        return {}
    sdir = Path(short_dir).resolve()
    hashes: dict[str, str] = {}
    for _, _, _, stem in _SHORT_STEMS:
        for ext in (".bundle.json", ".manifest_v2.json"):
            p = sdir / f"{stem}{ext}"
            if p.is_file():
                hashes[f"{stem}{ext}"] = sha256_file(p)
    return hashes


@dataclass
class PersonalizedCounters:
    incumbent_trains: int = 0
    lgbm_broad_inferences: int = 0
    lgbm_recent_inferences: int = 0
    lgbm_parent_blends: int = 0
    lstm_inferences: int = 0
    ensemble_blends: int = 0
    short_horizon_inferences: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    quarantined_bundles: int = 0
    reused_origins: int = 0
    recomputed_origins: int = 0


@dataclass
class PersonalizedAegisHooks:
    """Real personalized Aegis adapter for StageGraph(mode='research')."""

    root: Path
    processed_dir: Path
    epoch_dir: Path
    short_horizon_dir: Path | None = None
    previous_eval_dir: Path | None = None
    invalidation: dict[str, Any] | None = None
    allow_synthetic_epoch: bool = False
    counters: PersonalizedCounters = field(default_factory=PersonalizedCounters)
    _verified_epoch_manifest: dict[str, Any] | None = field(
        default=None, init=False, repr=False
    )

    def _ensure_epoch_verified(self) -> dict[str, Any]:
        if self._verified_epoch_manifest is None:
            self._verified_epoch_manifest = verify_sealed_epoch(
                self.epoch_dir, allow_synthetic=self.allow_synthetic_epoch
            )
        return self._verified_epoch_manifest

    def __post_init__(self) -> None:
        self.root = Path(self.root).resolve()
        self.processed_dir = Path(self.processed_dir).resolve()
        self.epoch_dir = Path(self.epoch_dir).resolve()
        if self.short_horizon_dir is not None:
            self.short_horizon_dir = Path(self.short_horizon_dir).resolve()
        if self.previous_eval_dir is not None:
            self.previous_eval_dir = Path(self.previous_eval_dir).resolve()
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
            self._side_cache = load_baseline_portfolio(
                self.epoch_dir, allow_synthetic=self.allow_synthetic_epoch
            )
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
                    "short_horizon_hashes": _short_horizon_hashes(
                        self.short_horizon_dir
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

    def _comp_identity(
        self,
        comp_name: str,
        model_hash: str,
        arch: str,
        contract: tuple[str, ...],
        data_fp: str,
        origins: np.ndarray,
        *,
        horizon: int = _HORIZON,
        uncertainty_kind: str = "point_only",
        allow_missing: bool = False,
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
            horizon=horizon,
            quantiles=(0.05, 0.5, 0.95),
            allow_missing=allow_missing,
            median_is_calibrated_point=True,
            uncertainty_kind=uncertainty_kind,
        )

    def _try_load(self, ident: PredictionIdentity) -> np.ndarray | None:
        try:
            loaded = self.cache.load(ident)
        except (CorruptPredictionCache, IncompletePredictionCache):
            self.cache.quarantine(ident.cache_key())
            self.counters.quarantined_bundles += 1
            return None
        if loaded is None:
            self.counters.cache_misses += 1
            return None
        self.counters.cache_hits += 1
        return loaded.median

    def _try_load_bundle(self, ident: PredictionIdentity):
        try:
            loaded = self.cache.load(ident)
        except (CorruptPredictionCache, IncompletePredictionCache):
            self.cache.quarantine(ident.cache_key())
            self.counters.quarantined_bundles += 1
            return None
        if loaded is None:
            self.counters.cache_misses += 1
            return None
        self.counters.cache_hits += 1
        return loaded

    def _store_point_only(
        self,
        ident: PredictionIdentity,
        point: np.ndarray,
        *,
        replace_derived: bool = False,
    ) -> list[dict[str, str]]:
        pt32 = point.astype(np.float32)
        q_nan = np.full(pt32.shape + (3,), np.nan, dtype=np.float32)
        if replace_derived and (self.cache.root / ident.cache_key()).exists():
            self.cache.quarantine(ident.cache_key())
            self.counters.quarantined_bundles += 1
        self.cache.store(ident, pt32, q_nan)
        bdir = self.cache.root / ident.cache_key()
        return [
            {"path": str(bdir / fn), "sha256": sha256_file(bdir / fn)}
            for fn in ("median.npy", "quantiles.npy", "manifest.json")
        ]

    def _bundle_artifacts(
        self, ident: PredictionIdentity
    ) -> list[dict[str, str]]:
        bdir = self.cache.root / ident.cache_key()
        return [
            {"path": str(bdir / fn), "sha256": sha256_file(bdir / fn)}
            for fn in ("median.npy", "quantiles.npy", "manifest.json")
        ]

    def _predict_with_incremental_reuse(
        self,
        comp_key: str,
        ident: PredictionIdentity,
        input_array_key: str,
        row_inputs: np.ndarray,
        origins: np.ndarray,
        compute_subset_fn: Any,
    ) -> np.ndarray:
        """Reuse prior predictions after identity & input checks."""
        if (
            self.previous_eval_dir is None
            or self.invalidation is None
            or not (
                self.previous_eval_dir
                / "artifacts"
                / "predictions_incumbent.json"
            ).is_file()
            or not (
                self.previous_eval_dir / "artifacts" / "features_sequences.npz"
            ).is_file()
        ):
            return compute_subset_fn(origins)

        try:
            prev_ref = json.loads(
                (
                    self.previous_eval_dir
                    / "artifacts"
                    / "predictions_incumbent.json"
                ).read_text(encoding="utf-8")
            )
            prev_key = (prev_ref.get("cache_keys") or {}).get(comp_key)
            if not prev_key:
                return compute_subset_fn(origins)
            prev_cache = PredictionCache(
                self.previous_eval_dir / "prediction_cache"
            )
            prev_manifest_path = prev_cache.root / prev_key / "manifest.json"
            if not prev_manifest_path.is_file():
                return compute_subset_fn(origins)
            prev_manifest = json.loads(
                prev_manifest_path.read_text(encoding="utf-8")
            )
            id_dict = dict(prev_manifest["identity"])
            id_dict["ordered_contract"] = tuple(id_dict["ordered_contract"])
            hqc = id_dict.pop("horizon_quantile_contract")
            deps = tuple(
                sorted(
                    (str(k), str(v))
                    for k, v in (
                        id_dict.pop("dependency_versions") or {}
                    ).items()
                )
            )
            prev_ident = PredictionIdentity(
                **id_dict,
                dependency_versions=deps,
                horizon=int(hqc["horizon"]),
                quantiles=tuple(float(q) for q in hqc["quantiles"]),
            )
            prev_loaded = prev_cache.load(prev_ident)
            if prev_loaded is None:
                return compute_subset_fn(origins)

            # Verify model, normalization, preprocessing, contract, deps
            compat_fields = (
                "model_identity",
                "architecture",
                "ordered_contract",
                "preprocessing_id",
                "normalization",
                "precision",
                "dependency_versions",
                "horizon",
                "quantiles",
                "allow_missing",
                "median_is_calibrated_point",
                "uncertainty_kind",
                "implementation_version",
            )
            if any(
                getattr(prev_ident, f) != getattr(ident, f)
                for f in compat_fields
            ):
                return compute_subset_fn(origins)

            prev_feat_p = (
                self.previous_eval_dir / "artifacts" / "features_sequences.npz"
            )
            if sha256_file(prev_feat_p) != prev_ident.data_fingerprint:
                return compute_subset_fn(origins)
            prev_feat = np.load(prev_feat_p, allow_pickle=False)
            prev_origins = prev_feat["origins"]
            prev_inputs = prev_feat[input_array_key]
        except (
            OSError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
            CorruptPredictionCache,
            IncompletePredictionCache,
        ):
            return compute_subset_fn(origins)

        if prev_origins.size != prev_loaded.median.shape[0]:
            return compute_subset_fn(origins)
        prev_origin_bytes = np.asarray(prev_origins, dtype=np.int64).tobytes()
        if (
            _sha256_bytes(prev_origin_bytes)
            != prev_ident.ordered_origins_sha256
        ):
            return compute_subset_fn(origins)

        prev_idx_map = {
            int(o): idx for idx, o in enumerate(prev_origins.tolist())
        }
        inv_features = dict(
            self.invalidation.get("input_feature_invalidation") or {}
        )
        for cur_idx, o in enumerate(origins.tolist()):
            oi = int(o)
            p_idx = prev_idx_map.get(oi)
            if p_idx is None:
                inv_features[f"missing_{oi}"] = {
                    "min_origin_utc": oi,
                    "max_origin_utc": oi,
                }
                continue
            if row_inputs[cur_idx].shape != prev_inputs[p_idx].shape or not (
                np.array_equal(
                    row_inputs[cur_idx], prev_inputs[p_idx], equal_nan=True
                )
            ):
                inv_features[f"row_mismatch_{oi}"] = {
                    "min_origin_utc": oi,
                    "max_origin_utc": oi,
                }

        eff_invalidation = {
            **dict(self.invalidation),
            "input_feature_invalidation": inv_features,
        }
        out, counts = incremental_reuse_arrays(
            prev_origins,
            prev_loaded.median,
            origins,
            compute_subset_fn,
            eff_invalidation,
        )
        self.counters.reused_origins += counts["reused_origins"]
        self.counters.recomputed_origins += counts["recomputed_origins"]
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
                    uncertainty_kind="point_only",
                ),
                "recent": self._comp_identity(
                    "lgbm_recent",
                    ch["recent"],
                    "lgbm_parent_v1",
                    lgbm_names,
                    data_fp,
                    origins,
                    uncertainty_kind="point_only",
                ),
                "parent": self._comp_identity(
                    "lgbm_parent",
                    ch["parent_blend"],
                    "lgbm_blend_v1",
                    lgbm_names,
                    data_fp,
                    origins,
                    uncertainty_kind="point_only",
                ),
                "lstm": self._comp_identity(
                    "contextual_lstm",
                    ch["lstm"],
                    "lstm_typed_step_v1",
                    lstm_names,
                    data_fp,
                    origins,
                    uncertainty_kind="point_only",
                ),
                "ensemble": self._comp_identity(
                    "equal_ensemble",
                    side["epoch_sha256"],
                    "lgbm_lstm_equal_v1",
                    lgbm_names + lstm_names,
                    data_fp,
                    origins,
                    uncertainty_kind="point_only",
                ),
            }

            origin_to_idx = {int(o): idx for idx, o in enumerate(origins)}
            broad_arr = self._try_load(ids["broad"])
            recent_arr = self._try_load(ids["recent"])
            parent_arr = self._try_load(ids["parent"])
            lstm_arr = self._try_load(ids["lstm"])
            ens_arr = self._try_load(ids["ensemble"])

            if broad_arr is None:

                def _run_broad(sub_o: np.ndarray) -> np.ndarray:
                    self.counters.lgbm_broad_inferences += 1
                    idx = np.asarray(
                        [origin_to_idx[int(o)] for o in sub_o], dtype=np.int64
                    )
                    return predict_components(side["broad"], features[idx])[
                        "ensemble"
                    ]

                broad_arr = self._predict_with_incremental_reuse(
                    "broad",
                    ids["broad"],
                    "features",
                    features,
                    origins,
                    _run_broad,
                )
                self._store_point_only(ids["broad"], broad_arr)
                parent_arr = None
                ens_arr = None

            if recent_arr is None:

                def _run_recent(sub_o: np.ndarray) -> np.ndarray:
                    self.counters.lgbm_recent_inferences += 1
                    idx = np.asarray(
                        [origin_to_idx[int(o)] for o in sub_o], dtype=np.int64
                    )
                    return predict_components(side["recent"], features[idx])[
                        "ensemble"
                    ]

                recent_arr = self._predict_with_incremental_reuse(
                    "recent",
                    ids["recent"],
                    "features",
                    features,
                    origins,
                    _run_recent,
                )
                self._store_point_only(ids["recent"], recent_arr)
                parent_arr = None
                ens_arr = None

            if parent_arr is None:
                self.counters.lgbm_parent_blends += 1
                parent_arr = predict_blend(
                    broad_arr, recent_arr, side["weights"]
                )
                self._store_point_only(
                    ids["parent"], parent_arr, replace_derived=True
                )
                ens_arr = None

            if lstm_arr is None:

                def _run_lstm(sub_o: np.ndarray) -> np.ndarray:
                    self.counters.lstm_inferences += 1
                    idx = np.asarray(
                        [origin_to_idx[int(o)] for o in sub_o], dtype=np.int64
                    )
                    return predict_lstm(
                        side["checkpoint"],
                        windows[idx],
                        side["sidecar"]["names"],
                        side["sidecar"],
                    )

                lstm_arr = self._predict_with_incremental_reuse(
                    "lstm",
                    ids["lstm"],
                    "windows",
                    windows,
                    origins,
                    _run_lstm,
                )
                self._store_point_only(ids["lstm"], lstm_arr)
                ens_arr = None

            if ens_arr is None:
                self.counters.ensemble_blends += 1
                ens_arr = blend_equal(parent_arr, lstm_arr)
                self._store_point_only(
                    ids["ensemble"], ens_arr, replace_derived=True
                )

            artifacts: list[dict[str, str]] = []
            for ident in ids.values():
                artifacts.extend(self._bundle_artifacts(ident))

            short_keys: dict[str, str] = {}
            if (
                self.short_horizon_dir is not None
                and self.short_horizon_dir.is_dir()
            ):
                sh_hashes = _short_horizon_hashes(self.short_horizon_dir)
                short_ids: dict[str, tuple[PredictionIdentity, int, str]] = {}
                for skey, _, step_idx, stem in _SHORT_STEMS:
                    art_p = self.short_horizon_dir / f"{stem}.bundle.json"
                    man_p = self.short_horizon_dir / f"{stem}.manifest_v2.json"
                    if not art_p.is_file() or not man_p.is_file():
                        continue
                    b_hash = sh_hashes[f"{stem}.bundle.json"]
                    m_hash = sh_hashes[f"{stem}.manifest_v2.json"]
                    man_obj = json.loads(man_p.read_text(encoding="utf-8"))
                    s_contract = tuple(
                        man_obj.get("feature_names") or (skey,)
                    ) + (f"target_step:{step_idx}",)
                    s_id = self._comp_identity(
                        skey,
                        f"{b_hash}:{m_hash}:step{step_idx}",
                        "lightgbm_short_v1",
                        s_contract,
                        data_fp,
                        origins,
                        horizon=1,
                        uncertainty_kind="native_quantiles",
                        allow_missing=True,
                    )
                    short_ids[skey] = (s_id, step_idx, stem)

                missing_shorts = {
                    k: v
                    for k, v in short_ids.items()
                    if self._try_load_bundle(v[0]) is None
                }
                if missing_shorts:
                    from ml_research.artifacts import load_frozen_bundle
                    from ml_research.config import Phase1Config
                    from ml_research.features import build_feature_matrix

                    p1_cfg = Phase1Config()
                    x_full, feat_names, _ = build_feature_matrix(
                        self._tables(), origins, p1_cfg
                    )
                    name_map = {n: i for i, n in enumerate(feat_names)}
                    for skey, (s_id, _, stem) in missing_shorts.items():
                        self.counters.short_horizon_inferences += 1
                        art_p = self.short_horizon_dir / f"{stem}.bundle.json"
                        man_p = (
                            self.short_horizon_dir / f"{stem}.manifest_v2.json"
                        )
                        bundle = load_frozen_bundle(art_p, man_p, p1_cfg)
                        x = x_full[
                            :, [name_map[c] for c in bundle.feature_names]
                        ]
                        pt, lo, hi, abstain, _ = bundle.predict(x)
                        pt_v = np.where(abstain, np.nan, pt)[:, None].astype(
                            np.float32
                        )
                        lo_v = np.where(abstain, np.nan, lo).astype(np.float32)
                        hi_v = np.where(abstain, np.nan, hi).astype(np.float32)
                        q_v = np.stack([lo_v, pt_v[:, 0], hi_v], axis=-1)[
                            :, None, :
                        ].astype(np.float32)
                        self.cache.store(s_id, pt_v, q_v)
                for skey, (s_id, _, _) in short_ids.items():
                    short_keys[skey] = s_id.cache_key()
                    artifacts.extend(self._bundle_artifacts(s_id))

            ref_art = _write_json(
                self.artifacts_dir / "predictions_incumbent.json",
                {
                    "cache_keys": {
                        k: ident.cache_key() for k, ident in ids.items()
                    },
                    "short_horizon_keys": short_keys,
                    "origin_count": int(origins.size),
                    "ordered_origins_sha256": ids[
                        "ensemble"
                    ].ordered_origins_sha256,
                },
            )
            artifacts.append(ref_art)
            out["incumbent"] = {
                "schema": "aegis.real_pred_ref.v3",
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
                "schema": "aegis.real_pred_ref.v3",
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

    def _load_cached_short_horizon(self, y_true: np.ndarray) -> dict[str, Any]:
        ref = json.loads(
            (self.artifacts_dir / "predictions_incumbent.json").read_text(
                encoding="utf-8"
            )
        )
        skeys = ref.get("short_horizon_keys") or {}
        out: dict[str, Any] = {}
        for skey, label, step_idx, stem in _SHORT_STEMS:
            key = skeys.get(skey)
            if not key:
                continue
            bdir = self.cache.root / key
            pt = np.load(bdir / "median.npy", allow_pickle=False)[:, 0].astype(
                np.float64
            )
            qs = np.load(bdir / "quantiles.npy", allow_pickle=False)[
                :, 0, :
            ].astype(np.float64)
            lo, hi = qs[:, 0], qs[:, 2]
            yt = y_true[:, step_idx].astype(np.float64)
            ok = np.isfinite(yt) & np.isfinite(pt)
            abstain_rate = float(np.mean(~np.isfinite(pt)))
            if not np.any(ok):
                out[label] = {"status": "NO_ELIGIBLE_CELLS", "n": 0}
                continue
            err = pt[ok] - yt[ok]
            cov = float(np.mean((yt[ok] >= lo[ok]) & (yt[ok] <= hi[ok])))
            out[label] = {
                "model_id": stem,
                "n": int(np.sum(ok)),
                "mae": round(float(np.mean(np.abs(err))), 4),
                "rmse": round(float(np.sqrt(np.mean(err**2))), 4),
                "bias": round(float(np.mean(err)), 4),
                "interval_coverage": round(cov, 4),
                "abstain_rate": round(abstain_rate, 4),
            }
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
        self._ensure_epoch_verified()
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
            sh_metrics = self._load_cached_short_horizon(y_true)
            if sh_metrics:
                metrics["short_horizon_lightgbm"] = sh_metrics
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
    previous_eval_dir: Path | None = None,
    invalidation: dict[str, Any] | None = None,
    allow_synthetic_epoch: bool = False,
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
        previous_eval_dir=previous_eval_dir,
        invalidation=invalidation,
        allow_synthetic_epoch=allow_synthetic_epoch,
    )
    hooks._ensure_epoch_verified()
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
        "short_horizon_hashes": _short_horizon_hashes(short_horizon_dir),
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
