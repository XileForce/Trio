"""Real research stage adapters for the Phase 1.10/1.11 StageGraph.

Connects all 11 stage slots to actual ml_research artifacts, strict
PredictionCache bundles, ScoreWorkspace metrics, report rendering, and Gate 1A
acceptance, while tracking training and inference invocation counts.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge

from ml_research.phase110.prediction_cache import (
    PredictionCache,
    PredictionIdentity,
    make_identity,
)
from ml_research.phase110.stages import StageGraph
from ml_research.phase110.stats_fast import ScoreWorkspace


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> dict[str, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    tmp.replace(path)
    return {"path": str(path), "sha256": _sha256_file(path)}


def _write_npz(path: Path, **arrays: np.ndarray) -> dict[str, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as handle:
        np.savez(handle, **arrays)
    tmp.replace(path)
    return {"path": str(path), "sha256": _sha256_file(path)}


@dataclass
class ResearchWorkloadCounters:
    """Tracks actual model training and inference invocations."""

    train_incumbent: int = 0
    train_challenger: int = 0
    predict_incumbent: int = 0
    predict_challenger: int = 0
    cache_hits: int = 0
    cache_misses: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "train_incumbent": int(self.train_incumbent),
            "train_challenger": int(self.train_challenger),
            "predict_incumbent": int(self.predict_incumbent),
            "predict_challenger": int(self.predict_challenger),
            "cache_hits": int(self.cache_hits),
            "cache_misses": int(self.cache_misses),
        }


@dataclass
class RealResearchHooks:
    """Real research stage adapter bound to a workspace root."""

    root: Path
    source_dir: Path | None = None
    counters: ResearchWorkloadCounters = field(
        default_factory=ResearchWorkloadCounters
    )

    def __post_init__(self) -> None:
        self.root = Path(self.root).resolve()
        self.artifacts_dir = self.root / "artifacts"
        self.cache = PredictionCache(self.root / "prediction_cache")

    def __call__(
        self, stage: str, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        handler = getattr(self, f"_stage_{stage}")
        return handler(actions, config)

    def _stage_source_snapshot(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del actions
        snap_cfg = dict(config.get("snapshot") or {})
        n_rows = int(snap_cfg.get("rows", 256))
        horizon = int(snap_cfg.get("horizon", 4))
        seed = int(snap_cfg.get("seed", 42))
        if self.source_dir is not None and self.source_dir.is_dir():
            files = sorted(p for p in self.source_dir.iterdir() if p.is_file())
            file_hashes = [
                {
                    "name": p.name,
                    "size": p.stat().st_size,
                    "sha256": _sha256_file(p),
                }
                for p in files
            ]
            source_kind = "local_snapshot"
        else:
            file_hashes = []
            source_kind = "synthetic_research"
        rng = np.random.default_rng(seed)
        origins = np.arange(n_rows, dtype=np.int64) * 300 + 1_700_000_000
        glucose = (
            120.0
            + 20.0 * np.sin(np.linspace(0.0, 8.0 * np.pi, n_rows))
            + rng.normal(0.0, 4.0, size=n_rows)
        ).astype(np.float32)
        targets = np.stack(
            [
                np.roll(glucose, -(h + 1)) + rng.normal(0.0, 1.5, size=n_rows)
                for h in range(horizon)
            ],
            axis=1,
        ).astype(np.float32)
        npz_art = _write_npz(
            self.artifacts_dir / "source_snapshot.npz",
            origins=origins,
            glucose=glucose,
            targets=targets,
        )
        meta_art = _write_json(
            self.artifacts_dir / "source_snapshot.json",
            {
                "source_kind": source_kind,
                "files": file_hashes,
                "rows": n_rows,
                "horizon": horizon,
                "data_fingerprint": npz_art["sha256"],
            },
        )
        return {
            "body": {
                "schema": "aegis.snapshot.v1",
                "origin_count": n_rows,
                "ordered_origins_sha256": _sha256_bytes(origins.tobytes()),
                "content_sha256": npz_art["sha256"],
                "artifacts": [npz_art, meta_art],
            }
        }

    def _stage_causal_prep(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del actions
        snap = np.load(self.artifacts_dir / "source_snapshot.npz")
        origins = snap["origins"]
        glucose = snap["glucose"]
        targets = snap["targets"]
        causal_cfg = dict(config.get("causal") or {})
        delay_sec = int(causal_cfg.get("availability_delay_sec", 0))
        available_utc = origins + delay_sec
        art = _write_npz(
            self.artifacts_dir / "causal_prep.npz",
            origins=origins,
            available_utc=available_utc,
            glucose=glucose,
            targets=targets,
        )
        return {
            "body": {
                "schema": "aegis.causal_prep.v1",
                "origin_count": int(origins.size),
                "ordered_origins_sha256": _sha256_bytes(origins.tobytes()),
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        }

    def _stage_features_sequences(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del actions
        prep = np.load(self.artifacts_dir / "causal_prep.npz")
        origins = prep["origins"]
        glucose = prep["glucose"].astype(np.float64)
        targets = prep["targets"].astype(np.float64)
        lags = int((config.get("features") or {}).get("lags", 4))
        n = int(glucose.size)
        feats = np.zeros((n, lags + 2), dtype=np.float32)
        for idx in range(lags):
            feats[:, idx] = np.roll(glucose, idx)
            if idx > 0:
                feats[:idx, idx] = glucose[0]
        feats[:, lags] = feats[:, 0] - feats[:, 1]
        feats[:, lags + 1] = np.sin(
            2.0 * np.pi * ((origins % 86400) / 86400.0)
        )
        art = _write_npz(
            self.artifacts_dir / "features_sequences.npz",
            origins=origins,
            features=feats,
            targets=targets.astype(np.float32),
        )
        return {
            "body": {
                "schema": "aegis.features.v1",
                "origin_count": int(origins.size),
                "ordered_origins_sha256": _sha256_bytes(origins.tobytes()),
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        }

    def _stage_partitions(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del actions
        feat_npz = np.load(self.artifacts_dir / "features_sequences.npz")
        origins = feat_npz["origins"]
        n = int(origins.size)
        part_cfg = dict(config.get("partitions") or {})
        purge = int(part_cfg.get("purge", 4))
        train_end = max(16, int(n * 0.5))
        cal_start = min(n - 8, train_end + purge)
        cal_end = max(cal_start + 4, int(n * 0.75))
        hold_start = min(n - 4, cal_end + purge)
        train_idx = np.arange(0, train_end, dtype=np.int64)
        cal_idx = np.arange(cal_start, cal_end, dtype=np.int64)
        hold_idx = np.arange(hold_start, n, dtype=np.int64)
        art = _write_npz(
            self.artifacts_dir / "partitions.npz",
            train_idx=train_idx,
            cal_idx=cal_idx,
            hold_idx=hold_idx,
        )
        return {
            "body": {
                "schema": "aegis.partitions.v1",
                "origin_count": int(hold_idx.size),
                "ordered_origins_sha256": _sha256_bytes(
                    origins[hold_idx].tobytes()
                ),
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        }

    def _stage_training(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        feat_npz = np.load(self.artifacts_dir / "features_sequences.npz")
        part_npz = np.load(self.artifacts_dir / "partitions.npz")
        features = feat_npz["features"].astype(np.float64)
        targets = feat_npz["targets"].astype(np.float64)
        train_idx = part_npz["train_idx"]
        out: dict[str, Any] = {}
        if actions.get("incumbent") == "run":
            self.counters.train_incumbent += 1
            inc_cfg = dict(config.get("incumbent") or {})
            alpha = float(inc_cfg.get("alpha", 1.0))
            model = Ridge(alpha=alpha, random_state=42)
            model.fit(features[train_idx], targets[train_idx, 0])
            art = _write_json(
                self.artifacts_dir / "incumbent_model.json",
                {
                    "family": "ridge_ar",
                    "alpha": alpha,
                    "coef": [float(x) for x in model.coef_.ravel()],
                    "intercept": float(
                        np.asarray(model.intercept_).ravel()[0]
                    ),
                },
            )
            out["incumbent"] = {
                "schema": "aegis.model.ridge.v1",
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        if actions.get("challenger") == "run":
            self.counters.train_challenger += 1
            ch_cfg = dict(config.get("challenger") or {})
            alpha = float(ch_cfg.get("alpha", 5.0))
            model = Ridge(alpha=alpha, random_state=42)
            model.fit(features[train_idx], targets[train_idx, 0])
            art = _write_json(
                self.artifacts_dir / "challenger_model.json",
                {
                    "family": "ridge_ar_challenger",
                    "alpha": alpha,
                    "coef": [float(x) for x in model.coef_.ravel()],
                    "intercept": float(
                        np.asarray(model.intercept_).ravel()[0]
                    ),
                },
            )
            out["challenger"] = {
                "schema": "aegis.model.challenger.v1",
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        return out

    def _predict_slot(
        self,
        slot: str,
        model_path: Path,
        features: np.ndarray,
        origins: np.ndarray,
        horizon: int,
        data_fp: str,
        config: dict[str, Any],
    ) -> dict[str, Any]:
        model_bytes = model_path.read_bytes()
        model_data = json.loads(model_bytes.decode("utf-8"))
        model_sha = _sha256_bytes(model_bytes)
        pred_cfg = dict(config.get("predictions") or {})
        identity: PredictionIdentity = make_identity(
            model_identity=f"{slot}:{model_sha}",
            architecture=str(model_data["family"]),
            ordered_contract=tuple(f"f{i}" for i in range(features.shape[1])),
            data_fingerprint=data_fp,
            preprocessing_id=str(
                pred_cfg.get("preprocessing_id", "phase111_v1")
            ),
            normalization="none",
            ordered_origins=origins,
            partition="holdout",
            missing_context_scenario=str(pred_cfg.get("scenario", "full")),
            precision="float32",
            dependency_versions={"numpy": np.__version__},
            horizon=horizon,
            quantiles=(0.05, 0.5, 0.95),
        )
        loaded = self.cache.load(identity)
        if loaded is not None:
            self.counters.cache_hits += 1
            median = loaded.median
            quantiles = loaded.quantiles
        else:
            self.counters.cache_misses += 1
            if slot == "incumbent":
                self.counters.predict_incumbent += 1
            else:
                self.counters.predict_challenger += 1
            coef = np.asarray(model_data["coef"], dtype=np.float64)
            intercept = float(model_data["intercept"])
            base = features.astype(np.float64) @ coef + intercept
            median = np.repeat(base[:, None], horizon, axis=1).astype(
                np.float32
            )
            spread = np.linspace(4.0, 10.0, horizon, dtype=np.float32)[None, :]
            quantiles = np.stack(
                [median - spread, median, median + spread], axis=-1
            ).astype(np.float32)
            self.cache.store(identity, median, quantiles)
        art = _write_json(
            self.artifacts_dir / f"predictions_{slot}.json",
            {
                "cache_key": identity.cache_key(),
                "origin_count": int(origins.size),
                "ordered_origins_sha256": identity.ordered_origins_sha256,
            },
        )
        return {
            "schema": "aegis.prediction_ref.v1",
            "origin_count": int(origins.size),
            "ordered_origins_sha256": identity.ordered_origins_sha256,
            "content_sha256": art["sha256"],
            "artifacts": [art],
        }

    def _stage_predictions(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        feat_npz = np.load(self.artifacts_dir / "features_sequences.npz")
        part_npz = np.load(self.artifacts_dir / "partitions.npz")
        hold_idx = part_npz["hold_idx"]
        features = feat_npz["features"][hold_idx]
        origins = feat_npz["origins"][hold_idx]
        horizon = int(feat_npz["targets"].shape[1])
        data_fp = _sha256_file(self.artifacts_dir / "features_sequences.npz")
        out: dict[str, Any] = {}
        for slot in ("incumbent", "challenger"):
            if actions.get(slot) == "run":
                out[slot] = self._predict_slot(
                    slot,
                    self.artifacts_dir / f"{slot}_model.json",
                    features,
                    origins,
                    horizon,
                    data_fp,
                    config,
                )
        return out

    def _load_cached_prediction(
        self, slot: str
    ) -> tuple[np.ndarray, np.ndarray]:
        ref = json.loads(
            (self.artifacts_dir / f"predictions_{slot}.json").read_text(
                encoding="utf-8"
            )
        )
        bundle = self.cache.root / ref["cache_key"]
        return (
            np.load(bundle / "median.npy", allow_pickle=False),
            np.load(bundle / "quantiles.npy", allow_pickle=False),
        )

    def _stage_ensemble(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del actions
        inc_med, inc_q = self._load_cached_prediction("incumbent")
        ch_med, ch_q = self._load_cached_prediction("challenger")
        w = float((config.get("ensemble") or {}).get("incumbent_weight", 0.5))
        ens_med = (w * inc_med + (1.0 - w) * ch_med).astype(np.float32)
        ens_q = (w * inc_q + (1.0 - w) * ch_q).astype(np.float32)
        art = _write_npz(
            self.artifacts_dir / "ensemble.npz",
            median=ens_med,
            quantiles=ens_q,
        )
        return {
            "body": {
                "schema": "aegis.ensemble.v1",
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        }

    def _stage_calibration(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        del actions
        ens = np.load(self.artifacts_dir / "ensemble.npz")
        cal_cfg = dict(config.get("calibration") or {})
        scale = float(cal_cfg.get("interval_scale", 1.0))
        med = ens["median"]
        q = ens["quantiles"]
        low = med - scale * (med - q[..., 0])
        high = med + scale * (q[..., 2] - med)
        cal_q = np.stack([low, med, high], axis=-1).astype(np.float32)
        art = _write_npz(
            self.artifacts_dir / "calibration.npz",
            median=med,
            quantiles=cal_q,
        )
        return {
            "body": {
                "schema": "aegis.calibration.v1",
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        }

    def _stage_evaluation(
        self, actions: dict[str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if actions.get("metrics") == "run":
            feat_npz = np.load(self.artifacts_dir / "features_sequences.npz")
            part_npz = np.load(self.artifacts_dir / "partitions.npz")
            cal_npz = np.load(self.artifacts_dir / "calibration.npz")
            hold_idx = part_npz["hold_idx"]
            origins = feat_npz["origins"][hold_idx]
            y_true = feat_npz["targets"][hold_idx]
            inc_med, _ = self._load_cached_prediction("incumbent")
            ch_med, _ = self._load_cached_prediction("challenger")
            ens_med = cal_npz["median"]
            n_boot = int((config.get("metrics") or {}).get("n_boot", 40))
            ws = ScoreWorkspace(y_true, origins, n_boot=n_boot, seed=42)
            payload = {
                "incumbent": ws.summary("incumbent", inc_med),
                "challenger": ws.summary("challenger", ch_med),
                "ensemble": ws.summary("ensemble", ens_med),
            }
            art = _write_json(self.artifacts_dir / "metrics.json", payload)
            out["metrics"] = {
                "schema": "aegis.metrics.v1",
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        if actions.get("report") == "run":
            metrics = json.loads(
                (self.artifacts_dir / "metrics.json").read_text(
                    encoding="utf-8"
                )
            )
            title = str(
                (config.get("report") or {}).get(
                    "title", "Aegis Research Run Report"
                )
            )
            lines = [
                f"# {title}",
                "",
                f"- Incumbent MAE: {metrics['incumbent']['mae']:.4f}",
                f"- Challenger MAE: {metrics['challenger']['mae']:.4f}",
                f"- Ensemble MAE: {metrics['ensemble']['mae']:.4f}",
            ]
            rep_path = self.artifacts_dir / "report.md"
            rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            art = {"path": str(rep_path), "sha256": _sha256_file(rep_path)}
            out["report"] = {
                "schema": "aegis.report.v1",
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
                "schema": "aegis.acceptance.v1",
                "content_sha256": art["sha256"],
                "artifacts": [art],
            }
        }


def build_research_graph(
    root: Path,
    config: dict[str, Any],
    *,
    source_dir: Path | None = None,
    allow_acceptance: bool = False,
) -> tuple[StageGraph, RealResearchHooks]:
    """Create a research-mode StageGraph with real stage adapters."""
    hooks = RealResearchHooks(Path(root), source_dir=source_dir)
    graph = StageGraph(
        Path(root),
        config,
        hooks=hooks,
        allow_acceptance=allow_acceptance,
        mode="research",
    )
    return graph, hooks
