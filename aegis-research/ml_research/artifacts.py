"""Zero-pickle safe model artifact serialization and Manifest v2."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from ml_research.calibration import AbstentionGate, SplitConformalCalibrator
from ml_research.manifest import (
    current_git_commit,
    feature_schema_hash,
    sha256_file,
)
from ml_research.models import LightGBMForecaster


def save_lightgbm_bundle(
    bundle_dir: str | Path,
    model: LightGBMForecaster,
    feature_names: list[str],
    calibrator: SplitConformalCalibrator,
    gate: AbstentionGate,
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    """Save LightGBM bundle using native text strings + JSON (zero pickle)."""
    bdir = Path(bundle_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    model_id = str(metadata["model_id"])
    art_path = bdir / f"{model_id}.bundle.json"
    man_path = bdir / f"{model_id}.manifest_v2.json"

    payload = {
        "format": "aegis_lgbm_bundle_v2",
        "model_name": model.name,
        "feature_names": feature_names,
        "pt_model_str": model.m_pt.booster_.model_to_string(),
        "lo_model_str": model.m_lo.booster_.model_to_string(),
        "hi_model_str": model.m_hi.booster_.model_to_string(),
        "calibrator": {"alpha": calibrator.alpha, "q_hat": calibrator.q_hat},
        "gate": {
            "requires_insulin": gate.requires_insulin,
            "max_width_mgdl": gate.max_width_mgdl,
            "ood_col_indices": gate.ood_col_indices,
            "train_median": (
                gate.train_median.tolist()
                if gate.train_median is not None
                else []
            ),
            "train_scale": (
                gate.train_scale.tolist()
                if gate.train_scale is not None
                else []
            ),
            "abstention_cfg": {
                "max_cgm_age_sec": gate.config.abstention.max_cgm_age_sec,
                "ood_bg_min": gate.config.abstention.ood_bg_min,
                "ood_bg_max": gate.config.abstention.ood_bg_max,
                "ood_z_max": gate.config.abstention.ood_z_max,
            },
        },
    }
    art_path.write_text(json.dumps(payload), encoding="utf-8")

    deps = {}
    for pkg in ("numpy", "lightgbm", "scikit-learn", "torch"):
        try:
            deps[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            deps[pkg] = "unknown"

    manifest = {
        "model_id": model_id,
        "model_family": str(metadata.get("model_family", "LightGBM")),
        "code_commit": current_git_commit(),
        "config_hash": str(metadata.get("config_hash", "default")),
        "feature_schema_hash": feature_schema_hash(feature_names),
        "input_data_schema": str(metadata.get("input_data_schema", "v2")),
        "local_training_fingerprint": str(
            metadata.get("local_training_fingerprint", "unknown")
        ),
        "training_cutoff": str(metadata.get("training_cutoff", "N/A")),
        "controller_regime": str(metadata.get("controller_regime", "UNKNOWN")),
        "availability_scenario": str(
            metadata.get("availability_scenario", "UNKNOWN")
        ),
        "forecast_horizon": int(metadata.get("forecast_horizon", 30)),
        "required_feature_groups": list(
            metadata.get("required_feature_groups", [])
        ),
        "preprocessing_version": "v2.0",
        "calibration_version": "split_conformal_v1",
        "abstention_configuration": payload["gate"]["abstention_cfg"],
        "artifact_hash": sha256_file(art_path),
        "random_seeds": {"global": 42},
        "dependency_versions": deps,
        "intended_research_use": "offline_observational_research_only",
        "prohibited_for_treatment": True,
    }
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return art_path, man_path


class LoadedLightGBMBundle:
    """Self-contained zero-pickle inference wrapper verifying manifest."""

    def __init__(self, payload: dict[str, Any], gate: AbstentionGate) -> None:
        self.feature_names: list[str] = payload["feature_names"]
        self.pt_booster = lgb.Booster(model_str=payload["pt_model_str"])
        self.lo_booster = lgb.Booster(model_str=payload["lo_model_str"])
        self.hi_booster = lgb.Booster(model_str=payload["hi_model_str"])
        self.calibrator = SplitConformalCalibrator(
            alpha=float(payload["calibrator"]["alpha"])
        )
        self.calibrator.q_hat = float(payload["calibrator"]["q_hat"])
        self.gate = gate

    def predict(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """Run point, conformalized [lo, hi], and abstention gate."""
        pt = self.pt_booster.predict(x)
        lo = np.minimum(self.lo_booster.predict(x), pt)
        hi = np.maximum(self.hi_booster.predict(x), pt)
        lo_c, hi_c = self.calibrator.transform(lo, hi)
        ab, reasons = self.gate.evaluate(
            x,
            self.feature_names,
            lo=lo_c,
            hi=hi_c,
            expected_n_features=len(self.feature_names),
        )
        return pt, lo_c, hi_c, ab, reasons


def load_lightgbm_bundle(
    art_path: str | Path, man_path: str | Path, config: Any
) -> LoadedLightGBMBundle:
    """Verify Manifest v2 SHA-256 + safety flag and load zero-pickle bundle."""
    manifest = json.loads(Path(man_path).read_text(encoding="utf-8"))
    if manifest.get("prohibited_for_treatment") is not True:
        raise ValueError("Manifest prohibited_for_treatment must be True")
    if manifest.get("artifact_hash") != sha256_file(art_path):
        raise ValueError("Artifact SHA-256 mismatch")

    payload = json.loads(Path(art_path).read_text(encoding="utf-8"))
    g_info = payload["gate"]
    gate = AbstentionGate(
        config,
        requires_insulin=bool(g_info["requires_insulin"]),
        max_width_mgdl=g_info["max_width_mgdl"],
    )
    gate.ood_col_indices = list(g_info["ood_col_indices"])
    gate.train_median = np.asarray(g_info["train_median"], dtype=np.float64)
    gate.train_scale = np.asarray(g_info["train_scale"], dtype=np.float64)
    return LoadedLightGBMBundle(payload, gate)


def dict_fingerprint(data: dict[str, Any]) -> str:
    """Return stable SHA-256 prefix for config/manifest dictionaries."""
    raw = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
