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
from ml_research.models import (
    LightGBMForecaster,
    ResidualOverStatisticalModel,
    RidgeARModel,
)
from ml_research.privacy import assert_private_output_path

SUPPORTED_FROZEN_FAMILIES: tuple[str, ...] = (
    "RidgeAR",
    "LightGBM",
    "LightGBM_Over_RidgeAR",
)
UNSUPPORTED_FROZEN_FAMILIES: tuple[str, ...] = (
    "XGBoost",
    "CausalTCN_GPU",
    "CompactGRU_GPU",
    "Ensemble_Convex",
    "BayesianRidge",
    "LightGBM_Recency",
)


def _serialize_gate(gate: AbstentionGate) -> dict[str, Any]:
    return {
        "requires_insulin": gate.requires_insulin,
        "max_width_mgdl": gate.max_width_mgdl,
        "ood_col_indices": gate.ood_col_indices,
        "train_median": (
            gate.train_median.tolist() if gate.train_median is not None else []
        ),
        "train_scale": (
            gate.train_scale.tolist() if gate.train_scale is not None else []
        ),
        "abstention_cfg": {
            "max_cgm_age_sec": gate.config.abstention.max_cgm_age_sec,
            "ood_bg_min": gate.config.abstention.ood_bg_min,
            "ood_bg_max": gate.config.abstention.ood_bg_max,
            "ood_z_max": gate.config.abstention.ood_z_max,
        },
    }


def _serialize_ridge_ar(model: RidgeARModel) -> dict[str, Any]:
    return {
        "alpha": float(model.model.alpha),
        "imputer_statistics": np.asarray(
            model.imputer.statistics_, dtype=np.float64
        ).tolist(),
        "scaler_mean": np.asarray(
            model.scaler.mean_, dtype=np.float64
        ).tolist(),
        "scaler_scale": np.asarray(
            model.scaler.scale_, dtype=np.float64
        ).tolist(),
        "coef": np.asarray(model.model.coef_, dtype=np.float64).tolist(),
        "intercept": float(model.model.intercept_),
    }


def _predict_ridge_ar_dict(
    rd: dict[str, Any], x: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stats = np.asarray(rd["imputer_statistics"], dtype=np.float64)
    mean = np.asarray(rd["scaler_mean"], dtype=np.float64)
    scale = np.asarray(rd["scaler_scale"], dtype=np.float64)
    coef = np.asarray(rd["coef"], dtype=np.float64)
    intercept = float(rd["intercept"])
    x_arr = np.asarray(x, dtype=np.float64)
    valid_cols = ~np.isnan(stats)
    x_sub = x_arr[:, valid_cols]
    stats_sub = stats[valid_cols]
    nan_mask = np.isnan(x_sub)
    if np.any(nan_mask):
        x_imp = np.where(nan_mask, stats_sub[None, :], x_sub)
    else:
        x_imp = x_sub
    x_scaled = (x_imp - mean[None, :]) / scale[None, :]
    pt = x_scaled @ coef + intercept
    return pt, pt - 25.0, pt + 25.0


def _collect_dependency_versions() -> dict[str, str]:
    deps: dict[str, str] = {}
    for pkg in ("numpy", "lightgbm", "scikit-learn", "torch", "xgboost"):
        try:
            deps[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            deps[pkg] = "unknown"
    return deps


def _write_bundle_and_manifest(
    bundle_dir: str | Path,
    payload: dict[str, Any],
    feature_names: list[str],
    metadata: dict[str, Any],
    model_family: str,
    allow_public_synthetic: bool = False,
) -> tuple[Path, Path]:
    bdir = assert_private_output_path(
        bundle_dir, allow_public_synthetic=allow_public_synthetic
    )
    bdir.mkdir(parents=True, exist_ok=True)
    model_id = str(metadata["model_id"])
    art_path = bdir / f"{model_id}.bundle.json"
    man_path = bdir / f"{model_id}.manifest_v2.json"

    art_path.write_text(json.dumps(payload), encoding="utf-8")

    manifest = {
        "model_id": model_id,
        "model_family": model_family,
        "code_commit": current_git_commit(),
        "config_hash": str(metadata.get("config_hash", "default")),
        "feature_schema_hash": feature_schema_hash(feature_names),
        "input_data_schema": str(metadata.get("input_data_schema", "v3")),
        "local_training_fingerprint": str(
            metadata.get("local_training_fingerprint", "unknown")
        ),
        "training_cutoff": str(
            metadata.get(
                "training_cutoff_utc", metadata.get("training_cutoff", "N/A")
            )
        ),
        "calibration_cutoff_utc": str(
            metadata.get("calibration_cutoff_utc", "N/A")
        ),
        "dev_holdout_end_utc": str(metadata.get("dev_holdout_end_utc", "N/A")),
        "controller_regime": str(metadata.get("controller_regime", "UNKNOWN")),
        "availability_scenario": str(
            metadata.get("availability_scenario", "UNKNOWN")
        ),
        "forecast_horizon": int(metadata.get("forecast_horizon", 30)),
        "required_feature_groups": list(
            metadata.get("required_feature_groups", [])
        ),
        "preprocessing_version": "v3.0",
        "calibration_version": "split_conformal_v1",
        "abstention_configuration": payload["gate"]["abstention_cfg"],
        "artifact_hash": sha256_file(art_path),
        "random_seeds": {"global": 42},
        "dependency_versions": _collect_dependency_versions(),
        "intended_research_use": "offline_observational_research_only",
        "prohibited_for_treatment": True,
    }
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return art_path, man_path


def save_ridge_ar_bundle(
    bundle_dir: str | Path,
    model: RidgeARModel,
    feature_names: list[str],
    calibrator: SplitConformalCalibrator,
    gate: AbstentionGate,
    metadata: dict[str, Any],
    allow_public_synthetic: bool = False,
) -> tuple[Path, Path]:
    """Save RidgeAR champion bundle as pure JSON (zero pickle)."""
    payload = {
        "format": "aegis_ridge_ar_bundle_v2",
        "model_name": model.name,
        "feature_names": list(feature_names),
        "ridge_ar": _serialize_ridge_ar(model),
        "calibrator": {"alpha": calibrator.alpha, "q_hat": calibrator.q_hat},
        "gate": _serialize_gate(gate),
    }
    return _write_bundle_and_manifest(
        bundle_dir,
        payload,
        feature_names,
        metadata,
        model_family="RidgeAR",
        allow_public_synthetic=allow_public_synthetic,
    )


def save_lightgbm_bundle(
    bundle_dir: str | Path,
    model: LightGBMForecaster,
    feature_names: list[str],
    calibrator: SplitConformalCalibrator,
    gate: AbstentionGate,
    metadata: dict[str, Any],
    allow_public_synthetic: bool = False,
) -> tuple[Path, Path]:
    """Save LightGBM bundle using native text strings + JSON (zero pickle)."""
    if model.m_lo is None or model.m_hi is None:
        raise ValueError("Cannot freeze LightGBMForecaster without quantiles.")
    payload = {
        "format": "aegis_lgbm_bundle_v2",
        "model_name": model.name,
        "feature_names": list(feature_names),
        "pt_model_str": model.m_pt.booster_.model_to_string(),
        "lo_model_str": model.m_lo.booster_.model_to_string(),
        "hi_model_str": model.m_hi.booster_.model_to_string(),
        "calibrator": {"alpha": calibrator.alpha, "q_hat": calibrator.q_hat},
        "gate": _serialize_gate(gate),
    }
    return _write_bundle_and_manifest(
        bundle_dir,
        payload,
        feature_names,
        metadata,
        model_family=str(metadata.get("model_family", "LightGBM")),
        allow_public_synthetic=allow_public_synthetic,
    )


def save_residual_over_ridge_bundle(
    bundle_dir: str | Path,
    model: ResidualOverStatisticalModel,
    feature_names: list[str],
    calibrator: SplitConformalCalibrator,
    gate: AbstentionGate,
    metadata: dict[str, Any],
    allow_public_synthetic: bool = False,
) -> tuple[Path, Path]:
    """Save LightGBM_Over_RidgeAR hybrid bundle (zero pickle)."""
    if model.resid.m_lo is None or model.resid.m_hi is None:
        raise ValueError("Residual LightGBM must include quantile boosters.")
    payload = {
        "format": "aegis_lgbm_over_ridge_bundle_v2",
        "model_name": model.name,
        "feature_names": list(feature_names),
        "ridge_ar": _serialize_ridge_ar(model.base),
        "pt_model_str": model.resid.m_pt.booster_.model_to_string(),
        "lo_model_str": model.resid.m_lo.booster_.model_to_string(),
        "hi_model_str": model.resid.m_hi.booster_.model_to_string(),
        "calibrator": {"alpha": calibrator.alpha, "q_hat": calibrator.q_hat},
        "gate": _serialize_gate(gate),
    }
    return _write_bundle_and_manifest(
        bundle_dir,
        payload,
        feature_names,
        metadata,
        model_family="LightGBM_Over_RidgeAR",
        allow_public_synthetic=allow_public_synthetic,
    )


class LoadedFrozenBundle:
    """Self-contained zero-pickle inference wrapper for champion families."""

    def __init__(self, payload: dict[str, Any], gate: AbstentionGate) -> None:
        self.format: str = str(payload["format"])
        self.model_name: str = str(payload.get("model_name", "FrozenModel"))
        self.feature_names: list[str] = list(payload["feature_names"])
        self.gate = gate
        self.calibrator = SplitConformalCalibrator(
            alpha=float(payload["calibrator"]["alpha"])
        )
        self.calibrator.q_hat = float(payload["calibrator"]["q_hat"])

        self.ridge_dict: dict[str, Any] | None = payload.get("ridge_ar")
        self.pt_booster: lgb.Booster | None = (
            lgb.Booster(model_str=payload["pt_model_str"])
            if "pt_model_str" in payload
            else None
        )
        self.lo_booster: lgb.Booster | None = (
            lgb.Booster(model_str=payload["lo_model_str"])
            if "lo_model_str" in payload
            else None
        )
        self.hi_booster: lgb.Booster | None = (
            lgb.Booster(model_str=payload["hi_model_str"])
            if "hi_model_str" in payload
            else None
        )

    def predict(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """Run point, conformalized [lo, hi], and abstention gate."""
        if self.format == "aegis_ridge_ar_bundle_v2":
            assert self.ridge_dict is not None
            pt, lo, hi = _predict_ridge_ar_dict(self.ridge_dict, x)
        elif self.format == "aegis_lgbm_bundle_v2":
            assert self.pt_booster is not None
            assert self.lo_booster is not None
            assert self.hi_booster is not None
            x32 = np.asarray(x, dtype=np.float32)
            pt = self.pt_booster.predict(x32)
            lo = np.minimum(self.lo_booster.predict(x32), pt)
            hi = np.maximum(self.hi_booster.predict(x32), pt)
        elif self.format == "aegis_lgbm_over_ridge_bundle_v2":
            assert self.ridge_dict is not None
            assert self.pt_booster is not None
            assert self.lo_booster is not None
            assert self.hi_booster is not None
            pt_b, _, _ = _predict_ridge_ar_dict(self.ridge_dict, x)
            x32 = np.asarray(x, dtype=np.float32)
            pt_r = self.pt_booster.predict(x32)
            lo_r = np.minimum(self.lo_booster.predict(x32), pt_r)
            hi_r = np.maximum(self.hi_booster.predict(x32), pt_r)
            pt = pt_b + pt_r
            lo = pt_b + lo_r
            hi = pt_b + hi_r
        else:
            raise ValueError(f"Unsupported bundle format: {self.format}")

        lo_c, hi_c = self.calibrator.transform(lo, hi)
        ab, reasons = self.gate.evaluate(
            x,
            self.feature_names,
            lo=lo_c,
            hi=hi_c,
            expected_n_features=len(self.feature_names),
        )
        return pt, lo_c, hi_c, ab, reasons


LoadedLightGBMBundle = LoadedFrozenBundle


def load_frozen_bundle(
    art_path: str | Path,
    man_path: str | Path,
    config: Any,
    expected_config_hash: str | None = None,
    expected_feature_names: list[str] | None = None,
) -> LoadedFrozenBundle:
    """Verify Manifest v2 SHA-256, config, schema, and safety flag."""
    manifest = json.loads(Path(man_path).read_text(encoding="utf-8"))
    if manifest.get("prohibited_for_treatment") is not True:
        raise ValueError("Manifest prohibited_for_treatment must be True")
    if (
        manifest.get("intended_research_use")
        != "offline_observational_research_only"
    ):
        raise ValueError("Manifest intended_research_use mismatch")
    if manifest.get("artifact_hash") != sha256_file(art_path):
        raise ValueError("Artifact SHA-256 mismatch")
    if (
        expected_config_hash is not None
        and manifest.get("config_hash") != expected_config_hash
    ):
        raise ValueError("Config hash mismatch")

    payload = json.loads(Path(art_path).read_text(encoding="utf-8"))
    f_names = list(payload["feature_names"])
    if manifest.get("feature_schema_hash") != feature_schema_hash(f_names):
        raise ValueError("Feature schema hash mismatch against payload")
    if expected_feature_names is not None and f_names != list(
        expected_feature_names
    ):
        raise ValueError("Feature ordering/schema mismatch")

    g_info = payload["gate"]
    gate = AbstentionGate(
        config,
        requires_insulin=bool(g_info["requires_insulin"]),
        max_width_mgdl=g_info["max_width_mgdl"],
    )
    gate.ood_col_indices = list(g_info["ood_col_indices"])
    gate.train_median = np.asarray(g_info["train_median"], dtype=np.float64)
    gate.train_scale = np.asarray(g_info["train_scale"], dtype=np.float64)
    return LoadedFrozenBundle(payload, gate)


def load_lightgbm_bundle(
    art_path: str | Path, man_path: str | Path, config: Any
) -> LoadedFrozenBundle:
    """Backward-compatible alias for load_frozen_bundle."""
    return load_frozen_bundle(art_path, man_path, config)


def dict_fingerprint(data: dict[str, Any]) -> str:
    """Return stable SHA-256 prefix for config/manifest dictionaries."""
    raw = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
