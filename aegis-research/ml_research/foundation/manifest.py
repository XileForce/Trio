"""Frozen foundation-model manifest & local restoration verification."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from typing import Any

from ml_research.foundation.chronos3 import (
    CHRONOS3_MINI_REPO_ID,
    CHRONOS3_MINI_REVISION,
    CHRONOS3_MINI_WEIGHTS_SHA256,
)
from ml_research.manifest import current_git_commit
from ml_research.privacy import assert_private_output_path


def save_chronos_research_manifest(
    bundle_dir: str | Path,
    model_id: str,
    context_len: int,
    covariate_mode: str,
    horizons: list[int],
    quantile_levels: list[float],
    dtype_name: str,
    calibrator: Any | None = None,
    residual_meta: dict[str, Any] | None = None,
    ensemble_meta: dict[str, Any] | None = None,
    allow_public_synthetic: bool = False,
) -> Path:
    """Save frozen Chronos-3 Mini research manifest strictly to private dir."""
    bdir = assert_private_output_path(
        bundle_dir, allow_public_synthetic=allow_public_synthetic
    )
    bdir.mkdir(parents=True, exist_ok=True)
    man_path = bdir / f"{model_id}.chronos_manifest.json"
    deps = {}
    for pkg in ("chronos-forecasting", "torch", "transformers", "safetensors"):
        try:
            deps[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            deps[pkg] = "unknown"

    payload = {
        "manifest_version": "chronos3_research_v1",
        "model_id": model_id,
        "official_repo_id": CHRONOS3_MINI_REPO_ID,
        "checkpoint_revision": CHRONOS3_MINI_REVISION,
        "weights_sha256": CHRONOS3_MINI_WEIGHTS_SHA256,
        "code_commit": current_git_commit(),
        "dependency_versions": deps,
        "dtype": dtype_name,
        "context_length": context_len,
        "covariate_mode": covariate_mode,
        "horizons_min": horizons,
        "quantile_levels": quantile_levels,
        "cross_learning": False,
        "personal_calibration": (
            {
                "alpha": calibrator.alpha,
                "median_bias": calibrator.median_bias,
                "q_hat": calibrator.conformal.q_hat,
            }
            if calibrator is not None
            else None
        ),
        "residual_meta": residual_meta,
        "ensemble_meta": ensemble_meta,
        "intended_research_use": "offline_observational_research_only",
        "prohibited_for_treatment": True,
    }
    man_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return man_path


def load_chronos_research_manifest(man_path: str | Path) -> dict[str, Any]:
    """Validate Chronos-3 Mini research manifest integrity & safety flags."""
    data = json.loads(Path(man_path).read_text(encoding="utf-8"))
    if data.get("prohibited_for_treatment") is not True:
        raise ValueError("Chronos manifest prohibited_for_treatment != True")
    if data.get("cross_learning") is not False:
        raise ValueError("Chronos manifest cross_learning must be False")
    if data.get("weights_sha256") != CHRONOS3_MINI_WEIGHTS_SHA256:
        raise ValueError("Chronos checkpoint SHA-256 mismatch")
    return data
