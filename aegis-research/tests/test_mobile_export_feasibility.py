"""Real export-feasibility checks for Chronos-3 Mini and LightGBM.

Chronos checks load the pinned local checkpoint. They skip when that
file is absent so a checkout without weights still runs the LightGBM
checks. Nothing here claims iPhone compatibility.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ml_research.foundation.chronos3 import CHRONOS3_MINI_WEIGHTS_SHA256
from ml_research.mobile_export.chronos_pathways import (
    run_chronos_export_feasibility,
)
from ml_research.mobile_export.lightgbm_mobile import (
    run_lightgbm_export_feasibility,
)

_WEIGHTS = (
    Path(__file__).resolve().parents[1]
    / "models_local"
    / "chronos-3-mini"
    / "model.safetensors"
)


def test_lightgbm_direct_and_hybrid_export(tmp_path: Path) -> None:
    """ONNX matches Direct and Hybrid heads; Core ML sklearn does not."""
    report = run_lightgbm_export_feasibility(tmp_path)
    direct_point = report["direct"]["heads"]["point"]
    assert direct_point["ok"]
    assert direct_point["onnxruntime_parity"]["max_abs"] < 1e-5
    assert report["direct"]["crossing_holds"]
    for name in ("quantile_0.05", "quantile_0.95"):
        head = report["direct"]["heads"][name]
        assert head["ok"]
        assert head["onnxruntime_parity"]["max_abs"] < 1e-5

    hybrid = report["hybrid"]
    assert hybrid["crossing_holds"]
    assert hybrid["sum_matches_hybrid_point"]["max_abs"] < 1e-6
    assert hybrid["ridge_onnx"]["ok"]
    assert hybrid["ridge_onnx"]["parity_vs_ridge_point"]["max_abs"] < 1e-5
    for name in ("point", "quantile_0.05", "quantile_0.95"):
        head = hybrid["residual_heads"][name]
        assert head["ok"]
        assert head["onnxruntime_parity"]["max_abs"] < 1e-5

    coreml = report["coreml_sklearn"]
    assert coreml["lightgbm_converter_present"] is False
    assert coreml["direct_lgbm"]["ok"] is False
    assert coreml["hybrid_ridge"]["ok"] is False
    assert report["iphone_compatibility_claimed"] is False
    assert report["runtime"]["native_macos_mlmodel_execution"] is False


@pytest.mark.skipif(
    not _WEIGHTS.is_file(),
    reason="Pinned Chronos-3 Mini weights are not in models_local",
)
def test_chronos_fixed_shape_parity_and_export_attempt(tmp_path: Path) -> None:
    """Eager parity holds, and export attempts record real blockers."""
    report = run_chronos_export_feasibility(
        _WEIGHTS.parent,
        tmp_path,
        include_palettization=False,
    )
    assert report["load"]["ok"]
    assert report["weights_sha256"] == CHRONOS3_MINI_WEIGHTS_SHA256
    assert report["iphone_compatibility_claimed"] is False
    assert report["runtime"]["native_macos_mlmodel_execution"] is False
    parity = report["parity"]
    assert parity["core_single_forward"]["max_abs"] < 1e-4
    assert parity["research_default"]["max_abs"] < 1e-3
    assert parity["research_default_export_rewrite"]["max_abs"] < 1e-3
    assert parity["missing_nan_context"]["max_abs"] < 1e-3
    assert parity["explicit_attention_mask"]["max_abs"] < 1e-4
    assert parity["calendar_future_covariates"]["max_abs"] < 1e-3
    assert parity["past_only_plus_calendar"]["max_abs"] < 1e-3
    assert parity["covariate_changes_cgm_only_forecast"]["max_abs"] > 1e-3
    assert parity["aggregation_min"]["max_abs"] < 1e-3
    assert parity["context_72_not_multiple_of_16"]["max_abs"] < 1e-3
    assert parity["integer_snap"]["max_abs"] < 1e-3
    assert parity["research_forecaster_quantiles"]["max_abs"] < 1e-3
    assert parity["research_forecaster_all_nan_matches"] is True
    assert parity["pipeline_all_nan_is_zero"] is True
    exports = report["exports"]
    assert "torch_jit_trace" in exports
    assert "coreml_unmodified_graph" in exports
    assert exports["coreml_unmodified_graph"]["ok"] is False
    if exports["torch_jit_trace"]["ok"]:
        assert exports["torch_jit_trace"]["max_abs_vs_eager"] < 1e-3
    dynamo = exports["onnx_dynamo"]
    if dynamo["ok"]:
        assert dynamo["onnxruntime_parity"]["max_abs"] < 1e-3
