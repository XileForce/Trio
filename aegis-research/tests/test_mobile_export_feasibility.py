"""Mobile export checks.

Conversion tests skip with an explicit BLOCKED reason when optional
packages are absent. That skip is not a pass. The lightweight JSON
exporter and the golden fixtures run with none of those packages.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from ml_research.mobile_export.conversion_status import (
    missing_conversion_packages,
)
from ml_research.mobile_export.lightweight_contract import (
    evaluate_lightweight,
    evaluate_rows,
    evaluate_tree,
    validate_lightweight,
)
from ml_research.mobile_export.lightweight_export import (
    export_lightgbm_direct,
    export_lightgbm_hybrid,
    export_ridge_ar,
)
from ml_research.models import (
    LightGBMForecaster,
    ResidualOverStatisticalModel,
    RidgeARModel,
)

_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "lightweight_golden_fixtures_v1.json"
)
_EXPORT_ROOT = Path(__file__).resolve().parents[1]
_LIGHTWEIGHT_SOURCES = (
    _EXPORT_ROOT / "ml_research" / "mobile_export" / "lightweight_contract.py",
    _EXPORT_ROOT / "ml_research" / "mobile_export" / "lightweight_export.py",
    _EXPORT_ROOT / "ml_research" / "mobile_export" / "lightweight_compiled.py",
    _EXPORT_ROOT / "ml_research" / "mobile_export" / "lightweight_fixtures.py",
)
_MALFORMED = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "lightweight_malformed_fixtures_v1.json"
)
_MANIFEST = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "lightweight_fixtures_manifest_v1.json"
)
_WEIGHTS = (
    Path(__file__).resolve().parents[1]
    / "models_local"
    / "chronos-3-mini"
    / "model.safetensors"
)
_PARITY = 1e-12


def _skip_if_conversion_blocked() -> None:
    missing = missing_conversion_packages()
    if missing:
        pytest.skip(
            "BLOCKED: optional conversion packages are not installed "
            f"({', '.join(missing)}). This is not a pass."
        )


def _gap(left: float, right: float) -> float:
    return abs(float(left) - float(right))


def test_lightgbm_direct_and_hybrid_export(tmp_path: Path) -> None:
    """ONNX matches Direct and Hybrid heads; Core ML sklearn does not."""
    _skip_if_conversion_blocked()
    from ml_research.mobile_export.lightgbm_mobile import (
        run_lightgbm_export_feasibility,
    )

    report = run_lightgbm_export_feasibility(tmp_path)
    assert report["status"] == "MEASURED"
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


def test_chronos_fixed_shape_parity_and_export_attempt(tmp_path: Path) -> None:
    """Eager parity holds, and export attempts record real blockers."""
    if not _WEIGHTS.is_file():
        pytest.skip("Pinned Chronos-3 Mini weights are not in models_local")
    _skip_if_conversion_blocked()
    from ml_research.foundation.chronos3 import CHRONOS3_MINI_WEIGHTS_SHA256
    from ml_research.mobile_export.chronos_pathways import (
        run_chronos_export_feasibility,
    )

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


def test_missing_conversion_packages_are_blocked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Hiding the converters must not become a successful export."""
    import importlib.util

    real = importlib.util.find_spec

    def hidden(name: str, package: str | None = None) -> object:
        root = name.split(".", 1)[0]
        if root in {
            "coremltools",
            "onnx",
            "onnxruntime",
            "onnxmltools",
            "skl2onnx",
        }:
            return None
        return real(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", hidden)
    from ml_research.mobile_export.lightgbm_mobile import (
        run_lightgbm_export_feasibility,
    )
    from ml_research.mobile_export.sequence_feasibility import (
        run_sequence_export_feasibility,
    )

    lightgbm_report = run_lightgbm_export_feasibility(tmp_path / "lgb")
    sequence_report = run_sequence_export_feasibility(tmp_path / "seq")
    for report in (lightgbm_report, sequence_report):
        assert report["status"] == "BLOCKED"
        assert report["ok"] is False
        assert report["iphone_compatibility_claimed"] is False
        assert "coremltools" in report["missing_packages"]
        assert "BLOCKED" in report["reason"]
        assert (
            report.get("direct", {}).get("heads", {}).get("point", {}).get("ok")
            is not True
        )


def test_lightweight_sources_do_not_import_conversion_packages() -> None:
    """The JSON path has to stay usable with zero conversion packages."""
    forbidden = {
        "onnx",
        "onnxruntime",
        "coremltools",
        "onnxmltools",
        "skl2onnx",
    }
    for path in _LIGHTWEIGHT_SOURCES:
        tree = ast.parse(path.read_text())
        modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(
                    alias.name.split(".", 1)[0] for alias in node.names
                )
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module.split(".", 1)[0])
        assert modules.isdisjoint(forbidden)


def _fit_synthetic() -> tuple[np.ndarray, list[str], dict[str, object]]:
    rng = np.random.default_rng(21)
    rows = 500
    bg = rng.normal(130.0, 12.0, rows)
    matrix = np.column_stack(
        [
            bg,
            bg + rng.normal(0.0, 3.0, rows),
            rng.normal(0.0, 1.0, rows),
            rng.normal(70.0, 5.0, rows),
        ]
    )
    matrix = np.asarray(np.asarray(matrix, dtype=np.float32), dtype=np.float64)
    matrix[rng.random(matrix.shape) < 0.08] = np.nan
    target = 0.8 * np.nan_to_num(matrix[:, 0]) + rng.normal(0.0, 1.0, rows)
    names = ["bg_now", "bg_lag_1", "bg_roc_15m", "hr"]
    train = matrix[:400]
    y_train = target[:400]
    fitted = {
        "ridge_ar": RidgeARModel(alpha=10.0).fit(train, y_train),
        "lightgbm_direct": LightGBMForecaster(
            "LightGBM_Direct", n_estimators=10, num_leaves=7
        ).fit(train, y_train),
        "lightgbm_hybrid_ridge": ResidualOverStatisticalModel(
            n_estimators=8
        ).fit(train, y_train),
    }
    return matrix[400:], names, fitted


def test_lightweight_matches_research_classes() -> None:
    """Evaluator parity against Ridge and LightGBM, including missing rows."""
    holdout, names, fitted = _fit_synthetic()
    ridge = export_ridge_ar(
        fitted["ridge_ar"],
        model_id="live-ridge",
        horizon_minutes=60,
        feature_names=names,
        abstention=None,
    )
    direct = export_lightgbm_direct(
        fitted["lightgbm_direct"],
        holdout,
        model_id="live-direct",
        horizon_minutes=60,
        feature_names=names,
        calibration=None,
        abstention=None,
    )
    hybrid = export_lightgbm_hybrid(
        fitted["lightgbm_hybrid_ridge"],
        holdout,
        model_id="live-hybrid",
        horizon_minutes=60,
        feature_names=names,
        calibration={
            "method": "none",
            "q_hat": None,
            "lower_offset": 0.0,
            "upper_offset": 0.0,
        },
        abstention=None,
    )
    artifacts = {
        "ridge_ar": ridge,
        "lightgbm_direct": direct,
        "lightgbm_hybrid_ridge": hybrid,
    }
    flags = {
        bool(node["default_left"])
        for tree in direct["trees"]["trees"]
        for node in tree["nodes"]
        if not node["is_leaf"] and node["missing_type"] == "NaN"
    }
    assert flags
    # Both directions are pinned in the golden branch probes. This live
    # fit only has to contain a real NaN branch and match the library.
    for family, artifact in artifacts.items():
        outputs = evaluate_rows(artifact, holdout)
        point, low, high = fitted[family].predict_quantiles(holdout)
        for index, output in enumerate(outputs):
            assert output["abstained"] is False
            assert _gap(output["point"], point[index]) < _PARITY
            assert _gap(output["q05"], low[index]) < _PARITY
            assert _gap(output["q95"], high[index]) < _PARITY


def test_zero_as_missing_matches_lightgbm() -> None:
    """missing_type Zero uses the default branch for near-zero values."""
    rng = np.random.default_rng(4)
    features = rng.normal(size=(300, 3))
    features[rng.random(features.shape) < 0.2] = 0.0
    target = features[:, 0] - 0.5 * features[:, 1]
    model = LightGBMForecaster(
        "zero",
        n_estimators=6,
        learning_rate=0.1,
        num_leaves=5,
    )
    for booster in (model.m_pt, model.m_lo, model.m_hi):
        booster.set_params(min_child_samples=5, zero_as_missing=True, n_jobs=1)
    model.fit(features, target)
    types: set[str] = set()

    def collect(node: dict) -> None:
        if "split_feature" not in node:
            return
        types.add(str(node["missing_type"]))
        collect(node["left_child"])
        collect(node["right_child"])

    for info in model.m_pt.booster_.dump_model()["tree_info"]:
        collect(info["tree_structure"])
    assert "Zero" in types
    exported = export_lightgbm_direct(
        model,
        features[:20],
        model_id="zero-as-missing",
        horizon_minutes=30,
        feature_names=["a", "b", "c"],
        calibration=None,
        abstention=None,
    )
    probe = features[:20].copy()
    probe[:, 0] = 0.0
    point, low, high = model.predict_quantiles(probe)
    outputs = evaluate_rows(exported, probe)
    for index, output in enumerate(outputs):
        assert _gap(output["point"], point[index]) < _PARITY
        assert _gap(output["q05"], low[index]) < _PARITY
        assert _gap(output["q95"], high[index]) < _PARITY


def test_golden_fixtures_match_evaluator_exactly() -> None:
    """Committed fixtures are the Swift parity contract."""
    document = json.loads(_FIXTURE.read_text())
    models = document["models"]
    assert set(models) == {
        "ridge_ar",
        "lightgbm_direct",
        "lightgbm_hybrid_ridge",
    }
    saw_abstain = False
    saw_missing = False
    saw_library = False
    for case in document["cases"]:
        output = evaluate_lightweight(
            models[case["model_family"]],
            case["features"],
            case.get("context"),
        )
        assert output["abstained"] is case["expected"]["abstained"]
        if output["abstained"]:
            saw_abstain = True
            assert output["point"] is None
            continue
        for key in ("point", "q05", "q95"):
            assert output[key] == case["expected"][key]
        if any(value is None for value in case["features"]):
            saw_missing = True
        if "library" in case:
            saw_library = True
            for key in ("point", "q05", "q95"):
                assert _gap(output[key], case["library"][key]) < _PARITY
    assert saw_abstain and saw_missing and saw_library
    directions = set()
    for probe in document["branch_probes"]:
        directions.add(probe["default_left"])
        model = models["lightgbm_direct"]
        tree = model["trees"]["trees"][int(probe["tree_index"])]
        start = int(probe["node_id"])
        assert (
            evaluate_tree(tree, probe["left_features"], start=start)
            == probe["expected_left_leaf"]
        )
        assert (
            evaluate_tree(tree, probe["right_features"], start=start)
            == probe["expected_right_leaf"]
        )
        assert (
            evaluate_tree(tree, probe["missing_features"], start=start)
            == probe["expected_missing_leaf"]
        )
        assert probe["expected_missing_leaf"] == (
            probe["expected_left_leaf"]
            if probe["default_left"]
            else probe["expected_right_leaf"]
        )
        assert probe["expected_left_leaf"] != probe["expected_right_leaf"]
    assert directions == {True, False}
    assert len(document["cases"]) == 30
    assert (
        document["incomplete_runtime_case"]["expected"][
            "research_runtime_completeness"
        ]
        == "incomplete_research_runtime"
    )
    assert document["incomplete_runtime_case"]["expected"]["abstained"] is False
    reasons = {
        case["expected"]["abstain_reason"]
        for case in document["abstention_cases"]
    }
    assert "unsupported_input_schema" in reasons
    assert "stale_data_freshness" in reasons
    assert "stale_observation" in reasons
    assert "ineligible_model_context" in reasons
    assert "ood_feature_value" in reasons
    assert "excessive_forecast_uncertainty" in reasons
    assert "incomplete_research_runtime" in reasons
    from ml_research.mobile_export.lightweight_compiled import (
        CompiledLightweightModel,
        benchmark_compiled_model,
    )

    realistic = document["realistic_scale"]
    compiled = CompiledLightweightModel(realistic["model"])
    for case in realistic["cases"]:
        got = compiled.evaluate(case["features"], realistic["context"])
        assert got["point"] == case["expected"]["point"]
        assert got["q05"] == case["expected"]["q05"]
        assert got["q95"] == case["expected"]["q95"]
    bench = benchmark_compiled_model(
        realistic["model"],
        [case["features"] for case in realistic["cases"]],
        realistic["context"],
    )
    assert bench["parity_max_abs"] <= _PARITY
    assert bench["batch_rows"] == 48
    assert bench["peak_bytes"] > 0
    assert realistic["horizon_indexes"] == {
        "15": 2,
        "30": 5,
        "60": 11,
        "120": 23,
    }


def test_malformed_lightweight_artifacts_are_rejected() -> None:
    """The bounded contract rejects unsupported or corrupt documents."""
    document = json.loads(_FIXTURE.read_text())
    good = document["models"]["ridge_ar"]
    validate_lightweight(good)
    broken = json.loads(json.dumps(good))
    broken["schema_version"] = "aegis.lightweight_model.v0"
    with pytest.raises(ValueError, match="schema_version"):
        validate_lightweight(broken)
    broken = json.loads(json.dumps(good))
    broken["ridge"]["coefficients"] = broken["ridge"]["coefficients"][:-1]
    broken.pop("integrity_sha256")
    from ml_research.mobile_export.lightweight_contract import with_integrity

    broken = with_integrity(broken)
    with pytest.raises(ValueError, match="coefficients"):
        validate_lightweight(broken)
    direct = json.loads(json.dumps(document["models"]["lightgbm_direct"]))
    node = direct["trees"]["trees"][0]["nodes"][0]
    assert node["is_leaf"] is False
    node["left_child"] = 0
    node["right_child"] = 0
    direct.pop("integrity_sha256")
    direct = with_integrity(direct)
    with pytest.raises(ValueError, match="cycle"):
        evaluate_lightweight(direct, document["cases"][0]["features"])
    direct = json.loads(json.dumps(document["models"]["lightgbm_direct"]))
    direct["integrity_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="integrity"):
        validate_lightweight(direct)


def test_sequence_and_chronos_probe(tmp_path: Path) -> None:
    """Compact exports and the time-boxed Chronos probe stay honest."""
    from ml_research.mobile_export.chronos_conversion import (
        run_chronos_conversion_probe,
    )

    probe = run_chronos_conversion_probe(tmp_path / "probe")
    assert probe["outcome"] == "MOBILE_EXPORT_BLOCKED"
    assert probe["iphone_compatibility_claimed"] is False
    assert probe["full_checkpoint_converted"] is False
    assert probe["contracts"]["cgm_24h"]["context_steps"] == 288
    assert probe["contracts"]["contextual_7d"]["context_steps"] == 2016
    numbers = probe["asinh_numerical"]
    assert (
        numbers["float32_grid"]["max_abs"]
        > numbers["stable_sign_log"]["max_abs"]
    )
    assert numbers["stable_sign_log"]["max_abs"] < 1e-5
    assert numbers["large_negative_overflows"] is True
    if "coremltools" in missing_conversion_packages():
        assert probe["status"] == "BLOCKED"
        assert probe["micro_ops"]["fixed_shape_rank2_pad"]["ok"] is False
    else:
        assert probe["micro_ops"]["fixed_shape_rank2_pad"]["ok"] is True
        assert probe["micro_ops"]["dynamic_rank2_pad"]["ok"] is False
        assert probe["micro_ops"]["asinh_log_sqrt_graph"]["ok"] is True

    _skip_if_conversion_blocked()
    from ml_research.mobile_export.sequence_feasibility import (
        run_sequence_export_feasibility,
    )
    from ml_research.mobile_export.tree_coreml import run_tree_ensemble_bypass

    report = run_sequence_export_feasibility(tmp_path / "sequence")
    assert report["status"] == "MEASURED"
    assert report["iphone_compatibility_claimed"] is False
    lstm = report["models"]["compact_lstm"]
    assert "LSTM" in lstm["onnx"]["operators"]
    assert lstm["onnx"]["opset"] == 18
    assert lstm["onnx"]["onnxruntime_parity"]["max_abs"] < 1e-5
    assert lstm["coreml"]["fp32"]["ok"] is True
    assert lstm["coreml"]["fp16"]["ok"] is True
    assert lstm["coreml"]["fp32"]["predict"]["ok"] is False
    assert lstm["coreml"]["fp32"]["fp16_parity"] is None
    assert lstm["outcome"] == "NATIVE_VALIDATION_REQUIRED"
    assert lstm["model_role"] == "preliminary_smoke"
    assert lstm["parameters"] == 484
    external = lstm["onnx"]["external_data"]["forced_external"]
    assert external["missing_file_fails"] is True
    assert external["corrupted_file_fails"] is True
    assert len(external["data_sha256"]) == 64
    assert external["total_package_bytes"] == (
        external["graph_bytes"] + external["data_bytes"]
    )
    assert lstm["coreml"]["fp32"]["stages"]["converted"] is True
    assert lstm["coreml"]["fp32"]["stages"]["compiled"] is False
    assert lstm["coreml"]["fp32"]["stages"]["native_executed"] is False
    assert lstm["coreml"]["fp32"]["stages"]["numerical_parity_verified"] == {
        "fp32": False,
        "fp16": False,
    }
    stock = report["models"]["patchtst_stock_encoder"]
    assert stock["onnx"]["ok"] is True
    assert stock["onnx"]["onnxruntime_parity"]["max_abs"] < 1e-5
    assert stock["coreml"]["fp32"]["ok"] is False
    assert stock["outcome"] == "MOBILE_EXPORT_BLOCKED"
    explicit = report["models"]["patchtst_explicit_attention"]
    assert "MatMul" in explicit["onnx"]["operators"]
    assert explicit["onnx"]["onnxruntime_parity"]["max_abs"] < 1e-5
    assert explicit["coreml"]["fp32"]["ok"] is True
    assert explicit["coreml"]["fp16"]["ok"] is True
    assert explicit["coreml"]["fp32"]["predict"]["ok"] is False
    assert explicit["outcome"] == "NATIVE_VALIDATION_REQUIRED"
    assert explicit["parameters"] == 2628
    assert explicit["not_a_trained_finalist"] is True
    ios = report["ios_onnxruntime"]
    assert ios["native_ios_execution"] is False
    assert ios["ios_framework_bytes"] is None
    assert ios["linux_cpu_package_bytes"] > 0
    document = json.loads(_FIXTURE.read_text())
    bypass = run_tree_ensemble_bypass(
        document["models"]["lightgbm_direct"],
        tmp_path / "trees",
        head="point",
    )
    assert bypass["ok"] is True
    assert bypass["missing_semantics_equivalent"] is False
    assert bypass["outcome"] == "NATIVE_VALIDATION_REQUIRED"
    assert bypass["iphone_compatibility_claimed"] is False
    assert bypass["spec_bytes"] > 0
    assert bypass["predict"]["executed"] is False


def test_malformed_fixtures_match_python_rejection() -> None:
    """Every Section A1 rejection class fails in the Python loader."""
    import hashlib

    from ml_research.mobile_export.lightweight_contract import (
        loads_lightweight,
    )
    from ml_research.mobile_export.lightweight_fixtures import (
        materialize_malformed_case,
    )

    document = json.loads(_MALFORMED.read_text())
    classes = {case["rejection_class"] for case in document["cases"]}
    assert classes == {
        "oversized_payload",
        "max_nodes_per_tree",
        "max_total_nodes",
        "max_tree_depth",
        "cycle",
        "unreachable_node",
        "invalid_split_operator",
        "categorical_split",
        "non_finite_parameter",
        "invalid_calibration",
        "bad_sha256",
        "treatment_claim",
    }
    manifest = json.loads(_MANIFEST.read_text())
    for name in (
        "lightweight_golden_fixtures_v1.json",
        "lightweight_malformed_fixtures_v1.json",
    ):
        path = _FIXTURE.parent / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert manifest["files"][name]["sha256"] == digest
        assert manifest["files"][name]["bytes"] == path.stat().st_size
    lock = json.loads(
        (_EXPORT_ROOT / "requirements-export.lock.json").read_text()
    )
    for package in (
        "torch",
        "numpy",
        "scipy",
        "lightgbm",
        "scikit-learn",
        "onnx",
        "onnxruntime",
        "coremltools",
        "protobuf",
    ):
        assert lock["packages"][package]
    assert lock["role"] == "optional_export_probe_not_the_research_environment"
    for case in document["cases"]:
        kind, value = materialize_malformed_case(case)
        with pytest.raises(ValueError, match=case["expect_message_contains"]):
            if kind == "bytes":
                loads_lightweight(value)
            else:
                validate_lightweight(value)


def test_wave2_finalists_are_not_the_smoke_nets(tmp_path: Path) -> None:
    """Selected PatchTST and LSTM shapes export with synthetic weights."""
    from ml_research.mobile_export.finalist_sequence import (
        ExplicitPatchTSTFinalist,
        LSTMCompactFinalist,
        run_selected_finalist_conversion,
    )

    patch = ExplicitPatchTSTFinalist()
    lstm = LSTMCompactFinalist()
    assert patch.context_length == 288
    assert patch.patch_size == 16
    assert patch.n_patches == 18
    assert patch.d_model == 32
    assert patch.depth == 2
    assert patch.n_heads == 4
    assert patch.d_head == 8
    assert patch.channel_independent is False
    assert patch.feature_count == 2
    assert patch.horizon_steps == 48
    assert lstm.context_length == 96
    assert lstm.hidden_size == 64
    assert lstm.num_layers == 2
    assert lstm.dropout == 0.0
    assert lstm.horizon_steps == 48
    assert sum(item.numel() for item in patch.parameters()) != 2628
    assert sum(item.numel() for item in lstm.parameters()) != 484
    _skip_if_conversion_blocked()
    report = run_selected_finalist_conversion(tmp_path / "finalists")
    assert report["status"] == "MEASURED"
    assert report["iphone_compatibility_claimed"] is False
    assert report["separated_from_preliminary_smoke"] is True
    assert report["chronos3_mini"] == "MOBILE_EXPORT_BLOCKED"
    for name, context in (
        ("patchtst_explicit_mha_v1", 288),
        ("lstm_compact", 96),
    ):
        body = report["models"][name]
        assert body["model_role"] == "wave2_trainable_finalist"
        assert body["weights"] == "synthetic"
        assert body["context_length"] == context
        assert body["feature_count"] == 2
        assert body["horizon_steps"] == 48
        assert body["quantile_levels"] == [0.05, 0.5, 0.95]
        assert body["output_shape"] == [1, 48, 3]
        assert body["outcome"] == "NATIVE_VALIDATION_REQUIRED"
        assert body["onnx"]["onnxruntime_parity_max_abs"] < 1e-4
        external = body["onnx"]["external_weights"]
        assert external["missing_file_fails"] is True
        assert external["corrupted_file_fails"] is True
        assert len(external["data_sha256"]) == 64
        assert body["onnx"]["total_package_bytes"] == (
            external["graph_bytes"] + external["data_bytes"]
        )
        assert body["cpu_latency"]["warm_seconds"] >= 0.0
        assert body["cpu_latency"]["peak_bytes"] > 0
        stages = body["coreml"]["fp32"]["stages"]
        assert stages["compiled"] is False
        assert stages["native_executed"] is False
        assert stages["numerical_parity_verified"]["fp32"] is False
        assert stages["numerical_parity_verified"]["fp16"] is False
        if name == "patchtst_explicit_mha_v1":
            assert "MatMul" in body["onnx"]["operators"]
            assert "LSTM" not in body["onnx"]["operators"]
        else:
            assert "LSTM" in body["onnx"]["operators"]
