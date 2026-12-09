"""Phase 1.7 native export and raw-archive LightGBM parity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ml_research.mobile_export.chronos_recheck import (
    recheck_chronos_mobile_conversion,
)
from ml_research.mobile_export.selected_lstm_export import (
    ARCHITECTURE_ID,
    CONTEXT,
    HORIZON,
    PUBLISHED_WEIGHT_SHA256,
    TARGET_CENTER,
    TARGET_SCALE,
    example_features,
    onnx_runtime_missing,
    scaling_sidecar,
    selected_lstm_spec,
    synthetic_lstm,
    synthetic_weight_sha256,
)
from ml_research.phase17.native_contextual import (
    FEATURE_NAMES,
    features_at,
    max_abs_against_research,
)
from ml_research.phase17.raw_trajectory import (
    SCHEMA_VERSION,
    build_synthetic_archive,
    score_trajectory,
    shared_fixture_paths,
)
from ml_research.phase17.sequence_contract import CONTEXTUAL_CHANNELS
from ml_research.phase17.typed_channels import parameter_count

_REPO = Path(__file__).resolve().parents[2]


def test_selected_lstm_contract_uses_published_scales() -> None:
    spec = selected_lstm_spec()
    assert spec.context_length == CONTEXT
    assert spec.n_channels == 19
    assert spec.hidden == 64
    assert spec.n_layers == 1
    assert spec.horizon == HORIZON
    assert parameter_count(spec) == 31177
    sidecar = scaling_sidecar()
    assert sidecar["scales_reestimated"] is False
    assert sidecar["input_shape"] == ["batch", 288, 38]
    assert sidecar["output_shape"] == ["batch", 48, 3]
    assert sidecar["target_center"] == TARGET_CENTER
    assert sidecar["target_scale"] == TARGET_SCALE
    assert (
        sidecar["published_weight_sha256_not_used"] == PUBLISHED_WEIGHT_SHA256
    )
    assert [row["name"] for row in sidecar["channels"]] == list(
        CONTEXTUAL_CHANNELS
    )
    assert len(sidecar["channels"]) == 19
    sleep = next(row for row in sidecar["channels"] if row["name"] == "sleep")
    assert sleep["center"] == 0.0
    assert sleep["scale"] == 1.0
    assert sleep["method"] == "zscore"
    model = synthetic_lstm()
    assert synthetic_weight_sha256(model) != PUBLISHED_WEIGHT_SHA256
    features = example_features(2)
    assert tuple(features.shape) == (2, 288, 38)
    with torch.no_grad():
        output = model(features)
    assert tuple(output.shape) == (2, 48, 3)
    assert model.architecture_id == ARCHITECTURE_ID


def test_selected_lstm_export_or_explicit_block(tmp_path: Path) -> None:
    from ml_research.mobile_export.selected_lstm_export import (
        export_selected_contextual_lstm,
    )

    report = export_selected_contextual_lstm(tmp_path)
    assert report["iphone_compatibility_claimed"] is False
    assert report["architecture_id"] == ARCHITECTURE_ID
    assert report["context_length"] == 288
    if onnx_runtime_missing():
        assert report["status"] == "BLOCKED"
        assert report["ok"] is False
        pytest.skip(
            "BLOCKED: ONNX conversion packages are not installed. "
            "This is not a pass."
        )
    assert report["status"] == "MEASURED"
    assert report["parameters"] == 31177
    assert report["rejected_context_length"] == 144
    assert report["packed_width"] == 38
    assert report["observation_masks"] == 19
    assert report["contract"]["parameters"] == 31177
    assert report["onnx"]["input_dims"][1:] == [288, 38]
    assert report["onnx"]["onnxruntime_max_abs"] < 1e-5
    assert report["onnx"]["onnxruntime_batch2_max_abs"] < 1e-5
    assert report["output_shape"] == [1, 48, 3]
    assert report["batch2_output_shape"] == [2, 48, 3]
    assert report["native_execution"] == "NATIVE_VALIDATION_REQUIRED"
    assert report["fp16_numerical_parity"] == "NATIVE_VALIDATION_REQUIRED"
    failures = report["onnx"]["load_failures"]
    assert failures["bad_input_shape_fails"] is True
    assert failures["rejected_context_144_fails"] is True
    assert failures["truncated_fails"] is True
    assert failures["corrupted_fails_or_changes"] is True
    assert failures["missing_external_data_fails"] is True
    assert failures["truncated_external_data_fails"] is True
    assert report["cpu_latency"]["cold_initialization_seconds"] >= 0.0
    assert report["cpu_latency"]["warm_inference_seconds"] >= 0.0
    assert (
        report["onnx"]["complete_package_bytes"]
        > report["onnx"]["embedded_bytes"]
    )
    coreml = report["coreml"]
    assert coreml["outcome"] == "NATIVE_VALIDATION_REQUIRED"
    assert coreml["fp16_numerical_parity"] == "NATIVE_VALIDATION_REQUIRED"
    assert coreml["native_execution"] == "NATIVE_VALIDATION_REQUIRED"
    produced = all(
        coreml[precision].get("ok") is True for precision in ("fp32", "fp16")
    )
    if produced:
        for precision in ("fp32", "fp16"):
            package = coreml[precision]
            assert package["truncated_spec_load_fails"] is True
            assert package["missing_package_load_fails"] is True
            assert package["stages"]["native_executed"] is False
            assert package["bytes"] > 0
    else:
        assert (
            coreml["fp32"].get("stages", {}).get("native_executed") is not True
        )
        assert (
            coreml["fp16"].get("stages", {}).get("native_executed") is not True
        )


def test_raw_archive_matches_research_features_and_native_evaluator() -> None:
    research, swift = shared_fixture_paths(_REPO)
    payload_bytes = research.read_bytes()
    assert payload_bytes == swift.read_bytes()
    assert (
        hashlib.sha256(payload_bytes).hexdigest()
        == hashlib.sha256(swift.read_bytes()).hexdigest()
    )
    document = json.loads(payload_bytes)
    assert document["schema_version"] == SCHEMA_VERSION
    assert document["feature_names"] == list(FEATURE_NAMES)
    assert document["prohibited_for_treatment"] is True
    origins = np.asarray(
        [case["origin_utc"] for case in document["cases"]], dtype=np.int64
    )
    gap = max_abs_against_research(document["archive"], origins)
    assert gap == 0.0
    for case in document["cases"]:
        row = features_at(document["archive"], int(case["origin_utc"]))
        assert (
            np.max(np.abs(row - np.asarray(case["expected_features"]))) == 0.0
        )
        scored = score_trajectory(
            document["independent"],
            document["conditioned"],
            document["residual"],
            document["ensemble_weights"],
            case["expected_features"],
            document["feature_names"],
        )
        assert len(scored) == 48
        assert (
            np.max(
                np.abs(
                    np.asarray(scored) - np.asarray(case["expected_trajectory"])
                )
            )
            == 0.0
        )
    probe = document["leak_probe"]
    hidden = features_at(document["leak_archive"], int(probe["origin_utc"]))
    assert float(hidden[0]) == probe["causal_bg_now"]
    assert float(hidden[0]) != 999.0
    revealed = build_synthetic_archive(leak_event=None)
    event = int(probe["event_utc"])
    revealed["cgm"] = [
        row for row in revealed["cgm"] if int(row["event_utc"]) != event
    ]
    revealed["cgm"].append(
        {
            "event_utc": event,
            "available_utc": event,
            "glucose_mgdl": 999.0,
            "local_hour": (event % 86400) / 3600.0,
            "day_of_week": int((event // 86400 + 4) % 7),
        }
    )
    assert features_at(revealed, int(probe["origin_utc"]))[0] == 999.0


def test_chronos_mobile_conversion_stays_blocked() -> None:
    report = recheck_chronos_mobile_conversion()
    assert report["chronos2_small"] == "MOBILE_EXPORT_BLOCKED"
    assert report["chronos3_mini"] == "MOBILE_EXPORT_BLOCKED"
    assert report["outcome"] == "MOBILE_EXPORT_BLOCKED"
    assert report["full_checkpoint_converted"] is False
    assert report["iphone_compatibility_claimed"] is False
    assert "chronos3_mini" in report["not_exported"]
    assert "lstm_typed_step_v1" in report["selected_ensemble_members"]
    assert "patchtst_typed_channel_mha_v1" in report["not_exported"]
    if report["probe_status"] == "BLOCKED":
        assert report["blocker_unchanged"] is True
