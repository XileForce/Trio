"""Phase 1.29 & 2Z: Sanitized native reference kit & structural audit tests."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest

from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.phase18.sequence_builder import IndexedSequenceBuilder
from ml_research.phase120.freeze_and_registry import (
    TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
    verify_research_freeze,
)
from ml_research.phase129.reference_kit_builder import (
    KIT_FILES,
    _empty_tables,
    validate_sanitized_kit,
)
from ml_research.phase129.structural_audit import (
    inspect_retained_boosters,
    run_wave5_audits,
)

AEGIS_ROOT = Path(__file__).resolve().parents[1]
KIT_DIR = AEGIS_ROOT / "native_reference_kit/phase129_v1"


def test_sanitized_kit_passes_privacy_and_allowlist(tmp_path: Path) -> None:
    res = validate_sanitized_kit(KIT_DIR)
    assert res["validated"] is True
    assert tuple(res["files"]) == KIT_FILES

    # Negative test: forbidden key rejected
    bad_dir = tmp_path / "bad_kit"
    bad_dir.mkdir()
    for fname in KIT_FILES:
        (bad_dir / fname).write_text(
            (KIT_DIR / fname).read_text(encoding="utf-8"), encoding="utf-8"
        )
    comp = json.loads(
        (bad_dir / "composition_fixtures.json").read_text(encoding="utf-8")
    )
    comp["offsets"] = [1.0] * 48
    (bad_dir / "composition_fixtures.json").write_text(
        json.dumps(comp), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Forbidden private key 'offsets'"):
        validate_sanitized_kit(bad_dir)


def test_structural_spec_schemas_clean_checkout() -> None:
    spec = json.loads(
        (KIT_DIR / "structural_spec.json").read_text(encoding="utf-8")
    )
    assert len(spec["short_horizon_44"]["feature_names"]) == 44
    assert len(spec["extended_72"]["feature_names"]) == 72
    assert len(spec["extended_72"]["conditioned_input_names"]) == 73
    assert len(spec["extended_72"]["residual_input_names"]) == 46
    assert len(spec["contextual_lstm"]["channels"]) == 19
    assert spec["contextual_lstm"]["packed_width"] == 38
    assert spec["contextual_lstm"]["parameter_count"] == 31177
    assert len(spec["preprocessing_72_matrix"]) == 72
    assert spec["representation_requirements"]["decision_types"] == ["<="]
    assert (
        spec["representation_requirements"]["has_categorical_splits"] is False
    )
    assert spec["representation_requirements"]["has_linear_leaves"] is False


def test_preprocessing_fixtures_reproducible_without_private_data() -> None:
    fix = json.loads(
        (KIT_DIR / "preprocessing_fixtures.json").read_text(encoding="utf-8")
    )
    tbl = _empty_tables()
    for r in fix["synthetic_inputs"]["cgm_rows"]:
        for k in tbl["cgm"]:
            tbl["cgm"][k].append(r[k])
            tbl["cgm_canonical"][k].append(r[k])
        for k in tbl["cgm_raw"]:
            tbl["cgm_raw"][k].append(r[k])
    for wr in fix["synthetic_inputs"]["wearable_rows"]:
        for k in tbl["wearables"]:
            tbl["wearables"][k].append(wr[k])

    origins = np.array(fix["synthetic_inputs"]["origins_utc"], dtype=np.int64)
    mat, names, _ = build_feature_matrix(tbl, origins, Phase1Config())
    assert names == fix["expected_feature_names"]
    exp = np.array(
        [
            [np.nan if x is None else float(x) for x in row]
            for row in fix["expected_feature_matrix"]
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(mat, exp, rtol=1e-6, atol=1e-6, equal_nan=True)

    seq = IndexedSequenceBuilder(tbl).build(
        origins[:2], contract="contextual", context_len=288
    )
    assert list(seq.channel_names) == fix["expected_context_channel_names"]
    assert list(seq.values.shape) == fix["expected_context_shape"]


def test_model_representation_fixtures_match_lightgbm() -> None:
    fix = json.loads(
        (KIT_DIR / "model_representation_fixtures.json").read_text(
            encoding="utf-8"
        )
    )
    for case in fix["cases"]:
        b = lgb.Booster(model_str=case["synthetic_booster_text"])
        x = np.array(
            [
                [np.nan if v is None else float(v) for v in row]
                for row in case["probe_inputs"]
            ],
            dtype=np.float32,
        )
        preds = b.predict(x)
        np.testing.assert_allclose(
            preds, np.array(case["expected_predictions"]), atol=1e-6
        )


def test_composition_fixtures_arithmetic() -> None:
    fix = json.loads(
        (KIT_DIR / "composition_fixtures.json").read_text(encoding="utf-8")
    )
    vc = fix["valid_cases"]
    broad = np.array(vc["broad_point"])
    recent = np.array(vc["recent_point"])
    w = np.array(vc["parent_blend_weights"])
    parent = w[:, 0] * broad + w[:, 1] * recent
    np.testing.assert_allclose(parent, np.array(vc["expected_parent"]))
    raw_eq = 0.5 * parent + 0.5 * np.array(vc["contextual_lstm_median"])
    np.testing.assert_allclose(raw_eq, np.array(vc["expected_raw_equal"]))
    cal_pt = raw_eq + np.array(vc["synthetic_offsets"])
    np.testing.assert_allclose(
        cal_pt, np.array(vc["expected_calibrated_point"])
    )
    err_hat = max(vc["method_c_a"] + vc["method_c_b"] * abs(122.0 - 118.0), 1.0)
    assert err_hat == vc["expected_method_c_err_hat"]
    assert err_hat * vc["method_c_q"] == vc["expected_method_c_half_width"]


def test_local_frozen_boosters_and_wave5_audits() -> None:
    freeze_p = (
        AEGIS_ROOT
        / "data_local/reports/phase120_research_freeze_manifest_private.json"
    )
    if not freeze_p.is_file():
        pytest.skip("Workspace frozen models not present")

    fv = verify_research_freeze(AEGIS_ROOT, verify_epoch_tree=True)
    assert fv["verified"] is True
    assert (
        fv["freeze_receipt_sha256"] == TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
    )

    boosters = inspect_retained_boosters(AEGIS_ROOT)
    for info in boosters.values():
        assert info["decision_types"] == ["<="]
        assert info["has_categorical_splits"] is False
        assert info["has_linear_leaves"] is False

    w5 = run_wave5_audits(AEGIS_ROOT, n_origins=32)
    for g_audit in w5["batch_availability_audit"].values():
        assert g_audit["affected_cells_full_vs_b8"] == 0
        assert g_audit["affected_cells_full_vs_b1"] == 0
    cv = w5["calibration_composition_validity"]
    assert all(
        cv[k] is True
        for k in (
            "broad_weights_valid",
            "recent_weights_valid",
            "parent_blend_valid",
            "calibration_offsets_finite",
            "calibration_floor_positive",
            "method_c_finite_and_valid",
        )
    )
    ii = w5["restoration_input_identity"]
    assert ii["feature_builder_matches_broad"] is True
    assert ii["feature_builder_matches_recent"] is True
    assert ii["sequence_builder_matches_sidecar"] is True
