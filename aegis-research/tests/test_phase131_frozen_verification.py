"""Phase 1.31 & 2AB: Frozen representation & boundary verification tests."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pytest
import numpy as np

from ml_research.phase120.freeze_and_registry import (
    TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
    verify_research_freeze,
)
from ml_research.phase18.masking import mask_unobserved_treatments
from ml_research.phase129.structural_audit import (
    EXTENDED_72_FEATURE_NAMES,
    SHORT_44_FEATURE_NAMES,
)
from ml_research.phase131.frozen_verification import (
    audit_integrated_masking_boundary,
    audit_short_horizon_contracts,
    verify_206_booster_bounds,
    verify_exact_schema_equality,
)

AEGIS_ROOT = Path(__file__).resolve().parents[1]


def test_phase130_v2_and_phase129_v1_schemas_clean_checkout() -> None:
    s129 = json.loads(
        (
            AEGIS_ROOT / "native_reference_kit/phase129_v1/structural_spec.json"
        ).read_text(encoding="utf-8")
    )
    s130 = json.loads(
        (
            AEGIS_ROOT / "native_reference_kit/phase130_v2/structural_spec.json"
        ).read_text(encoding="utf-8")
    )
    assert s129["short_horizon_44"]["feature_names"] == list(
        SHORT_44_FEATURE_NAMES
    )
    assert s130["shortNames"] == list(SHORT_44_FEATURE_NAMES)
    assert s129["extended_72"]["feature_names"] == list(
        EXTENDED_72_FEATURE_NAMES
    )
    assert s130["extendedNames"] == list(EXTENDED_72_FEATURE_NAMES)
    assert s130["sequenceNames"] == [
        c["name"] for c in s129["contextual_lstm"]["channels"]
    ]


def test_integrated_masking_boundary_synthetic() -> None:
    res = audit_integrated_masking_boundary()
    assert res["python_masks_iob_when_cov_lt_2"] is True
    assert res["python_masks_meal_when_carb_age_ge_998"] is True
    assert res["swift_caller_must_invoke_maskPrepared_first"] is True


def test_public_prepared_rows_and_dependency_receipts() -> None:
    root = AEGIS_ROOT / "native_reference_kit/phase130_v2"
    spec = json.loads((root / "structural_spec.json").read_bytes())
    for filename, receipt in spec["fixtures"].items():
        data = (root / filename).read_bytes()
        assert b"\r\n" not in data
        assert hashlib.sha256(data).hexdigest() == receipt
    pre = json.loads((root / "preprocessing.json").read_bytes())
    prepared = np.array(pre["prepared"], dtype=np.float64)
    expected = np.array(pre["masked"], dtype=np.float64)
    np.testing.assert_array_equal(mask_unobserved_treatments(prepared, spec["extendedNames"]), expected)
    short = json.loads((root / "models.json").read_bytes())["short"]
    dependencies = json.loads((root / "short_dependencies_v1.json").read_bytes())
    assert dependencies == [
        {"artifactIdentity": model["identity"], "requiresInsulin": False} for model in short
    ]


def test_frozen_schemas_206_boosters_and_short_gates() -> None:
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

    eq = verify_exact_schema_equality(AEGIS_ROOT)
    assert eq["exact_equality_verified"] is True
    assert eq["contradictions"] == []
    assert eq["checked_boosters_feature_names"] == 206

    bnds = verify_206_booster_bounds(AEGIS_ROOT)
    assert bnds["total_boosters_checked"] == 206
    assert bnds["all_within_lightweight_limits"] is True
    assert bnds["all_finite_params"] is True
    assert bnds["any_linear_leaves"] is False
    assert bnds["any_categorical_splits"] is False

    sh = audit_short_horizon_contracts(AEGIS_ROOT)
    assert len(sh["bundles"]) == 4
    assert sh["all_requires_insulin_false"] is True
