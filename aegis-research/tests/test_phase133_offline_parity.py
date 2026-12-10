"""Phase 1.33 & 2AD: Owner-side offline parity, fixture & identity tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ml_research.phase120.freeze_and_registry import (
    TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
    verify_research_freeze,
)
from ml_research.phase133.offline_parity_audit import (
    NIST_SHA256_VECTORS,
    evaluate_synthetic_identity_binding_cases,
    run_phase133_parity_audit,
)

AEGIS_ROOT = Path(__file__).resolve().parents[1]


def test_windows_phase130_v2_fixture_byte_integrity() -> None:
    kdir = AEGIS_ROOT / "native_reference_kit/phase130_v2"
    spec = json.loads(
        (kdir / "structural_spec.json").read_text(encoding="utf-8")
    )
    for fname, exp in spec["fixtures"].items():
        actual = hashlib.sha256((kdir / fname).read_bytes()).hexdigest()
        assert actual == exp, f"{fname} SHA-256 mismatch on disk"


def test_nist_sha256_known_answer_vectors() -> None:
    for msg, exp in NIST_SHA256_VECTORS:
        assert hashlib.sha256(msg).hexdigest() == exp


def test_synthetic_graph_role_identity_binding_6_cases() -> None:
    res = evaluate_synthetic_identity_binding_cases()
    assert res["all_6_negative_cases_rejected"] is True
    assert len(res["cases"]) == 6


def test_local_frozen_32_origin_offline_parity() -> None:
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

    rep = run_phase133_parity_audit(
        AEGIS_ROOT, n_origins=32, run_sha256_bench=False
    )
    ext = rep["extended_parity_32_origins"]
    for key in (
        "broad_conditioned_batched_vs_loop",
        "recent_conditioned_batched_vs_loop",
        "broad_lgbm",
        "recent_lgbm",
        "parent_lgbm",
        "contextual_lstm",
        "raw_ensemble",
        "calibrated_point",
        "calibrated_low",
        "calibrated_high",
    ):
        assert ext[key]["parity_ok"] is True
        assert ext[key]["n_finite_both"] == 1536
        assert ext[key]["mask_mismatches"] == 0
    assert ext["method_c_bounds_validation"]["ordered_bounds"] is True
    assert ext["method_c_bounds_validation"]["valid_cells"] == 1536

    sh = rep["short_horizon_32_origins"]
    for key in ("phase1_3_30m", "phase1_3_60m", "phase1_5_30m", "phase1_5_60m"):
        assert sh[key]["n_valid"] > 0
        assert sh[key]["ordered_quantiles_ok"] is True
    assert (
        rep["independent_readiness"]["status"]
        == "READY_AWAITING_NEW_OBSERVATIONS"
    )
