"""Tests for Phase 1.26 & 2W frozen portfolio audit & contract checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml_research.phase126.portfolio_and_contract_audit import (
    audit_freeze_and_inventory,
    audit_restoration_and_contracts,
)


def test_phase126_freeze_inventory_and_restoration_parity() -> None:
    aegis_root = Path(__file__).resolve().parents[1]
    freeze_p = (
        aegis_root
        / "data_local/reports/phase120_research_freeze_manifest_private.json"
    )
    if not freeze_p.is_file():
        pytest.skip("Workspace frozen models not present")

    inv = audit_freeze_and_inventory(aegis_root)
    assert inv["freeze_verified"] is True
    assert inv["receipt_matches_pinned"] is True
    assert inv["n_components"] == 11

    res = audit_restoration_and_contracts(aegis_root, n_origins=16)
    rest = res["restoration_32_origins"]
    for key in (
        "broad_lgbm",
        "recent_lgbm",
        "parent_lgbm",
        "contextual_lstm",
        "raw_ensemble",
        "calibrated_point",
        "calibrated_low",
        "calibrated_high",
    ):
        assert rest[key]["parity_ok"] is True
        assert rest[key]["mask_mismatches"] == 0
    mc_bounds = rest["method_c_bounds_validation"]
    assert mc_bounds["ordered_bounds"] is True
    assert mc_bounds["frozen_floor_positive"] is True
    assert (
        rest["method_c_historical_parity"]["status"]
        == "NO_HISTORICAL_REFERENCE_ARRAY_AVAILABLE"
    )

    con = res["contracts"]
    assert con["short_horizon_44"] == 44
    assert con["extended_parent_72"] == 72
    assert con["arm_b_direct_125"] == 125
    assert con["arm_c_bolus_132"] == 132
    assert con["bolus_addon_7_match"] is True
    assert con["bolus_addon_7_exact_order"] is True
    assert con["x_125_matches_arm_b"] is True
    assert con["lstm_context_length"] == 288
    assert con["lstm_n_channels"] == 19
    assert con["lstm_packed_width"] == 38
    assert con["lstm_parameters"] == 31177
    assert con["lstm_horizon_steps"] == 48

    sc = res["cached_scorecard_parity"]
    assert sc["scope"] == "scratch_reproducibility_replay"
    assert sc["bundle_completeness"] == "COMPLETE_VERIFIED_BUNDLE"
    assert sc["fits"] == 0
    assert sc["recalibrations"] == 0
    assert sc["inference_calls"] == 0
    assert sc["by_horizon_exact_match"] is True
    assert sc["uncertainty_exact_match"] is True

    arch = res["phase125_archive_compat"]
    assert arch["verified_count"] == 1
    assert arch["conflict_record_individually_valid"] is True
    assert arch["repeated_scenario_id_conflict_rejected"] is True
