"""Phase 1.53: Historical acceptance completeness & negative tests."""

from __future__ import annotations

import copy

from ml_research.phase147.personalized_historical_acceptance import (
    evaluate_historical_preparation_acceptance,
)
from tests.test_phase152_final_desktop_acceptance import _valid_summary


def test_absent_mismatch_fields_never_pass() -> None:
    base = _valid_summary()
    for section, key in (
        ("historical_features", "missingness_mismatches"),
        ("contextual_sequence", "raw_nan_mismatches"),
        ("treatment_boundary", "mask_prepared_mismatches_72cols"),
    ):
        cand = copy.deepcopy(base)
        del cand[section][key]
        res = evaluate_historical_preparation_acceptance(cand)
        assert res["status"] == "HISTORICAL_PREPARATION_FAIL", key


def test_negative_metrics_incomplete_cells_and_substituted_identities() -> None:
    base = _valid_summary()

    # Negative numerical metric rejected
    neg = copy.deepcopy(base)
    neg["historical_features"]["max_abs_diff"] = -1e-12
    assert (
        evaluate_historical_preparation_acceptance(neg)["status"]
        == "HISTORICAL_PREPARATION_FAIL"
    )

    # Incomplete available + missing cell accounting rejected
    inc = copy.deepcopy(base)
    inc["historical_features"]["missing_cells"] = 100
    assert (
        evaluate_historical_preparation_acceptance(inc)["status"]
        == "HISTORICAL_PREPARATION_FAIL"
    )

    # Substituted feature identity rejected (count stays 47)
    sub_f = copy.deepcopy(base)
    ids = list(sub_f["historical_features"]["supported_feature_identities"])
    ids[0] = "spoofed_feature"
    sub_f["historical_features"]["supported_feature_identities"] = ids
    assert (
        evaluate_historical_preparation_acceptance(sub_f)["status"]
        == "HISTORICAL_PREPARATION_FAIL"
    )

    # Substituted contextual channel identity rejected (count stays 19)
    sub_c = copy.deepcopy(base)
    ch = list(sub_c["contextual_sequence"]["channel_identities"])
    ch[0] = "spoofed_channel"
    sub_c["contextual_sequence"]["channel_identities"] = ch
    assert (
        evaluate_historical_preparation_acceptance(sub_c)["status"]
        == "HISTORICAL_PREPARATION_FAIL"
    )

    # Incomplete packed cell count rejected
    bad_pk = copy.deepcopy(base)
    bad_pk["contextual_sequence"]["packed_acceptance"]["total_cells"] = 100
    assert (
        evaluate_historical_preparation_acceptance(bad_pk)["status"]
        == "HISTORICAL_PREPARATION_FAIL"
    )
