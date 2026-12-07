"""Tests for InsulinHistoryQuality completeness and abstention gating."""

from __future__ import annotations

import numpy as np

from ml_research.calibration import AbstentionGate
from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.insulin_quality import (
    InsulinHistoryState,
    assess_insulin_history_at_cutoff,
)


def _empty_tables() -> dict:
    return {
        "cgm": {
            "event_utc": [0, 300, 600],
            "available_utc": [0, 300, 600],
            "glucose_mgdl": [110.0, 112.0, 114.0],
            "local_hour": [12.0, 12.1, 12.2],
            "day_of_week": [1, 1, 1],
            "is_tz_shift": [False, False, False],
            "is_post_gap_warmup": [False, False, False],
            "is_anomalous_jump": [False, False, False],
        },
        "insulin": {
            "start_utc": [],
            "end_utc": [],
            "available_utc": [],
            "units": [],
            "delivery_reason": [],
            "source_name": [],
            "is_suspend": [],
        },
        "meals": {
            "event_utc": [],
            "available_utc": [],
            "nutrient_type": [],
            "grams": [],
        },
        "manual_context": {
            "event_utc": [],
            "available_utc": [],
            "tag": [],
            "value": [],
        },
        "wearables": {
            "record_type": [],
            "start_utc": [],
            "end_utc": [],
            "available_utc": [],
            "value": [],
            "category": [],
        },
        "workouts": {
            "start_utc": [],
            "end_utc": [],
            "available_utc": [],
            "total_kcal": [],
        },
    }


def _make_basal(t0: int, n_steps: int, source: str = "Trio") -> dict:
    sts = [t0 + k * 300 for k in range(n_steps)]
    ens = [s + 300 for s in sts]
    return {
        "start_utc": sts,
        "end_utc": ens,
        "available_utc": list(sts),
        "units": [0.08] * n_steps,
        "delivery_reason": ["basal"] * n_steps,
        "source_name": [source] * n_steps,
        "is_suspend": [0] * n_steps,
    }


def test_complete_vs_partial_bolus_only_vs_missing_basal() -> None:
    """Continuous 6h basal -> COMPLETE; bolus-only or gaps -> PARTIAL."""
    t0 = 1_700_000_000
    cutoff = t0 + 6 * 3600

    # 1. Complete 6h history
    ins_ok = _make_basal(t0, 72)
    q_ok = assess_insulin_history_at_cutoff(cutoff, ins_ok, 360.0)
    assert q_ok.state == InsulinHistoryState.COMPLETE
    assert q_ok.basal_coverage_frac >= 0.99

    # 2. Single recent bolus with missing history -> MUST NOT be COMPLETE
    ins_bol = {
        "start_utc": [cutoff - 600],
        "end_utc": [cutoff - 600],
        "available_utc": [cutoff - 600],
        "units": [2.0],
        "delivery_reason": ["bolus"],
        "source_name": ["Trio"],
        "is_suspend": [0],
    }
    q_bol = assess_insulin_history_at_cutoff(cutoff, ins_bol, 360.0)
    assert q_bol.state == InsulinHistoryState.PARTIAL

    # 3. Multiple hours of missing basal data -> PARTIAL
    ins_gap = _make_basal(t0, 30)
    q_gap = assess_insulin_history_at_cutoff(cutoff, ins_gap, 360.0)
    assert q_gap.state == InsulinHistoryState.PARTIAL
    assert q_gap.longest_unexplained_gap_min >= 180.0


def test_confirmed_suspend_overlaps_duplicates_and_transition() -> None:
    """Verify suspend, overlapping/duplicate records, and Loop->Trio."""
    t0 = 1_700_000_000
    cutoff = t0 + 6 * 3600

    # 4. Confirmed 6h suspension
    ins_susp = {
        "start_utc": [t0],
        "end_utc": [cutoff],
        "available_utc": [t0],
        "units": [0.0],
        "delivery_reason": ["basal"],
        "source_name": ["Trio"],
        "is_suspend": [1],
    }
    q_susp = assess_insulin_history_at_cutoff(cutoff, ins_susp, 360.0)
    assert q_susp.state == InsulinHistoryState.CONFIRMED_NO_DELIVERY
    assert q_susp.has_confirmed_suspend

    # 5. Overlapping basal + duplicate + Loop->Trio transition
    ins_mix = _make_basal(t0, 72, source="Loop")
    ins_mix["source_name"][36:] = ["Trio"] * 36
    # Inject duplicate and overlapping segment
    ins_mix["start_utc"].append(t0 + 300)
    ins_mix["end_utc"].append(t0 + 600)
    ins_mix["available_utc"].append(t0 + 300)
    ins_mix["units"].append(0.08)
    ins_mix["delivery_reason"].append("basal")
    ins_mix["source_name"].append("Trio")
    ins_mix["is_suspend"].append(0)

    ins_mix["start_utc"].append(t0 + 400)
    ins_mix["end_utc"].append(t0 + 700)
    ins_mix["available_utc"].append(t0 + 400)
    ins_mix["units"].append(0.05)
    ins_mix["delivery_reason"].append("basal")
    ins_mix["source_name"].append("Trio")
    ins_mix["is_suspend"].append(0)

    order = sorted(
        range(len(ins_mix["start_utc"])), key=lambda k: ins_mix["start_utc"][k]
    )
    for k in ins_mix:
        ins_mix[k] = [ins_mix[k][i] for i in order]

    q_mix = assess_insulin_history_at_cutoff(cutoff, ins_mix, 360.0)
    assert q_mix.state == InsulinHistoryState.HIGH_ESTIMATED_COVERAGE
    assert q_mix.n_duplicates == 1
    assert q_mix.n_overlaps >= 1
    assert q_mix.has_source_transition


def test_late_arriving_insulin_and_abstention_gate_incomplete() -> None:
    """Late-arriving insulin makes history PARTIAL and triggers abstention."""
    t0 = 1_700_000_000
    cutoff = t0 + 6 * 3600
    tbl = _empty_tables()
    tbl["cgm"]["event_utc"] = [cutoff - 300, cutoff]
    tbl["cgm"]["available_utc"] = [cutoff - 300, cutoff]
    tbl["cgm"]["glucose_mgdl"] = [115.0, 118.0]
    tbl["cgm"]["local_hour"] = [12.0, 12.1]
    tbl["cgm"]["day_of_week"] = [1, 1]
    tbl["cgm"]["is_tz_shift"] = [False, False]
    tbl["cgm"]["is_post_gap_warmup"] = [False, False]
    tbl["cgm"]["is_anomalous_jump"] = [False, False]

    ins = _make_basal(t0, 72)
    # Last 2 hours arrive after cutoff
    for i in range(48, 72):
        ins["available_utc"][i] = cutoff + 600
    tbl["insulin"] = ins

    cfg = Phase1Config()
    x, names, _ = build_feature_matrix(
        tbl, np.array([cutoff], dtype=np.int64), cfg
    )
    gate = AbstentionGate(cfg, requires_insulin=True)
    ab, reasons = gate.evaluate(x, names)
    assert ab[0] is np.True_
    assert reasons[0] == "ABSTAIN_INCOMPLETE_INSULIN_HISTORY"


def test_confirmed_suspension_with_bolus_or_unknown_stream() -> None:
    """Confirmed suspension is NOT proof of zero total insulin if bolus>0."""
    from ml_research.insulin_quality import insulin_tolerance_sensitivity

    t0 = 1_700_000_000
    cutoff = t0 + 6 * 3600
    ins = _make_basal(t0, 72)
    ins["is_suspend"] = [1] * 72
    ins["units"] = [0.0] * 72

    q_no_bolus = assess_insulin_history_at_cutoff(
        cutoff, ins, 360.0, bolus_stream_known=True
    )
    assert q_no_bolus.state == InsulinHistoryState.CONFIRMED_SUSPENSION
    assert q_no_bolus.confirmed_zero_total_insulin is True

    q_unknown_bolus = assess_insulin_history_at_cutoff(
        cutoff, ins, 360.0, bolus_stream_known=False
    )
    assert q_unknown_bolus.confirmed_zero_total_insulin is False

    ins["start_utc"].append(cutoff - 900)
    ins["end_utc"].append(cutoff - 900)
    ins["available_utc"].append(cutoff - 900)
    ins["units"].append(3.0)
    ins["delivery_reason"].append("bolus")
    ins["source_name"].append("Trio")
    ins["is_suspend"].append(0)
    q_with_bolus = assess_insulin_history_at_cutoff(cutoff, ins, 360.0)
    assert q_with_bolus.confirmed_zero_total_insulin is False

    sens = insulin_tolerance_sensitivity(
        np.array([cutoff], dtype=np.int64), _make_basal(t0, 72)
    )
    assert len(sens) == 16
