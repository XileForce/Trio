"""Tests for real engineering acceptance gates and prospective workflow."""

from __future__ import annotations

from pathlib import Path

from ml_research.acceptance import (
    REQUIRED_ACCEPTANCE_DOMAINS,
    evaluate_engineering_acceptance,
)
from ml_research.config import Phase1Config
from ml_research.ingest import ingest_export
from ml_research.prospective import (
    evaluate_frozen_future_export,
    freeze_champion_models,
)
from ml_research.synthetic import generate_synthetic_export_xml


def test_acceptance_gate_never_unconditionally_passes() -> None:
    """Missing domains -> UNVERIFIED; failed domain -> BLOCKED; all -> PASS."""
    partial = {
        "privacy_enforcement": {"status": "PASS", "passed": True},
        "trio_isolation": {"status": "PASS", "passed": True},
    }
    res_unv = evaluate_engineering_acceptance(partial)
    assert res_unv["overall_status"] == "UNVERIFIED"
    assert len(res_unv["unverified_domains"]) == 5

    full_ok = {
        dom: {"status": "PASS", "passed": True}
        for dom in REQUIRED_ACCEPTANCE_DOMAINS
    }
    assert evaluate_engineering_acceptance(full_ok)["overall_status"] == "PASS"

    full_bad = dict(full_ok)
    full_bad["cache_correctness"] = {
        "status": "FAIL",
        "passed": False,
        "detail": "stale key",
    }
    res_blk = evaluate_engineering_acceptance(full_bad)
    assert res_blk["overall_status"] == "BLOCKED"
    assert res_blk["blocked_domains"] == ["cache_correctness"]


def test_freeze_and_prospective_embargo_enforcement(tmp_path: Path) -> None:
    """Dev export must yield NO_POST_FREEZE_DATA_AVAILABLE; future scores."""
    dev_xml = tmp_path / "dev.xml"
    dev_proc = tmp_path / "dev_proc"
    frz_dir = tmp_path / "frozen"
    cfg = Phase1Config()
    generate_synthetic_export_xml(dev_xml, days=12, seed=21)
    ingest_export(dev_xml, dev_proc, cfg)

    fm = freeze_champion_models(
        dev_proc,
        frz_dir,
        cfg,
        horizons=(30,),
        embargo_hours=24.0,
        allow_public_synthetic=True,
    )
    assert fm["prohibited_for_treatment"] is True
    assert fm["max_roundtrip_parity_diff"] < 1e-5
    assert len(fm["models"]) == 3

    # Re-evaluating the same dev export MUST find zero eligible post-freeze rows
    rep_dev = tmp_path / "rep_dev.md"
    ev_dev = evaluate_frozen_future_export(
        frz_dir, dev_proc, rep_dev, cfg, allow_public_synthetic=True
    )
    assert ev_dev["status"] == "NO_POST_FREEZE_DATA_AVAILABLE"
    assert ev_dev["n_post_freeze_cutoffs"] == 0

    # Evaluating a longer export spanning 20 days (post dev_last + 24h) scores
    fut_xml = tmp_path / "fut.xml"
    fut_proc = tmp_path / "fut_proc"
    rep_fut = tmp_path / "rep_fut.md"
    generate_synthetic_export_xml(fut_xml, days=20, seed=21)
    ingest_export(fut_xml, fut_proc, cfg)

    ev_fut = evaluate_frozen_future_export(
        frz_dir, fut_proc, rep_fut, cfg, allow_public_synthetic=True
    )
    assert ev_fut["status"] == "EVALUATION_EXECUTED"
    assert ev_fut["sufficiency_status"] == "POST_FREEZE_DATA_ACCUMULATING"
    assert ev_fut["n_post_freeze_cutoffs"] > 100
    assert 30 in ev_fut["results"]
    assert set(ev_fut["results"][30].keys()) == {
        "RidgeAR",
        "LightGBM",
        "LightGBM_Over_RidgeAR",
    }
