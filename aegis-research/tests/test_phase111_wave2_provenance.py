"""Wave 2 adversarial tests: per-cell prospective provenance & sealed epoch verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml_research.phase17.freeze import hash_tree
from ml_research.phase110.archive_contract import GENERATION_DELAY_POLICY
from ml_research.phase19.future_eval import (
    FutureEvalError,
    classify_record,
    evaluate_archive,
    evaluate_frozen,
)


def _rec(**overrides: Any) -> dict[str, Any]:
    origin = 1_720_000_000
    base: dict[str, Any] = {
        "canonical_id": "rec-1",
        "origin_utc": origin,
        "input_cutoff_utc": origin,
        "forecast_generated_utc": origin + 60,
        "recording_utc": origin + 60,
        "target_utc": [origin + 300, origin + 600],
        "outcome_available_utc": [origin + 300, origin + 600],
        "outcome": [110.0, 120.0],
        "outcome_status": "mature",
        "stored_forecast": {
            "point": [112.0, 118.0],
            "reference": [115.0, 125.0],
            "low": [95.0, 95.0],
            "high": [135.0, 145.0],
            "abstain": [False, False],
        },
        "artifact_sha256": "a" * 64,
        "generation_delay_policy": GENERATION_DELAY_POLICY,
    }
    base.update(overrides)
    return base


def test_adversarial_per_cell_prospective_provenance() -> None:
    freeze_utc = 1_719_900_000
    boundary = 1_719_800_000
    origin = 1_720_000_000

    # 1. Generation before origin -> unverifiable
    r_before = _rec(forecast_generated_utc=origin - 10)
    assert (
        classify_record(
            r_before, last_inspected_origin_utc=boundary, freeze_utc=freeze_utc
        )
        == "unverifiable"
    )

    # 2. Recording after all outcome availability -> post_freeze_replay
    r_late_rec = _rec(recording_utc=origin + 700)
    assert (
        classify_record(
            r_late_rec, last_inspected_origin_utc=boundary, freeze_utc=freeze_utc
        )
        == "post_freeze_replay"
    )

    # 3. Forecast generated after target 0 (300) but before target 1 (600):
    #    record is genuine_prospective ONLY for cell 1; cell 0 is excluded!
    r_partial_cell = _rec(
        forecast_generated_utc=origin + 350,
        recording_utc=origin + 350,
    )
    res = evaluate_archive(
        {
            "generation_delay_policy": GENERATION_DELAY_POLICY,
            "records": [r_partial_cell],
        },
        last_inspected_origin_utc=boundary,
        freeze_utc=freeze_utc,
    )
    gp = res["reports_by_class"]["genuine_prospective"]
    # Point[1]=118 vs Outcome[1]=120 -> abs err 2.0 (cell 0 ignored!)
    assert gp["n_matured_outcomes"] == 1
    assert pytest.approx(gp["trajectory"]["mae"], abs=1e-5) == 2.0

    # 4. Inconsistent target lengths -> unverifiable
    r_len = _rec(target_utc=[origin + 300])
    assert (
        classify_record(
            r_len, last_inspected_origin_utc=boundary, freeze_utc=freeze_utc
        )
        == "unverifiable"
    )

    # 5. Maturity timestamp preceding target time -> unverifiable
    r_early_mat = _rec(outcome_available_utc=[origin + 200, origin + 600])
    assert (
        classify_record(
            r_early_mat,
            last_inspected_origin_utc=boundary,
            freeze_utc=freeze_utc,
        )
        == "unverifiable"
    )

    # 6. Artifact identity missing -> unverifiable
    r_no_art = _rec(artifact_sha256="")
    assert (
        classify_record(
            r_no_art, last_inspected_origin_utc=boundary, freeze_utc=freeze_utc
        )
        == "unverifiable"
    )

    # 7. Conflicting duplicates quarantined
    r_dup_a = _rec(canonical_id="dup-1")
    r_dup_b = _rec(
        canonical_id="dup-1",
        stored_forecast={
            "point": [199.0, 199.0],
            "reference": [115.0, 125.0],
            "low": [95.0, 95.0],
            "high": [135.0, 145.0],
            "abstain": [False, False],
        },
    )
    res_dup = evaluate_archive(
        {
            "generation_delay_policy": GENERATION_DELAY_POLICY,
            "records": [r_dup_a, r_dup_b],
        },
        last_inspected_origin_utc=boundary,
        freeze_utc=freeze_utc,
    )
    assert res_dup["n_conflicting_duplicates"] == 1
    assert res_dup["n_quarantined_records"] == 2
    assert res_dup["n_eligible_future_observations"] == 0


def test_evaluate_frozen_verifies_sealed_artifact_tree(tmp_path: Path) -> None:
    epoch = tmp_path / "phase19_baseline_epoch"
    epoch.mkdir(parents=True)
    weights = epoch / "weights.json"
    weights.write_text('{"w": [1, 2, 3]}', encoding="utf-8")
    manifest = {
        "epoch_id": "phase19_baseline_epoch",
        "retained_portfolio": True,
        "weight_class": "synthetic_engineering",
        "last_inspected_boundary": {"last_origin_utc": 1_719_800_000},
        "freeze_created_utc": "2024-06-30T00:00:00Z",
        "files": hash_tree(epoch),
    }
    (epoch / "freeze_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    ok = evaluate_frozen(epoch)
    assert ok["artifact_tree_verified"] is True

    # Tamper with sealed weights while keeping epoch_id intact -> must fail closed
    weights.write_text('{"w": [9, 9, 9]}', encoding="utf-8")
    with pytest.raises(FutureEvalError, match="integrity verification"):
        evaluate_frozen(epoch)
