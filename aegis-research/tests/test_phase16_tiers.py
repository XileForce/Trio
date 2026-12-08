"""Tier budgets, reuse, and read-only incumbent cache checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ml_research.phase16.tiers import (
    SharedReuseStore,
    content_address,
    inventory_phase15_forecasts,
    load_tier_budgets,
    run_tier,
    verify_sidecar_npz,
)

CONFIG = (
    Path(__file__).resolve().parents[1] / "configs" / "phase16_tiers.yaml"
)


def test_tier_config_covers_zero_through_five() -> None:
    budgets = load_tier_budgets(CONFIG)
    assert [budgets[i].name for i in range(6)] == [
        "smoke",
        "regression",
        "architecture_screening",
        "controlled_hpo",
        "full_historical_finalist",
        "frozen_future",
    ]
    smoke = budgets[0]
    estimate = smoke.estimate_seconds(2, 10, 0.5)
    assert estimate == 10.0
    blocked = run_tier(
        smoke,
        n_models=1,
        n_windows=10_000,
        seconds_per_window=0.01,
        work=lambda: {"status": "PASS"},
    )
    assert blocked["status"] == "BLOCKED"
    pending = run_tier(
        budgets[5],
        n_models=1,
        n_windows=1,
        seconds_per_window=0.0,
        work=lambda: {"status": "PASS"},
        future_export_present=False,
    )
    assert pending["status"] == "UNVERIFIED"


def test_reuse_store_hits_and_sidecar_mismatch_is_not_deleted(
    tmp_path: Path,
) -> None:
    store = SharedReuseStore(tmp_path / "reuse")
    payload = b"sequence-v1"
    values = np.arange(4, dtype=np.float32)
    store.put_array(payload, values, unit_seconds=1.5)
    again = store.get_array(payload, unit_seconds=1.5)
    assert again is not None
    assert np.array_equal(again, values)
    assert store.hits == 1
    assert store.seconds_saved == 1.5
    assert content_address(payload) == store.put_array(payload, values, 0.0)
    artifact = tmp_path / "forecast.npz"
    np.savez(artifact, values=values)
    side = artifact.with_suffix(artifact.suffix + ".sha256")
    side.write_text("0" * 64 + "\n", encoding="utf-8")
    checked = verify_sidecar_npz(artifact)
    assert checked["status"] == "BLOCKED"
    assert artifact.exists()
    assert side.exists()


def test_phase15_inventory_does_not_claim_unhashed_lightgbm_forecasts() -> None:
    root = Path(__file__).resolve().parents[1] / "data_local" / "cache"
    report = inventory_phase15_forecasts(root)
    if not root.exists():
        assert report["status"] == "UNVERIFIED"
        return
    assert report["lightgbm_forecast_reuse"] == "UNVERIFIED"
    assert report["chronos_sidecar_files"] > 0
