"""Wave 1 tests: real research StageGraph, artifact validation, and strict cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml_research.phase110.prediction_cache import (
    CorruptPredictionCache,
    PredictionCache,
    make_identity,
)
from ml_research.phase110.real_stages import build_research_graph
from ml_research.phase110.stages import StageGraph


def _base_config(rows: int = 96) -> dict[str, Any]:
    return {
        "snapshot": {"rows": rows, "horizon": 4, "seed": 7},
        "causal": {"availability_delay_sec": 0},
        "features": {"lags": 4},
        "partitions": {"purge": 4},
        "incumbent": {"alpha": 1.0},
        "challenger": {"alpha": 5.0},
        "predictions": {"preprocessing_id": "phase111_v1", "scenario": "full"},
        "ensemble": {"incumbent_weight": 0.5},
        "calibration": {"interval_scale": 1.0},
        "metrics": {"n_boot": 20},
        "report": {"title": "Initial Report"},
        "acceptance": {"gate": "1a"},
    }


def test_metadata_hook_rejected_in_research_mode(tmp_path: Path) -> None:
    graph = StageGraph(
        tmp_path / "stages",
        _base_config(),
        allow_acceptance=False,
        mode="research",
    )
    with pytest.raises(RuntimeError, match="metadata-only"):
        graph.execute()


def test_real_stage_graph_incremental_reuse_and_recovery(tmp_path: Path) -> None:
    root = tmp_path / "run"
    cfg = _base_config()
    graph, hooks = build_research_graph(root, cfg, allow_acceptance=False)

    # Dry-run must not mutate disk or run hooks
    dry = graph.execute(dry_run=True)
    assert dry["executed"] == []
    assert not (root / "stage_graph.json").exists()
    assert hooks.counters.train_incumbent == 0

    # Cold full execution (acceptance refused because allow_acceptance=False)
    first = graph.execute()
    assert "training" in first["executed"]
    assert first["acceptance"] == "refused"
    assert hooks.counters.train_incumbent == 1
    assert hooks.counters.train_challenger == 1
    assert hooks.counters.predict_incumbent == 1
    assert hooks.counters.predict_challenger == 1

    # Report-only change: zero training, zero predictions, zero metrics
    cfg_report = _base_config()
    cfg_report["report"] = {"title": "Updated Report Title"}
    graph_rep, hooks_rep = build_research_graph(root, cfg_report)
    res_rep = graph_rep.execute()
    assert res_rep["executed"] == ["evaluation"]
    assert hooks_rep.counters.train_incumbent == 0
    assert hooks_rep.counters.train_challenger == 0
    assert hooks_rep.counters.predict_incumbent == 0
    assert hooks_rep.counters.predict_challenger == 0

    # Metric-only change: zero training, zero predictions
    cfg_met = dict(cfg_report)
    cfg_met["metrics"] = {"n_boot": 30}
    graph_met, hooks_met = build_research_graph(root, cfg_met)
    res_met = graph_met.execute()
    assert res_met["executed"] == ["evaluation"]
    assert hooks_met.counters.train_incumbent == 0
    assert hooks_met.counters.train_challenger == 0
    assert hooks_met.counters.predict_incumbent == 0
    assert hooks_met.counters.predict_challenger == 0

    # Challenger-only change: zero incumbent retrain/re-predict
    cfg_ch = dict(cfg_met)
    cfg_ch["challenger"] = {"alpha": 10.0}
    graph_ch, hooks_ch = build_research_graph(root, cfg_ch)
    res_ch = graph_ch.execute()
    assert "training" in res_ch["executed"]
    assert hooks_ch.counters.train_incumbent == 0
    assert hooks_ch.counters.predict_incumbent == 0
    assert hooks_ch.counters.train_challenger == 1
    assert hooks_ch.counters.predict_challenger == 1

    # Corrupting an on-disk artifact invalidates that stage & downstream
    (root / "artifacts" / "ensemble.npz").unlink()
    graph_rec, hooks_rec = build_research_graph(root, cfg_ch)
    plan_rec = graph_rec.plan()
    assert plan_rec["resume_at"] == "ensemble"
    res_rec = graph_rec.execute(resume=True)
    assert res_rec["executed"] == ["ensemble", "calibration", "evaluation"]
    assert hooks_rec.counters.train_incumbent == 0
    assert hooks_rec.counters.train_challenger == 0


def test_strict_prediction_cache_quantile_and_origin_contracts(
    tmp_path: Path,
) -> None:
    cache = PredictionCache(tmp_path / "pcache")
    origins = np.arange(4, dtype=np.int64) * 300
    identity = make_identity(
        model_identity="m1",
        architecture="ridge_ar",
        ordered_contract=("f0", "f1"),
        data_fingerprint="fp1",
        preprocessing_id="p1",
        normalization="none",
        ordered_origins=origins,
        partition="holdout",
        missing_context_scenario="full",
        precision="float32",
        dependency_versions={"numpy": "2"},
        horizon=3,
        quantiles=(0.05, 0.5, 0.95),
    )
    med = np.full((4, 3), 120.0, dtype=np.float32)

    # Non-monotonic quantiles rejected
    bad_q = np.stack([med + 2.0, med, med + 5.0], axis=-1).astype(np.float32)
    with pytest.raises(ValueError, match="monotonic"):
        cache.store(identity, med, bad_q)

    # Row-count mismatch vs ordered_origins_count rejected
    short_med = np.full((3, 3), 120.0, dtype=np.float32)
    short_q = np.stack([short_med - 1.0, short_med, short_med + 1.0], axis=-1)
    with pytest.raises(ValueError, match="ordered_origins_count"):
        cache.store(identity, short_med, short_q)

    # Median != 0.5 quantile rejected unless calibrated flag is set
    shifted_q = np.stack([med - 2.0, med + 3.0, med + 5.0], axis=-1)
    with pytest.raises(ValueError, match="0.5 quantile"):
        cache.store(identity, med, shifted_q)

    cal_identity = make_identity(
        model_identity="m1",
        architecture="ridge_ar",
        ordered_contract=("f0", "f1"),
        data_fingerprint="fp1",
        preprocessing_id="p1",
        normalization="none",
        ordered_origins=origins,
        partition="holdout",
        missing_context_scenario="full",
        precision="float32",
        dependency_versions={"numpy": "2"},
        horizon=3,
        quantiles=(0.05, 0.5, 0.95),
        median_is_calibrated_point=True,
    )
    loaded = cache.store(cal_identity, med, shifted_q)
    assert loaded.median.shape == (4, 3)

    # Corrupting stored file on disk fails closed
    key = cal_identity.cache_key()
    bad_path = cache.root / key / "manifest.json"
    manifest = json.loads(bad_path.read_text(encoding="utf-8"))
    manifest["median_sha256"] = "0" * 64
    bad_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CorruptPredictionCache):
        cache.load(cal_identity)
