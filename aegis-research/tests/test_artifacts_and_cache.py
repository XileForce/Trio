"""Tests for zero-pickle artifact parity, Manifest v2, and causal cache."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ml_research.artifacts import load_lightgbm_bundle, save_lightgbm_bundle
from ml_research.availability import SCENARIO_A_ORACLE, SCENARIO_C1_NEAR_RT
from ml_research.cache import build_or_load_cached_features
from ml_research.calibration import AbstentionGate, SplitConformalCalibrator
from ml_research.config import Phase1Config
from ml_research.ingest import ingest_export, load_processed_tables
from ml_research.models import LightGBMForecaster
from ml_research.synthetic import generate_synthetic_export_xml


def test_zero_pickle_bundle_roundtrip_parity(tmp_path: Path) -> None:
    """Saved/reloaded bundle must reproduce predictions within 1e-6."""
    rng = np.random.default_rng(42)
    names = ["bg_now", "cgm_age_sec", "bg_delta_15m", "bg_roc_15m"]
    x_tr = np.column_stack(
        [
            rng.normal(120.0, 20.0, 120),
            np.zeros(120),
            rng.normal(0.0, 5.0, 120),
            rng.normal(0.0, 0.3, 120),
        ]
    )
    y_tr = x_tr[:, 0] + 10.0 * x_tr[:, 3] + rng.normal(0.0, 2.0, 120)

    cfg = Phase1Config()
    mdl = LightGBMForecaster(n_estimators=40).fit(x_tr, y_tr)
    gate = AbstentionGate(cfg, requires_insulin=False, max_width_mgdl=150.0)
    gate.fit_ood_reference(x_tr, names)
    pt_c, lo_c, hi_c = mdl.predict_quantiles(x_tr[:30])
    cal = SplitConformalCalibrator(alpha=0.10).fit(y_tr[:30], lo_c, hi_c)

    art_p, man_p = save_lightgbm_bundle(
        tmp_path / "bundle",
        mdl,
        names,
        cal,
        gate,
        metadata={
            "model_id": "test_lgb_30m",
            "forecast_horizon": 30,
            "availability_scenario": "ORACLE_AVAILABILITY_RESEARCH_ONLY",
        },
    )
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    assert manifest["prohibited_for_treatment"] is True
    assert (
        manifest["intended_research_use"]
        == "offline_observational_research_only"
    )
    assert len(manifest["artifact_hash"]) == 64

    reloaded = load_lightgbm_bundle(art_p, man_p, cfg)
    pt_orig, lo_orig, hi_orig = mdl.predict_quantiles(x_tr[30:50])
    lo_orig_c, hi_orig_c = cal.transform(lo_orig, hi_orig)
    ab_orig, rs_orig = gate.evaluate(x_tr[30:50], names, lo_orig_c, hi_orig_c)

    pt_rel, lo_rel, hi_rel, ab_rel, rs_rel = reloaded.predict(x_tr[30:50])
    assert np.allclose(pt_orig, pt_rel, atol=1e-6)
    assert np.allclose(lo_orig_c, lo_rel, atol=1e-6)
    assert np.allclose(hi_orig_c, hi_rel, atol=1e-6)
    assert np.array_equal(ab_orig, ab_rel)
    assert rs_orig == rs_rel


def test_causal_feature_cache_hit_and_invalidation(tmp_path: Path) -> None:
    """Cache hits must match cold build; changing scenario invalidates key."""
    xml_path = tmp_path / "export.xml"
    proc_dir = tmp_path / "processed"
    cache_dir = tmp_path / "cache"
    generate_synthetic_export_xml(xml_path, days=3, seed=5)
    cfg = Phase1Config()
    ingest_export(xml_path, proc_dir, cfg)
    tables = load_processed_tables(proc_dir)
    cutoffs = np.asarray(tables["cgm"]["event_utc"][:40], dtype=np.int64)

    x1, n1, _, hit1 = build_or_load_cached_features(
        cache_dir, "fp1", tables, cutoffs, cfg, SCENARIO_A_ORACLE
    )
    assert hit1 is False

    x2, n2, _, hit2 = build_or_load_cached_features(
        cache_dir, "fp1", tables, cutoffs, cfg, SCENARIO_A_ORACLE
    )
    assert hit2 is True
    assert n1 == n2
    assert np.array_equal(x1, x2, equal_nan=True)

    # Different scenario -> cache miss (invalidated)
    x3, _, _, hit3 = build_or_load_cached_features(
        cache_dir, "fp1", tables, cutoffs, cfg, SCENARIO_C1_NEAR_RT
    )
    assert hit3 is False
    assert x3.shape == x1.shape
