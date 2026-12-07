"""Regression tests for content-based atomic cache & invalidation."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from ml_research.availability import SCENARIO_A_ORACLE
from ml_research.cache import build_or_load_cached_features
from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.ingest import ingest_export, load_processed_tables
from ml_research.synthetic import generate_synthetic_export_xml


def test_cache_invalidation_across_all_axes_and_corruption(
    tmp_path: Path,
) -> None:
    """Any change in data, config, seed, PKPD, or corruption invalidates."""
    xml_p = tmp_path / "exp.xml"
    proc_p = tmp_path / "proc"
    cache_p = tmp_path / "cache"
    generate_synthetic_export_xml(xml_p, days=2, seed=14)
    cfg = Phase1Config()
    ingest_export(xml_p, proc_p, cfg)
    tables = load_processed_tables(proc_p)
    cutoffs = np.asarray(tables["cgm"]["event_utc"][:50], dtype=np.int64)

    x0, _, _, hit0 = build_or_load_cached_features(
        cache_p, "fp", tables, cutoffs, cfg, SCENARIO_A_ORACLE
    )
    assert hit0 is False
    orig_npz = list(cache_p.glob("features_*.npz"))[0]

    # Cached == uncached equivalence
    x_uncached, _, _ = build_feature_matrix(tables, cutoffs, cfg)
    assert np.array_equal(x0, x_uncached, equal_nan=True)

    # 1. Mutate scenario dropout_seed -> miss
    sc_seed = dataclasses.replace(SCENARIO_A_ORACLE, dropout_seed=999)
    _, _, _, hit_seed = build_or_load_cached_features(
        cache_p, "fp", tables, cutoffs, cfg, sc_seed
    )
    assert hit_seed is False

    # 2. Mutate PK/PD parameter -> miss
    _, _, _, hit_pkpd = build_or_load_cached_features(
        cache_p, "fp", tables, cutoffs, cfg, SCENARIO_A_ORACLE, isf=42.0
    )
    assert hit_pkpd is False

    # 3. Mutate config -> miss
    cfg2 = dataclasses.replace(
        cfg, pkpd=dataclasses.replace(cfg.pkpd, insulin_peak_min=65.0)
    )
    _, _, _, hit_cfg = build_or_load_cached_features(
        cache_p, "fp", tables, cutoffs, cfg2, SCENARIO_A_ORACLE
    )
    assert hit_cfg is False

    # 4. Mutate cutoff sequence -> miss
    _, _, _, hit_cut = build_or_load_cached_features(
        cache_p, "fp", tables, cutoffs[:-1], cfg, SCENARIO_A_ORACLE
    )
    assert hit_cut is False

    # 5. Mutate input table content -> miss
    tables_mut = {
        k: {ck: list(cv) for ck, cv in v.items()} for k, v in tables.items()
    }
    tables_mut["cgm"]["glucose_mgdl"][5] += 10.0
    _, _, _, hit_tbl = build_or_load_cached_features(
        cache_p, "fp", tables_mut, cutoffs, cfg, SCENARIO_A_ORACLE
    )
    assert hit_tbl is False

    # 6. Corrupt original .npz artifact -> cache rejects and rebuilds cleanly
    orig_npz.write_bytes(b"CORRUPTED_BYTES")
    _, _, _, hit_corrupt = build_or_load_cached_features(
        cache_p, "fp", tables, cutoffs, cfg, SCENARIO_A_ORACLE
    )
    assert hit_corrupt is False
