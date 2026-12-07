"""Parity tests verifying all 5 exact optimizations produce zero loss."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ml_research.availability import SCENARIO_A_ORACLE, SCENARIO_C1_NEAR_RT
from ml_research.cache import build_or_load_cached_features
from ml_research.config import Phase1Config
from ml_research.evaluation import paired_skill_bootstrap
from ml_research.features import build_feature_matrix
from ml_research.ingest import ingest_export, load_processed_tables
from ml_research.models import LightGBMForecaster
from ml_research.sequence_models import CausalTCNForecaster
from ml_research.synthetic import generate_synthetic_export_xml


def _naive_bootstrap(
    y: np.ndarray,
    pm: np.ndarray,
    pb: np.ndarray,
    mask: np.ndarray,
    block_size: int = 72,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    ae_m = np.abs(pm[mask] - y[mask])
    ae_b = np.abs(pb[mask] - y[mask])
    n = len(ae_m)
    rng = np.random.default_rng(seed)
    b_size = min(block_size, max(6, n // 6))
    n_blocks = max(1, math.ceil(n / b_size))
    offsets = np.arange(b_size)
    skills = []
    for _ in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).ravel()[:n] % n
        bm = float(np.mean(ae_m[idx]))
        bb = float(np.mean(ae_b[idx]))
        if bb > 1e-9:
            skills.append(1.0 - bm / bb)
    return (
        round(100.0 * float(np.quantile(skills, 0.025)), 2),
        round(100.0 * float(np.quantile(skills, 0.975)), 2),
    )


def test_prefix_sum_bootstrap_exact_parity() -> None:
    """Prefix-sum circular block bootstrap must match naive reference."""
    rng = np.random.default_rng(11)
    y = rng.normal(140.0, 25.0, 250)
    pm = y + rng.normal(0.0, 8.0, 250)
    pb = y + rng.normal(0.0, 12.0, 250)
    mask = np.ones(250, dtype=bool)

    fast = paired_skill_bootstrap(y, pm, pb, mask, block_size=72, n_boot=500)
    ref_lo, ref_hi = _naive_bootstrap(
        y, pm, pb, mask, block_size=72, n_boot=500
    )
    assert fast["ci95_lo_pct"] == ref_lo
    assert fast["ci95_hi_pct"] == ref_hi


def test_sliding_window_sequence_tensor_exact_parity() -> None:
    """Vectorized sliding_window_view must match naive loop bit-for-bit."""
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, (120, 5))
    x[10, 2] = float("nan")
    seq_len = 16
    fast = CausalTCNForecaster.build_sequence_tensor(x, seq_len=seq_len)

    x_clean = np.nan_to_num(x, nan=0.0).astype(np.float32)
    ref = np.zeros((120, 5, seq_len), dtype=np.float32)
    for i in range(120):
        st = max(0, i - seq_len + 1)
        win = x_clean[st : i + 1]
        ref[i, :, seq_len - win.shape[0] :] = win.T
    assert np.array_equal(fast, ref)


def test_superset_cache_slicing_matches_direct_build(tmp_path: Path) -> None:
    """Superset cache slice must match direct build_feature_matrix."""
    xml_p = tmp_path / "exp.xml"
    proc_p = tmp_path / "proc"
    cache_p = tmp_path / "cache"
    generate_synthetic_export_xml(xml_p, days=2, seed=9)
    cfg = Phase1Config()
    ingest_export(xml_p, proc_p, cfg)
    tables = load_processed_tables(proc_p)
    cutoffs = np.asarray(tables["cgm"]["event_utc"][:60], dtype=np.int64)
    grps = ("cgm_history", "circadian_time", "heart_rate", "data_quality")

    x_dir, n_dir, _ = build_feature_matrix(
        tables, cutoffs, cfg, enabled_groups=grps
    )
    x_c1, n_c1, _, hit1 = build_or_load_cached_features(
        cache_p, "fp", tables, cutoffs, cfg, SCENARIO_A_ORACLE, grps
    )
    x_c2, n_c2, _, hit2 = build_or_load_cached_features(
        cache_p, "fp", tables, cutoffs, cfg, SCENARIO_A_ORACLE, grps
    )
    assert not hit1 and hit2
    assert n_dir == n_c1 == n_c2
    assert np.allclose(x_dir, x_c1, atol=1e-9, equal_nan=True)
    assert np.array_equal(x_c1, x_c2, equal_nan=True)

    # Also verify LightGBM fit_quantiles=False matches fit_quantiles=True point
    rng = np.random.default_rng(3)
    xm = rng.normal(0.0, 1.0, (100, 6))
    ym = xm[:, 0] * 3.0 + rng.normal(0.0, 0.2, 100)
    m_full = LightGBMForecaster(n_estimators=20, fit_quantiles=True).fit(xm, ym)
    m_pt = LightGBMForecaster(n_estimators=20, fit_quantiles=False).fit(xm, ym)
    assert np.allclose(
        m_full.predict_quantiles(xm[:20])[0],
        m_pt.predict_quantiles(xm[:20])[0],
        atol=1e-9,
    )
    _ = SCENARIO_C1_NEAR_RT
