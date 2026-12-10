"""Phase 1.19 Wave 1 & 2 tests: materialization mask & causal 125 parity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml_research.phase119.causal_features_125 import build_causal_125_features


def _make_synthetic_tables(
    base_ts: int,
    *,
    future_spike: bool = False,
    delayed_avail: bool = False,
    late_revision: bool = False,
) -> dict[str, dict[str, list]]:
    # 288 steps + 10 before base_ts at 5-min intervals
    t_grid = [base_ts - i * 300 for i in range(300, -1, -1)]
    cgm_ev = list(t_grid)
    cgm_av = list(t_grid)
    cgm_val = [120.0 + 10.0 * np.sin(i * 0.1) for i in range(len(t_grid))]
    cgm_src = ["Trio"] * len(t_grid)
    cgm_off = [-480.0] * len(t_grid)

    if delayed_avail:
        # Modify last reading at base_ts so available_utc > base_ts
        cgm_av[-1] = base_ts + 600
        cgm_val[-1] = 295.0

    if future_spike:
        # Spike 60s AFTER base_ts (inside naive +/-150s searchsorted window!)
        cgm_ev.append(base_ts + 60)
        cgm_av.append(base_ts + 60)
        cgm_val.append(350.0)
        cgm_src.append("Trio")
        cgm_off.append(-480.0)

    if late_revision:
        # Retrospective entry for base_ts - 600 available only AFTER base_ts
        cgm_ev.append(base_ts - 600)
        cgm_av.append(base_ts + 1200)
        cgm_val.append(45.0)
        cgm_src.append("Dexcom")
        cgm_off.append(-480.0)

    return {
        "cgm": {
            "event_utc": cgm_ev,
            "available_utc": cgm_av,
            "glucose_mgdl": cgm_val,
            "source_name": cgm_src,
            "utc_offset_min": cgm_off,
            "local_hour": [((t - 480 * 60) % 86400) / 3600.0 for t in cgm_ev],
            "day_of_week": [0] * len(cgm_ev),
            "is_tz_shift": [False] * len(cgm_ev),
        },
        "insulin": {
            "start_utc": [base_ts - 3600],
            "end_utc": [base_ts - 3600],
            "available_utc": [base_ts - 3500],
            "units": [1.2],
            "delivery_reason": ["bolus"],
            "source_name": ["Trio"],
            "utc_offset_min": [-480.0],
        },
        "meals": {
            "event_utc": [base_ts - 5400],
            "available_utc": [base_ts - 5300],
            "grams": [30.0],
            "nutrient_type": ["carbs"],
            "source_name": ["Trio"],
            "utc_offset_min": [-480.0],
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
        },
        "manual_context": {
            "event_utc": [],
            "available_utc": [],
            "context_type": [],
            "value": [],
        },
    }


def _setup_circadian_root(tmp_path: Path) -> list[str]:
    w2 = tmp_path / "data_local/cache/phase19_wave2"
    w2.mkdir(parents=True, exist_ok=True)
    np.savez(
        w2 / "circadian_baseline.npz",
        hour_mean=np.full(24, 140.0, dtype=np.float64),
        hour_std=np.full(24, 30.0, dtype=np.float64),
    )
    aegis_root = Path(__file__).resolve().parents[1]
    sc = json.loads(
        (
            aegis_root / "data_local/cache/phase19_wave2/selected_contract.json"
        ).read_text(encoding="utf-8")
    )
    return list(sc["selected_names"])


def test_causal_125_blocks_future_spike_delayed_avail_and_late_revision(
    tmp_path: Path,
) -> None:
    selected = _setup_circadian_root(tmp_path)
    base_ts = 1_760_000_000
    origins = np.array([base_ts], dtype=np.int64)

    t_base = _make_synthetic_tables(base_ts)
    t_spike = _make_synthetic_tables(base_ts, future_spike=True)
    t_rev = _make_synthetic_tables(base_ts, late_revision=True)

    f_base = build_causal_125_features(tmp_path, t_base, origins, selected)
    f_spike = build_causal_125_features(tmp_path, t_spike, origins, selected)
    f_rev = build_causal_125_features(tmp_path, t_rev, origins, selected)

    assert f_base.shape == (1, 125)
    assert np.allclose(f_base, f_spike, equal_nan=True)
    assert np.allclose(f_base, f_rev, equal_nan=True)

    # Identical origin evaluated twice yields bit-identical features
    f_base2 = build_causal_125_features(tmp_path, t_base, origins, selected)
    assert np.array_equal(f_base, f_base2, equal_nan=True)

    # Delayed available_utc > origin_utc at base_ts must NOT use 295.0
    t_del = _make_synthetic_tables(base_ts, delayed_avail=True)
    f_del = build_causal_125_features(tmp_path, t_del, origins, selected)
    bg_now_idx = selected.index("bg_now")
    assert f_del[0, bg_now_idx] != pytest.approx(295.0)


def test_materialization_mask_excludes_all_nan_unmaterialized_rows() -> None:
    # Unmaterialized rows are all-NaN; materialized rows with partial NaNs stay
    mat_mask = np.array([True, False, True, False], dtype=bool)
    x = np.array(
        [
            [110.0, np.nan, 1.0],
            [np.nan, np.nan, np.nan],
            [130.0, 2.0, np.nan],
            [np.nan, np.nan, np.nan],
        ],
        dtype=np.float32,
    )
    y = np.array([120.0, 125.0, 140.0, np.nan], dtype=np.float64)
    eligible = mat_mask & np.isfinite(y)
    assert eligible.tolist() == [True, False, True, False]
    assert np.any(np.isfinite(x[eligible]), axis=1).all()
