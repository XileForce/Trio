"""Controlled matched LightGBM experiment for Glooko bolus context (Phase 1.17).

Usage:
    uv run --project aegis-research python -m
    ml_research.phase117.run_bolus_context_experiment
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from ml_research.features import build_feature_matrix
from ml_research.ingest import load_processed_tables
from ml_research.phase18.calibration48 import selection_calibration_split
from ml_research.phase18.wave2 import prepare
from ml_research.phase117.glooko_training_ready import (
    compute_observed_bolus_features,
)

HORIZONS: tuple[tuple[str, int], ...] = (
    ("30m", 5),
    ("60m", 11),
    ("120m", 23),
    ("240m", 47),
)


def _score_horizon(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    n = int(np.sum(ok))
    if n == 0:
        return {"n": 0, "mae": None}
    err = y_pred[ok] - y_true[ok]
    ae = np.abs(err)
    return {
        "n": n,
        "mae": round(float(np.mean(ae)), 4),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 4),
        "bias": round(float(np.mean(err)), 4),
        "p95_ae": round(float(np.quantile(ae, 0.95)), 4),
        "p99_ae": round(float(np.quantile(ae, 0.99)), 4),
    }


def _paired_mae_diff_ci(
    origins_utc: np.ndarray,
    y_true: np.ndarray,
    pred_b: np.ndarray,
    pred_c: np.ndarray,
    *,
    block_hours: int = 6,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    ok = np.isfinite(y_true) & np.isfinite(pred_b) & np.isfinite(pred_c)
    if not np.any(ok):
        return {"mean_diff": None, "ci95": None}
    diff = np.abs(pred_c[ok] - y_true[ok]) - np.abs(pred_b[ok] - y_true[ok])
    pt = float(np.mean(diff))
    ts = origins_utc[ok]
    b_ids = ts // (block_hours * 3600)
    uniq_b, inv = np.unique(b_ids, return_inverse=True)
    nb = uniq_b.size
    if nb < 5:
        return {"mean_diff": round(pt, 4), "ci95": None, "n_blocks": int(nb)}
    groups = [np.flatnonzero(inv == b) for b in range(nb)]
    rng = np.random.default_rng(seed)
    boots = [
        float(
            np.mean(
                diff[
                    np.concatenate(
                        [groups[b] for b in rng.integers(0, nb, size=nb)]
                    )
                ]
            )
        )
        for _ in range(n_boot)
    ]
    return {
        "mean_diff": round(pt, 4),
        "ci95": [
            round(float(np.quantile(boots, 0.025)), 4),
            round(float(np.quantile(boots, 0.975)), 4),
        ],
        "n_blocks": int(nb),
    }


def _fit_matched_lgbm(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
) -> lgb.LGBMRegressor:
    m_tr = np.isfinite(y_tr)
    m_va = np.isfinite(y_va)
    model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=8,
        verbose=-1,
    )
    model.fit(
        x_tr[m_tr],
        y_tr[m_tr],
        eval_set=[(x_va[m_va], y_va[m_va])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return model


def run_experiment(aegis_root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(aegis_root).resolve()
    v2_dir = root / "data_local/processed_glooko_v2"
    man_v2 = json.loads(
        (v2_dir / "enrichment_v2_manifest.json").read_text(encoding="utf-8")
    )
    bol_df = pl.read_parquet(v2_dir / "bolus_unified.parquet")
    obs_days = set(man_v2["observed_bolus_calendar_days"])

    prep = prepare(root)
    origins_all = np.asarray(prep.origins, dtype=np.int64)
    targets_all = np.asarray(prep.targets, dtype=np.float64)
    tab = np.load(
        root / "data_local/cache/phase19_wave3/tabular.mmap", mmap_mode="r"
    )

    tr_rows = prep.cohort.train_rows
    cal_rows = prep.cohort.calibration_rows
    hold_rows = prep.cohort.holdout_rows
    sel, _ = selection_calibration_split(cal_rows.size, 48)
    va_rows = cal_rows[sel]

    t_feat0 = time.perf_counter()
    bol_feats_0, bol_names = compute_observed_bolus_features(
        origins_all, bol_df, obs_days, delay_sec=0
    )
    bol_feats_300, _ = compute_observed_bolus_features(
        origins_all, bol_df, obs_days, delay_sec=300
    )
    feat_gen_s = round(time.perf_counter() - t_feat0, 3)

    # Detect Trio start UTC for management-era stratification
    trio_start_utc = None
    cgm_tbl = prep.tables.get("cgm") or {}
    if "source_name" in cgm_tbl and "event_utc" in cgm_tbl:
        srcs = np.asarray(cgm_tbl["source_name"]).astype(str)
        evts = np.asarray(cgm_tbl["event_utc"], dtype=np.int64)
        tm = np.char.find(srcs, "Trio") >= 0
        if np.any(tm):
            trio_start_utc = int(np.min(evts[tm]))

    # Recent 560-origin Trio window
    ev_dir = root / "data_local/phase114_real_eval"
    ref_560 = json.loads(
        (ev_dir / "artifacts/predictions_incumbent.json").read_text(
            encoding="utf-8"
        )
    )
    prep_560 = np.load(ev_dir / "artifacts/causal_prep.npz")
    o_560 = prep_560["origins"].astype(np.int64)
    y_560 = prep_560["targets"].astype(np.float64)
    arm_a_560 = np.load(
        ev_dir
        / "prediction_cache"
        / ref_560["cache_keys"]["parent"]
        / "median.npy"
    ).astype(np.float64)

    from ml_research.config import Phase1Config

    tbl_v2 = load_processed_tables(root / "data_local/processed_v2")
    build_feature_matrix(tbl_v2, o_560, Phase1Config())
    orig_map = {int(o): i for i, o in enumerate(origins_all.tolist())}
    idx_560_in_tab = [orig_map.get(int(o), -1) for o in o_560.tolist()]
    in_tab_560 = all(i >= 0 for i in idx_560_in_tab)

    x_b_tr = np.asarray(tab[tr_rows], dtype=np.float32)
    x_b_va = np.asarray(tab[va_rows], dtype=np.float32)
    x_b_ho = np.asarray(tab[hold_rows], dtype=np.float32)

    x_c_tr = np.hstack([x_b_tr, bol_feats_0[tr_rows]])
    x_c_va = np.hstack([x_b_va, bol_feats_0[va_rows]])
    x_c_ho = np.hstack([x_b_ho, bol_feats_0[hold_rows]])
    x_c_ho_delay = np.hstack([x_b_ho, bol_feats_300[hold_rows]])
    masked_bol = np.full(
        (hold_rows.size, len(bol_names)), np.nan, dtype=np.float32
    )
    masked_bol[:, 4:] = 0.0
    x_c_ho_masked = np.hstack([x_b_ho, masked_bol])

    rng = np.random.default_rng(123)
    perm_tr = rng.permutation(tr_rows.size)
    perm_va = rng.permutation(va_rows.size)
    x_neg_tr = np.hstack([x_b_tr, bol_feats_0[tr_rows][perm_tr]])
    x_neg_va = np.hstack([x_b_va, bol_feats_0[va_rows][perm_va]])

    arm_a_ho = np.load(
        root / "data_local/cache/phase18_wave3/phase17_lightgbm_holdout.npy"
    )
    y_ho = targets_all[hold_rows]
    o_ho = origins_all[hold_rows]

    train_times: dict[str, float] = {}
    horizon_results: dict[str, Any] = {}
    pred_b_60 = pred_c_60 = pred_c_60_delay = pred_c_60_masked = None

    for hname, step in HORIZONS:
        t_h = time.perf_counter()
        m_b = _fit_matched_lgbm(
            x_b_tr,
            targets_all[tr_rows, step],
            x_b_va,
            targets_all[va_rows, step],
        )
        m_c = _fit_matched_lgbm(
            x_c_tr,
            targets_all[tr_rows, step],
            x_c_va,
            targets_all[va_rows, step],
        )
        m_neg = _fit_matched_lgbm(
            x_neg_tr,
            targets_all[tr_rows, step],
            x_neg_va,
            targets_all[va_rows, step],
        )
        train_times[hname] = round(time.perf_counter() - t_h, 2)

        pb = m_b.predict(x_b_ho)
        pc = m_c.predict(x_c_ho)
        pneg = m_neg.predict(x_c_ho)
        pa = arm_a_ho[:, step]

        horizon_results[hname] = {
            "Arm_A_frozen_lgbm": _score_horizon(y_ho[:, step], pa),
            "Arm_B_matched_control": _score_horizon(y_ho[:, step], pb),
            "Arm_C_glooko_bolus": _score_horizon(y_ho[:, step], pc),
            "Neg_ctrl_permuted": _score_horizon(y_ho[:, step], pneg),
            "paired_C_minus_B": _paired_mae_diff_ci(
                o_ho, y_ho[:, step], pb, pc
            ),
            "paired_Neg_minus_B": _paired_mae_diff_ci(
                o_ho, y_ho[:, step], pb, pneg
            ),
        }
        if step == 11:
            pred_b_60 = pb
            pred_c_60 = pc
            pred_c_60_delay = m_c.predict(x_c_ho_delay)
            pred_c_60_masked = m_c.predict(x_c_ho_masked)

    # Subgroups & Era Transfer at 60m primary endpoint
    assert pred_b_60 is not None and pred_c_60 is not None
    b_ho = bol_feats_0[hold_rows]
    avail_6h = b_ho[:, 6] == 1.0
    rec_bol = avail_6h & (b_ho[:, 2] > 0.0)
    no_bol = avail_6h & (b_ho[:, 2] == 0.0)
    unavail = ~avail_6h

    subgroups: dict[str, Any] = {}
    for sname, mask in [
        ("recent_bolus_6h", rec_bol),
        ("no_recent_bolus_6h", no_bol),
        ("unavailable_bolus_6h", unavail),
    ]:
        subgroups[sname] = {
            "n_origins": int(np.sum(mask)),
            "Arm_B": _score_horizon(y_ho[mask, 11], pred_b_60[mask]),
            "Arm_C": _score_horizon(y_ho[mask, 11], pred_c_60[mask]),
            "paired_C_minus_B": _paired_mae_diff_ci(
                o_ho[mask], y_ho[mask, 11], pred_b_60[mask], pred_c_60[mask]
            ),
        }

    if trio_start_utc is not None:
        pre_m = o_ho < trio_start_utc
        trio_m = o_ho >= trio_start_utc
        for sname, mask in [
            ("era_pre_trio", pre_m),
            ("era_earlier_trio", trio_m),
        ]:
            subgroups[sname] = {
                "n_origins": int(np.sum(mask)),
                "Arm_B": _score_horizon(y_ho[mask, 11], pred_b_60[mask]),
                "Arm_C": _score_horizon(y_ho[mask, 11], pred_c_60[mask]),
                "paired_C_minus_B": _paired_mae_diff_ci(
                    o_ho[mask], y_ho[mask, 11], pred_b_60[mask], pred_c_60[mask]
                ),
            }

    robustness_60m = {
        "delay_300s": _score_horizon(y_ho[:, 11], pred_c_60_delay),
        "all_bolus_masked": _score_horizon(y_ho[:, 11], pred_c_60_masked),
        "paired_delay300_minus_B": _paired_mae_diff_ci(
            o_ho, y_ho[:, 11], pred_b_60, pred_c_60_delay
        ),
        "paired_masked_minus_B": _paired_mae_diff_ci(
            o_ho, y_ho[:, 11], pred_b_60, pred_c_60_masked
        ),
    }

    diff_60 = horizon_results["60m"]["paired_C_minus_B"]
    ci_hi = (diff_60.get("ci95") or [0.0, 0.0])[1]
    neg_diff = horizon_results["60m"]["paired_Neg_minus_B"]["mean_diff"] or 0.0
    if (
        diff_60["mean_diff"] is not None
        and diff_60["mean_diff"] <= -0.15
        and ci_hi < 0.0
        and diff_60["mean_diff"] < neg_diff
    ):
        disposition = "CONTEXT_SIGNAL_PROMISING"
    else:
        disposition = "NO_MEANINGFUL_INCREMENTAL_VALUE"

    report = {
        "disposition": disposition,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
        "bolus_feature_gen_sec": feat_gen_s,
        "train_times_sec": train_times,
        "n_train": int(tr_rows.size),
        "n_val": int(va_rows.size),
        "n_holdout": int(hold_rows.size),
        "recent_560_in_tabular_mmap": in_tab_560,
        "arm_a_560_60m": _score_horizon(y_560[:, 11], arm_a_560[:, 11]),
        "horizons": horizon_results,
        "subgroups_60m": subgroups,
        "missing_context_and_delay_60m": robustness_60m,
    }
    out_p = root / "data_local/reports/phase117_bolus_experiment_private.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    aegis_dir = Path(__file__).resolve().parents[2]
    rep = run_experiment(aegis_dir)
    print(
        f"Disposition: {rep['disposition']} | "
        f"runtime={rep['total_runtime_sec']}s | "
        f"feat_gen={rep['bolus_feature_gen_sec']}s | "
        f"train_times={rep['train_times_sec']}"
    )
    for h, res in rep["horizons"].items():
        print(
            f"  {h}: A={res['Arm_A_frozen_lgbm']['mae']} "
            f"B={res['Arm_B_matched_control']['mae']} "
            f"C={res['Arm_C_glooko_bolus']['mae']} "
            f"Neg={res['Neg_ctrl_permuted']['mae']} | "
            f"C-B={res['paired_C_minus_B']}"
        )
    print("Subgroups 60m:")
    for s, res in rep["subgroups_60m"].items():
        print(
            f"  {s} (n={res['n_origins']}): B={res['Arm_B']['mae']} "
            f"C={res['Arm_C']['mae']} C-B={res['paired_C_minus_B']}"
        )
    print(
        "Robustness 60m:",
        json.dumps(rep["missing_context_and_delay_60m"], indent=2),
    )
