"""Phase 1.18 resumable causal bolus-context & portfolio reassessment runner.

Usage:
    uv run --project aegis-research python -m
    ml_research.phase118.run_reassessment --mode all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.ingest import load_processed_tables
from ml_research.phase18.calibration48 import selection_calibration_split
from ml_research.phase18.wave2 import prepare
from ml_research.phase19.feature_series import _write_series
from ml_research.phase19.sequence_channels import engineered_names
from ml_research.phase118.glooko_v3_causal import (
    compute_causal_bolus_features_v3,
)

HORIZONS: tuple[tuple[str, int], ...] = (
    ("30m", 5),
    ("60m", 11),
    ("120m", 23),
    ("240m", 47),
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def fast_block_mae_diff_ci(
    origins_utc: np.ndarray,
    y_true: np.ndarray,
    pred_b: np.ndarray,
    pred_c: np.ndarray,
    *,
    block_hours: int = 6,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """O(n_blocks) block-sum bootstrap CI for paired MAE difference (C - B)."""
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
    b_sums = np.bincount(inv, weights=diff)
    b_cnts = np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, nb, size=(n_boot, nb))
    boots = np.sum(b_sums[picks], axis=1) / np.sum(b_cnts[picks], axis=1)
    return {
        "mean_diff": round(pt, 4),
        "ci95": [
            round(float(np.quantile(boots, 0.025)), 4),
            round(float(np.quantile(boots, 0.975)), 4),
        ],
        "n_blocks": int(nb),
    }


def _save_or_load_arm_model(
    model_dir: Path,
    arm_name: str,
    hname: str,
    feature_names: list[str],
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    *,
    fit_if_missing: bool = True,
) -> tuple[lgb.Booster, dict[str, Any], bool]:
    mdir = Path(model_dir) / hname
    mdir.mkdir(parents=True, exist_ok=True)
    txt_p = mdir / "model.txt"
    meta_p = mdir / "metadata.json"

    if txt_p.is_file() and meta_p.is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        raw = txt_p.read_bytes()
        if (
            meta.get("model_sha256") == _sha256_bytes(raw)
            and meta.get("feature_names") == feature_names
            and meta.get("research_only") is True
            and meta.get("prohibited_for_treatment") is True
        ):
            return lgb.Booster(model_file=str(txt_p)), meta, True

    if not fit_if_missing:
        raise FileNotFoundError(f"Missing persisted model: {mdir}")

    m_tr = np.isfinite(y_tr)
    m_va = np.isfinite(y_va)
    reg = lgb.LGBMRegressor(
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
    reg.fit(
        x_tr[m_tr],
        y_tr[m_tr],
        eval_set=[(x_va[m_va], y_va[m_va])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    booster = reg.booster_
    tmp_txt = mdir / "model.txt.tmp"
    booster.save_model(str(tmp_txt))
    os.replace(tmp_txt, txt_p)
    raw = txt_p.read_bytes()
    meta = {
        "arm": arm_name,
        "horizon": hname,
        "feature_names": feature_names,
        "best_iteration": int(reg.best_iteration_),
        "params": reg.get_params(),
        "model_sha256": _sha256_bytes(raw),
        "n_train": int(np.sum(m_tr)),
        "n_val": int(np.sum(m_va)),
        "lightgbm_version": lgb.__version__,
        "numpy_version": np.__version__,
        "research_only": True,
        "prohibited_for_treatment": True,
    }
    tmp_m = mdir / "metadata.json.tmp"
    tmp_m.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp_m, meta_p)
    # Verify restoration parity immediately
    restored = lgb.Booster(model_file=str(txt_p))
    p1 = booster.predict(x_va[:32])
    p2 = restored.predict(x_va[:32])
    if not np.allclose(p1, p2, atol=1e-6):
        raise ValueError(f"Restoration parity failed for {arm_name} {hname}")
    return restored, meta, False


def _build_125_for_recent_560(
    root: Path,
    o_560: np.ndarray,
    selected_names: list[str],
    work_dir: Path,
) -> np.ndarray:
    """Construct the exact 125-feature contract for recent_trio_560."""
    tbl_v2 = load_processed_tables(root / "data_local/processed_v2")
    x72, n72, _ = build_feature_matrix(tbl_v2, o_560, Phase1Config())
    feat_560 = np.load(
        root / "data_local/phase114_real_eval/artifacts/features_sequences.npz"
    )
    # Build 4-col (560, 288, 4) from tbl_v2['cgm'] directly via _write_series
    cgm_tbl = tbl_v2["cgm"]
    ev = np.asarray(cgm_tbl["event_utc"], dtype=np.int64)
    val = np.asarray(cgm_tbl["glucose_mgdl"], dtype=np.float64)
    order = np.argsort(ev)
    ev, val = ev[order], val[order]
    win4 = np.full((o_560.size, 288, 4), np.nan, dtype=np.float32)
    for i, t in enumerate(o_560.tolist()):
        grid = np.arange(t - 287 * 300, t + 1, 300, dtype=np.int64)
        idx = np.searchsorted(ev, grid)
        for j, g_t in enumerate(grid):
            k = int(idx[j])
            best = np.nan
            if k < ev.size and abs(int(ev[k]) - int(g_t)) <= 150:
                best = val[k]
            elif k > 0 and abs(int(ev[k - 1]) - int(g_t)) <= 150:
                best = val[k - 1]
            win4[i, j, 0] = best
    del feat_560
    s_names = engineered_names()
    s_dir = root / "data_local/cache/phase118_560_series/series"
    s_dir.mkdir(parents=True, exist_ok=True)
    s_path = s_dir / "engineered_560.mmap"
    s_arr = _write_series(s_path, o_560, win4, cgm_tbl, s_names)

    all_cols: dict[str, np.ndarray] = {
        name: x72[:, idx] for idx, name in enumerate(n72)
    }
    for idx, name in enumerate(s_names):
        all_cols[name] = np.asarray(s_arr[:, idx], dtype=np.float32)
    return np.column_stack([all_cols[n] for n in selected_names]).astype(
        np.float32
    )


def run_reassessment(aegis_root: Path, *, mode: str = "all") -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(aegis_root).resolve()
    work_dir = root / "data_local/phase118_reassessment"
    work_dir.mkdir(parents=True, exist_ok=True)
    v3_dir = root / "data_local/processed_glooko_v3"
    man_v3 = json.loads(
        (v3_dir / "enrichment_v3_manifest.json").read_text(encoding="utf-8")
    )
    bol_df = pl.read_parquet(v3_dir / "bolus_unified_v3.parquet")
    cov_intervals = [tuple(x) for x in man_v3["coverage_intervals_utc"]]

    contract = json.loads(
        (
            root / "data_local/cache/phase19_wave2/selected_contract.json"
        ).read_text(encoding="utf-8")
    )
    base_names = list(contract["selected_names"])
    prep = prepare(root)
    origins_all = np.asarray(prep.origins, dtype=np.int64)
    targets_all = np.asarray(prep.targets, dtype=np.float64)
    tab = np.load(
        root / "data_local/cache/phase19_wave3/tabular.mmap", mmap_mode="r"
    )
    assert tab.shape == (origins_all.size, len(base_names))

    tr_rows = prep.cohort.train_rows
    cal_rows = prep.cohort.calibration_rows
    hold_rows = prep.cohort.holdout_rows
    sel, _ = selection_calibration_split(cal_rows.size, 48)
    va_rows = cal_rows[sel]

    t_f0 = time.perf_counter()
    bol_0_p = work_dir / "bolus_feats_0.npy"
    bol_300_p = work_dir / "bolus_feats_300.npy"
    if bol_0_p.is_file() and bol_300_p.is_file() and mode != "prepare":
        bol_feats_0 = np.load(bol_0_p)
        bol_feats_300 = np.load(bol_300_p)
        bol_names = [
            "obs_bolus_u_30m",
            "obs_bolus_u_2h",
            "obs_bolus_u_6h",
            "mins_since_last_obs_bolus",
            "obs_bolus_avail_30m",
            "obs_bolus_avail_2h",
            "obs_bolus_avail_6h",
        ]
    else:
        bol_feats_0, bol_names = compute_causal_bolus_features_v3(
            origins_all, bol_df, cov_intervals, delay_sec=0
        )
        bol_feats_300, _ = compute_causal_bolus_features_v3(
            origins_all, bol_df, cov_intervals, delay_sec=300
        )
        np.save(bol_0_p, bol_feats_0)
        np.save(bol_300_p, bol_feats_300)
    feat_gen_s = round(time.perf_counter() - t_f0, 3)

    if mode == "prepare":
        return {"status": "PREPARED", "feat_gen_s": feat_gen_s}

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

    # Availability-preserving negative control (permute within avail_6h == 1)
    rng = np.random.default_rng(123)
    bol_n_tr = bol_feats_0[tr_rows].copy()
    av_tr = np.flatnonzero(bol_n_tr[:, 6] == 1.0)
    bol_n_tr[av_tr, :4] = bol_n_tr[rng.permutation(av_tr), :4]
    bol_n_va = bol_feats_0[va_rows].copy()
    av_va = np.flatnonzero(bol_n_va[:, 6] == 1.0)
    bol_n_va[av_va, :4] = bol_n_va[rng.permutation(av_va), :4]
    x_n_tr = np.hstack([x_b_tr, bol_n_tr])
    x_n_va = np.hstack([x_b_va, bol_n_va])

    # Build 125-feature matrix for recent_trio_560
    ev_dir = root / "data_local/phase114_real_eval"
    ref_560 = json.loads(
        (ev_dir / "artifacts/predictions_incumbent.json").read_text(
            encoding="utf-8"
        )
    )
    prep_560 = np.load(ev_dir / "artifacts/causal_prep.npz")
    o_560 = prep_560["origins"].astype(np.int64)
    y_560 = prep_560["targets"].astype(np.float64)
    x_b_560_p = work_dir / "x_b_560.npy"
    if x_b_560_p.is_file():
        x_b_560 = np.load(x_b_560_p)
    else:
        x_b_560 = _build_125_for_recent_560(root, o_560, base_names, work_dir)
        np.save(x_b_560_p, x_b_560)
    bol_560, _ = compute_causal_bolus_features_v3(
        o_560, bol_df, cov_intervals, delay_sec=0
    )
    x_c_560 = np.hstack([x_b_560, bol_560])

    fit_missing = mode in ("all", "fit")
    arm_b_dir = root / "data_local/models/phase118_arm_b_v1"
    arm_c_dir = root / "data_local/models/phase118_arm_c_v1"
    arm_n_dir = root / "data_local/models/phase118_arm_n_v1"

    # Load frozen portfolio archives on holdout (77,838)
    c19 = root / "data_local/cache/phase19_wave3/predictions"
    c18 = root / "data_local/cache/phase18_wave3"
    broad_ho = np.load(c19 / "broad_lgbm_holdout.npy")
    recent_ho = np.load(c19 / "recent_lgbm_holdout.npy")
    parent_ho = np.load(c18 / "phase17_lightgbm_holdout.npy")
    lstm_ho = np.load(c18 / "phase17_lstm_holdout.npy")
    raw_ens_ho = 0.5 * (parent_ho + lstm_ho)
    cal_p = (
        root
        / "models_local/phase19_baseline_epoch/calibration"
        / "equal_weight_baseline.npz"
    )
    cal_npz = np.load(cal_p)
    cal_ens_ho = raw_ens_ho + cal_npz["offsets"].reshape(1, -1)

    y_ho = targets_all[hold_rows]
    o_ho = origins_all[hold_rows]

    trio_start_utc = None
    cgm_tbl = prep.tables.get("cgm") or {}
    if "source_name" in cgm_tbl and "event_utc" in cgm_tbl:
        srcs = np.asarray(cgm_tbl["source_name"]).astype(str)
        evts = np.asarray(cgm_tbl["event_utc"], dtype=np.int64)
        tm = np.char.find(srcs, "Trio") >= 0
        if np.any(tm):
            trio_start_utc = int(np.min(evts[tm]))

    cache_hits = 0
    fresh_fits = 0
    horizon_results: dict[str, Any] = {}
    recent_560_results: dict[str, Any] = {}
    pred_b_60 = pred_c_60 = pred_c_delay = pred_c_masked = None

    pc_dir = ev_dir / "prediction_cache"
    broad_560 = np.load(pc_dir / ref_560["cache_keys"]["broad"] / "median.npy")
    recent_560 = np.load(
        pc_dir / ref_560["cache_keys"]["recent"] / "median.npy"
    )
    parent_560 = np.load(
        pc_dir / ref_560["cache_keys"]["parent"] / "median.npy"
    )
    lstm_560 = np.load(pc_dir / ref_560["cache_keys"]["lstm"] / "median.npy")
    raw_560 = np.load(pc_dir / ref_560["cache_keys"]["ensemble"] / "median.npy")
    cal_560 = np.load(ev_dir / "artifacts/calibrated.npz")["point"]

    for hname, step in HORIZONS:
        mb, _, hb = _save_or_load_arm_model(
            arm_b_dir,
            "Arm_B",
            hname,
            base_names,
            x_b_tr,
            targets_all[tr_rows, step],
            x_b_va,
            targets_all[va_rows, step],
            fit_if_missing=fit_missing,
        )
        mc, _, hc = _save_or_load_arm_model(
            arm_c_dir,
            "Arm_C",
            hname,
            base_names + bol_names,
            x_c_tr,
            targets_all[tr_rows, step],
            x_c_va,
            targets_all[va_rows, step],
            fit_if_missing=fit_missing,
        )
        mn, _, hn = _save_or_load_arm_model(
            arm_n_dir,
            "Arm_N",
            hname,
            base_names + bol_names,
            x_n_tr,
            targets_all[tr_rows, step],
            x_n_va,
            targets_all[va_rows, step],
            fit_if_missing=fit_missing,
        )
        cache_hits += int(hb) + int(hc) + int(hn)
        fresh_fits += (1 - int(hb)) + (1 - int(hc)) + (1 - int(hn))

        pb = mb.predict(x_b_ho)
        pc = mc.predict(x_c_ho)
        pn = mn.predict(x_c_ho)
        horizon_results[hname] = {
            "broad_lgbm": _score_horizon(y_ho[:, step], broad_ho[:, step]),
            "recent_lgbm": _score_horizon(y_ho[:, step], recent_ho[:, step]),
            "parent_lgbm": _score_horizon(y_ho[:, step], parent_ho[:, step]),
            "contextual_lstm": _score_horizon(y_ho[:, step], lstm_ho[:, step]),
            "raw_ensemble": _score_horizon(y_ho[:, step], raw_ens_ho[:, step]),
            "calibrated_ensemble": _score_horizon(
                y_ho[:, step], cal_ens_ho[:, step]
            ),
            "Arm_B_matched_control": _score_horizon(y_ho[:, step], pb),
            "Arm_C_glooko_v3_bolus": _score_horizon(y_ho[:, step], pc),
            "Arm_N_avail_preserving": _score_horizon(y_ho[:, step], pn),
            "paired_C_minus_B_6h": fast_block_mae_diff_ci(
                o_ho, y_ho[:, step], pb, pc, block_hours=6
            ),
            "paired_C_minus_B_12h": fast_block_mae_diff_ci(
                o_ho, y_ho[:, step], pb, pc, block_hours=12
            ),
            "paired_C_minus_B_24h": fast_block_mae_diff_ci(
                o_ho, y_ho[:, step], pb, pc, block_hours=24
            ),
            "paired_N_minus_B_6h": fast_block_mae_diff_ci(
                o_ho, y_ho[:, step], pb, pn, block_hours=6
            ),
        }

        pb_560 = mb.predict(x_b_560)
        pc_560 = mc.predict(x_c_560)
        pn_560 = mn.predict(x_c_560)
        recent_560_results[hname] = {
            "broad_lgbm": _score_horizon(y_560[:, step], broad_560[:, step]),
            "recent_lgbm": _score_horizon(y_560[:, step], recent_560[:, step]),
            "parent_lgbm": _score_horizon(y_560[:, step], parent_560[:, step]),
            "contextual_lstm": _score_horizon(
                y_560[:, step], lstm_560[:, step]
            ),
            "raw_ensemble": _score_horizon(y_560[:, step], raw_560[:, step]),
            "calibrated_ensemble": _score_horizon(
                y_560[:, step], cal_560[:, step]
            ),
            "Arm_B_matched_control": _score_horizon(y_560[:, step], pb_560),
            "Arm_C_glooko_v3_bolus": _score_horizon(y_560[:, step], pc_560),
            "Arm_N_avail_preserving": _score_horizon(y_560[:, step], pn_560),
            "paired_C_minus_B_6h": fast_block_mae_diff_ci(
                o_560, y_560[:, step], pb_560, pc_560, block_hours=6
            ),
        }
        if step == 11:
            pred_b_60 = pb
            pred_c_60 = pc
            pred_c_delay = mc.predict(x_c_ho_delay)
            pred_c_masked = mc.predict(x_c_ho_masked)

    assert pred_b_60 is not None and pred_c_60 is not None
    b_ho = bol_feats_0[hold_rows]
    avail_6h = b_ho[:, 6] == 1.0
    subgroups: dict[str, Any] = {}
    for sname, mask in [
        ("recent_bolus_6h", avail_6h & (b_ho[:, 2] > 0.0)),
        ("no_recent_bolus_6h", avail_6h & (b_ho[:, 2] == 0.0)),
        ("unavailable_bolus_6h", ~avail_6h),
    ]:
        subgroups[sname] = {
            "n_origins": int(np.sum(mask)),
            "Arm_B": _score_horizon(y_ho[mask, 11], pred_b_60[mask]),
            "Arm_C": _score_horizon(y_ho[mask, 11], pred_c_60[mask]),
            "paired_C_minus_B": fast_block_mae_diff_ci(
                o_ho[mask], y_ho[mask, 11], pred_b_60[mask], pred_c_60[mask]
            ),
        }
    if trio_start_utc is not None:
        for sname, mask in [
            ("era_pre_trio", o_ho < trio_start_utc),
            ("era_earlier_trio", o_ho >= trio_start_utc),
        ]:
            subgroups[sname] = {
                "n_origins": int(np.sum(mask)),
                "Arm_B": _score_horizon(y_ho[mask, 11], pred_b_60[mask]),
                "Arm_C": _score_horizon(y_ho[mask, 11], pred_c_60[mask]),
                "paired_C_minus_B": fast_block_mae_diff_ci(
                    o_ho[mask], y_ho[mask, 11], pred_b_60[mask], pred_c_60[mask]
                ),
            }

    # Explain Arm B vs frozen historical tree
    n_tr_finite = int(np.sum(np.isfinite(x_b_tr).any(axis=1)))
    diff_60 = horizon_results["60m"]["paired_C_minus_B_6h"]
    ci_hi = (diff_60.get("ci95") or [0.0, 0.0])[1]
    neg_d = horizon_results["60m"]["paired_N_minus_B_6h"]["mean_diff"] or 0.0
    if (
        diff_60["mean_diff"] is not None
        and diff_60["mean_diff"] <= -0.15
        and ci_hi < 0.0
        and diff_60["mean_diff"] < neg_d
    ):
        bolus_disp = "CONTEXT_SIGNAL_PROMISING"
    else:
        bolus_disp = "NO_MEANINGFUL_INCREMENTAL_VALUE"

    report = {
        "bolus_disposition": bolus_disp,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
        "bolus_feature_gen_sec": feat_gen_s,
        "model_cache_hits": cache_hits,
        "model_fresh_fits": fresh_fits,
        "control_diagnostics": {
            "n_train_rows": int(tr_rows.size),
            "n_train_finite_tabular_rows": n_tr_finite,
            "n_features_control": len(base_names),
            "n_val_rows": int(va_rows.size),
            "n_holdout_rows": int(hold_rows.size),
        },
        "historical_holdout": horizon_results,
        "recent_trio_560": recent_560_results,
        "subgroups_60m": subgroups,
        "robustness_60m": {
            "delay_300s": _score_horizon(y_ho[:, 11], pred_c_delay),
            "all_bolus_masked": _score_horizon(y_ho[:, 11], pred_c_masked),
        },
    }
    out_p = root / "data_local/reports/phase118_reassessment_private.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("all", "prepare", "fit", "evaluate", "report"),
        default="all",
    )
    args = parser.parse_args()
    aegis_dir = Path(__file__).resolve().parents[2]
    rep = run_reassessment(aegis_dir, mode=args.mode)
    if args.mode == "prepare":
        print(json.dumps(rep, indent=2))
    else:
        print(
            f"Bolus disposition: {rep['bolus_disposition']} | "
            f"runtime={rep['total_runtime_sec']}s | "
            f"hits={rep['model_cache_hits']} fits={rep['model_fresh_fits']}"
        )
        print("Control diagnostics:", rep["control_diagnostics"])
        print("\n=== Historical Holdout (77,838) ===")
        for h, r in rep["historical_holdout"].items():
            b_m = r["broad_lgbm"]["mae"]
            rc_m = r["recent_lgbm"]["mae"]
            p_m = r["parent_lgbm"]["mae"]
            l_m = r["contextual_lstm"]["mae"]
            re_m = r["raw_ensemble"]["mae"]
            ce_m = r["calibrated_ensemble"]["mae"]
            ab_m = r["Arm_B_matched_control"]["mae"]
            ac_m = r["Arm_C_glooko_v3_bolus"]["mae"]
            an_m = r["Arm_N_avail_preserving"]["mae"]
            cb = r["paired_C_minus_B_6h"]
            print(
                f"  {h}: broad={b_m} recent={rc_m} parent={p_m} lstm={l_m} "
                f"raw_ens={re_m} cal_ens={ce_m} | "
                f"ArmB={ab_m} ArmC={ac_m} ArmN={an_m} | C-B(6h)={cb}"
            )
        print("\n=== Recent Trio 560 ===")
        for h, r in rep["recent_trio_560"].items():
            p_m = r["parent_lgbm"]["mae"]
            l_m = r["contextual_lstm"]["mae"]
            ce_m = r["calibrated_ensemble"]["mae"]
            ab_m = r["Arm_B_matched_control"]["mae"]
            ac_m = r["Arm_C_glooko_v3_bolus"]["mae"]
            an_m = r["Arm_N_avail_preserving"]["mae"]
            cb = r["paired_C_minus_B_6h"]
            print(
                f"  {h}: parent={p_m} lstm={l_m} cal_ens={ce_m} | "
                f"ArmB={ab_m} ArmC={ac_m} ArmN={an_m} | C-B(6h)={cb}"
            )
