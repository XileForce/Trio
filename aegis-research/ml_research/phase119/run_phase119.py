"""Phase 1.19 truthful 5-mode runner: prepare, fit, predict, evaluate."""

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

from ml_research.artifacts import load_frozen_bundle
from ml_research.config import Phase1Config
from ml_research.ingest import load_processed_tables
from ml_research.phase18.calibration48 import selection_calibration_split
from ml_research.phase18.wave2 import prepare as prepare_phase18
from ml_research.phase118.glooko_v3_causal import (
    _sha256_file,
    compute_causal_bolus_features_v3,
)
from ml_research.phase118.run_reassessment import fast_block_mae_diff_ci
from ml_research.phase119.audit_matrix import (
    HORIZONS,
    _sha256_array,
    build_materialized_mask,
)
from ml_research.phase119.causal_features_125 import (
    FEATURE_BUILDER_VERSION,
    build_causal_125_features,
)
from ml_research.phase119.glooko_v4_causal import (
    BOLUS_FEATURE_NAMES,
    V4_IMPL_VERSION,
)

RUNNER_VERSION = "phase119.run_phase119.v1"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(tmp, path)


def _dep_versions() -> dict[str, str]:
    return {"lightgbm": lgb.__version__, "numpy": np.__version__}


_DEFAULT_TRAINING_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "n_estimators": 500,
    "learning_rate": 0.04,
    "num_leaves": 31,
    "min_child_samples": 80,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "early_stopping_rounds": 50,
}


def _save_or_load_arm_model_v2(
    model_dir: Path,
    arm_name: str,
    hname: str,
    feature_names: list[str],
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    o_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    o_va: np.ndarray,
    mat_mask_sha: str,
    avail_semantics: str,
    source_impl: dict[str, str],
    *,
    training_params: dict[str, Any] | None = None,
    fit_if_missing: bool = True,
    allow_legacy_v1_metadata: bool = False,
) -> tuple[lgb.Booster, dict[str, Any], bool]:
    """Persist or reload LightGBM model bound to complete training inputs."""
    mdir = Path(model_dir) / hname
    mdir.mkdir(parents=True, exist_ok=True)
    txt_p = mdir / "model.txt"
    meta_p = mdir / "metadata.json"

    t_cfg = dict(_DEFAULT_TRAINING_PARAMS)
    if training_params:
        t_cfg.update(training_params)

    m_tr = np.isfinite(y_tr)
    m_va = np.isfinite(y_va)
    x_tr_f = np.ascontiguousarray(x_tr[m_tr], dtype=np.float32)
    y_tr_f = np.ascontiguousarray(y_tr[m_tr], dtype=np.float64)
    o_tr_f = np.ascontiguousarray(o_tr[m_tr], dtype=np.int64)
    x_va_f = np.ascontiguousarray(x_va[m_va], dtype=np.float32)
    y_va_f = np.ascontiguousarray(y_va[m_va], dtype=np.float64)
    o_va_f = np.ascontiguousarray(o_va[m_va], dtype=np.int64)

    base_binding = {
        "arm": arm_name,
        "horizon": hname,
        "feature_names": feature_names,
        "x_tr_sha256": _sha256_array(x_tr_f),
        "y_tr_sha256": _sha256_array(y_tr_f),
        "tr_origins_sha256": _sha256_array(o_tr_f),
        "x_va_sha256": _sha256_array(x_va_f),
        "y_va_sha256": _sha256_array(y_va_f),
        "va_origins_sha256": _sha256_array(o_va_f),
        "materialization_mask_sha256": mat_mask_sha,
        "availability_semantics": avail_semantics,
        "source_impl": source_impl,
        "dependency_versions": _dep_versions(),
        "n_train": int(x_tr_f.shape[0]),
        "n_val": int(x_va_f.shape[0]),
    }
    strict_binding = {
        **base_binding,
        "training_params": t_cfg,
        "runner_version": RUNNER_VERSION,
    }

    if txt_p.is_file() and meta_p.is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        raw = txt_p.read_bytes()
        strict_ok = all(meta.get(k) == v for k, v in strict_binding.items())
        legacy_ok = (
            allow_legacy_v1_metadata
            and "training_params" not in meta
            and all(meta.get(k) == v for k, v in base_binding.items())
        )
        if (
            (strict_ok or legacy_ok)
            and meta.get("model_sha256") == _sha256_bytes(raw)
            and meta.get("research_only") is True
            and meta.get("prohibited_for_treatment") is True
        ):
            return lgb.Booster(model_file=str(txt_p)), meta, True

    if not fit_if_missing:
        raise FileNotFoundError(f"Missing/invalid model cache: {mdir}")

    reg = lgb.LGBMRegressor(
        objective=str(t_cfg["objective"]),
        n_estimators=int(t_cfg["n_estimators"]),
        learning_rate=float(t_cfg["learning_rate"]),
        num_leaves=int(t_cfg["num_leaves"]),
        min_child_samples=int(t_cfg["min_child_samples"]),
        subsample=float(t_cfg["subsample"]),
        subsample_freq=int(t_cfg["subsample_freq"]),
        colsample_bytree=float(t_cfg["colsample_bytree"]),
        random_state=int(t_cfg["random_state"]),
        n_jobs=8,
        verbose=-1,
    )
    reg.fit(
        x_tr_f,
        y_tr_f,
        eval_set=[(x_va_f, y_va_f)],
        callbacks=[
            lgb.early_stopping(
                int(t_cfg["early_stopping_rounds"]), verbose=False
            )
        ],
    )
    booster = reg.booster_
    tmp_txt = mdir / "model.txt.tmp"
    booster.save_model(str(tmp_txt))
    os.replace(tmp_txt, txt_p)
    raw = txt_p.read_bytes()
    meta = {
        **strict_binding,
        "best_iteration": int(reg.best_iteration_),
        "params": reg.get_params(),
        "model_sha256": _sha256_bytes(raw),
        "research_only": True,
        "prohibited_for_treatment": True,
    }
    _atomic_json(meta_p, meta)

    restored = lgb.Booster(model_file=str(txt_p))
    probe = x_va_f[: min(32, x_va_f.shape[0])]
    if not np.allclose(
        booster.predict(probe), restored.predict(probe), atol=1e-6
    ):
        raise ValueError(f"Restoration parity failed for {arm_name} {hname}")
    return restored, meta, False


def _write_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _save_pred(
    pred_dir: Path,
    model_id: str,
    split: str,
    hname: str,
    pred: np.ndarray,
    origins: np.ndarray,
    model_sha: str,
    *,
    embed_origins: bool = False,
) -> dict[str, Any]:
    out_dir = Path(pred_dir) / model_id / split
    arr = np.ascontiguousarray(pred, dtype=np.float32)
    npz_p = out_dir / f"{hname}.npz"
    arrays = {"pred": arr}
    if embed_origins:
        arrays["origins"] = origins
    _write_npz_atomic(npz_p, **arrays)
    man = {
        "model_id": model_id,
        "split": split,
        "horizon": hname,
        "n_rows": int(arr.shape[0]),
        "pred_sha256": _sha256_array(arr),
        "origins_sha256": _sha256_array(origins),
        "model_sha256": model_sha,
    }
    _atomic_json(out_dir / f"{hname}.manifest.json", man)
    return man


def _load_verified_pred(
    pred_dir: Path,
    model_id: str,
    split: str,
    hname: str,
    origins: np.ndarray,
    *,
    expected_model_sha: str | None = None,
    expected_horizon: str | None = None,
    expected_split: str | None = None,
    expected_n_rows: int | None = None,
) -> np.ndarray:
    out_dir = Path(pred_dir) / model_id / split
    man_p = out_dir / f"{hname}.manifest.json"
    npz_p = out_dir / f"{hname}.npz"
    if not man_p.is_file() or not npz_p.is_file():
        raise FileNotFoundError(f"Missing prediction bundle: {out_dir}/{hname}")
    man = json.loads(man_p.read_text(encoding="utf-8"))
    exp_h = expected_horizon or hname
    exp_s = expected_split or split
    exp_n = (
        expected_n_rows if expected_n_rows is not None else int(origins.size)
    )
    if man.get("horizon") != exp_h:
        raise ValueError(
            f"Horizon mismatch in {model_id}/{split}/{hname}: "
            f"{man.get('horizon')} != {exp_h}"
        )
    if man.get("split") != exp_s:
        raise ValueError(
            f"Split mismatch in {model_id}/{split}/{hname}: "
            f"{man.get('split')} != {exp_s}"
        )
    if man.get("n_rows") != exp_n:
        raise ValueError(
            f"Row count mismatch in {model_id}/{split}/{hname}: "
            f"{man.get('n_rows')} != {exp_n}"
        )
    if (
        expected_model_sha is not None
        and man.get("model_sha256") != expected_model_sha
    ):
        raise ValueError(f"Model SHA mismatch in {model_id}/{split}/{hname}")
    if man.get("origins_sha256") != _sha256_array(origins):
        raise ValueError(
            f"Origin mismatch in prediction bundle {model_id}/{split}/{hname}"
        )
    with np.load(npz_p) as z:
        arr = np.asarray(z["pred"], dtype=np.float32)
    if arr.shape != (exp_n,):
        raise ValueError(
            f"Shape mismatch in {model_id}/{split}/{hname}: {arr.shape}"
        )
    if man.get("pred_sha256") != _sha256_array(arr):
        raise ValueError(
            f"Checksum mismatch in prediction bundle {model_id}/{split}/{hname}"
        )
    return arr


def _score_full(
    y_true: np.ndarray, y_pred: np.ndarray, bg_now: np.ndarray
) -> dict[str, Any]:
    elig = np.isfinite(y_true)
    n_elig = int(np.sum(elig))
    ok = elig & np.isfinite(y_pred)
    n_ok = int(np.sum(ok))
    if n_ok == 0:
        return {
            "n_eligible": n_elig,
            "n_predicted": 0,
            "availability_pct": 0.0,
            "abstention_pct": 100.0,
            "mae": None,
        }
    err = y_pred[ok] - y_true[ok]
    ae = np.abs(err)
    bg_ok = ok & np.isfinite(bg_now)
    if np.any(bg_ok):
        dy_t = y_true[bg_ok] - bg_now[bg_ok]
        dy_p = y_pred[bg_ok] - bg_now[bg_ok]
        dir_acc = round(
            float(np.mean(np.sign(dy_t) == np.sign(dy_p))) * 100.0, 2
        )
    else:
        dir_acc = None
    avail_pct = round(100.0 * n_ok / max(1, n_elig), 2)
    return {
        "n_eligible": n_elig,
        "n_predicted": n_ok,
        "availability_pct": avail_pct,
        "abstention_pct": round(100.0 - avail_pct, 2),
        "mae": round(float(np.mean(ae)), 4),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 4),
        "bias": round(float(np.mean(err)), 4),
        "med_ae": round(float(np.median(ae)), 4),
        "p95_ae": round(float(np.quantile(ae, 0.95)), 4),
        "p99_ae": round(float(np.quantile(ae, 0.99)), 4),
        "directional_accuracy_pct": dir_acc,
    }


def _evaluate_horizon_models(
    models: dict[str, np.ndarray],
    y_true: np.ndarray,
    bg_now: np.ndarray,
) -> dict[str, Any]:
    """Return separate native and common-matched-cell metrics."""
    native = {m: _score_full(y_true, p, bg_now) for m, p in models.items()}
    common_mask = np.isfinite(y_true)
    for p in models.values():
        common_mask &= np.isfinite(p)
    n_common = int(np.sum(common_mask))
    matched = {}
    for m, p in models.items():
        s = _score_full(
            y_true[common_mask], p[common_mask], bg_now[common_mask]
        )
        s["n_matched"] = n_common
        matched[m] = s
    return {
        "n_common_matched": n_common,
        "native": native,
        "common_matched": matched,
    }


def _prepare_stage(root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cache_dir = root / "data_local/phase119_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    v4_dir = root / "data_local/processed_glooko_v4"
    man_v4 = json.loads(
        (v4_dir / "enrichment_v4_manifest.json").read_text(encoding="utf-8")
    )
    bol_df = pl.read_parquet(v4_dir / "bolus_unified_v4.parquet")
    cov_intervals = [tuple(x) for x in man_v4["coverage_intervals_utc"]]

    contract = json.loads(
        (
            root / "data_local/cache/phase19_wave2/selected_contract.json"
        ).read_text(encoding="utf-8")
    )
    selected_names = list(contract["selected_names"])
    prep = prepare_phase18(root)
    origins_all = np.asarray(prep.origins, dtype=np.int64)
    mat_info = build_materialized_mask(root, origins_all.size)
    mat_mask = mat_info["materialized_mask"]

    ev_dir = root / "data_local/phase114_real_eval"
    prep_560 = np.load(ev_dir / "artifacts/causal_prep.npz")
    o_560 = prep_560["origins"].astype(np.int64)

    # Measure per-1000-row causal reconstruction cost on 256 origins
    tbl_v2 = load_processed_tables(root / "data_local/processed_v2")
    t_b0 = time.perf_counter()
    _ = build_causal_125_features(root, tbl_v2, o_560[:256], selected_names)
    cost_per_1k = round((time.perf_counter() - t_b0) * (1000.0 / 256.0), 3)

    x_b_560 = build_causal_125_features(root, tbl_v2, o_560, selected_names)
    bol_0, _ = compute_causal_bolus_features_v3(
        origins_all, bol_df, cov_intervals, delay_sec=0
    )
    bol_300, _ = compute_causal_bolus_features_v3(
        origins_all, bol_df, cov_intervals, delay_sec=300
    )
    bol_560, _ = compute_causal_bolus_features_v3(
        o_560, bol_df, cov_intervals, delay_sec=0
    )

    _write_npz_atomic(cache_dir / "x_b_560.npz", x=x_b_560)
    _write_npz_atomic(
        cache_dir / "bolus_v4_features.npz",
        bol_0=bol_0,
        bol_300=bol_300,
        bol_560=bol_560,
    )
    _write_npz_atomic(cache_dir / "materialized_mask.npz", mask=mat_mask)

    manifest = {
        "impl_version": RUNNER_VERSION,
        "feature_builder_version": FEATURE_BUILDER_VERSION,
        "v4_impl_version": V4_IMPL_VERSION,
        "v2_cgm_sha256": _sha256_file(
            root / "data_local/processed_v2/cgm.parquet"
        ),
        "bolus_unified_v4_sha256": man_v4["bolus_unified_sha256"],
        "selected_contract_sha256": hashlib.sha256(
            json.dumps(selected_names).encode("utf-8")
        ).hexdigest(),
        "origins_all_sha256": _sha256_array(origins_all),
        "o_560_sha256": _sha256_array(o_560),
        "mat_mask_sha256": _sha256_array(mat_mask),
        "x_b_560_sha256": _sha256_array(x_b_560),
        "bol_0_sha256": _sha256_array(bol_0),
        "bol_300_sha256": _sha256_array(bol_300),
        "bol_560_sha256": _sha256_array(bol_560),
        "causal_125_sec_per_1k_rows": cost_per_1k,
        "est_full_172557_rows_sec": round(cost_per_1k * 172.557, 1),
        "dependency_versions": _dep_versions(),
    }
    _atomic_json(cache_dir / "prepare_manifest.json", manifest)
    return {
        "mode": "prepare",
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "causal_125_sec_per_1k_rows": cost_per_1k,
        "est_full_172557_rows_sec": manifest["est_full_172557_rows_sec"],
    }


def _load_prepared(root: Path) -> dict[str, Any]:
    cdir = root / "data_local/phase119_cache"
    man_p = cdir / "prepare_manifest.json"
    if not man_p.is_file():
        raise FileNotFoundError(f"Missing prepare_manifest.json: {man_p}")
    man = json.loads(man_p.read_text(encoding="utf-8"))

    # Verify current source, contract, and implementation bindings
    v4_man_p = (
        root / "data_local/processed_glooko_v4/enrichment_v4_manifest.json"
    )
    v4_man = json.loads(v4_man_p.read_text(encoding="utf-8"))
    sc_p = root / "data_local/cache/phase19_wave2/selected_contract.json"
    sc = json.loads(sc_p.read_text(encoding="utf-8"))
    sc_sha = hashlib.sha256(
        json.dumps(list(sc["selected_names"])).encode("utf-8")
    ).hexdigest()
    v2_cgm_sha = _sha256_file(root / "data_local/processed_v2/cgm.parquet")
    checks = (
        ("feature_builder_version", FEATURE_BUILDER_VERSION),
        ("v4_impl_version", V4_IMPL_VERSION),
        ("v2_cgm_sha256", v2_cgm_sha),
        ("bolus_unified_v4_sha256", v4_man.get("bolus_unified_sha256")),
        ("selected_contract_sha256", sc_sha),
        ("dependency_versions", _dep_versions()),
    )
    for k, expected in checks:
        if man.get(k) != expected:
            raise ValueError(f"Prepared cache stale/mismatch on {k}")

    with np.load(cdir / "x_b_560.npz") as z:
        x_b_560 = np.asarray(z["x"], dtype=np.float32)
    with np.load(cdir / "bolus_v4_features.npz") as z:
        bol_0 = np.asarray(z["bol_0"], dtype=np.float32)
        bol_300 = np.asarray(z["bol_300"], dtype=np.float32)
        bol_560 = np.asarray(z["bol_560"], dtype=np.float32)
    with np.load(cdir / "materialized_mask.npz") as z:
        mat_mask = np.asarray(z["mask"], dtype=bool)
    for arr, key in (
        (x_b_560, "x_b_560_sha256"),
        (bol_0, "bol_0_sha256"),
        (bol_300, "bol_300_sha256"),
        (bol_560, "bol_560_sha256"),
        (mat_mask, "mat_mask_sha256"),
    ):
        if _sha256_array(arr) != man.get(key):
            raise ValueError(f"Prepared {key} checksum mismatch")
    return {
        "manifest": man,
        "x_b_560": x_b_560,
        "bol_0": bol_0,
        "bol_300": bol_300,
        "bol_560": bol_560,
        "mat_mask": mat_mask,
    }


def run_phase119(aegis_root: Path, *, mode: str = "all") -> dict[str, Any]:
    root = Path(aegis_root).resolve()
    modes = (
        ("prepare", "fit", "predict", "evaluate", "report")
        if mode == "all"
        else (mode,)
    )
    out: dict[str, Any] = {}
    for m in modes:
        if m == "prepare":
            out["prepare"] = _prepare_stage(root)
        elif m == "fit":
            out["fit"] = _fit_stage(root)
        elif m == "predict":
            out["predict"] = _predict_stage(root)
        elif m == "evaluate":
            out["evaluate"] = _evaluate_stage(root)
        elif m == "report":
            out["report"] = _report_stage(root)
        else:
            raise ValueError(f"Unknown mode: {m}")
    return out


def _context_splits(root: Path) -> dict[str, Any]:
    prep = prepare_phase18(root)
    origins_all = np.asarray(prep.origins, dtype=np.int64)
    targets_all = np.asarray(prep.targets, dtype=np.float64)
    contract = json.loads(
        (
            root / "data_local/cache/phase19_wave2/selected_contract.json"
        ).read_text(encoding="utf-8")
    )
    base_names = list(contract["selected_names"])
    tab = np.load(
        root / "data_local/cache/phase19_wave3/tabular.mmap", mmap_mode="r"
    )
    tr_all = prep.cohort.train_rows
    cal_all = prep.cohort.calibration_rows
    ho_all = prep.cohort.holdout_rows
    sel, _ = selection_calibration_split(cal_all.size, 48)
    va_all = cal_all[sel]

    prep_data = _load_prepared(root)
    mat = prep_data["mat_mask"]
    tr_rows = tr_all[mat[tr_all]]
    va_rows = va_all[mat[va_all]]
    ho_rows = ho_all[mat[ho_all]]

    ev_dir = root / "data_local/phase114_real_eval"
    prep_560 = np.load(ev_dir / "artifacts/causal_prep.npz")
    o_560 = prep_560["origins"].astype(np.int64)
    y_560 = prep_560["targets"].astype(np.float64)

    return {
        "prep": prep,
        "origins_all": origins_all,
        "targets_all": targets_all,
        "base_names": base_names,
        "tab": tab,
        "tr_rows": tr_rows,
        "va_rows": va_rows,
        "ho_rows": ho_rows,
        "o_560": o_560,
        "y_560": y_560,
        **prep_data,
    }


def _arm_n_bolus(bol: np.ndarray, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = bol.copy()
    av = np.flatnonzero(out[:, 6] == 1.0)
    out[av, :4] = out[rng.permutation(av), :4]
    return out


def _fit_stage(root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    ctx = _context_splits(root)
    tab = ctx["tab"]
    tr_rows, va_rows = ctx["tr_rows"], ctx["va_rows"]
    origins_all, targets_all = ctx["origins_all"], ctx["targets_all"]
    bol_0 = ctx["bol_0"]
    base_names = ctx["base_names"]
    bol_names = list(BOLUS_FEATURE_NAMES)
    mat_sha = ctx["manifest"]["mat_mask_sha256"]
    src_impl = {
        "feature_builder": FEATURE_BUILDER_VERSION,
        "glooko_v4": V4_IMPL_VERSION,
    }

    x_b_tr = np.asarray(tab[tr_rows], dtype=np.float32)
    x_b_va = np.asarray(tab[va_rows], dtype=np.float32)
    x_c_tr = np.hstack([x_b_tr, bol_0[tr_rows]])
    x_c_va = np.hstack([x_b_va, bol_0[va_rows]])
    x_n_tr = np.hstack([x_b_tr, _arm_n_bolus(bol_0[tr_rows], seed=123)])
    x_n_va = np.hstack([x_b_va, _arm_n_bolus(bol_0[va_rows], seed=123)])

    hits = fits = 0
    for hname, step in HORIZONS:
        y_tr = targets_all[tr_rows, step]
        y_va = targets_all[va_rows, step]
        o_tr = origins_all[tr_rows]
        o_va = origins_all[va_rows]
        for arm_id, mdir, fnames, xt, xv, sem in (
            (
                "Arm_B",
                root / "data_local/models/phase119_arm_b_v1",
                base_names,
                x_b_tr,
                x_b_va,
                "materialized_base_125",
            ),
            (
                "Arm_C",
                root / "data_local/models/phase119_arm_c_v1",
                base_names + bol_names,
                x_c_tr,
                x_c_va,
                "glooko_v4_causal_7_bolus",
            ),
            (
                "Arm_N",
                root / "data_local/models/phase119_arm_n_v1",
                base_names + bol_names,
                x_n_tr,
                x_n_va,
                "glooko_v4_avail_preserving_perm",
            ),
        ):
            _, _, hit = _save_or_load_arm_model_v2(
                mdir,
                arm_id,
                hname,
                fnames,
                xt,
                y_tr,
                o_tr,
                xv,
                y_va,
                o_va,
                mat_sha,
                sem,
                src_impl,
                fit_if_missing=True,
                allow_legacy_v1_metadata=True,
            )
            hits += int(hit)
            fits += int(not hit)
    return {
        "mode": "fit",
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "model_cache_hits": hits,
        "model_fresh_fits": fits,
    }


def _predict_stage(root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    ctx = _context_splits(root)
    tab = ctx["tab"]
    tr_rows, va_rows, ho_rows = ctx["tr_rows"], ctx["va_rows"], ctx["ho_rows"]
    origins_all, targets_all = ctx["origins_all"], ctx["targets_all"]
    o_ho, o_560 = origins_all[ho_rows], ctx["o_560"]
    bol_0, bol_300, bol_560 = ctx["bol_0"], ctx["bol_300"], ctx["bol_560"]
    base_names = ctx["base_names"]
    bol_names = list(BOLUS_FEATURE_NAMES)
    mat_sha = ctx["manifest"]["mat_mask_sha256"]
    src_impl = {
        "feature_builder": FEATURE_BUILDER_VERSION,
        "glooko_v4": V4_IMPL_VERSION,
    }
    pred_dir = root / "data_local/phase119_predictions"

    x_b_tr = np.asarray(tab[tr_rows], dtype=np.float32)
    x_b_va = np.asarray(tab[va_rows], dtype=np.float32)
    x_b_ho = np.asarray(tab[ho_rows], dtype=np.float32)
    x_b_560 = ctx["x_b_560"]

    x_c_tr = np.hstack([x_b_tr, bol_0[tr_rows]])
    x_c_va = np.hstack([x_b_va, bol_0[va_rows]])
    x_c_ho = np.hstack([x_b_ho, bol_0[ho_rows]])
    x_c_ho_del = np.hstack([x_b_ho, bol_300[ho_rows]])
    masked_bol = np.full(
        (ho_rows.size, len(bol_names)), np.nan, dtype=np.float32
    )
    masked_bol[:, 4:] = 0.0
    x_c_ho_msk = np.hstack([x_b_ho, masked_bol])
    x_c_560 = np.hstack([x_b_560, bol_560])

    x_n_tr = np.hstack([x_b_tr, _arm_n_bolus(bol_0[tr_rows], seed=123)])
    x_n_va = np.hstack([x_b_va, _arm_n_bolus(bol_0[va_rows], seed=123)])
    x_n_ho = np.hstack([x_b_ho, bol_0[ho_rows]])
    x_n_560 = np.hstack([x_b_560, bol_560])

    inferences = 0
    for hname, step in HORIZONS:
        y_tr = targets_all[tr_rows, step]
        y_va = targets_all[va_rows, step]
        o_tr, o_va = origins_all[tr_rows], origins_all[va_rows]

        mb, meta_b, _ = _save_or_load_arm_model_v2(
            root / "data_local/models/phase119_arm_b_v1",
            "Arm_B",
            hname,
            base_names,
            x_b_tr,
            y_tr,
            o_tr,
            x_b_va,
            y_va,
            o_va,
            mat_sha,
            "materialized_base_125",
            src_impl,
            fit_if_missing=False,
            allow_legacy_v1_metadata=True,
        )
        mc, meta_c, _ = _save_or_load_arm_model_v2(
            root / "data_local/models/phase119_arm_c_v1",
            "Arm_C",
            hname,
            base_names + bol_names,
            x_c_tr,
            y_tr,
            o_tr,
            x_c_va,
            y_va,
            o_va,
            mat_sha,
            "glooko_v4_causal_7_bolus",
            src_impl,
            fit_if_missing=False,
            allow_legacy_v1_metadata=True,
        )
        mn, meta_n, _ = _save_or_load_arm_model_v2(
            root / "data_local/models/phase119_arm_n_v1",
            "Arm_N",
            hname,
            base_names + bol_names,
            x_n_tr,
            y_tr,
            o_tr,
            x_n_va,
            y_va,
            o_va,
            mat_sha,
            "glooko_v4_avail_preserving_perm",
            src_impl,
            fit_if_missing=False,
            allow_legacy_v1_metadata=True,
        )

        _save_pred(
            pred_dir,
            "Arm_B",
            "holdout",
            hname,
            mb.predict(x_b_ho),
            o_ho,
            meta_b["model_sha256"],
        )
        _save_pred(
            pred_dir,
            "Arm_B",
            "recent_560",
            hname,
            mb.predict(x_b_560),
            o_560,
            meta_b["model_sha256"],
        )
        _save_pred(
            pred_dir,
            "Arm_C",
            "holdout",
            hname,
            mc.predict(x_c_ho),
            o_ho,
            meta_c["model_sha256"],
        )
        _save_pred(
            pred_dir,
            "Arm_C",
            "recent_560",
            hname,
            mc.predict(x_c_560),
            o_560,
            meta_c["model_sha256"],
        )
        _save_pred(
            pred_dir,
            "Arm_N",
            "holdout",
            hname,
            mn.predict(x_n_ho),
            o_ho,
            meta_n["model_sha256"],
        )
        _save_pred(
            pred_dir,
            "Arm_N",
            "recent_560",
            hname,
            mn.predict(x_n_560),
            o_560,
            meta_n["model_sha256"],
        )
        inferences += 6

        if hname == "60m":
            _save_pred(
                pred_dir,
                "Arm_C_delay300",
                "holdout",
                hname,
                mc.predict(x_c_ho_del),
                o_ho,
                meta_c["model_sha256"],
            )
            _save_pred(
                pred_dir,
                "Arm_C_masked",
                "holdout",
                hname,
                mc.predict(x_c_ho_msk),
                o_ho,
                meta_c["model_sha256"],
            )
            inferences += 2

    # Dedicated 30m and 60m frozen LightGBM on holdout + recent_560
    name_map = {n: i for i, n in enumerate(base_names)}
    p1_cfg = Phase1Config()
    ev_dir = root / "data_local/phase114_real_eval"
    ref_560 = json.loads(
        (ev_dir / "artifacts/predictions_incumbent.json").read_text(
            encoding="utf-8"
        )
    )
    pc_dir = ev_dir / "prediction_cache"
    for hname, skey, stem in (
        ("30m", "short_30m", "C1_NEAR_RT_30m_LightGBM"),
        ("60m", "short_60m", "C1_NEAR_RT_60m_LightGBM"),
    ):
        art_p = root / "models_local/frozen_phase1_3" / f"{stem}.bundle.json"
        man_p = (
            root / "models_local/frozen_phase1_3" / f"{stem}.manifest_v2.json"
        )
        bundle = load_frozen_bundle(art_p, man_p, p1_cfg)
        x_sh = x_b_ho[:, [name_map[c] for c in bundle.feature_names]]
        pt, _, _, abstain, _ = bundle.predict(x_sh)
        pt_v = np.where(abstain, np.nan, pt).astype(np.float32)
        _save_pred(
            pred_dir,
            "dedicated_short",
            "holdout",
            hname,
            pt_v,
            o_ho,
            _sha256_file(art_p),
        )
        inferences += 1

        # Verify and copy recent_560 short horizon predictions
        sh_key = ref_560["short_horizon_keys"][skey]
        sh_dir = pc_dir / sh_key
        sh_man = json.loads(
            (sh_dir / "manifest.json").read_text(encoding="utf-8")
        )
        if _sha256_file(sh_dir / "median.npy") != sh_man["median_sha256"]:
            raise ValueError(
                f"Short horizon 560 cache checksum mismatch: {skey}"
            )
        sh_560 = np.load(sh_dir / "median.npy")[:, 0]
        _save_pred(
            pred_dir,
            "dedicated_short",
            "recent_560",
            hname,
            sh_560,
            o_560,
            sh_man["identity"]["model_identity"],
        )

    return {
        "mode": "predict",
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "inference_calls": inferences,
    }


def _evaluate_stage(root: Path) -> dict[str, Any]:
    """Evaluate strictly from verified cached predictions (0 fits, 0 infer)."""
    t0 = time.perf_counter()
    ctx = _context_splits(root)
    ho_rows = ctx["ho_rows"]
    o_ho, o_560 = ctx["origins_all"][ho_rows], ctx["o_560"]
    y_ho, y_560 = ctx["targets_all"][ho_rows], ctx["y_560"]
    bg_ho = np.asarray(ctx["tab"][ho_rows, 0], dtype=np.float64)
    bg_560 = np.asarray(ctx["x_b_560"][:, 0], dtype=np.float64)
    bol_ho = ctx["bol_0"][ho_rows]
    pred_dir = root / "data_local/phase119_predictions"

    # Load verified retained references on holdout (77,838)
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
    cal_ens_ho = raw_ens_ho + np.load(cal_p)["offsets"].reshape(1, -1)

    # Load verified retained references on recent_560
    ev_dir = root / "data_local/phase114_real_eval"
    ref_560 = json.loads(
        (ev_dir / "artifacts/predictions_incumbent.json").read_text(
            encoding="utf-8"
        )
    )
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

    trio_start_utc = None
    cgm_tbl = ctx["prep"].tables.get("cgm") or {}
    if "source_name" in cgm_tbl and "event_utc" in cgm_tbl:
        srcs = np.asarray(cgm_tbl["source_name"]).astype(str)
        evts = np.asarray(cgm_tbl["event_utc"], dtype=np.int64)
        tm = np.char.find(srcs, "Trio") >= 0
        if np.any(tm):
            trio_start_utc = int(np.min(evts[tm]))

    ho_eval: dict[str, Any] = {}
    r560_eval: dict[str, Any] = {}
    paired_vs_refs: dict[str, Any] = {"holdout": {}, "recent_560": {}}
    diversity_ho: dict[str, Any] = {}

    def _exp_model_sha(arm_dir: str, hname: str) -> str:
        mp = root / "data_local/models" / arm_dir / hname / "metadata.json"
        return str(json.loads(mp.read_text(encoding="utf-8"))["model_sha256"])

    for hname, step in HORIZONS:
        mb_sha = _exp_model_sha("phase119_arm_b_v1", hname)
        mc_sha = _exp_model_sha("phase119_arm_c_v1", hname)
        mn_sha = _exp_model_sha("phase119_arm_n_v1", hname)
        pb_ho = _load_verified_pred(
            pred_dir,
            "Arm_B",
            "holdout",
            hname,
            o_ho,
            expected_model_sha=mb_sha,
        )
        pc_ho = _load_verified_pred(
            pred_dir,
            "Arm_C",
            "holdout",
            hname,
            o_ho,
            expected_model_sha=mc_sha,
        )
        pn_ho = _load_verified_pred(
            pred_dir,
            "Arm_N",
            "holdout",
            hname,
            o_ho,
            expected_model_sha=mn_sha,
        )

        models_ho: dict[str, np.ndarray] = {
            "broad_lgbm": broad_ho[:, step],
            "recent_lgbm": recent_ho[:, step],
            "parent_lgbm": parent_ho[:, step],
            "contextual_lstm": lstm_ho[:, step],
            "raw_ensemble": raw_ens_ho[:, step],
            "calibrated_ensemble": cal_ens_ho[:, step],
            "Arm_B_direct": pb_ho,
            "Arm_C_glooko_v4": pc_ho,
            "Arm_N_avail_perm": pn_ho,
        }
        if hname in ("30m", "60m"):
            models_ho["dedicated_short_lgbm"] = _load_verified_pred(
                pred_dir, "dedicated_short", "holdout", hname, o_ho
            )

        ho_eval[hname] = _evaluate_horizon_models(
            models_ho, y_ho[:, step], bg_ho
        )
        ho_eval[hname]["bolus_paired_C_minus_B"] = {
            f"{bh}h": fast_block_mae_diff_ci(
                o_ho, y_ho[:, step], pb_ho, pc_ho, block_hours=bh
            )
            for bh in (6, 12, 24)
        }
        ho_eval[hname]["bolus_paired_N_minus_B_6h"] = fast_block_mae_diff_ci(
            o_ho, y_ho[:, step], pb_ho, pn_ho, block_hours=6
        )

        # Paired Arm B vs retained references
        paired_vs_refs["holdout"][hname] = {}
        for ref_name in (
            "parent_lgbm",
            "contextual_lstm",
            "raw_ensemble",
            "calibrated_ensemble",
            "dedicated_short_lgbm",
        ):
            if ref_name in models_ho:
                paired_vs_refs["holdout"][hname][f"ArmB_minus_{ref_name}"] = {
                    f"{bh}h": fast_block_mae_diff_ci(
                        o_ho,
                        y_ho[:, step],
                        models_ho[ref_name],
                        pb_ho,
                        block_hours=bh,
                    )
                    for bh in (6, 12, 24)
                }

        # Diversity diagnostics on holdout
        ok_d = (
            np.isfinite(y_ho[:, step])
            & np.isfinite(pb_ho)
            & np.isfinite(lstm_ho[:, step])
            & np.isfinite(parent_ho[:, step])
        )
        eb = pb_ho[ok_d] - y_ho[ok_d, step]
        el = lstm_ho[ok_d, step] - y_ho[ok_d, step]
        ep = parent_ho[ok_d, step] - y_ho[ok_d, step]
        dis_bl = np.abs(pb_ho[ok_d] - lstm_ho[ok_d, step])
        diversity_ho[hname] = {
            "n": int(np.sum(ok_d)),
            "err_corr_ArmB_vs_LSTM": round(float(np.corrcoef(eb, el)[0, 1]), 4),
            "err_corr_ArmB_vs_Parent": round(
                float(np.corrcoef(eb, ep)[0, 1]), 4
            ),
            "disagreement_vs_ArmB_ae_corr": round(
                float(np.corrcoef(dis_bl, np.abs(eb))[0, 1]), 4
            ),
            "disagreement_vs_LSTM_ae_corr": round(
                float(np.corrcoef(dis_bl, np.abs(el))[0, 1]), 4
            ),
        }

        # recent_560
        pb_560 = _load_verified_pred(
            pred_dir,
            "Arm_B",
            "recent_560",
            hname,
            o_560,
            expected_model_sha=mb_sha,
        )
        pc_560 = _load_verified_pred(
            pred_dir,
            "Arm_C",
            "recent_560",
            hname,
            o_560,
            expected_model_sha=mc_sha,
        )
        pn_560 = _load_verified_pred(
            pred_dir,
            "Arm_N",
            "recent_560",
            hname,
            o_560,
            expected_model_sha=mn_sha,
        )
        models_560: dict[str, np.ndarray] = {
            "broad_lgbm": broad_560[:, step],
            "recent_lgbm": recent_560[:, step],
            "parent_lgbm": parent_560[:, step],
            "contextual_lstm": lstm_560[:, step],
            "raw_ensemble": raw_560[:, step],
            "calibrated_ensemble": cal_560[:, step],
            "Arm_B_direct": pb_560,
            "Arm_C_glooko_v4": pc_560,
            "Arm_N_avail_perm": pn_560,
        }
        if hname in ("30m", "60m"):
            models_560["dedicated_short_lgbm"] = _load_verified_pred(
                pred_dir, "dedicated_short", "recent_560", hname, o_560
            )
        r560_eval[hname] = _evaluate_horizon_models(
            models_560, y_560[:, step], bg_560
        )
        r560_eval[hname]["bolus_paired_C_minus_B_6h"] = fast_block_mae_diff_ci(
            o_560, y_560[:, step], pb_560, pc_560, block_hours=6
        )
        paired_vs_refs["recent_560"][hname] = {
            f"ArmB_minus_{rn}": fast_block_mae_diff_ci(
                o_560, y_560[:, step], models_560[rn], pb_560, block_hours=6
            )
            for rn in (
                "parent_lgbm",
                "contextual_lstm",
                "calibrated_ensemble",
                "dedicated_short_lgbm",
            )
            if rn in models_560
        }

    # Subgroups & robustness at 60m (step=11)
    pb_60 = _load_verified_pred(pred_dir, "Arm_B", "holdout", "60m", o_ho)
    pc_60 = _load_verified_pred(pred_dir, "Arm_C", "holdout", "60m", o_ho)
    pc_del = _load_verified_pred(
        pred_dir, "Arm_C_delay300", "holdout", "60m", o_ho
    )
    pc_msk = _load_verified_pred(
        pred_dir, "Arm_C_masked", "holdout", "60m", o_ho
    )
    y60 = y_ho[:, 11]
    av6h = bol_ho[:, 6] == 1.0
    has6h = av6h & (bol_ho[:, 2] > 0.0)
    no6h = av6h & (bol_ho[:, 2] == 0.0)
    subgroups: dict[str, Any] = {}
    masks = [
        ("recent_bolus_6h", has6h),
        ("no_recent_bolus_6h", no6h),
        ("unavailable_bolus_6h", ~av6h),
    ]
    if trio_start_utc is not None:
        masks.append(("era_pre_trio", o_ho < trio_start_utc))
        masks.append(("era_earlier_trio", o_ho >= trio_start_utc))
    for sname, smask in masks:
        subgroups[sname] = {
            "n_origins": int(np.sum(smask)),
            "Arm_B": _score_full(y60[smask], pb_60[smask], bg_ho[smask]),
            "Arm_C": _score_full(y60[smask], pc_60[smask], bg_ho[smask]),
            "paired_C_minus_B": fast_block_mae_diff_ci(
                o_ho[smask],
                y60[smask],
                pb_60[smask],
                pc_60[smask],
                block_hours=6,
            ),
        }

    diff_60 = ho_eval["60m"]["bolus_paired_C_minus_B"]["6h"]
    disposition = (
        "CONTEXT_SIGNAL_PROMISING"
        if (diff_60["ci95"] and diff_60["ci95"][1] <= -0.15)
        else "NO_MEANINGFUL_INCREMENTAL_VALUE"
    )

    rep = {
        "runner_version": RUNNER_VERSION,
        "bolus_disposition": disposition,
        "bolus_mii_mgdl": 0.15,
        "evaluate_runtime_sec": round(time.perf_counter() - t0, 3),
        "fits": 0,
        "inference_calls": 0,
        "historical_holdout": ho_eval,
        "recent_trio_560": r560_eval,
        "paired_arm_b_vs_references": paired_vs_refs,
        "diversity_holdout": diversity_ho,
        "subgroups_60m": subgroups,
        "robustness_60m": {
            "delay_300s": _score_full(y60, pc_del, bg_ho),
            "all_bolus_masked": _score_full(y60, pc_msk, bg_ho),
        },
    }
    _atomic_json(
        root / "data_local/reports/phase119_evaluation_private.json", rep
    )
    return rep


def _report_stage(root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    p = root / "data_local/reports/phase119_evaluation_private.json"
    rep = json.loads(p.read_text(encoding="utf-8"))
    return {
        "mode": "report",
        "report_runtime_sec": round(time.perf_counter() - t0, 4),
        "fits": 0,
        "inference_calls": 0,
        "bolus_disposition": rep["bolus_disposition"],
        "report": rep,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("all", "prepare", "fit", "predict", "evaluate", "report"),
        default="all",
    )
    args = parser.parse_args()
    aegis_dir = Path(__file__).resolve().parents[2]
    res = run_phase119(aegis_dir, mode=args.mode)
    if "report" in res:
        rep = res["report"]["report"]
        print(
            f"Disposition={rep['bolus_disposition']} | "
            f"eval_rt={rep['evaluate_runtime_sec']}s | "
            f"report_rt={res['report']['report_runtime_sec']}s"
        )
        for split in ("historical_holdout", "recent_trio_560"):
            print(f"\n=== {split} ===")
            for h, d in rep[split].items():
                cm = d["common_matched"]
                sh = cm.get("dedicated_short_lgbm", {}).get("mae")
                print(
                    f"  {h} (n_common={d['n_common_matched']}): "
                    f"short={sh} parent={cm['parent_lgbm']['mae']} "
                    f"lstm={cm['contextual_lstm']['mae']} "
                    f"raw_ens={cm['raw_ensemble']['mae']} "
                    f"cal_ens={cm['calibrated_ensemble']['mae']} | "
                    f"ArmB={cm['Arm_B_direct']['mae']} "
                    f"ArmC={cm['Arm_C_glooko_v4']['mae']} "
                    f"ArmN={cm['Arm_N_avail_perm']['mae']}"
                )
    else:
        print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
