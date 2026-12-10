"""Phase 1.22 & 2S: Lineage audit, benchmark & Swift archive parity."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from ml_research.artifacts import load_frozen_bundle
from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.ingest import load_processed_tables
from ml_research.manifest import sha256_file
from ml_research.phase17.neural_data import (
    apply_channel_stats,
    observation_mask,
    pack_typed,
)
from ml_research.phase17.typed_channels import (
    ModelSpec,
    build_model,
    roles_for,
)
from ml_research.phase18.artifacts import load_checkpoint
from ml_research.phase18.calibration48 import (
    apply_residual_offsets,
    apply_symmetric_interval,
)
from ml_research.phase18.restoration import blend_equal
from ml_research.phase19.graph import (
    load_parent_graph,
    predict_blend,
    predict_components,
)
from ml_research.phase115.reliability_estimator import (
    DisagreementReliabilityArtifact,
)
from ml_research.phase120.freeze_and_registry import verify_research_freeze
from ml_research.phase121.shadow_archive import (
    SHADOW_ARCHIVE_SCHEMA_V2,
    export_shadow_archive,
    reconcile_archive_with_outcomes,
    verify_shadow_archive,
)


def audit_short_horizon_lineage(aegis_root: Path) -> dict[str, Any]:
    """Compare frozen_phase1_3 (evaluator) vs phase15_epoch (phase114 cache)."""
    root = Path(aegis_root).resolve()
    d13 = root / "models_local/frozen_phase1_3"
    d15 = root / "data_local/freeze/phase15_epoch"
    cfg = Phase1Config()
    horizons: dict[str, Any] = {}

    ev_dir = root / "data_local/phase114_real_eval"
    prep = np.load(ev_dir / "artifacts/causal_prep.npz")
    origins = prep["origins"][:16].astype(np.int64)
    tbl = load_processed_tables(root / "data_local/processed_v2")
    x_nat, n_nat, _ = build_feature_matrix(tbl, origins, cfg)
    nat_map = {n: i for i, n in enumerate(n_nat)}

    for h in ("30m", "60m"):
        stem = f"C1_NEAR_RT_{h}_LightGBM"
        b13_p = d13 / f"{stem}.bundle.json"
        m13_p = d13 / f"{stem}.manifest_v2.json"
        b15_p = d15 / f"{stem}.bundle.json"
        m15_p = d15 / f"{stem}.manifest_v2.json"
        m13 = json.loads(m13_p.read_text(encoding="utf-8"))
        m15 = json.loads(m15_p.read_text(encoding="utf-8"))

        bun13 = load_frozen_bundle(b13_p, m13_p, cfg)
        bun15 = load_frozen_bundle(b15_p, m15_p, cfg)
        p13, _, _, a13, _ = bun13.predict(
            x_nat[:, [nat_map[c] for c in bun13.feature_names]]
        )
        p15, _, _, a15, _ = bun15.predict(
            x_nat[:, [nat_map[c] for c in bun15.feature_names]]
        )
        diff = np.abs(p13 - p15)
        horizons[h] = {
            "frozen_phase1_3_bundle_sha256": sha256_file(b13_p),
            "phase15_epoch_bundle_sha256": sha256_file(b15_p),
            "identical_artifacts": False,
            "identical_feature_schema": (
                m13.get("feature_schema_hash") == m15.get("feature_schema_hash")
                and bun13.feature_names == bun15.feature_names
            ),
            "feature_count": len(bun13.feature_names),
            "frozen_phase1_3_code_commit": m13.get("code_commit"),
            "phase15_epoch_code_commit": m15.get("code_commit"),
            "frozen_phase1_3_train_cutoff": m13.get("training_cutoff"),
            "phase15_epoch_train_cutoff": m15.get("training_cutoff"),
            "max_abs_pred_diff_mgdl": round(float(np.max(diff)), 6),
            "mean_abs_pred_diff_mgdl": round(float(np.mean(diff)), 6),
            "mask_mismatches": int(np.sum(a13 != a15)),
        }
    return {
        "evaluator_bound_dir": "models_local/frozen_phase1_3",
        "phase114_cache_dir": "data_local/freeze/phase15_epoch",
        "horizons": horizons,
    }


def benchmark_python_corrected(
    aegis_root: Path, *, single_reps: int = 50, batch_reps: int = 20
) -> dict[str, Any]:
    """Separate load, init, prep, single-origin, batch32, and archive timing."""
    root = Path(aegis_root).resolve()
    ep = root / "models_local/phase19_baseline_epoch"
    rel_dir = root / "data_local/models/reliability_method_c_v2"
    proc = psutil.Process()

    tracemalloc.start()
    t_load0 = time.perf_counter()
    sidecar = json.loads(
        (ep / "lstm/model.sidecar.json").read_text(encoding="utf-8")
    )
    w_blend = np.load(ep / "ensemble/parent_blend_weights.npy")
    cal_npz = np.load(ep / "calibration/equal_weight_baseline.npz")
    cal_offsets = cal_npz["offsets"]
    cal_floor = cal_npz["floor"]
    load_sec = round(time.perf_counter() - t_load0, 4)

    t_init0 = time.perf_counter()
    broad_g = load_parent_graph(ep / "lightgbm/broad_full_s6")
    recent_g = load_parent_graph(ep / "lightgbm/recent_60d_s1")
    lstm_spec = ModelSpec.from_dict(sidecar["spec"])
    lstm_model = build_model(lstm_spec)
    load_checkpoint(ep / "lstm/model.pt", lstm_model)
    lstm_model.eval()
    lstm_roles = roles_for(tuple(sidecar["names"]))
    lstm_stats = list(sidecar["channel_stats"])
    lstm_center = float(sidecar["target_center"])
    lstm_scale = float(sidecar["target_scale"])
    rel_art = DisagreementReliabilityArtifact.load(rel_dir)
    init_sec = round(time.perf_counter() - t_init0, 4)

    t_prep0 = time.perf_counter()
    rng = np.random.default_rng(122)
    x_1 = rng.normal(size=(1, 72)).astype(np.float32)
    w_1 = rng.normal(size=(1, 288, 19)).astype(np.float32)
    x_32 = rng.normal(size=(32, 72)).astype(np.float32)
    w_32 = rng.normal(size=(32, 288, 19)).astype(np.float32)
    prep_ms = round((time.perf_counter() - t_prep0) * 1000.0, 3)

    def _run_once(x_in: np.ndarray, w_in: np.ndarray) -> np.ndarray:
        p_b = predict_components(broad_g, x_in)["ensemble"]
        p_r = predict_components(recent_g, x_in)["ensemble"]
        p_par = predict_blend(p_b, p_r, w_blend)
        obs = observation_mask(w_in, lstm_roles)
        scaled = apply_channel_stats(w_in, obs, lstm_roles, lstm_stats)
        packed = pack_typed(scaled, obs)
        with torch.no_grad():
            raw_ls = (
                lstm_model(torch.from_numpy(np.ascontiguousarray(packed)))
                .float()
                .cpu()
                .numpy()
            )
        p_ls = raw_ls.astype(np.float64)[:, :, 1] * lstm_scale + lstm_center
        raw = blend_equal(p_par, p_ls)
        cal = apply_residual_offsets(raw, cal_offsets)
        _lo, _hi = apply_symmetric_interval(cal, cal_floor)
        _ = rel_art.predict_uncertainty(
            p_par,
            p_ls,
            forecast_component_ids={
                "lgbm": "lgbm_parent",
                "lstm": "contextual_lstm",
            },
            normalization_id="sealed_epoch_sidecar",
        )
        return cal

    # Warmup
    cal_1 = _run_once(x_1, w_1)

    single_ms: list[float] = []
    for _ in range(single_reps):
        t0 = time.perf_counter()
        cal_1 = _run_once(x_1, w_1)
        single_ms.append((time.perf_counter() - t0) * 1000.0)

    batch_ms: list[float] = []
    for _ in range(batch_reps):
        t0 = time.perf_counter()
        _ = _run_once(x_32, w_32)
        batch_ms.append((time.perf_counter() - t0) * 1000.0)

    # Archive v2 serialization benchmark
    horizons = list(range(5, 245, 5))
    rec = {
        "record_id": "py_bench_001",
        "origin_utc": 1_800_000_000,
        "input_cutoff_utc": 1_800_000_000,
        "generated_utc": 1_800_000_001,
        "recorded_utc": 1_800_000_002,
        "model_identity": "phase19_baseline_epoch",
        "freeze_receipt_sha256": "94afb3a3",
        "feature_contract_id": "phase18_72f_context288",
        "calibration_identity": "equal_weight_baseline",
        "supported_horizons_min": horizons,
        "forecast_units": "mg/dL",
        "ml_forecasts": {
            f"{h}m": float(cal_1[0, i]) for i, h in enumerate(horizons)
        },
        "forecast_availability": {f"{h}m": True for h in horizons},
        "uncertainty": {
            f"{h}m": {
                "low": float(cal_1[0, i] - 10.0),
                "point": float(cal_1[0, i]),
                "high": float(cal_1[0, i] + 10.0),
            }
            for i, h in enumerate(horizons)
        },
        "native_trio_scenarios": {
            s: {"available": False} for s in ("IOB", "COB", "UAM", "ZT")
        },
        "inference_perf_ms": float(np.median(single_ms)),
        "evidence_classification": "synthetic_fixture",
    }
    t_ser0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpd:
        export_shadow_archive(
            Path(tmpd) / "arch",
            [rec],
            snapshot_id="py_bench",
            schema_version=SHADOW_ARCHIVE_SCHEMA_V2,
            compress=True,
        )
    ser_ms = round((time.perf_counter() - t_ser0) * 1000.0, 3)

    t_fail0 = time.perf_counter()
    try:
        with torch.no_grad():
            _ = lstm_model(torch.zeros((1, 10, 19)))
    except Exception:
        pass
    fail_ms = round((time.perf_counter() - t_fail0) * 1000.0, 3)

    _, tm_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    mem = proc.memory_info()
    disk_bytes = sum(p.stat().st_size for p in ep.rglob("*") if p.is_file())

    return {
        "artifact_load_sec": load_sec,
        "model_init_sec": init_sec,
        "feature_prep_ms": prep_ms,
        "single_origin_reps": single_reps,
        "single_origin_median_ms": round(float(np.median(single_ms)), 3),
        "single_origin_p95_ms": round(float(np.quantile(single_ms, 0.95)), 3),
        "single_origin_max_ms": round(float(np.max(single_ms)), 3),
        "batch32_reps": batch_reps,
        "batch32_median_ms": round(float(np.median(batch_ms)), 3),
        "batch32_p95_ms": round(float(np.quantile(batch_ms, 0.95)), 3),
        "archive_v2_serialization_ms": ser_ms,
        "failure_path_ms": fail_ms,
        "tracemalloc_peak_mb": round(tm_peak / (1024 * 1024), 2),
        "process_rss_mb": round(mem.rss / (1024 * 1024), 1),
        "process_peak_wset_mb": round(
            getattr(mem, "peak_wset", mem.rss) / (1024 * 1024), 1
        ),
        "epoch_artifact_size_mb": round(disk_bytes / (1024 * 1024), 2),
        "note": (
            "Desktop Windows Python measurements only; "
            "do not extrapolate to iPhone latency, memory, or battery."
        ),
    }


def run_swift_harness_and_parity(aegis_root: Path) -> dict[str, Any]:
    """Run Swift AegisSyntheticHarness in WSL2 and verify archive in Python."""
    repo_root = Path(aegis_root).resolve().parent
    wsl_obs = (
        f"/mnt/{repo_root.drive[0].lower()}"
        f"{repo_root.as_posix()[2:]}/aegis-observational"
    )
    out_wsl = "/tmp/aegis_synth_phase122"
    cmd = (
        f"cd {wsl_obs} && rm -rf {out_wsl} && "
        f"swift run AegisSyntheticHarness --fixtures-dir Tests/Fixtures "
        f"--out-dir {out_wsl} --reps 50"
    )
    res = subprocess.run(
        ["wsl", "-e", "bash", "-lc", cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"AegisSyntheticHarness failed ({res.returncode}): {res.stderr}"
        )
    swift_summary = json.loads(res.stdout.strip().splitlines()[-1])

    with tempfile.TemporaryDirectory() as tmpd:
        tdir = Path(tmpd)
        for fname in ("shadow_forecasts.jsonl", "archive_manifest.json"):
            cat_res = subprocess.run(
                ["wsl", "-e", "bash", "-lc", f"cat {out_wsl}/{fname}"],
                capture_output=True,
                check=True,
            )
            (tdir / fname).write_bytes(cat_res.stdout)

        loaded = verify_shadow_archive(tdir)
        rec = loaded[0]
        horizons = list(range(5, 245, 5))
        cgm_tbl = {
            "event_utc": [1_800_000_000 + h * 60 for h in horizons],
            "glucose_mgdl": [120.0 + 0.5 * i for i in range(len(horizons))],
        }
        reconciled = reconcile_archive_with_outcomes(
            tdir, cgm_tbl, horizon_min=60, horizons_min=horizons
        )
        # Compare Python-loaded values against Swift fixture expected points
        fix = json.loads(
            (
                repo_root
                / "aegis-observational/Tests/Fixtures"
                / "representative_trajectory_ensemble_v1.json"
            ).read_text(encoding="utf-8")
        )
        diffs = [
            abs(
                float(rec["ml_forecasts"][f"{(i + 1) * 5}m"])
                - float(case["expected"]["point"])
            )
            for i, case in enumerate(fix["cases"])
        ]
    return {
        "swift_harness_summary": swift_summary,
        "python_verified_record_count": len(loaded),
        "archive_schema": SHADOW_ARCHIVE_SCHEMA_V2,
        "reconciled_trajectory_counts": reconciled["trajectory_status_counts"],
        "max_abs_forecast_diff_vs_fixture": float(max(diffs)),
        "parity_status": "PASS" if max(diffs) <= 1e-12 else "FAIL",
    }


def main() -> None:
    aegis_dir = Path(__file__).resolve().parents[2]
    verify_research_freeze(aegis_dir)
    rep = {
        "short_horizon_lineage": audit_short_horizon_lineage(aegis_dir),
        "python_benchmark_corrected": benchmark_python_corrected(aegis_dir),
        "swift_harness_and_parity": run_swift_harness_and_parity(aegis_dir),
    }
    out_p = aegis_dir / "data_local/reports/phase122_readiness_private.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(rep, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        "Lineage 30m identical:",
        rep["short_horizon_lineage"]["horizons"]["30m"]["identical_artifacts"],
    )
    print(
        "Python single_origin_median_ms:",
        rep["python_benchmark_corrected"]["single_origin_median_ms"],
    )
    print(
        "Swift parity_status:", rep["swift_harness_and_parity"]["parity_status"]
    )


if __name__ == "__main__":
    main()
