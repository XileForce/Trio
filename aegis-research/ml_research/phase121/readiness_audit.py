"""Phase 1.21: Frozen evaluator parity, host audit & isolated benchmark."""

from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from ml_research.artifacts import load_frozen_bundle
from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.ingest import load_processed_tables
from ml_research.phase18.calibration48 import (
    apply_residual_offsets,
    apply_symmetric_interval,
)
from ml_research.phase18.masking import mask_unobserved_treatments
from ml_research.phase18.restoration import blend_equal, predict_lstm
from ml_research.phase18.sequence_builder import IndexedSequenceBuilder
from ml_research.phase19.graph import (
    load_parent_graph,
    predict_blend,
    predict_components,
)
from ml_research.phase120.freeze_and_registry import verify_research_freeze


def _parity_stats(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    fa, fb = np.isfinite(a), np.isfinite(b)
    mm = int(np.sum(fa != fb))
    both = fa & fb
    if np.any(both):
        diff = np.abs(a[both] - b[both])
        mad = float(np.max(diff))
        mean_d = float(np.mean(diff))
    else:
        mad = mean_d = 0.0
    return {
        "mask_mismatches": mm,
        "max_abs_diff": round(mad, 6),
        "mean_abs_diff": round(mean_d, 6),
        "parity_ok": (mm == 0 and mad <= 1e-4),
    }


def verify_evaluator_parity(
    aegis_root: Path, *, n_origins: int = 32
) -> dict[str, Any]:
    """Verify frozen evaluator outputs against phase114_real_eval cache."""
    root = Path(aegis_root).resolve()
    verify_research_freeze(root)
    ev_dir = root / "data_local/phase114_real_eval"
    prep_560 = np.load(ev_dir / "artifacts/causal_prep.npz")
    origins = prep_560["origins"][:n_origins].astype(np.int64)
    ref_json = json.loads(
        (ev_dir / "artifacts/predictions_incumbent.json").read_text(
            encoding="utf-8"
        )
    )
    pc_dir = ev_dir / "prediction_cache"

    tbl_v2 = load_processed_tables(root / "data_local/processed_v2")
    p1_cfg = Phase1Config()
    x_nat, n_nat, _ = build_feature_matrix(tbl_v2, origins, p1_cfg)
    nat_map = {n: i for i, n in enumerate(n_nat)}
    x_masked = mask_unobserved_treatments(x_nat, n_nat)
    win_288 = np.asarray(
        IndexedSequenceBuilder(tbl_v2)
        .build(origins, contract="contextual", context_len=288)
        .values,
        dtype=np.float32,
    )

    ep = root / "models_local/phase19_baseline_epoch"
    broad_g = load_parent_graph(ep / "lightgbm/broad_full_s6")
    recent_g = load_parent_graph(ep / "lightgbm/recent_60d_s1")
    w_blend = np.load(ep / "ensemble/parent_blend_weights.npy")
    broad_48 = predict_components(broad_g, x_masked)["ensemble"]
    recent_48 = predict_components(recent_g, x_masked)["ensemble"]
    parent_48 = predict_blend(broad_48, recent_48, w_blend)

    sidecar = json.loads(
        (ep / "lstm/model.sidecar.json").read_text(encoding="utf-8")
    )
    lstm_48 = predict_lstm(
        ep / "lstm/model.pt", win_288, sidecar["names"], sidecar
    )
    raw_48 = blend_equal(parent_48, lstm_48)
    cal_npz = np.load(ep / "calibration/equal_weight_baseline.npz")
    cal_48 = apply_residual_offsets(raw_48, cal_npz["offsets"])
    cal_lo, cal_hi = apply_symmetric_interval(cal_48, cal_npz["floor"])

    cal_ref = np.load(ev_dir / "artifacts/calibrated.npz")
    checks: dict[str, Any] = {
        "broad_lgbm": _parity_stats(
            broad_48,
            np.load(pc_dir / ref_json["cache_keys"]["broad"] / "median.npy")[
                :n_origins
            ],
        ),
        "recent_lgbm": _parity_stats(
            recent_48,
            np.load(pc_dir / ref_json["cache_keys"]["recent"] / "median.npy")[
                :n_origins
            ],
        ),
        "parent_lgbm": _parity_stats(
            parent_48,
            np.load(pc_dir / ref_json["cache_keys"]["parent"] / "median.npy")[
                :n_origins
            ],
        ),
        "contextual_lstm": _parity_stats(
            lstm_48,
            np.load(pc_dir / ref_json["cache_keys"]["lstm"] / "median.npy")[
                :n_origins
            ],
        ),
        "raw_ensemble": _parity_stats(
            raw_48,
            np.load(pc_dir / ref_json["cache_keys"]["ensemble"] / "median.npy")[
                :n_origins
            ],
        ),
        "calibrated_point": _parity_stats(cal_48, cal_ref["point"][:n_origins]),
        "calibrated_low": _parity_stats(cal_lo, cal_ref["low"][:n_origins]),
        "calibrated_high": _parity_stats(cal_hi, cal_ref["high"][:n_origins]),
    }

    for hname, skey in (("30m", "short_30m"), ("60m", "short_60m")):
        stem = f"C1_NEAR_RT_{hname}_LightGBM"
        sh_dir = root / "data_local/freeze/phase15_epoch"
        art_p = sh_dir / f"{stem}.bundle.json"
        man_p = sh_dir / f"{stem}.manifest_v2.json"
        bundle = load_frozen_bundle(art_p, man_p, p1_cfg)
        pt, _, _, abstain, _ = bundle.predict(
            x_nat[:, [nat_map[c] for c in bundle.feature_names]]
        )
        ps = np.where(abstain, np.nan, pt).astype(np.float32)
        ref_sh = np.load(
            pc_dir / ref_json["short_horizon_keys"][skey] / "median.npy"
        )[:n_origins, 0]
        checks[f"dedicated_short_{hname}"] = _parity_stats(ps, ref_sh)

    all_ok = all(v["parity_ok"] for v in checks.values())
    return {
        "status": "PASS" if all_ok else "FAIL",
        "n_origins": n_origins,
        "checks": checks,
    }


def audit_host_and_native_env(aegis_root: Path) -> dict[str, Any]:
    """Inventory Windows/WSL2/Swift/xtool/Apple SDK availability."""
    repo_root = Path(aegis_root).resolve().parent
    obs_sources = sorted(
        p.name
        for p in (repo_root / "aegis-observational/Sources").rglob("*.swift")
    )
    tel_sources = sorted(
        p.name for p in (repo_root / "aegis-telemetry/Sources").rglob("*.swift")
    )
    wsl_probe = subprocess.run(
        [
            "wsl",
            "-e",
            "bash",
            "-lc",
            "swift --version | head -n 1; which xtool 2>&1 || true; uname -sr",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [ln.strip() for ln in wsl_probe.stdout.splitlines() if ln.strip()]
    return {
        "windows_host": platform.platform(),
        "python_version": platform.python_version(),
        "wsl_swift_line": lines[0] if len(lines) > 0 else "unavailable",
        "wsl_xtool_path": lines[1] if len(lines) > 1 else "unavailable",
        "wsl_kernel": lines[2] if len(lines) > 2 else "unavailable",
        "apple_native_status": "APPLE_NATIVE_VALIDATION_BLOCKED_BY_HOST",
        "apple_blockers": [
            "No macOS host / Xcode / iOS SDK available locally",
            (
                "Core ML (.mlpackage) compilation and Apple Neural "
                "Engine/CPU/GPU parity unexecuted"
            ),
            (
                "HealthKit runtime queries, NSFileProtectionComplete, "
                "and iPhone Simulator unexecuted"
            ),
            (
                "Disconnected physical-device battery/thermal profiling "
                "NOT_PERFORMED"
            ),
        ],
        "aegis_observational_swift_files": len(obs_sources),
        "aegis_telemetry_swift_files": len(tel_sources),
    }


def benchmark_isolated_inference(aegis_root: Path) -> dict[str, Any]:
    """Benchmark desktop Python vs Linux Swift synthetic inference."""
    root = Path(aegis_root).resolve()
    repo_root = root.parent
    proc = psutil.Process()

    # 1. Desktop Python cold load + warm inference (32 synthetic origins)
    t_load0 = time.perf_counter()
    ep = root / "models_local/phase19_baseline_epoch"
    broad_g = load_parent_graph(ep / "lightgbm/broad_full_s6")
    recent_g = load_parent_graph(ep / "lightgbm/recent_60d_s1")
    w_blend = np.load(ep / "ensemble/parent_blend_weights.npy")
    sidecar = json.loads(
        (ep / "lstm/model.sidecar.json").read_text(encoding="utf-8")
    )
    cal_npz = np.load(ep / "calibration/equal_weight_baseline.npz")
    cold_load_sec = round(time.perf_counter() - t_load0, 4)

    rng = np.random.default_rng(7)
    x_synth = rng.normal(size=(32, 72)).astype(np.float32)
    win_synth = rng.normal(size=(32, 288, 19)).astype(np.float32)

    lat_ms: list[float] = []
    for _ in range(5):
        ti0 = time.perf_counter()
        p_b = predict_components(broad_g, x_synth)["ensemble"]
        p_r = predict_components(recent_g, x_synth)["ensemble"]
        p_par = predict_blend(p_b, p_r, w_blend)
        p_ls = predict_lstm(
            ep / "lstm/model.pt", win_synth, sidecar["names"], sidecar
        )
        raw = blend_equal(p_par, p_ls)
        _ = apply_residual_offsets(raw, cal_npz["offsets"])
        lat_ms.append((time.perf_counter() - ti0) * 1000.0)

    # Failure-path latency (wrong shape)
    tf0 = time.perf_counter()
    try:
        predict_lstm(
            ep / "lstm/model.pt",
            np.zeros((2, 10, 19), dtype=np.float32),
            sidecar["names"],
            sidecar,
        )
    except Exception:
        pass
    fail_ms = round((time.perf_counter() - tf0) * 1000.0, 3)

    # 2. Linux Swift synthetic suite timing (WSL2)
    t_sw0 = time.perf_counter()
    wsl_obs = (
        f"/mnt/{repo_root.drive[0].lower()}"
        f"{repo_root.as_posix()[2:]}/aegis-observational"
    )
    sw_run = subprocess.run(
        ["wsl", "-e", "bash", "-lc", f"cd {wsl_obs} && swift test"],
        capture_output=True,
        text=True,
        check=False,
    )
    sw_sec = round(time.perf_counter() - t_sw0, 3)

    return {
        "desktop_python_synthetic_batch32": {
            "cold_load_sec": cold_load_sec,
            "warm_median_ms": round(float(np.median(lat_ms)), 2),
            "warm_p95_ms": round(float(np.quantile(lat_ms, 0.95)), 2),
            "warm_max_ms": round(float(np.max(lat_ms)), 2),
            "failure_path_ms": fail_ms,
            "peak_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        },
        "linux_swift_wsl2_observational": {
            "exit_code": sw_run.returncode,
            "wall_sec": sw_sec,
        },
        "note": (
            "Desktop/WSL2 benchmarks only; battery/thermal not extrapolated."
        ),
    }


def main() -> None:
    aegis_dir = Path(__file__).resolve().parents[2]
    rep = {
        "evaluator_parity": verify_evaluator_parity(aegis_dir),
        "host_and_native_env": audit_host_and_native_env(aegis_dir),
        "isolated_benchmark": benchmark_isolated_inference(aegis_dir),
    }
    out_p = aegis_dir / "data_local/reports/phase121_readiness_private.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("Parity status:", rep["evaluator_parity"]["status"])
    print("Host/Apple:", json.dumps(rep["host_and_native_env"], indent=2))
    print("Benchmark:", json.dumps(rep["isolated_benchmark"], indent=2))


if __name__ == "__main__":
    main()
