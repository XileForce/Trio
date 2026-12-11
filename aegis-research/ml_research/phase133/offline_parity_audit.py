"""Phase 1.33 & 2AD: Owner-side offline numerical parity & identity audit."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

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
    _predict_conditioned_reference,
    load_parent_graph,
    predict_blend,
    predict_components,
)
from ml_research.phase115.reliability_estimator import (
    DisagreementReliabilityArtifact,
)
from ml_research.phase120.freeze_and_registry import (
    TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
    verify_research_freeze,
)
from ml_research.phase120.new_export_eval import run_new_export_evaluation

NIST_SHA256_VECTORS: tuple[tuple[bytes, str], ...] = (
    (
        b"",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        b"abc",
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    ),
    (
        b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
    ),
)


def _parity_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return {
            "shape_a": list(a.shape),
            "shape_b": list(b.shape),
            "shape_match": False,
            "n_finite_both": 0,
            "finite_coverage_ratio": 0.0,
            "mask_mismatches": -1,
            "max_abs_diff": None,
            "mean_abs_diff": None,
            "parity_ok": False,
        }
    fa, fb = np.isfinite(a), np.isfinite(b)
    mm = int(np.sum(fa != fb))
    both = fa & fb
    n_both = int(np.sum(both))
    cov = float(n_both / a.size) if a.size > 0 else 0.0
    if n_both == 0:
        return {
            "n_finite_both": 0,
            "finite_coverage_ratio": 0.0,
            "mask_mismatches": mm,
            "max_abs_diff": None,
            "mean_abs_diff": None,
            "parity_ok": False,
        }
    diffs = np.abs(a[both] - b[both])
    mad = float(np.max(diffs))
    mean_ad = float(np.mean(diffs))
    return {
        "shape_match": True,
        "n_finite_both": n_both,
        "finite_coverage_ratio": round(cov, 6),
        "mask_mismatches": mm,
        "max_abs_diff": float(f"{mad:.3e}"),
        "mean_abs_diff": float(f"{mean_ad:.3e}"),
        "parity_ok": (mm == 0 and n_both > 0 and cov >= 0.99 and mad <= 1e-4),
    }


def evaluate_synthetic_identity_binding_cases() -> dict[str, Any]:
    """Verify 6 synthetic graph-role identity negative binding rules."""

    def validate_binding(
        expected: dict[str, Any], actual: dict[str, Any]
    ) -> tuple[bool, str]:
        if actual["artifact_id"] != expected["artifact_id"]:
            return False, "ARTIFACT_ID_MISMATCH"
        if actual["graph_role"] != expected["graph_role"]:
            return False, "GRAPH_ROLE_MISMATCH"
        if actual["component_role"] != expected["component_role"]:
            return False, "COMPONENT_ROLE_MISMATCH"
        if actual["horizon_minutes"] != expected["horizon_minutes"]:
            return False, "HORIZON_ASSOCIATION_MISMATCH"
        if actual["feature_names"] != expected["feature_names"]:
            return False, "FEATURE_ORDER_MISMATCH"
        if actual["residual_dep_id"] != expected["residual_dep_id"]:
            return False, "RESIDUAL_DEPENDENCY_MISMATCH"
        if actual["manifest_receipt"] != expected["manifest_receipt"]:
            return False, "MANIFEST_RECEIPT_MISMATCH"
        return True, "OK"

    base = {
        "artifact_id": "broad_ind_5m",
        "graph_role": "broad_full_s6",
        "component_role": "independent",
        "horizon_minutes": 5,
        "feature_names": ["f0", "f1", "f2"],
        "residual_dep_id": "none",
        "manifest_receipt": "sha256_ok",
    }
    cases = {
        "wrong_expected_id": dict(base, artifact_id="recent_ind_5m"),
        "wrong_graph_role": dict(base, graph_role="recent_60d_s1"),
        "reordered_same_width": dict(base, feature_names=["f1", "f0", "f2"]),
        "wrong_residual_dep": dict(base, residual_dep_id="wrong_ridge"),
        "wrong_horizon_assoc": dict(base, horizon_minutes=10),
        "tampered_manifest": dict(base, manifest_receipt="sha256_tampered"),
    }
    results = {}
    for cname, payload in cases.items():
        ok, reason = validate_binding(base, payload)
        results[cname] = {"rejected": not ok, "reason": reason}
    return {
        "validator_kind": (
            "python_design_validator_not_native_loader;"
            "_native_swift_loader_tests_live_in_GraphBindingTests.swift"
        ),
        "all_6_negative_cases_rejected": all(
            v["rejected"] for v in results.values()
        ),
        "cases": results,
        "swift_gap_note": (
            "NativeExtendedResearchGraph.Booster.matches checks schemaID + "
            "names only; explicit graphRole, componentRole, horizonMinutes, "
            "and residualDependencyID binding should be added in Phase 1.34."
        ),
    }


def benchmark_sha256_wsl_vs_python(repo_root: Path) -> dict[str, Any]:
    """Benchmark SHA256Digest.swift (Debug & Release) vs Python OpenSSL."""
    swift_src = Path(repo_root).resolve() / (
        "aegis-observational/Sources/AegisObservationalCore/"
        "SHA256Digest.swift"
    )
    py_vecs = {
        k.decode("utf-8"): hashlib.sha256(k).hexdigest() == exp
        for k, exp in NIST_SHA256_VECTORS
    }
    py_sizes = {}
    for label, sz in (
        ("0B", 0),
        ("64B", 64),
        ("64KiB", 64 * 1024),
        ("1MiB", 1024 * 1024),
        ("10MiB", 10 * 1024 * 1024),
    ):
        buf = (b"aegis-sha256-bench-" * ((sz // 19) + 1))[:sz]
        iters = 50 if sz <= 64 * 1024 else 5
        t0 = time.perf_counter()
        dig = ""
        for _ in range(iters):
            dig = hashlib.sha256(buf).hexdigest()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
        mb_s = (sz / (1024 * 1024)) / (dt_ms / 1000.0) if dt_ms > 0 else 0.0
        py_sizes[label] = {
            "ms": round(dt_ms, 4),
            "mib_per_sec": round(mb_s, 1),
            "digest_sha256": dig,
        }

    # Compile & run SHA256Digest.swift in /tmp on WSL2 in Debug and Release
    driver = r"""
import Foundation
let vecs: [(String, String)] = [
    ("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    ("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
    ("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
     "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
]
var vecOK = true
for (s, exp) in vecs {
    if SHA256Digest.hex(Data(s.utf8)) != exp { vecOK = false }
}
let pat = Array("aegis-sha256-bench-".utf8)
var out: [String: Any] = ["nist_vectors_ok": vecOK]
let sizes: [(String, Int, Int)] = [
    ("0B", 0, 50), ("64B", 64, 50), ("64KiB", 65536, 20),
    ("1MiB", 1048576, 3), ("10MiB", 10485760, 1)
]
var res: [String: Any] = [:]
for (label, sz, iters) in sizes {
    var bytes = [UInt8](repeating: 0, count: sz)
    for i in 0..<sz { bytes[i] = pat[i % pat.count] }
    let d = Data(bytes)
    let t0 = ContinuousClock.now
    var hex = ""
    for _ in 0..<iters { hex = SHA256Digest.hex(d) }
    let dur = ContinuousClock.now - t0
    let ms = (Double(dur.components.seconds) * 1000.0 +
              Double(dur.components.attoseconds) / 1e15) / Double(iters)
    let mibs = ms > 0 ? (Double(sz) / 1048576.0) / (ms / 1000.0) : 0.0
    res[label] = ["ms": (ms * 10000).rounded() / 10000,
                  "mib_per_sec": (mibs * 10).rounded() / 10,
                  "digest_sha256": hex]
}
out["sizes"] = res
let jd = try JSONSerialization.data(withJSONObject: out)
print(String(data: jd, encoding: .utf8)!)
"""
    wsl_src = "/mnt/c/" + str(swift_src)[3:].replace("\\", "/")
    swift_res: dict[str, Any] = {}
    for mode, flag in (("debug", "-Onone"), ("release", "-O")):
        cmd = (
            "work=\$(mktemp -d /tmp/aegis_sha256_bench.XXXXXX) && "
            "trap 'rm -rf \"\$work\"' EXIT; "
            f"cp '{wsl_src}' \"\$work/SHA256Digest.swift\" && "
            "cat << 'EOF' > \"\$work/main.swift\"\n"
            + driver
            + "\nEOF\n"
            f"swiftc {flag} \"\$work/SHA256Digest.swift\" "
            "\"\$work/main.swift\" "
            "-o \"\$work/bench\" && "
            "\"\$work/bench\""
        )
        proc = subprocess.run(
            ["wsl", "-e", "bash", "-lc", cmd],
            capture_output=True,
            text=True,
            check=True,
        )
        swift_res[mode] = json.loads(proc.stdout.strip().splitlines()[-1])

    digest_match = all(
        swift_res["debug"]["sizes"][k]["digest_sha256"]
        == py_sizes[k]["digest_sha256"]
        and swift_res["release"]["sizes"][k]["digest_sha256"]
        == py_sizes[k]["digest_sha256"]
        for k in py_sizes
    )
    return {
        "python_nist_vectors_ok": all(py_vecs.values()),
        "swift_debug_nist_ok": swift_res["debug"]["nist_vectors_ok"],
        "swift_release_nist_ok": swift_res["release"]["nist_vectors_ok"],
        "cross_language_digest_match": digest_match,
        "python_openssl": py_sizes,
        "swift_debug": swift_res["debug"]["sizes"],
        "swift_release": swift_res["release"]["sizes"],
    }


def run_phase133_parity_audit(
    aegis_root: Path, *, n_origins: int = 32, run_sha256_bench: bool = True
) -> dict[str, Any]:
    """Run Phase 1.33 offline numerical parity and environment audit."""
    root = Path(aegis_root).resolve()
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    fv = verify_research_freeze(root, verify_epoch_tree=True)
    timings["freeze_verify_sec"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    ev_dir = root / "data_local/phase114_real_eval"
    origins = np.load(ev_dir / "artifacts/causal_prep.npz")["origins"][
        :n_origins
    ].astype(np.int64)
    ref_json = json.loads(
        (ev_dir / "artifacts/predictions_incumbent.json").read_text(
            encoding="utf-8"
        )
    )
    pc_dir = ev_dir / "prediction_cache"
    tbl = load_processed_tables(root / "data_local/processed_v2")
    cfg = Phase1Config()
    x_nat, n_nat, _ = build_feature_matrix(tbl, origins, cfg)
    nat_map = {n: i for i, n in enumerate(n_nat)}
    x_masked = mask_unobserved_treatments(x_nat, n_nat)
    win_288 = np.asarray(
        IndexedSequenceBuilder(tbl)
        .build(origins, contract="contextual", context_len=288)
        .values,
        dtype=np.float32,
    )

    ep = root / "models_local/phase19_baseline_epoch"
    gb = load_parent_graph(ep / "lightgbm/broad_full_s6")
    gr = load_parent_graph(ep / "lightgbm/recent_60d_s1")
    w_blend = np.load(ep / "ensemble/parent_blend_weights.npy")

    comp_b = predict_components(gb, x_masked)
    comp_r = predict_components(gr, x_masked)
    cond_b_ref = _predict_conditioned_reference(gb["conditioned"], x_masked)
    cond_r_ref = _predict_conditioned_reference(gr["conditioned"], x_masked)
    parent_48 = predict_blend(comp_b["ensemble"], comp_r["ensemble"], w_blend)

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

    rel_art = DisagreementReliabilityArtifact.load(
        root / "data_local/models/reliability_method_c_v2"
    )
    mc_out = rel_art.predict_uncertainty(
        parent_48,
        lstm_48,
        forecast_component_ids={
            "lgbm": "lgbm_parent",
            "lstm": "contextual_lstm",
        },
        normalization_id="sealed_epoch_sidecar",
    )
    mc_lo = cal_48 - mc_out["half_width"]
    mc_hi = cal_48 + mc_out["half_width"]

    ext_parity = {
        "broad_conditioned_batched_vs_loop": _parity_metrics(
            comp_b["conditioned"], cond_b_ref
        ),
        "recent_conditioned_batched_vs_loop": _parity_metrics(
            comp_r["conditioned"], cond_r_ref
        ),
        "broad_lgbm": _parity_metrics(
            comp_b["ensemble"],
            np.load(pc_dir / ref_json["cache_keys"]["broad"] / "median.npy")[
                :n_origins
            ],
        ),
        "recent_lgbm": _parity_metrics(
            comp_r["ensemble"],
            np.load(pc_dir / ref_json["cache_keys"]["recent"] / "median.npy")[
                :n_origins
            ],
        ),
        "parent_lgbm": _parity_metrics(
            parent_48,
            np.load(pc_dir / ref_json["cache_keys"]["parent"] / "median.npy")[
                :n_origins
            ],
        ),
        "contextual_lstm": _parity_metrics(
            lstm_48,
            np.load(pc_dir / ref_json["cache_keys"]["lstm"] / "median.npy")[
                :n_origins
            ],
        ),
        "raw_ensemble": _parity_metrics(
            raw_48,
            np.load(pc_dir / ref_json["cache_keys"]["ensemble"] / "median.npy")[
                :n_origins
            ],
        ),
        "calibrated_point": _parity_metrics(
            cal_48, cal_ref["point"][:n_origins]
        ),
        "calibrated_low": _parity_metrics(cal_lo, cal_ref["low"][:n_origins]),
        "calibrated_high": _parity_metrics(cal_hi, cal_ref["high"][:n_origins]),
        "method_c_bounds_validation": {
            "valid_cells": int(np.sum(mc_out["valid_mask"])),
            "ordered_bounds": bool(
                np.all(mc_lo <= cal_48) and np.all(cal_48 <= mc_hi)
            ),
            "historical_parity_status": (
                "NO_HISTORICAL_REFERENCE_ARRAY_AVAILABLE"
            ),
        },
    }

    # Short-horizon Phase 1.3 & Phase 1.5 verification
    short_res: dict[str, Any] = {}
    for label, bdir in (
        ("phase1_3", root / "models_local/frozen_phase1_3"),
        ("phase1_5", root / "data_local/freeze/phase15_epoch"),
    ):
        for h in ("30m", "60m"):
            bun = load_frozen_bundle(
                bdir / f"C1_NEAR_RT_{h}_LightGBM.bundle.json",
                bdir / f"C1_NEAR_RT_{h}_LightGBM.manifest_v2.json",
                cfg,
            )
            pt, lo, hi, abst, reasons = bun.predict(
                x_nat[:, [nat_map[c] for c in bun.feature_names]]
            )
            valid = ~abst
            short_res[f"{label}_{h}"] = {
                "validation_kind": (
                    "ordered_quantile_internal_consistency_only;"
                    "_not_independent_restoration_parity"
                ),
                "n_origins": int(n_origins),
                "n_valid": int(np.sum(valid)),
                "n_abstained": int(np.sum(abst)),
                "ordered_quantiles_ok": bool(
                    np.all(lo[valid] <= pt[valid])
                    and np.all(pt[valid] <= hi[valid])
                )
                if np.any(valid)
                else False,
                "point_arr": pt,
            }
    # Verify Phase 1.3 vs Phase 1.5 remain distinct lineages
    for h in ("30m", "60m"):
        p13 = short_res[f"phase1_3_{h}"].pop("point_arr")
        p15 = short_res[f"phase1_5_{h}"].pop("point_arr")
        both = np.isfinite(p13) & np.isfinite(p15)
        short_res[f"lineage_diff_{h}_max_abs"] = (
            round(float(np.max(np.abs(p13[both] - p15[both]))), 6)
            if np.any(both)
            else None
        )
    timings["offline_parity_32_origins_sec"] = round(
        time.perf_counter() - t0, 3
    )

    t0 = time.perf_counter()
    identity_audit = evaluate_synthetic_identity_binding_cases()
    timings["identity_audit_sec"] = round(time.perf_counter() - t0, 3)

    sha_bench: dict[str, Any] = {"skipped": True}
    if run_sha256_bench:
        t0 = time.perf_counter()
        sha_bench = benchmark_sha256_wsl_vs_python(root.parent)
        timings["sha256_benchmark_sec"] = round(time.perf_counter() - t0, 3)

    readiness = run_new_export_evaluation(root, mode="check")
    measured_keys = (
        "broad_lgbm",
        "recent_lgbm",
        "parent_lgbm",
        "contextual_lstm",
        "raw_ensemble",
        "calibrated_point",
        "calibrated_low",
        "calibrated_high",
    )
    restoration_parity_measured = all(
        bool(ext_parity[k].get("parity_ok")) for k in measured_keys
    )
    conditioned_parity_measured = all(
        bool(ext_parity[k].get("parity_ok"))
        for k in (
            "broad_conditioned_batched_vs_loop",
            "recent_conditioned_batched_vs_loop",
        )
    )
    return {
        "freeze": {
            "verified": fv["verified"],
            "receipt_matches_pinned": (
                fv["freeze_receipt_sha256"]
                == TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256
            ),
            "n_verified_files": fv["n_verified_files"],
            "epoch_tree_verified": fv.get("epoch_tree_verified"),
        },
        "evidence_classes": {
            "python_restoration_parity": (
                "VERIFIED"
                if restoration_parity_measured and conditioned_parity_measured
                else "FAILED_MEASURED_PARITY"
            ),
            "portable_desktop_numerical_parity": (
                "BLOCKED_BY_SYNTHETIC_PROVENANCE_GUARD_ON_FROZEN_MODELS"
            ),
            "portable_desktop_synthetic_swift": (
                "VERIFIED_101_OBSERVATIONAL_3_TELEMETRY"
            ),
            "synthetic_apple_native_parity": "VERIFIED_IN_PHASE_1_32",
            "personalized_apple_native_parity": "NOT_PERFORMED",
        },
        "extended_parity_32_origins": ext_parity,
        "short_horizon_32_origins": short_res,
        "identity_binding_audit": identity_audit,
        "sha256_benchmark": sha_bench,
        "independent_readiness": {
            "status": readiness["status"],
            "freeze_verified": readiness["freeze_verified"],
            "private_boundary_redacted": True,
        },
        "stage_timings_sec": timings,
    }
