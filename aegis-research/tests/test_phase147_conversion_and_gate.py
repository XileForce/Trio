"""Phase 1.47 conversion, abstention-gate, and transactional export tests."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest

from ml_research.calibration import AbstentionGate, SplitConformalCalibrator
from ml_research.config import Phase1Config
from ml_research.phase141.reference_generator import (
    export_cross_language_reference_bundle,
)
from ml_research.phase147.convert_frozen_portfolio import (
    booster_to_native_trees,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PARITY_PKG = REPO_ROOT / "aegis-offline-parity"
PINNED_RECEIPT = (
    "94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4"
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parity_bin() -> Path:
    res = subprocess.run(
        [
            "swift",
            "build",
            "--package-path",
            str(PARITY_PKG),
            "--show-bin-path",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    exe = Path(res.stdout.strip()) / "aegis-offline-parity"
    if not exe.exists():
        subprocess.run(
            ["swift", "build", "--package-path", str(PARITY_PKG)],
            check=True,
        )
    return exe


def test_short_horizon_gate_differential_python_vs_swift(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(147)
    feats = [
        "bg_now",
        "cgm_age_sec",
        "bg_roc_15m",
        "is_post_gap_warmup",
        "insulin_coverage_code",
    ]
    x_tr = np.column_stack(
        [
            rng.uniform(80.0, 180.0, size=32),
            rng.uniform(60.0, 300.0, size=32),
            rng.uniform(-2.0, 2.0, size=32),
            np.zeros(32),
            np.full(32, 2.0),
        ]
    ).astype(np.float32)

    def _fit(y: np.ndarray, seed: int) -> lgb.Booster:
        ds = lgb.Dataset(x_tr, label=y, free_raw_data=False)
        return lgb.train(
            {
                "objective": "regression",
                "num_leaves": 4,
                "min_data_in_leaf": 2,
                "verbosity": -1,
                "seed": seed,
            },
            ds,
            num_boost_round=2,
        )

    b_pt = _fit(x_tr[:, 0] + 5.0, 1)
    b_lo = _fit(x_tr[:, 0] - 5.0, 2)
    b_hi = _fit(x_tr[:, 0] + 15.0, 3)

    cal = SplitConformalCalibrator(alpha=0.10)
    cal.q_hat = 2.5
    cfg = Phase1Config()
    gate = AbstentionGate(cfg, requires_insulin=True, max_width_mgdl=40.0)
    gate.fit_ood_reference(x_tr, feats)

    # Row 0: valid; Row 1: stale CGM; Row 2: warmup; Row 3: missing insulin
    x_ev = np.array(
        [
            [120.0, 180.0, 0.5, 0.0, 2.0],
            [120.0, 1500.0, 0.5, 0.0, 2.0],
            [120.0, 180.0, 0.5, 1.0, 2.0],
            [120.0, 180.0, 0.5, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    pt = b_pt.predict(x_ev)
    lo = np.minimum(b_lo.predict(x_ev), pt)
    hi = np.maximum(b_hi.predict(x_ev), pt)
    lo_c, hi_c = cal.transform(lo, hi)
    ab_py, _ = gate.evaluate(
        x_ev, feats, lo=lo_c, hi=hi_c, expected_n_features=len(feats)
    )
    valid_py = ~ab_py
    assert valid_py.tolist() == [True, False, False, False]

    t_pt, tc1, nc1 = booster_to_native_trees(b_pt)
    t_lo, tc2, nc2 = booster_to_native_trees(b_lo)
    t_hi, tc3, nc3 = booster_to_native_trees(b_hi)
    assert tc1 == 2 and tc2 == 2 and tc3 == 2
    assert nc1 > 0 and nc2 > 0 and nc3 > 0

    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    art_path = bundle_dir / "short_gated.json"
    art_doc = {
        "componentID": "phase1_3_30m",
        "featureOrder": feats,
        "horizons": [30],
        "baseScore": 0.0,
        "learningRate": 1.0,
        "abstentionContract": {
            "conformalHalfPad": float(cal.q_hat),
            "maxIntervalWidth": 40.0,
            "maxCgmAgeSec": float(cfg.abstention.max_cgm_age_sec),
            "oodBgMin": float(cfg.abstention.ood_bg_min),
            "oodBgMax": float(cfg.abstention.ood_bg_max),
            "oodZMax": float(cfg.abstention.ood_z_max),
            "requiresInsulin": True,
            "oodColIndices": [int(i) for i in gate.ood_col_indices],
            "trainMedian": [float(v) for v in gate.train_median],
            "trainScale": [float(v) for v in gate.train_scale],
        },
        "horizonTrees": [t_pt, t_lo, t_hi],
    }
    art_bytes = json.dumps(art_doc, sort_keys=True).encode("utf-8")
    art_path.write_bytes(art_bytes)

    man_doc = {
        "freezeReceiptSHA256": PINNED_RECEIPT,
        "manifestIdentity": "gated_short_v1",
        "componentRole": "short_horizon",
        "graphRole": "dedicated",
        "featureSchemaID": "short_5ch_v1",
        "featureOrder": feats,
        "numericalDependencyID": "lightgbm_gated_v1",
        "horizonAssociation": [30],
        "preprocessingID": "short_5ch_preproc",
        "calibrationID": "none",
        "residualDependencyID": "none",
        "referenceSampleID": "p147_gate_diff_v1",
        "isSyntheticFixture": True,
    }
    man_bytes = json.dumps(
        man_doc, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    man_path = bundle_dir / "short_gated.manifest.json"
    man_path.write_bytes(man_bytes)

    vals_3 = np.stack([pt, lo_c, hi_c], axis=1)
    m_3 = np.stack([valid_py] * 3, axis=1)
    origin_ids = ["o0", "o1", "o2", "o3"]
    export_cross_language_reference_bundle(
        bundle_dir,
        sample_id="p147_gate_diff_v1",
        origin_ids=origin_ids,
        freeze_receipt_sha256=PINNED_RECEIPT,
        provenance="SYNTHETIC_REFERENCE_FIXTURE",
        components={
            "phase1_3_30m": {
                "horizons": [30],
                "output_channels": ["point", "low", "high"],
                "shape": [4, 3],
                "dtype": "float64",
                "values": np.where(m_3, vals_3, 0.0).tolist(),
                "valid_mask": m_3.tolist(),
            }
        },
        feature_contracts={"phase1_3_30m": feats},
    )

    desc = {
        "evidenceClassification": "synthetic_fixture",
        "referenceProvenance": "SYNTHETIC_REFERENCE_FIXTURE",
        "expectedFreezeReceiptSHA256": PINNED_RECEIPT,
        "expectedOriginIDs": origin_ids,
        "lightgbmComponents": {"phase1_3_30m": x_ev.tolist()},
        "artifacts": [
            {
                "componentID": "phase1_3_30m",
                "role": "short_horizon",
                "artifactRelPath": "short_gated.json",
                "manifestRelPath": "short_gated.manifest.json",
                "expectedFreezeReceiptSHA256": PINNED_RECEIPT,
                "expectedManifestSHA256": _sha256_bytes(man_bytes),
                "expectedManifestIdentity": "gated_short_v1",
                "expectedArtifactSHA256": _sha256_bytes(art_bytes),
                "expectedPackageFilesSHA256": None,
                "expectedComponentRole": "short_horizon",
                "expectedGraphRole": "dedicated",
                "expectedFeatureSchemaID": "short_5ch_v1",
                "expectedFeatureOrder": feats,
                "expectedNumericalDependencyID": "lightgbm_gated_v1",
                "expectedHorizonAssociation": [30],
                "expectedOutputChannels": ["point", "low", "high"],
                "expectedPreprocessingID": "short_5ch_preproc",
                "expectedCalibrationID": "none",
                "expectedResidualDependencyID": "none",
                "expectedReferenceSampleID": "p147_gate_diff_v1",
                "inputShape": [4, 5],
                "outputShape": [4, 3],
                "maxAllowedTolerance": 0.001,
            }
        ],
    }
    (bundle_dir / "execution_descriptor.json").write_text(
        json.dumps(desc), encoding="utf-8"
    )
    res = subprocess.run(
        [str(_parity_bin()), "--execute-bundle", str(bundle_dir)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    rep = json.loads(res.stdout)
    assert rep["disposition"] == "SYNTHETIC_NATIVE_EXECUTION_PASS"
    assert rep["parityResult"]["maxAbsError"] <= 0.001


def test_transactional_cross_language_reference_interruption(
    tmp_path: Path,
) -> None:
    dest = tmp_path / "xlang_refs"
    comps = {
        "phase1_3_30m": {
            "horizons": [30],
            "output_channels": ["point"],
            "shape": [1, 1],
            "dtype": "float64",
            "values": [[110.0]],
            "valid_mask": [[True]],
        }
    }
    with pytest.raises(RuntimeError, match="Simulated cross-language"):
        export_cross_language_reference_bundle(
            dest,
            sample_id="s1",
            origin_ids=["o0"],
            freeze_receipt_sha256=PINNED_RECEIPT,
            provenance="SYNTHETIC_REFERENCE_FIXTURE",
            components=comps,
            feature_contracts={"phase1_3_30m": ["bg_now"]},
            simulate_failure_before_publish=True,
        )
    assert not dest.exists()

    arc, man = export_cross_language_reference_bundle(
        dest,
        sample_id="s1",
        origin_ids=["o0"],
        freeze_receipt_sha256=PINNED_RECEIPT,
        provenance="SYNTHETIC_REFERENCE_FIXTURE",
        components=comps,
        feature_contracts={"phase1_3_30m": ["bg_now"]},
        allow_overwrite=False,
    )
    assert arc.exists() and man.exists()

    with pytest.raises(FileExistsError):
        export_cross_language_reference_bundle(
            dest,
            sample_id="s1",
            origin_ids=["o0"],
            freeze_receipt_sha256=PINNED_RECEIPT,
            provenance="SYNTHETIC_REFERENCE_FIXTURE",
            components=comps,
            feature_contracts={"phase1_3_30m": ["bg_now"]},
            allow_overwrite=False,
        )
