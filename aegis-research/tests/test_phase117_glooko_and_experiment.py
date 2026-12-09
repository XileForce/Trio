"""Tests for Phase 1.17 Glooko training-ready enrichment & warm epoch trust."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

from ml_research.phase112.real_pipeline import (
    EpochContractError,
    build_personalized_graph,
)
from ml_research.phase116.glooko_ingest import parse_glooko_zip
from ml_research.phase117.glooko_training_ready import (
    audit_glooko_segments,
    build_apple_health_glooko_v2,
    compute_observed_bolus_features,
    verify_glooko_cache_integrity,
)
from tests.test_phase116_glooko_ingest import _write_synth_glooko_zip


def test_glooko_v2_cache_audit_segment_refusal_and_bolus_features(
    tmp_path: Path,
) -> None:
    zp = tmp_path / "synth.zip"
    _write_synth_glooko_zip(zp)
    croot = tmp_path / "gcache"
    parsed = parse_glooko_zip(zp, cache_dir=croot)
    cdir = Path(parsed["cache_dir"])

    verified = verify_glooko_cache_integrity(cdir)
    assert verified["tables"]["bolus"].height == 2

    # Missing canonical table must raise, not silently become empty
    (cdir / "bolus.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="Missing non-empty"):
        verify_glooko_cache_integrity(cdir)

    # Restore cache and build v2
    parsed = parse_glooko_zip(zp, cache_dir=tmp_path / "gcache2")
    cdir2 = Path(parsed["cache_dir"])
    tz_la = ZoneInfo("America/Los_Angeles")
    t_a = [
        int(datetime(2025, 11, 1, 8, 0, tzinfo=tz_la).timestamp()),
        int(datetime(2025, 11, 1, 8, 5, tzinfo=tz_la).timestamp()),
    ]
    # Low-sample segment (< 24 rows) must be refused by segment audit
    ap_cgm = pl.DataFrame({"event_utc": t_a, "glucose_mgdl": [120.0, 125.0]})
    seg = audit_glooko_segments(parsed["tables"]["cgm"], ap_cgm)
    assert seg["n_refused_segments"] >= 1

    ap_dir = tmp_path / "ap_v2"
    ap_dir.mkdir()
    ap_cgm.write_parquet(ap_dir / "cgm.parquet")
    pl.DataFrame(
        {
            "start_utc": [t_a[0]],
            "available_utc": [t_a[0]],
            "units": [3.0],
            "delivery_reason": ["bolus"],
            "source_name": ["Trio"],
        }
    ).write_parquet(ap_dir / "insulin.parquet")

    out_v2 = tmp_path / "out_v2"
    man_v2 = build_apple_health_glooko_v2(ap_dir, cdir2, out_v2)
    assert (out_v2 / "bolus_unified.parquet").is_file()
    assert man_v2["apple_bolus_count"] == 1

    # Vectorized bolus features + gap masking + delay sensitivity
    bol_df = pl.read_parquet(out_v2 / "bolus_unified.parquet")
    origins = np.array(
        [t_a[0] + 600, t_a[0] + 5 * 86400], dtype=np.int64
    )  # 2nd origin is on a missing-insulin day
    feats0, names = compute_observed_bolus_features(
        origins,
        bol_df,
        set(man_v2["observed_bolus_calendar_days"]),
        delay_sec=0,
    )
    assert names[0] == "obs_bolus_u_30m"
    assert feats0[0, 0] == pytest.approx(3.0)
    assert feats0[0, 3] == pytest.approx(10.0)  # 600s = 10 min
    assert feats0[0, 4] == 1.0  # available
    assert np.isnan(feats0[1, 0])  # gap day -> NaN, not 0.0
    assert feats0[1, 4] == 0.0  # unavailable

    # Delay sensitivity (+900s): bolus at t_a[0] not yet available at t_a[0]+600
    feats_d, _ = compute_observed_bolus_features(
        origins,
        bol_df,
        set(man_v2["observed_bolus_calendar_days"]),
        delay_sec=900,
    )
    assert feats_d[0, 0] == 0.0


def test_warm_epoch_verification_catches_tampering_even_when_cached(
    tmp_path: Path,
) -> None:
    epoch = tmp_path / "epoch"
    (epoch / "calibration").mkdir(parents=True)
    (epoch / "ensemble").mkdir(parents=True)
    (epoch / "lstm").mkdir(parents=True)
    (epoch / "lightgbm" / "broad_full_s6").mkdir(parents=True)
    (epoch / "lightgbm" / "recent_60d_s1").mkdir(parents=True)
    files = {
        "portfolio_identity.json": b'{"ok":true}',
        "feature_schema.json": b'{"names":["a"]}',
        "calibration.json": b"{}",
        "eligibility.json": b"{}",
        "calibration/equal_weight_baseline.npz": b"cal",
        "ensemble/parent_blend_weights.npy": b"w",
        "lstm/model.pt": b"pt",
        "lstm/model.sidecar.json": b'{"spec":{"context_length":288}}',
        "lightgbm/broad_full_s6/graph.json": b"{}",
        "lightgbm/recent_60d_s1/graph.json": b"{}",
    }
    hashes = {}
    for rel, raw in files.items():
        (epoch / rel).write_bytes(raw)
        hashes[rel] = hashlib.sha256(raw).hexdigest()
    manifest = {
        "epoch_id": "phase19_baseline_epoch",
        "retained_portfolio": True,
        "prohibited_for_treatment": True,
        "weight_class": "synthetic_test",
        "files": hashes,
    }
    (epoch / "freeze_manifest.json").write_bytes(
        json.dumps(manifest).encode("utf-8")
    )

    proc = tmp_path / "proc"
    proc.mkdir()
    pl.DataFrame({"event_utc": [1000], "glucose_mgdl": [120.0]}).write_parquet(
        proc / "cgm.parquet"
    )
    # Valid epoch succeeds
    build_personalized_graph(
        tmp_path / "eval",
        {},
        processed_dir=proc,
        epoch_dir=epoch,
        allow_synthetic_epoch=True,
    )
    # Tamper weight file while manifest stays unchanged -> fail closed
    (epoch / "lstm/model.pt").write_bytes(b"TAMPERED")
    with pytest.raises(EpochContractError, match="integrity"):
        build_personalized_graph(
            tmp_path / "eval",
            {},
            processed_dir=proc,
            epoch_dir=epoch,
            allow_synthetic_epoch=True,
        )
