"""Phase 1.48 provenance verification & preprocessing differential tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from ml_research.phase17.neural_data import (
    apply_channel_stats,
    observation_mask,
    pack_typed,
)
from ml_research.phase17.typed_channels import ChannelRole
from ml_research.phase120.freeze_and_registry import (
    TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
)
from ml_research.phase147.convert_frozen_portfolio import (
    CONVERSION_SCHEMA,
    EXPECTED_CONVERTED_COMPONENTS,
    verify_conversion_provenance,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_verify_conversion_provenance_positive_and_negative(
    tmp_path: Path,
) -> None:
    conv_dir = tmp_path / "conv"
    conv_dir.mkdir()
    file_map = {
        "phase1_3_30m": "phase1_3_30m.json",
        "phase1_3_60m": "phase1_3_60m.json",
        "phase1_5_30m": "phase1_5_30m.json",
        "phase1_5_60m": "phase1_5_60m.json",
        "broad_lightgbm": "broad_lightgbm.json",
        "recent_lightgbm": "recent_lightgbm.json",
        "parent_lightgbm": "parent_lightgbm.params.json",
        "calibrated_forecast": "calibrated_forecast.params.json",
        "method_c_uncertainty": "method_c_uncertainty.params.json",
    }
    comps: dict[str, dict] = {}
    for cid, fname in file_map.items():
        data = json.dumps({"componentID": cid}).encode("utf-8")
        (conv_dir / fname).write_bytes(data)
        comps[cid] = {"derived_sha256": _sha256_bytes(data)}

    pkg_dir = conv_dir / "lstm_typed_step_v1_fp32.mlpackage"
    (pkg_dir / "Data").mkdir(parents=True)
    w_bytes = b"synth_pkg_weight"
    (pkg_dir / "Data/weight.bin").write_bytes(w_bytes)
    pkg_map = {"Data/weight.bin": _sha256_bytes(w_bytes)}
    pkg_sha = _sha256_bytes(
        f"Data/weight.bin:{pkg_map['Data/weight.bin']}".encode("utf-8")
    )
    sc_bytes = json.dumps({"componentID": "contextual_lstm"}).encode("utf-8")
    (conv_dir / "contextual_lstm.sidecar.json").write_bytes(sc_bytes)
    comps["contextual_lstm"] = {
        "lstm_converted": True,
        "parameters": 31177,
        "package_files_sha256": pkg_map,
        "derived_package_sha256": pkg_sha,
        "derived_sidecar_sha256": _sha256_bytes(sc_bytes),
    }

    assert set(comps.keys()) == EXPECTED_CONVERTED_COMPONENTS
    manifest = {
        "schema_version": CONVERSION_SCHEMA,
        "freeze_receipt_sha256": TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256,
        "components": comps,
    }
    man_path = conv_dir / "conversion_provenance_manifest.json"
    man_path.write_text(json.dumps(manifest), encoding="utf-8")

    verified = verify_conversion_provenance(conv_dir)
    assert verified["schema_version"] == CONVERSION_SCHEMA

    # Wrong freeze receipt fails
    with pytest.raises(ValueError, match="freeze_receipt_sha256"):
        verify_conversion_provenance(
            conv_dir, expected_freeze_receipt="0" * 64
        )

    # Corrupted derived artifact fails
    (conv_dir / "calibrated_forecast.params.json").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_conversion_provenance(conv_dir)

    # Missing component in manifest fails
    bad_man = dict(manifest)
    bad_comps = dict(comps)
    bad_comps.pop("method_c_uncertainty")
    bad_man["components"] = bad_comps
    man_path.write_text(json.dumps(bad_man), encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete or unexpected"):
        verify_conversion_provenance(conv_dir)


def test_python_lstm_preprocessing_matches_native_contract() -> None:
    roles = (
        ChannelRole(name="cgm", kind="value", observation="cgm_obs"),
        ChannelRole(name="cgm_obs", kind="indicator", observation=None),
    ) + tuple(
        ChannelRole(name=f"ch_{i}", kind="value", observation=None)
        for i in range(2, 19)
    )
    stats = (
        [{"center": 120.0, "scale": 30.0, "method": "zscore"}]
        + [{"center": 0.0, "scale": 1.0, "method": "identity"}]
        + [{"center": 10.0, "scale": 2.0, "method": "zscore"}] * 17
    )
    win = np.full((1, 288, 19), np.nan, dtype=np.float32)
    win[0, 0, 0] = 150.0
    win[0, 0, 1] = 1.0
    win[0, 1, 0] = 150.0
    win[0, 1, 1] = 0.0
    win[0, 2, 0] = np.nan
    win[0, 2, 1] = 1.0

    obs = observation_mask(win, roles)
    scaled = apply_channel_stats(win, obs, roles, stats)
    packed = pack_typed(scaled, obs)
    assert packed.shape == (1, 288, 38)
    assert pytest.approx(1.0, abs=1e-6) == float(packed[0, 0, 0])
    assert pytest.approx(1.0, abs=1e-6) == float(packed[0, 0, 19])
    assert pytest.approx(0.0, abs=1e-6) == float(packed[0, 1, 0])
    assert pytest.approx(0.0, abs=1e-6) == float(packed[0, 1, 19])
    assert pytest.approx(0.0, abs=1e-6) == float(packed[0, 2, 0])
    assert pytest.approx(0.0, abs=1e-6) == float(packed[0, 2, 19])
