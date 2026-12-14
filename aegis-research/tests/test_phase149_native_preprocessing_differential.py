"""Genuine Python-to-Swift contextual LSTM preprocessing differential tests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from ml_research.phase17.neural_data import (
    apply_channel_stats,
    channel_stats,
    observation_mask,
    pack_typed,
)
from ml_research.phase17.sequence_contract import channel_names_for
from ml_research.phase17.typed_channels import roles_for

REPO_ROOT = Path(__file__).resolve().parents[2]
PARITY_PKG = REPO_ROOT / "aegis-offline-parity"


def _parity_bin() -> Path:
    subprocess.run(
        ["swift", "build", "--package-path", str(PARITY_PKG)],
        check=True,
        capture_output=True,
        text=True,
    )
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
    return Path(res.stdout.strip()) / "aegis-offline-parity"


def test_python_to_swift_lstm_preprocessing_differential(
    tmp_path: Path,
) -> None:
    names = channel_names_for("contextual")
    assert len(names) == 19
    roles = roles_for(names)
    name_to_idx = {n: i for i, n in enumerate(names)}

    rng = np.random.default_rng(149)
    raw = rng.normal(100.0, 20.0, size=(3, 288, 19)).astype(np.float32)

    # Set realistic indicator/flag channels and test missingness cases
    for r in roles:
        col = name_to_idx[r.name]
        if r.kind != "value":
            raw[:, :, col] = 1.0
    # Window 0: normal + zero-value observed cells
    raw[0, 10, name_to_idx["active_energy"]] = 0.0
    # Window 1: NaN missing values + missing observation partner (obs=0)
    raw[1, 0:5, name_to_idx["glucose"]] = np.nan
    raw[1, 10:15, name_to_idx["hr_observed"]] = 0.0
    raw[1, 20:25, name_to_idx["sleep_observed"]] = 0.0
    raw[1, 20:25, name_to_idx["sleep"]] = 3.0  # must be masked out!
    # Window 2: NaN in non-partnered value channel
    raw[2, 50:60, name_to_idx["tod_sin"]] = np.nan

    obs_py = observation_mask(raw, roles)
    stats_py = channel_stats(
        raw, obs_py, np.array([0], dtype=np.int64), roles, "zscore"
    )
    scaled_py = apply_channel_stats(raw, obs_py, roles, stats_py)
    packed_py = pack_typed(scaled_py, obs_py)
    assert packed_py.shape == (3, 288, 38)

    swift_roles = [
        {
            "name": r.name,
            "kind": r.kind,
            "observationPartnerIndex": (
                name_to_idx[r.observation]
                if r.observation is not None
                else None
            ),
        }
        for r in roles
    ]
    swift_stats = [
        {
            "center": float(st["center"]),
            "scale": float(st["scale"]),
            "method": str(st["method"]),
        }
        for st in stats_py
    ]
    raw_json_rows = [
        [[None if np.isnan(v) else float(v) for v in step] for step in win]
        for win in raw
    ]
    req_path = tmp_path / "preprocess_req.json"
    req_path.write_text(
        json.dumps(
            {
                "roles": swift_roles,
                "stats": swift_stats,
                "rawWindows": raw_json_rows,
            }
        ),
        encoding="utf-8",
    )

    exe = _parity_bin()
    res1 = subprocess.run(
        [str(exe), "--preprocess-lstm", str(req_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    res2 = subprocess.run(
        [str(exe), "--preprocess-lstm", str(req_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    out1 = json.loads(res1.stdout)
    out2 = json.loads(res2.stdout)
    assert out1["mode"] == "NATIVE_SWIFT_CONTEXTUAL_PREPROCESSING"
    packed_sw1 = np.asarray(out1["packedWindows"], dtype=np.float64)
    packed_sw2 = np.asarray(out2["packedWindows"], dtype=np.float64)

    # Deterministic repeatability
    assert np.array_equal(packed_sw1, packed_sw2)
    assert packed_sw1.shape == (3, 288, 38)

    # Compare all 32,832 cells: value channels <= 1e-6, mask channels exact!
    val_diff = np.abs(packed_sw1[:, :, :19] - packed_py[:, :, :19])
    assert float(np.max(val_diff)) <= 1e-6
    assert np.array_equal(packed_sw1[:, :, 19:], packed_py[:, :, 19:])

    # Negative 1: incomplete window (100 steps) must fail
    bad_len_path = tmp_path / "bad_len.json"
    bad_len_path.write_text(
        json.dumps(
            {
                "roles": swift_roles,
                "stats": swift_stats,
                "rawWindows": [raw_json_rows[0][:100]],
            }
        ),
        encoding="utf-8",
    )
    bad_len = subprocess.run(
        [str(exe), "--preprocess-lstm", str(bad_len_path)],
        capture_output=True,
        text=True,
    )
    assert bad_len.returncode != 0

    # Negative 2: wrong channel count (18 instead of 19) must fail
    bad_ch_path = tmp_path / "bad_ch.json"
    bad_ch_path.write_text(
        json.dumps(
            {
                "roles": swift_roles,
                "stats": swift_stats,
                "rawWindows": [[step[:18] for step in raw_json_rows[0]]],
            }
        ),
        encoding="utf-8",
    )
    bad_ch = subprocess.run(
        [str(exe), "--preprocess-lstm", str(bad_ch_path)],
        capture_output=True,
        text=True,
    )
    assert bad_ch.returncode != 0
