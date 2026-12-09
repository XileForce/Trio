"""Point-in-time B, C, D, and circadian series for every origin.

The array is one vector per origin. A sequence window gathers it by
time. The historical holdout is materialized and is not a fitting set.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.manifest import sha256_file
from ml_research.phase19.context_math import circadian_features
from ml_research.phase19.glucose_math import (
    glucose_names,
    stack_glucose_features,
)
from ml_research.phase19.sequence_channels import (
    FEATURE_SERIES_VERSION,
    engineered_names,
)
from ml_research.privacy import assert_private_output_path

PARITY_ATOL = 1e-3


def _log(message: str) -> None:
    print(f"[phase19-wave3] {message}", flush=True)


def materialize_engineered(
    root: Path,
    origins: np.ndarray,
    glucose_windows: np.ndarray,
    cgm: dict[str, list[Any]],
    calibration_rows: np.ndarray,
) -> np.ndarray:
    """Build or reload the engineered series. Parity uses calibration rows."""
    dest = assert_private_output_path(
        root / "data_local" / "cache" / "phase19_wave3" / "series"
    )
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "engineered.mmap"
    manifest_path = dest / "manifest.json"
    names = engineered_names()
    expected = (int(origins.shape[0]), len(names))
    if _fresh(path, manifest_path, expected):
        _log("reusing engineered feature series")
        series = np.lib.format.open_memmap(path, mode="r")
    else:
        series = _write_series(
            path, origins, glucose_windows, cgm, names
        )
        digest = sha256_file(path)
        manifest_path.write_text(
            json.dumps(
                {
                    "version": FEATURE_SERIES_VERSION,
                    "shape": list(expected),
                    "names": list(names),
                    "sha256": digest,
                    "holdout_used_for_fit": False,
                }
            ),
            encoding="utf-8",
        )
        series = np.lib.format.open_memmap(path, mode="r")
    _assert_calibration_parity(root, series, names, calibration_rows)
    return series


def _fresh(path: Path, manifest_path: Path, shape: tuple[int, int]) -> bool:
    if not path.is_file() or not manifest_path.is_file():
        return False
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("version") != FEATURE_SERIES_VERSION:
        return False
    if payload.get("shape") != list(shape):
        return False
    if payload.get("sha256") != sha256_file(path):
        raise RuntimeError("Engineered series checksum does not match.")
    return True


def _write_series(
    path: Path,
    origins: np.ndarray,
    glucose_windows: np.ndarray,
    cgm: dict[str, list[Any]],
    names: tuple[str, ...],
) -> np.ndarray:
    from ml_research.phase19.wave2 import _glucose_at, _local_clock

    count = int(origins.shape[0])
    store = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=(count, len(names))
    )
    glucose_index = {
        name: pos for pos, name in enumerate(glucose_names())
    }
    columns = [glucose_index[name] for name in names if name in glucose_index]
    _log(f"glucose feature paths rows={count}")
    for start in range(0, count, 4096):
        stop = min(count, start + 4096)
        windows = np.array(
            glucose_windows[start:stop, :, 0], dtype=np.float64
        )
        block, _order = stack_glucose_features(windows)
        store[start:stop, : len(columns)] = block[:, columns]
        if stop == 4096 or stop == count or stop % 40960 == 0:
            _log(f"glucose paths {stop}/{count}")
    events = np.asarray(cgm["event_utc"], dtype=np.int64)
    offsets = np.asarray(cgm["utc_offset_min"], dtype=np.float64)
    hour, dow = _local_clock(
        np.asarray(origins, dtype=np.int64), events, offsets
    )
    available = np.asarray(cgm["available_utc"], dtype=np.int64)
    values = np.asarray(cgm["glucose_mgdl"], dtype=np.float64)
    now = np.array(glucose_windows[:, -1, 0], dtype=np.float64)
    prev = _glucose_at(
        events,
        available,
        values,
        np.asarray(origins, dtype=np.int64),
        np.asarray(origins, dtype=np.int64) - 86400,
    )
    baseline = np.load(
        path.parent.parent.parent
        / "phase19_wave2"
        / "circadian_baseline.npz"
    )
    clock = circadian_features(
        hour,
        dow,
        now,
        prev,
        np.asarray(baseline["hour_mean"], dtype=np.float64),
        np.asarray(baseline["hour_std"], dtype=np.float64),
    )
    for offset, name in enumerate(names):
        if name not in clock:
            continue
        store[:, offset] = np.asarray(clock[name], dtype=np.float32)
    store.flush()
    del store
    _log("engineered series written")
    return np.lib.format.open_memmap(path, mode="r")


def _assert_calibration_parity(
    root: Path,
    series: np.ndarray,
    names: tuple[str, ...],
    calibration_rows: np.ndarray,
) -> None:
    cache = root / "data_local" / "cache" / "phase19_wave2"
    contract = json.loads(
        (cache / "selected_contract.json").read_text(encoding="utf-8")
    )
    selected = list(contract["selected_names"])
    union = np.load(
        root
        / "data_local"
        / "cache"
        / "phase18_wave2"
        / "lightgbm"
        / "union.npy"
    )
    cal_pos = np.load(cache / "cal_rows.npy")
    origin = union[cal_pos]
    if not np.array_equal(origin, np.asarray(calibration_rows, dtype=np.int64)):
        raise RuntimeError("Calibration feature rows are not the cohort rows.")
    matrix = np.load(cache / "cal.mmap", mmap_mode="r")
    rng = np.random.default_rng(19)
    sample = min(512, int(origin.shape[0]))
    pick = rng.choice(origin.shape[0], size=sample, replace=False)
    worst_name = ""
    worst = 0.0
    for name in names:
        column = selected.index(name)
        column_at = names.index(name)
        left = np.asarray(series[origin[pick], column_at], dtype=np.float64)
        right = np.asarray(matrix[pick, column], dtype=np.float64)
        left_f = np.isfinite(left)
        right_f = np.isfinite(right)
        if not np.array_equal(left_f, right_f):
            raise RuntimeError(f"Calibration mask mismatch for {name}.")
        if not np.any(left_f):
            continue
        gap = float(np.max(np.abs(left[left_f] - right[left_f])))
        if gap > worst:
            worst = gap
            worst_name = name
        if gap > PARITY_ATOL:
            raise RuntimeError(
                f"Contemporaneous {name} left the tabular contract "
                f"by {gap:.6f}."
            )
    _log(f"calibration feature parity max abs {worst:.6f} on {worst_name}")
