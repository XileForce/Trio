"""Phase 1.19 Wave 2: Causal 125-feature reconstruction & parity check."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.ingest import load_processed_tables
from ml_research.phase18.masking import mask_unobserved_treatments
from ml_research.phase18.sequence_builder import IndexedSequenceBuilder
from ml_research.phase19.context_math import circadian_features
from ml_research.phase19.glucose_math import (
    glucose_names,
    stack_glucose_features,
)
from ml_research.phase19.wave2 import _glucose_at, _local_clock

FEATURE_BUILDER_VERSION = "phase119.causal_features_125.v1"


def build_causal_125_features(
    root: Path,
    tables: dict[str, dict[str, list[Any]]],
    origins_utc: np.ndarray,
    selected_names: list[str],
    *,
    config: Phase1Config | None = None,
) -> np.ndarray:
    """Reconstruct exact 125-feature contract using verified causal builders.

    - Base 72 features: ``build_feature_matrix(tables, origins_utc, config)``
    - 288-step CGM window: ``IndexedSequenceBuilder(tables).build(...,
      contract="cgm_only", context_len=288)`` enforcing ``event_utc <= origin``
      and ``available_utc <= origin`` with canonical source priority.
    - Families B/C/D: ``stack_glucose_features(windows_288)``
    - Circadian 6 features: ``_local_clock``, ``_glucose_at(..., t - 86400)``,
      and ``circadian_features`` with ``circadian_baseline.npz``.
    """
    cfg = config or Phase1Config()
    origins = np.asarray(origins_utc, dtype=np.int64)
    if origins.size == 0:
        return np.zeros((0, len(selected_names)), dtype=np.float32)

    x72, n72, _ = build_feature_matrix(tables, origins, cfg)
    x72 = mask_unobserved_treatments(x72, n72)

    seq_builder = IndexedSequenceBuilder(tables)
    batch = seq_builder.build(origins, contract="cgm_only", context_len=288)
    win288 = np.asarray(batch.values[:, :, 0], dtype=np.float64)

    g_block, g_names = stack_glucose_features(win288)

    cgm = tables["cgm"]
    events = np.asarray(cgm["event_utc"], dtype=np.int64)
    offsets = np.asarray(cgm["utc_offset_min"], dtype=np.float64)
    available = np.asarray(cgm["available_utc"], dtype=np.int64)
    values = np.asarray(cgm["glucose_mgdl"], dtype=np.float64)
    if events.size > 1 and bool(np.any(events[1:] < events[:-1])):
        order = np.argsort(events, kind="mergesort")
        events = events[order]
        offsets = offsets[order]
        available = available[order]
        values = values[order]

    hour, dow = _local_clock(origins, events, offsets)
    now = win288[:, -1]
    prev = _glucose_at(events, available, values, origins, origins - 86400)
    baseline = np.load(
        Path(root) / "data_local/cache/phase19_wave2/circadian_baseline.npz"
    )
    clock = circadian_features(
        hour,
        dow,
        now,
        prev,
        np.asarray(baseline["hour_mean"], dtype=np.float64),
        np.asarray(baseline["hour_std"], dtype=np.float64),
    )

    cols: dict[str, np.ndarray] = {}
    for idx, name in enumerate(n72):
        cols[name] = np.asarray(x72[:, idx], dtype=np.float32)
    for idx, name in enumerate(g_names):
        cols[name] = np.asarray(g_block[:, idx], dtype=np.float32)
    for name, arr in clock.items():
        cols[name] = np.asarray(arr, dtype=np.float32)

    missing = [n for n in selected_names if n not in cols]
    if missing:
        raise KeyError(f"Missing columns in causal 125 builder: {missing}")
    return np.column_stack([cols[n] for n in selected_names]).astype(np.float32)


def _family_of_col(name: str, g_names_set: set[str]) -> str:
    if name.startswith("circ_"):
        return "circadian"
    if name in g_names_set:
        return "glucose_B_C_D"
    return "base_72"


def verify_historical_parity(
    aegis_root: Path,
    *,
    n_sample: int = 256,
    atol: float = 1e-3,
) -> dict[str, Any]:
    """Verify causal 125-feature builder against tabular.mmap on dev+cal."""
    from ml_research.phase18.wave2 import prepare
    from ml_research.phase119.audit_matrix import build_materialized_mask

    root = Path(aegis_root).resolve()
    prep = prepare(root)
    origins_all = np.asarray(prep.origins, dtype=np.int64)
    mat_mask = build_materialized_mask(root, origins_all.size)[
        "materialized_mask"
    ]
    tab = np.load(
        root / "data_local/cache/phase19_wave3/tabular.mmap", mmap_mode="r"
    )
    contract = json.loads(
        (
            root / "data_local/cache/phase19_wave2/selected_contract.json"
        ).read_text(encoding="utf-8")
    )
    selected_names = list(contract["selected_names"])

    # Deterministic stratified sample across materialized dev + cal
    dev_mat = prep.cohort.train_rows[mat_mask[prep.cohort.train_rows]]
    cal_mat = prep.cohort.calibration_rows[
        mat_mask[prep.cohort.calibration_rows]
    ]
    pool = np.concatenate([dev_mat, cal_mat])
    step = max(1, pool.size // n_sample)
    sample_idx = pool[::step][:n_sample]

    tables_v1 = load_processed_tables(root / "data_local/processed")
    rebuilt = build_causal_125_features(
        root, tables_v1, origins_all[sample_idx], selected_names
    )
    ref = np.asarray(tab[sample_idx], dtype=np.float32)

    g_set = set(glucose_names())
    families: dict[str, dict[str, Any]] = {}
    overall_max_diff = 0.0
    overall_mask_mismatches = 0
    col_mismatches: list[dict[str, Any]] = []

    for j, cname in enumerate(selected_names):
        fam = _family_of_col(cname, g_set)
        if fam not in families:
            families[fam] = {
                "n_cols": 0,
                "mask_mismatches": 0,
                "max_abs_diff": 0.0,
            }
        families[fam]["n_cols"] += 1

        a = rebuilt[:, j]
        b = ref[:, j]
        fa = np.isfinite(a)
        fb = np.isfinite(b)
        mm = int(np.sum(fa != fb))
        families[fam]["mask_mismatches"] += mm
        overall_mask_mismatches += mm

        both = fa & fb
        mad = float(np.max(np.abs(a[both] - b[both]))) if np.any(both) else 0.0
        families[fam]["max_abs_diff"] = max(families[fam]["max_abs_diff"], mad)
        overall_max_diff = max(overall_max_diff, mad)

        if mm > 0 or mad > atol:
            col_mismatches.append(
                {
                    "col": cname,
                    "family": fam,
                    "mask_mismatches": mm,
                    "max_abs_diff": round(mad, 6),
                }
            )

    for fam in families:
        families[fam]["max_abs_diff"] = round(families[fam]["max_abs_diff"], 6)

    passed = (overall_mask_mismatches == 0) and (overall_max_diff <= atol)
    report = {
        "status": "PASS" if passed else "FAIL",
        "n_sample": int(sample_idx.size),
        "sample_origins_sha256": hashlib.sha256(
            origins_all[sample_idx].tobytes()
        ).hexdigest(),
        "atol": atol,
        "overall_mask_mismatches": overall_mask_mismatches,
        "overall_max_abs_diff": round(overall_max_diff, 6),
        "by_family": families,
        "column_mismatches": col_mismatches[:20],
    }
    out_p = root / "data_local/reports/phase119_parity_report_private.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    aegis_dir = Path(__file__).resolve().parents[2]
    rep = verify_historical_parity(aegis_dir)
    print(json.dumps(rep, indent=2))
