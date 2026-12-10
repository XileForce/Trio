"""Phase 1.19 Wave 1: Historical tabular.mmap & materialization audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.phase18.calibration48 import selection_calibration_split
from ml_research.phase18.wave2 import prepare

HORIZONS: tuple[tuple[str, int], ...] = (
    ("30m", 5),
    ("60m", 11),
    ("120m", 23),
    ("240m", 47),
)


def _sha256_array(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode("utf-8"))
    h.update(str(a.shape).encode("utf-8"))
    h.update(a.tobytes())
    return h.hexdigest()


def build_materialized_mask(root: Path, n_rows: int) -> dict[str, Any]:
    """Compute exact materialization mask from union.npy and wave2 splits."""
    w2 = root / "data_local" / "cache" / "phase19_wave2"
    union = np.load(
        root
        / "data_local"
        / "cache"
        / "phase18_wave2"
        / "lightgbm"
        / "union.npy"
    )
    mat_mask = np.zeros(n_rows, dtype=bool)
    split_indices: dict[str, np.ndarray] = {}
    for split in ("dev", "cal", "holdout"):
        pos = np.load(w2 / f"{split}_rows.npy")
        idx = union[pos]
        split_indices[split] = idx
        mat_mask[idx] = True
    return {
        "materialized_mask": mat_mask,
        "union": union,
        "split_indices": split_indices,
    }


def audit_historical_matrix(aegis_root: Path) -> dict[str, Any]:
    """Audit tabular.mmap, Phase 1.18 unmaterialized consumption, and splits."""
    root = Path(aegis_root).resolve()
    prep = prepare(root)
    origins_all = np.asarray(prep.origins, dtype=np.int64)
    targets_all = np.asarray(prep.targets, dtype=np.float64)
    n_rows = int(origins_all.shape[0])

    tab = np.load(
        root / "data_local/cache/phase19_wave3/tabular.mmap", mmap_mode="r"
    )
    contract = json.loads(
        (
            root / "data_local/cache/phase19_wave2/selected_contract.json"
        ).read_text(encoding="utf-8")
    )
    selected_names = list(contract["selected_names"])
    assert tab.shape == (n_rows, len(selected_names))

    mat_info = build_materialized_mask(root, n_rows)
    mat_mask = mat_info["materialized_mask"]

    tr_rows = prep.cohort.train_rows
    cal_rows = prep.cohort.calibration_rows
    hold_rows = prep.cohort.holdout_rows
    sel, _ = selection_calibration_split(cal_rows.size, 48)
    va_rows = cal_rows[sel]

    tr_mat = tr_rows[mat_mask[tr_rows]]
    tr_unmat = tr_rows[~mat_mask[tr_rows]]
    va_mat = va_rows[mat_mask[va_rows]]
    cal_mat = cal_rows[mat_mask[cal_rows]]
    ho_mat = hold_rows[mat_mask[hold_rows]]

    # Check feature finiteness on materialized vs unmaterialized rows
    any_finite_tr = np.any(np.isfinite(tab[tr_rows]), axis=1)
    any_finite_tr_mat = np.any(np.isfinite(tab[tr_mat]), axis=1)
    any_finite_tr_unmat = np.any(np.isfinite(tab[tr_unmat]), axis=1)
    partial_nan_tr_mat = np.any(~np.isfinite(tab[tr_mat]), axis=1)

    bol_p = root / "data_local/phase118_reassessment/bolus_feats_0.npy"
    bol_0 = np.load(bol_p) if bol_p.is_file() else None

    per_horizon: dict[str, Any] = {}
    for hname, step in HORIZONS:
        y_tr = targets_all[tr_rows, step]
        fin_y_tr = np.isfinite(y_tr)
        is_mat_tr = mat_mask[tr_rows]

        y_va = targets_all[va_rows, step]
        fin_y_va = np.isfinite(y_va)
        is_mat_va = mat_mask[va_rows]

        y_ho = targets_all[hold_rows, step]
        fin_y_ho = np.isfinite(y_ho)

        n_nom = int(np.sum(fin_y_tr))
        n_mat = int(np.sum(fin_y_tr & is_mat_tr))
        n_unmat_consumed = int(np.sum(fin_y_tr & (~is_mat_tr)))

        bol_unmat_avail6h = None
        bol_unmat_any_finite = None
        if bol_0 is not None:
            b_tr = bol_0[tr_rows]
            unmat_fin_y = fin_y_tr & (~is_mat_tr)
            bol_unmat_avail6h = int(np.sum(unmat_fin_y & (b_tr[:, 6] == 1.0)))
            bol_unmat_any_finite = int(
                np.sum(unmat_fin_y & np.any(np.isfinite(b_tr[:, :4]), axis=1))
            )

        per_horizon[hname] = {
            "step": step,
            "train_nominal_finite_target": n_nom,
            "train_materialized_finite_target": n_mat,
            "train_unmaterialized_consumed_phase118": n_unmat_consumed,
            "train_unmaterialized_share_pct": round(
                100.0 * n_unmat_consumed / max(1, n_nom), 2
            ),
            "train_unmat_with_avail6h_eq_1": bol_unmat_avail6h,
            "train_unmat_with_any_finite_bolus_val": bol_unmat_any_finite,
            "val_nominal_finite_target": int(np.sum(fin_y_va)),
            "val_materialized_finite_target": int(np.sum(fin_y_va & is_mat_va)),
            "holdout_materialized_finite_target": int(
                np.sum(fin_y_ho & mat_mask[hold_rows])
            ),
        }

    report = {
        "total_origins": n_rows,
        "tabular_shape": list(tab.shape),
        "n_selected_features": len(selected_names),
        "selected_contract_sha256": hashlib.sha256(
            json.dumps(selected_names).encode("utf-8")
        ).hexdigest(),
        "materialized_mask_sha256": _sha256_array(mat_mask),
        "partitions": {
            "train_nominal": int(tr_rows.size),
            "train_materialized": int(tr_mat.size),
            "train_unmaterialized": int(tr_unmat.size),
            "train_any_finite_base_features": int(np.sum(any_finite_tr)),
            "train_mat_any_finite": int(np.sum(any_finite_tr_mat)),
            "train_mat_with_partial_nan": int(np.sum(partial_nan_tr_mat)),
            "train_unmat_any_finite": int(np.sum(any_finite_tr_unmat)),
            "val_nominal": int(va_rows.size),
            "val_materialized": int(va_mat.size),
            "cal_nominal": int(cal_rows.size),
            "cal_materialized": int(cal_mat.size),
            "holdout_nominal": int(hold_rows.size),
            "holdout_materialized": int(ho_mat.size),
        },
        "ordered_origin_hashes": {
            "train_mat_sha256": _sha256_array(origins_all[tr_mat]),
            "val_mat_sha256": _sha256_array(origins_all[va_mat]),
            "cal_mat_sha256": _sha256_array(origins_all[cal_mat]),
            "holdout_mat_sha256": _sha256_array(origins_all[ho_mat]),
        },
        "per_horizon": per_horizon,
        "prior_experiment_impact": {
            "phase19_wave3_hybrid": (
                "UNAFFECTED: phase19/wave3.py filtered to "
                "pre[present[pre]] (materialized rows only)."
            ),
            "phase117_bolus_experiment": (
                "AFFECTED_QUALIFIED: consumed unmaterialized all-NaN base "
                "rows with finite targets alongside bolus features."
            ),
            "phase118_reassessment": (
                "AFFECTED_QUALIFIED: Arm B/C/N consumed unmaterialized all-NaN "
                "base rows with finite targets; Arm C/N received finite bolus "
                "context on rows where all 125 base features were NaN."
            ),
            "frozen_portfolio_phase19": (
                "UNAFFECTED: broad_lgbm, recent_lgbm, parent_lgbm, "
                "contextual_lstm, raw_ensemble, calibrated_ensemble, and "
                "dedicated 30m/60m models are preserved intact."
            ),
        },
    }

    out_p = root / "data_local/reports/phase119_matrix_audit_private.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    aegis_dir = Path(__file__).resolve().parents[2]
    rep = audit_historical_matrix(aegis_dir)
    print("Partitions:", json.dumps(rep["partitions"], indent=2))
    print("Per horizon:", json.dumps(rep["per_horizon"], indent=2))
