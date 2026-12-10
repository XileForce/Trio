"""Phase 1.19 Wave 5: Read-only reliability & 19-channel availability audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.phase17.sequence_contract import channel_names_for
from ml_research.phase18.wave2 import prepare as prepare_phase18


def audit_reliability_channels(aegis_root: Path) -> dict[str, Any]:
    """Verify Method C provenance and clarify 19-channel availability."""
    root = Path(aegis_root).resolve()
    c_dir = root / "data_local/models/reliability_method_c_v2"
    c_man = json.loads((c_dir / "manifest.json").read_text(encoding="utf-8"))
    rel_rep = json.loads(
        (
            root
            / "data_local/reports/phase117_reliability_corrected_private.json"
        ).read_text(encoding="utf-8")
    )

    ch_names = list(channel_names_for("contextual"))
    prep = prepare_phase18(root)
    ctx_all = np.asarray(prep.contextual, dtype=np.float32)
    fit_rows = prep.cohort.train_rows[:43238]
    ctx_fit = ctx_all[fit_rows]

    feat_560 = np.load(
        root / "data_local/phase114_real_eval/artifacts/features_sequences.npz"
    )
    w_560 = np.asarray(feat_560["windows"], dtype=np.float32)

    # Classify each of the 19 channels
    mask_channels = {
        i: n
        for i, n in enumerate(ch_names)
        if n.endswith("_observed")
        or n.endswith("_available")
        or n.endswith("_flag")
    }
    value_channels = {
        i: n for i, n in enumerate(ch_names) if i not in mask_channels
    }

    per_channel: list[dict[str, Any]] = []
    for i, name in enumerate(ch_names):
        fit_fin = float(np.mean(np.isfinite(ctx_fit[:, :, i])))
        w560_fin = float(np.mean(np.isfinite(w_560[:, :, i])))
        kind = "mask_or_flag" if i in mask_channels else "value_or_clock"
        entry: dict[str, Any] = {
            "index": i,
            "name": name,
            "kind": kind,
            "fit_finite_frac": round(fit_fin, 4),
            "recent_560_finite_frac": round(w560_fin, 4),
        }
        if i in mask_channels:
            entry["fit_positive_frac"] = round(
                float(np.mean(np.nan_to_num(ctx_fit[:, :, i], nan=0.0) > 0.0)),
                4,
            )
            entry["recent_560_positive_frac"] = round(
                float(np.mean(np.nan_to_num(w_560[:, :, i], nan=0.0) > 0.0)),
                4,
            )
        per_channel.append(entry)

    val_idx = sorted(value_channels.keys())
    obs_idx = [i for i, n in enumerate(ch_names) if n.endswith("_observed")]

    summary = {
        "method_c_v2_manifest": {
            "artifact_dir": str(c_dir),
            "version": c_man.get("version"),
            "candidate": rel_rep.get("candidate"),
            "disposition": rel_rep.get("disposition"),
            "cross_process_max_diff": rel_rep.get(
                "cross_process_restoration_max_diff"
            ),
        },
        "method_c_recent_560_matched": rel_rep["matched_point_comparison"][
            "evaluations"
        ]["recent_trio_560"]["methods"]["C_disagreement_conformal"][
            "calibration"
        ],
        "method_a_recent_560_ref": rel_rep["matched_point_comparison"][
            "evaluations"
        ]["recent_trio_560"]["methods"]["A_frozen_intervals"]["calibration"],
        "channel_count": len(ch_names),
        "all_19_finite_frac": {
            "fit": round(float(np.mean(np.isfinite(ctx_fit))), 4),
            "recent_560": round(float(np.mean(np.isfinite(w_560))), 4),
        },
        "value_channels_only_finite_frac": {
            "fit": round(
                float(np.mean(np.isfinite(ctx_fit[:, :, val_idx]))), 4
            ),
            "recent_560": round(
                float(np.mean(np.isfinite(w_560[:, :, val_idx]))), 4
            ),
        },
        "explicit_observed_mask_positive_frac": {
            "fit": round(
                float(
                    np.mean(
                        np.nan_to_num(ctx_fit[:, :, obs_idx], nan=0.0) > 0.0
                    )
                ),
                4,
            )
            if obs_idx
            else None,
            "recent_560": round(
                float(
                    np.mean(np.nan_to_num(w_560[:, :, obs_idx], nan=0.0) > 0.0)
                ),
                4,
            )
            if obs_idx
            else None,
        },
        "per_channel": per_channel,
    }
    out_p = root / "data_local/reports/phase119_reliability_audit_private.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    aegis_dir = Path(__file__).resolve().parents[2]
    rep = audit_reliability_channels(aegis_dir)
    print("all_19_finite_frac:", rep["all_19_finite_frac"])
    print(
        "value_channels_only_finite_frac:",
        rep["value_channels_only_finite_frac"],
    )
    print(
        "explicit_observed_mask_positive_frac:",
        rep["explicit_observed_mask_positive_frac"],
    )
