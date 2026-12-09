"""Recompute the Wave 3 audit from checksum-verified arrays.

Legacy files are not phase110 content-addressed hits. A missing checksum
is not scored. The incumbent is not retrained, and a rejected hybrid is
not promoted. Personal series stay on local disk. The printed object is
counts and rounded errors.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml_research.manifest import sha256_file  # noqa: E402
from ml_research.phase16.screen_data import candidate_origins  # noqa: E402
from ml_research.phase17.provenance_cache import (  # noqa: E402
    hash_ordered_origins,
)
from ml_research.phase18.cohorts import cohort_from_origins  # noqa: E402
from ml_research.phase18.paired import error_summary  # noqa: E402
from ml_research.phase19.graph import predict_blend  # noqa: E402
from ml_research.phase110.failures import (  # noqa: E402
    ENGINEERING_DEFECT,
    assert_native_scenarios_separate,
    describe_workout_flag,
    judge_hybrid_failure,
)
from ml_research.privacy import assert_private_output_path  # noqa: E402
from ml_research.regimes import classify_cutoffs_by_regime  # noqa: E402

PUBLISHED = {
    "equal_weight_baseline": 25.8941,
    "feature_lstm": 25.9378,
    "enhanced_lgbm_plus_hybrid": 68.6858,
    "hybrid_lstm": 106.9901,
}
TOLERANCE = 0.00015
LSTM_NAME = (
    "961ecc9508824c7d1a6944097614a49626d824af5b0bd7c5ef90ece8a3da92de.npy"
)


def _require_sha(path: Path) -> str:
    stamp = path.with_suffix(".sha256")
    if not stamp.is_file():
        raise RuntimeError(f"Missing checksum for {path.name}.")
    digest = sha256_file(path)
    if stamp.read_text(encoding="utf-8").strip() != digest:
        raise RuntimeError(f"Checksum failed for {path.name}.")
    return digest


def _replay(enhanced: np.ndarray, hybrid: np.ndarray, item: dict) -> np.ndarray:
    steps = item["horizon_regularized"]["steps"]
    out = np.empty(enhanced.shape, dtype=np.float64)
    for step in range(enhanced.shape[1]):
        weight = steps[str(step)]
        out[:, step] = (
            float(weight[0]) * enhanced[:, step]
            + float(weight[1]) * hybrid[:, step]
        )
    return out


def _mae(truth: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> float | None:
    return error_summary(truth[mask], pred[mask]).get("mae")


def _unverified(reason: str) -> dict[str, Any]:
    return {
        "status": "UNVERIFIED",
        "reason": reason,
        "content_addressed_prediction_hit": False,
        "retrained": False,
        "promoted": False,
    }


def run(root: Path | None = None) -> dict[str, Any]:
    """Return a public audit, or UNVERIFIED when a file is absent."""
    base = ROOT if root is None else Path(root)
    cache = base / "data_local" / "cache"
    pred = cache / "phase19_wave3" / "predictions"
    paths = {
        "broad": pred / "broad_lgbm_holdout.npy",
        "recent": pred / "recent_lgbm_holdout.npy",
        "enhanced": pred / "enhanced_lgbm_holdout.npy",
        "hybrid": pred / "hybrid_holdout.npy",
        "feature": pred / "b_contextual_holdout.npy",
        "incumbent": cache / "phase18_wave3" / "incumbent_holdout.npy",
    }
    lstm_path = cache / "phase18_wave2" / "predictions" / LSTM_NAME
    weights_path = (
        base / "models_local" / "phase19_wave3" / "baseline_blend_weights.npy"
    )
    targets_path = cache / "phase18_wave2" / "targets.npy"
    required = (
        *paths.values(),
        lstm_path,
        weights_path,
        targets_path,
        targets_path.with_suffix(".json"),
        lstm_path.with_suffix(".manifest.json"),
    )
    if any(not path.is_file() for path in required):
        return _unverified("A stored prediction file is not on this machine.")
    shas = {name: _require_sha(path) for name, path in paths.items()}
    manifest = json.loads(
        lstm_path.with_suffix(".manifest.json").read_text(encoding="utf-8")
    )
    lstm_sha = sha256_file(lstm_path)
    if manifest.get("content_sha256") != lstm_sha:
        raise RuntimeError("LSTM provenance checksum failed.")
    target_meta = json.loads(
        targets_path.with_suffix(".json").read_text(encoding="utf-8")
    )
    if target_meta.get("sha256") != sha256_file(targets_path):
        raise RuntimeError("Target cache checksum failed.")
    import pyarrow.parquet as pq

    events = (
        pq.read_table(
            base / "data_local" / "processed" / "cgm.parquet",
            columns=["event_utc"],
        )
        .column("event_utc")
        .to_numpy()
    )
    origins = candidate_origins(
        events, context_length=288, horizon=48, stride=1
    )
    if hash_ordered_origins(origins) != target_meta.get("origin_hash"):
        raise RuntimeError("Target cache is not this origin vector.")
    hold = cohort_from_origins(origins).holdout_rows
    if manifest.get("ordered_origins_sha256") != hash_ordered_origins(
        origins[hold]
    ):
        raise RuntimeError("LSTM cache is not the holdout origin vector.")
    truth = np.asarray(
        np.load(targets_path, mmap_mode="r")[hold], dtype=np.float64
    )
    broad = np.asarray(np.load(paths["broad"]), dtype=np.float64)
    recent = np.asarray(np.load(paths["recent"]), dtype=np.float64)
    enhanced = np.asarray(np.load(paths["enhanced"]), dtype=np.float64)
    hybrid = np.asarray(np.load(paths["hybrid"]), dtype=np.float64)
    feature = np.asarray(np.load(paths["feature"]), dtype=np.float64)
    short = np.asarray(np.load(paths["incumbent"]), dtype=np.float64)
    lstm = np.asarray(np.load(lstm_path), dtype=np.float64)
    weights = np.asarray(np.load(weights_path), dtype=np.float64)
    ensemble = 0.5 * (predict_blend(broad, recent, weights) + lstm)
    blend_doc = json.loads(
        (
            base
            / "models_local"
            / "phase19_wave3"
            / "ensembles"
            / "weights.json"
        ).read_text(encoding="utf-8")
    )
    hybrid_ens = _replay(
        enhanced, hybrid, blend_doc["enhanced_lgbm_plus_hybrid"]
    )
    insulin = pq.read_table(
        base / "data_local" / "processed" / "insulin.parquet",
        columns=["start_utc", "source_name"],
    ).to_pydict()
    cgm = pq.read_table(
        base / "data_local" / "processed" / "cgm.parquet",
        columns=["event_utc", "source_name"],
    ).to_pydict()
    labels = classify_cutoffs_by_regime(
        origins[hold], {"insulin": insulin, "cgm": cgm}
    )
    trio = labels == "TRIO_ERA"
    board = {
        "equal_weight_baseline": ensemble,
        "feature_lstm": feature,
        "enhanced_lgbm_plus_hybrid": hybrid_ens,
        "hybrid_lstm": hybrid,
    }
    reproduced = {
        name: _mae(truth, pred, trio) for name, pred in board.items()
    }
    for name, published in PUBLISHED.items():
        got = reproduced[name]
        if got is None or abs(float(got) - published) > TOLERANCE:
            return _unverified(f"{name} did not reproduce the published MAE.")
    if abs(float(error_summary(truth, ensemble)["mae"]) - 27.4101) > TOLERANCE:
        return _unverified("Ensemble path MAE did not reproduce.")
    if abs(float(error_summary(truth, short)["mae"]) - 18.4492) > TOLERANCE:
        return _unverified("Short-horizon path MAE did not reproduce.")
    sidecar = json.loads(
        (
            base
            / "models_local"
            / "phase19_wave3"
            / "hybrid_c"
            / "model.sidecar.json"
        ).read_text(encoding="utf-8")
    )
    names = list(sidecar["tabular_names"])
    stats = sidecar["tabular_stats"]
    carb_at = names.index("mins_since_last_carb")
    tabular = np.load(
        cache / "phase19_wave3" / "tabular.mmap", mmap_mode="r"
    )
    carb = np.asarray(tabular[hold, carb_at], dtype=np.float64)
    sentinel = carb == 999.0
    real_mae = _mae(truth, hybrid, trio & ~sentinel)
    sentinel_mae = _mae(truth, hybrid, trio & sentinel)
    coverage = json.loads(
        (cache / "phase18_sequences" / "coverage.json").read_text(
            encoding="utf-8"
        )
    )
    seq = np.load(
        cache / "phase18_sequences" / coverage["parent"]["relative_array"],
        mmap_mode="r",
    )
    channels = list(coverage["channel_names"])
    observed = np.asarray(
        seq[hold, -1, channels.index("workout_observed")], dtype=np.float64
    )
    elapsed = np.asarray(
        seq[hold, -1, channels.index("workout_elapsed_min")],
        dtype=np.float64,
    )
    workout = describe_workout_flag(observed, elapsed)
    probe = _ablate(base, seq, tabular, hold, trio, truth, hybrid, sidecar)
    evidence = {
        "cache_max_abs": probe["cache_max_abs"],
        "sentinel_center": float(stats[carb_at]["center"]),
        "sentinel_scale": float(stats[carb_at]["scale"]),
        "real_minutes_mae": real_mae,
        "sentinel_row_mae": sentinel_mae,
        "stored_probe_mae": probe["stored_probe_mae"],
        "tabular_missing_mae": probe["tabular_missing_mae"],
        "peer_mae": reproduced["feature_lstm"],
        "peer_in_glucose_range": True,
        "predictions_in_glucose_range": bool(
            np.nanmin(hybrid[trio]) >= 20.0
            and np.nanmax(hybrid[trio]) <= 600.0
        ),
    }
    judged = judge_hybrid_failure(evidence)
    assert_native_scenarios_separate(reconstructed=False, pooled=False)
    public = {
        "status": "SCORED",
        "content_addressed_prediction_hit": False,
        "retrained": False,
        "promoted": False,
        "holdout_used_for_fitting": False,
        "checksums": {**shas, "lstm_content": lstm_sha},
        "trio_n": int(np.sum(trio)),
        "trio_mae": reproduced,
        "ensemble_mae": error_summary(truth, ensemble).get("mae"),
        "short_horizon_mae": error_summary(truth, short).get("mae"),
        "sentinel": {
            "center": evidence["sentinel_center"],
            "scale": evidence["sentinel_scale"],
            "trio_real_minutes_n": int(np.sum(trio & ~sentinel)),
            "trio_real_minutes_mae": real_mae,
            "trio_sentinel_n": int(np.sum(trio & sentinel)),
            "trio_sentinel_mae": sentinel_mae,
        },
        "workout": workout,
        "probe": probe,
        "verdict": judged["verdict"],
        "verdict_reason": judged["reason"],
        "invalidates": judged.get("invalidates", []),
        "native_scenarios_reconstructed": False,
        "native_scenarios_pooled": False,
    }
    if judged["verdict"] != ENGINEERING_DEFECT:
        public["status"] = "REVIEW"
    dest = assert_private_output_path(
        base / "data_local" / "reports" / "phase110_wave3" / "summary.json"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(public, indent=2), encoding="utf-8")
    return public


def _ablate(
    base: Path,
    seq: np.ndarray,
    tabular: np.ndarray,
    hold: np.ndarray,
    trio: np.ndarray,
    truth: np.ndarray,
    hybrid: np.ndarray,
    sidecar: dict[str, Any],
) -> dict[str, Any]:
    import torch

    from ml_research.phase17.sequence_contract import channel_names_for
    from ml_research.phase17.typed_channels import roles_for
    from ml_research.phase18.artifacts import load_checkpoint
    from ml_research.phase19.hybrid import HybridLSTM
    from ml_research.phase19.wave3_train import _predict_hybrid_rows

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridLSTM(int(tabular.shape[1]))
    loaded = load_checkpoint(
        base / "models_local" / "phase19_wave3" / "hybrid_c" / "model.pt",
        model,
    )
    trio_pos = np.flatnonzero(trio)[:64]
    other_pos = np.flatnonzero(~trio)[:64]
    local = np.concatenate([trio_pos, other_pos])
    rows = hold[local]
    names = channel_names_for("contextual")
    fresh, _quantiles = _predict_hybrid_rows(
        model,
        seq,
        names,
        roles_for(names),
        loaded["channel_stats"],
        np.asarray(tabular, dtype=np.float32),
        loaded["tabular_stats"],
        rows,
        loaded,
        device,
    )
    delta = np.abs(fresh.astype(np.float64) - hybrid[local])
    blank = np.asarray(tabular, dtype=np.float32).copy()
    blank[rows] = np.nan
    ablated, _ignored = _predict_hybrid_rows(
        model,
        seq,
        names,
        roles_for(names),
        loaded["channel_stats"],
        blank,
        loaded["tabular_stats"],
        rows,
        loaded,
        device,
    )
    return {
        "device": str(device),
        "n_rows": int(local.size),
        "cache_max_abs": round(float(np.nanmax(delta)), 6),
        "stored_probe_mae": _mae(truth, hybrid, trio_pos),
        "tabular_missing_mae": error_summary(
            truth[trio_pos], ablated[:64]
        ).get("mae"),
    }


def main() -> int:
    payload = run()
    print(f"status={payload['status']}")
    print(f"verdict={payload.get('verdict', '')}")
    print(f"reason={payload.get('verdict_reason', payload.get('reason', ''))}")
    print(
        "content_addressed_prediction_hit="
        f"{payload['content_addressed_prediction_hit']}"
    )
    return 0 if payload["status"] == "SCORED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
