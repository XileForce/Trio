"""Focused hybrid repair experiment (Wave 3, Section 13).

Fixes the collapsed-sentinel and unscaled missingness defects in the HybridLSTM
tabular branch using ``RobustNormalizationContract``
(``phase111_robust_norm_v1``) while holding architecture, seed, optimizer,
and budget fixed. Does not promote or modify ``phase19_baseline_epoch``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from ml_research.phase16.sequence_challengers import set_torch_seed
from ml_research.phase17.neural_trainer import (
    TrainConfig,
    amp_status,
    release_gpu,
)
from ml_research.phase17.sequence_contract import channel_names_for
from ml_research.phase17.typed_channels import roles_for
from ml_research.phase18.artifacts import load_checkpoint, save_checkpoint
from ml_research.phase18.plan import epoch_budget
from ml_research.phase18.train_loop import channel_stats_chunked, pack_rows
from ml_research.phase19.hybrid import HybridLSTM
from ml_research.phase19.wave3_train import (
    ADAPT_EPOCHS,
    ADAPT_LR_SCALE,
    ADAPT_PATIENCE,
    _run_loop,
    _target_scale,
)
from ml_research.phase111.robust_inputs import (
    ROBUST_NORM_VERSION,
    RobustNormalizationContract,
)
from ml_research.privacy import assert_private_output_path

REPAIRED_HYBRID_VERSION = "phase111_hybrid_repair_v1"


@dataclass(frozen=True)
class HybridRepairSpec:
    experiment_id: str = REPAIRED_HYBRID_VERSION
    norm_version: str = ROBUST_NORM_VERSION
    clip_z: float = 8.0
    seed: int = 42
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    promoted: bool = False


def evaluate_predictions(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, Any]:
    """Compute MAE, RMSE, bias, p95, p99, and numerical validity."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    valid = np.isfinite(yt) & np.isfinite(yp)
    nonfinite_preds = int(np.sum(~np.isfinite(yp)))
    if not np.any(valid):
        return {
            "n_cells": 0,
            "mae": None,
            "rmse": None,
            "bias": None,
            "p95_abs": None,
            "p99_abs": None,
            "nonfinite_preds": nonfinite_preds,
        }
    err = yp[valid] - yt[valid]
    abs_err = np.abs(err)
    return {
        "n_cells": int(np.sum(valid)),
        "mae": round(float(np.mean(abs_err)), 4),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 4),
        "bias": round(float(np.mean(err)), 4),
        "p95_abs": round(float(np.percentile(abs_err, 95)), 4),
        "p99_abs": round(float(np.percentile(abs_err, 99)), 4),
        "nonfinite_preds": nonfinite_preds,
    }


def run_focused_hybrid_repair(
    dest_dir: Path,
    *,
    windows: np.ndarray,
    tabular: np.ndarray,
    tabular_names: Sequence[str],
    targets: np.ndarray,
    pretrain_fit: np.ndarray,
    pretrain_val: np.ndarray,
    adapt_fit: np.ndarray,
    adapt_val: np.ndarray,
    eval_rows: np.ndarray,
    device: torch.device | None = None,
    max_epochs_override: int | None = None,
    spec: HybridRepairSpec = HybridRepairSpec(),
) -> dict[str, Any]:
    """Train and evaluate the single pre-registered repaired HybridLSTM."""
    t0 = time.perf_counter()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dest = assert_private_output_path(Path(dest_dir))
    dest.mkdir(parents=True, exist_ok=True)

    names = channel_names_for("contextual")
    roles = roles_for(names)
    context_len = int(windows.shape[1])
    seq_stats = channel_stats_chunked(
        windows, pretrain_fit, roles, context_len
    )
    tab_contract = RobustNormalizationContract.fit(
        tabular[pretrain_fit], tabular_names, clip_z=spec.clip_z
    )
    center, scale = _target_scale(targets, pretrain_fit)

    def _batch_fn(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        seq_b = pack_rows(windows, rows, names, roles, seq_stats, context_len)
        tab_b, _ = tab_contract.transform(tabular[rows])
        return seq_b, tab_b

    set_torch_seed(spec.seed)
    model = HybridLSTM(int(tabular.shape[1]))
    budget = epoch_budget(int(pretrain_fit.size), {})
    max_epochs = (
        int(max_epochs_override)
        if max_epochs_override is not None
        else int(budget[0])
    )
    patience = min(int(budget[1]), max_epochs)
    pre_cfg = TrainConfig(
        seed=spec.seed,
        max_epochs=max_epochs,
        patience=patience,
        batch_size=256,
        learning_rate=spec.learning_rate,
        weight_decay=spec.weight_decay,
        loss="pinball",
    )
    model, pre_info = _run_loop(
        model,
        device,
        pre_cfg,
        pretrain_fit,
        pretrain_val,
        targets,
        center,
        scale,
        "repaired hybrid pretrain",
        _batch_fn,
        lambda xb, tb: model(xb, tb),
    )

    skip_adapt = int(adapt_fit.size) < 80 or int(adapt_val.size) < 16
    if not skip_adapt:
        adapt_epochs = (
            min(ADAPT_EPOCHS, max_epochs_override)
            if max_epochs_override is not None
            else ADAPT_EPOCHS
        )
        adapt_cfg = TrainConfig(
            seed=spec.seed,
            max_epochs=adapt_epochs,
            patience=min(ADAPT_PATIENCE, adapt_epochs),
            batch_size=256,
            learning_rate=spec.learning_rate * ADAPT_LR_SCALE,
            weight_decay=spec.weight_decay,
            loss="pinball",
        )
        model, adapt_info = _run_loop(
            model,
            device,
            adapt_cfg,
            adapt_fit,
            adapt_val,
            targets,
            center,
            scale,
            "repaired hybrid adapt",
            _batch_fn,
            lambda xb, tb: model(xb, tb),
        )
    else:
        adapt_info = {"adaptation": "skipped", "epochs_ran": 0}

    sidecar = {
        "experiment_id": spec.experiment_id,
        "norm_version": spec.norm_version,
        "norm_contract": tab_contract.to_dict(),
        "channel_stats": seq_stats,
        "target_center": center,
        "target_scale": scale,
        "tabular_names": [str(n) for n in tabular_names],
        "pretrain": pre_info,
        "adapt": adapt_info,
        "amp": amp_status(device)["mode"],
    }
    ckpt = dest / "repaired_hybrid.pt"
    save_checkpoint(ckpt, model, sidecar)

    reloaded = HybridLSTM(int(tabular.shape[1]))
    load_checkpoint(ckpt, reloaded)
    reloaded = reloaded.to(device)
    reloaded.eval()

    eval_rows = np.asarray(eval_rows, dtype=np.int64)
    preds = np.full(
        (eval_rows.size, int(targets.shape[1])), np.nan, dtype=np.float32
    )
    _, eval_diag = tab_contract.transform(tabular[eval_rows])
    infer_t0 = time.perf_counter()
    try:
        with torch.no_grad():
            for start in range(0, eval_rows.size, 256):
                batch_ids = eval_rows[start : start + 256]
                seq_b, tab_b = _batch_fn(batch_ids)
                xb = torch.from_numpy(seq_b).to(device)
                tb = torch.from_numpy(tab_b).to(device)
                raw = reloaded(xb, tb).detach().cpu().numpy()
                preds[start : start + batch_ids.size] = (
                    raw[:, :, 1].astype(np.float64) * scale + center
                ).astype(np.float32)
    finally:
        reloaded.to("cpu")
        release_gpu()
    infer_s = time.perf_counter() - infer_t0

    metrics = evaluate_predictions(targets[eval_rows], preds)
    total_s = time.perf_counter() - t0
    summary = {
        "experiment_id": spec.experiment_id,
        "promoted": False,
        "skip_adapt": skip_adapt,
        "norm_contract_sha256": tab_contract.contract_sha256(),
        "ineligible_features": [
            s.name for s in tab_contract.specs if not s.eligible
        ],
        "constant_features": [
            s.name for s in tab_contract.specs if s.is_constant
        ],
        "eval_diagnostics": eval_diag,
        "metrics": metrics,
        "runtime_sec": round(total_s, 4),
        "infer_sec": round(infer_s, 4),
        "n_eval_rows": int(eval_rows.size),
    }
    (dest / "repair_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
