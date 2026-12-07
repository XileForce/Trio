"""Rolling-origin purged validation, block sensitivity, and Holm correction."""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.evaluation import ChronologicalSplits, paired_skill_bootstrap


def make_rolling_origin_folds(
    cutoffs_utc: np.ndarray,
    n_folds: int = 4,
    max_lookback_hours: float = 24.0,
    max_horizon_hours: float = 4.0,
    min_purge_buffer_hours: float = 2.0,
) -> list[ChronologicalSplits]:
    """Build expanding-window rolling-origin folds with derived purge gaps."""
    purge_h = max_lookback_hours + max_horizon_hours + min_purge_buffer_hours
    purge_sec = int(purge_h * 3600)
    t0 = int(cutoffs_utc[0])
    t_end = int(cutoffs_utc[-1])
    total_span = t_end - t0
    if total_span <= 3 * purge_sec:
        raise ValueError("Span too short for rolling-origin folds with purges")

    # Reserve last 20% as DEV_HOLDOUT_PREVIOUSLY_INSPECTED; roll on first 80%
    dev_end = t0 + int(0.80 * total_span)
    step = (dev_end - t0 - 2 * purge_sec) // max(1, n_folds + 1)
    if step <= 0:
        raise ValueError("Insufficient span for requested rolling folds")

    folds: list[ChronologicalSplits] = []
    for k in range(n_folds):
        tr_end = t0 + (k + 2) * step
        cal_st = tr_end + purge_sec
        cal_en = cal_st + max(step // 2, 24 * 3600)
        ho_st = cal_en + purge_sec
        ho_en = ho_st + step
        if ho_st >= dev_end:
            break
        tr_mask = cutoffs_utc <= tr_end
        ca_mask = (cutoffs_utc >= cal_st) & (cutoffs_utc <= cal_en)
        ho_mask = (cutoffs_utc >= ho_st) & (cutoffs_utc <= min(ho_en, dev_end))
        if (
            int(np.sum(tr_mask)) >= 50
            and int(np.sum(ca_mask)) >= 20
            and int(np.sum(ho_mask)) >= 20
        ):
            folds.append(
                ChronologicalSplits(
                    train_mask=tr_mask,
                    cal_mask=ca_mask,
                    holdout_mask=ho_mask,
                    purge_gap_hours=purge_h,
                )
            )
    return folds


def block_length_sensitivity(
    y_true: np.ndarray,
    pred_model: np.ndarray,
    pred_base: np.ndarray,
    common_mask: np.ndarray,
    block_sizes: tuple[int, ...] = (36, 72, 144),
) -> dict[int, dict[str, Any]]:
    """Evaluate CBB 95% CI sensitivity across block lengths (3h, 6h, 12h)."""
    return {
        b: paired_skill_bootstrap(
            y_true, pred_model, pred_base, common_mask, block_size=b
        )
        for b in block_sizes
    }


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = round(running_max, 6)
    return adj
