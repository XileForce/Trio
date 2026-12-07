"""Regression tests for Phase 1.1 diagnostic fixes and features."""

from __future__ import annotations

import numpy as np

from ml_research.calibration import AbstentionGate
from ml_research.config import Phase1Config
from ml_research.evaluation import (
    context_stratified_breakdown,
    evaluate_pre_onset_hypo_episodes,
    paired_skill_bootstrap,
)
from ml_research.models import SimpleLogisticBaseline


def test_abstention_gate_ignores_constant_sentinel_and_catches_roc_ood() -> (
    None
):
    """Constant 9999 sentinel must not trigger OOD; |roc|>10 must trigger."""
    cfg = Phase1Config()
    names = [
        "bg_now",
        "cgm_age_sec",
        "bg_delta_15m",
        "bg_roc_15m",
        "bg_std_3h",
        "iob_u",
        "mins_since_last_workout_end",
        "steps_3h",
    ]
    x_tr = np.tile(
        np.array([120.0, 0.0, 2.0, 0.1, 15.0, 1.0, 9999.0, 0.0]), (40, 1)
    )
    # Add realistic jitter to core cols
    rng = np.random.default_rng(42)
    x_tr[:, :6] += rng.normal(0.0, 1.0, size=(40, 6))

    gate = AbstentionGate(cfg, requires_insulin=False).fit_ood_reference(
        x_tr, names
    )
    x_te = np.array(
        [
            [
                125.0,
                0.0,
                3.0,
                0.2,
                16.0,
                1.1,
                120.0,
                4500.0,
            ],  # OK despite shift
            [125.0, 0.0, 3.0, 11.0, 16.0, 1.1, 9999.0, 0.0],  # |roc| > 10 OOD
        ]
    )
    ab, reasons = gate.evaluate(x_te, names)
    assert ab[0] is np.False_ and reasons[0] == "OK"
    assert ab[1] is np.True_ and reasons[1] == "ABSTAIN_OOD_INPUT"


def test_circular_block_bootstrap_covers_point_skill() -> None:
    """CBB 95% CI must contain sample point skill even on edge-heavy series."""
    n = 174
    y = np.zeros(n)
    pred_b = np.ones(n) * 10.0
    pred_m = np.ones(n) * 5.0
    # Put edge errors in first/last 15 rows where non-circular MBB underweights
    pred_m[:15] = 0.0
    pred_m[-15:] = 0.0
    common = np.ones(n, dtype=bool)
    res = paired_skill_bootstrap(y, pred_m, pred_b, common, block_size=72)
    assert res["ci95_lo_pct"] <= res["skill_pct"] <= res["ci95_hi_pct"]


def test_pre_onset_hypo_excludes_already_low_and_measures_lead() -> None:
    """Pre-onset evaluator must exclude bg_now<70 and measure >0 lead time."""
    cutoffs = np.arange(0, 60 * 300, 300, dtype=np.int64)
    bg_now = np.full(len(cutoffs), 100.0)
    # Episode onset at step 30..33 (<70 mg/dL)
    bg_now[30:34] = 65.0
    y_look = np.zeros(len(cutoffs))
    y_look[18:34] = 1.0  # 60m lookahead positive
    probs = np.full(len(cutoffs), 0.05)
    # Alarm fires 25 min before step 30 (at step 25)
    probs[25:34] = 0.80

    res = evaluate_pre_onset_hypo_episodes(
        cutoffs, bg_now, y_look, probs, horizon_min=60, threshold=0.50
    )
    assert res["n_episodes"] == 1
    assert res["event_sensitivity"] == 1.0
    assert res["pre_onset_15m_sens"] == 1.0
    assert res["median_lead_time_min"] == 25.0


def test_simple_logistic_baseline_uses_only_bg_and_slope() -> None:
    """SimpleLogisticBaseline must ignore non-BG/slope columns."""
    rng = np.random.default_rng(7)
    n = 120
    bg = rng.normal(120.0, 25.0, size=n)
    roc = rng.normal(0.0, 1.5, size=n)
    noise = rng.normal(0.0, 100.0, size=n)
    x = np.column_stack([bg, roc, noise])
    y = ((bg + 20.0 * roc) > 160.0).astype(float)

    clf = SimpleLogisticBaseline(bg_idx=0, roc15_idx=1)
    clf.fit(x[:80], y[:80]).calibrate(x[80:100], y[80:100])
    p1 = clf.predict_proba(x[100:])
    x_pert = x[100:].copy()
    x_pert[:, 2] = 99999.0
    p2 = clf.predict_proba(x_pert)
    assert np.allclose(p1, p2)


def test_online_active_exertion_stratum_populated() -> None:
    """context_stratified_breakdown must populate active_exertion causally."""
    names = [
        "workout_active_flag",
        "exercise_mins_30m",
        "active_kcal_30m",
        "hr_mean_30m",
        "mins_since_last_workout_end",
        "is_overnight_00_06",
        "bg_roc_15m",
        "carbs_g_3h",
        "manual_alcohol_6h",
        "is_post_gap_warmup",
    ]
    n = 120
    x = np.zeros((n, len(names)))
    x[:, 4] = 9999.0
    x[:60, 1] = 15.0  # 15 min AppleExerciseTime -> active_exertion
    y_true = np.full(n, 110.0)
    y_pred = np.full(n, 112.0)
    y_base = np.full(n, 120.0)
    ab = np.zeros(n, dtype=bool)

    strata = context_stratified_breakdown(x, names, y_true, y_pred, y_base, ab)
    assert strata["active_exertion"]["status"] == "OK"
    assert strata["active_exertion"]["n"] == 60
    assert strata["active_exertion"]["skill_pct"] == 80.0
