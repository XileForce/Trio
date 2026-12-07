"""Tests for strict episode matching, gap/abstention handling, and hypo."""

from __future__ import annotations

import numpy as np

from ml_research.hypo_research import (
    cluster_clinical_episodes,
    evaluate_hypo_research,
    regression_to_hypo_prob,
)


def test_episode_clustering_separates_gaps_and_recurrent() -> None:
    """Episodes crossing >30m gaps are flagged; recurrent within 30m."""
    times = np.array([0, 300, 600, 2700, 3000, 10000, 10300], dtype=np.int64)
    is_low = np.array([1, 1, 1, 1, 1, 1, 1], dtype=int)
    bg = np.array([65.0, 62.0, 66.0, 64.0, 68.0, 60.0, 63.0])

    # Merging at 1800s joins steps 0..4 (diff 2700-600=2100>1800 -> separate!)
    eps = cluster_clinical_episodes(
        times, is_low, bg, merge_gap_sec=1800, min_prior_euglycemia_sec=2400
    )
    assert len(eps) == 3
    assert eps[0]["is_recurrent"] is False
    assert eps[1]["is_recurrent"] is True  # 2700 - 600 = 2100 < 2400
    assert eps[2]["is_recurrent"] is False


def test_hypo_matching_one_alarm_multiple_eps_and_fp_counting() -> None:
    """One long alarm spanning 2 episodes counts 1 FP=0; outside horizon FP."""
    cutoffs = np.arange(0, 120 * 300, 300, dtype=np.int64)
    bg = np.full(len(cutoffs), 110.0)
    # Two episodes: step 40..42 and step 50..52 (separated by 40m > 30m)
    bg[40:43] = 65.0
    bg[50:53] = 64.0

    y_look = np.zeros(len(cutoffs))
    y_look[28:53] = 1.0

    probs = np.full(len(cutoffs), 0.05)
    # Valid pre-onset alarm at step 35..39 (within 60m of step 40 & 50)
    probs[35:40] = 0.80
    # False positive alarm way out at step 90 (outside any horizon)
    probs[90:92] = 0.80
    abstained = np.zeros(len(cutoffs), dtype=bool)
    # Abstain one pre-onset row and one during-episode row
    abstained[34] = True
    abstained[41] = True

    res = evaluate_hypo_research(
        cutoffs, bg, y_look, probs, abstained, horizon_min=60, threshold=0.50
    )
    assert res["n_episodes"] == 2
    assert res["tp_episodes"] == 1
    assert res["event_sensitivity"] == 0.5
    assert res["fp_events_per_day"] > 0.0
    assert res["abstention_pre_pct"] > 0.0
    assert res["abstention_during_pct"] > 0.0


def test_rare_event_insufficient_data_and_regression_prob() -> None:
    """<5 episodes -> INSUFFICIENT_DATA; regression_to_hypo_prob bounded."""
    cutoffs = np.arange(0, 60 * 300, 300, dtype=np.int64)
    bg = np.full(len(cutoffs), 115.0)
    bg[30:32] = 66.0
    y_look = np.zeros(len(cutoffs))
    y_look[20:32] = 1.0
    probs = regression_to_hypo_prob(
        np.full(len(cutoffs), 110.0),
        np.full(len(cutoffs), 80.0),
        np.full(len(cutoffs), 140.0),
    )
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    res = evaluate_hypo_research(
        cutoffs,
        bg,
        y_look,
        probs,
        np.zeros(len(cutoffs), dtype=bool),
        horizon_min=60,
    )
    assert res["status"] == "INSUFFICIENT_DATA_RARE_EVENTS"
    assert res["n_episodes"] == 1


def test_canonical_vs_available_separation_and_censoring() -> None:
    """Canonical BG drives onset & censoring; 1 alarm cannot match 2 eps."""
    cutoffs = np.arange(0, 120 * 300, 300, dtype=np.int64)
    canon_bg = np.full(len(cutoffs), 115.0)
    avail_bg = np.full(len(cutoffs), 115.0)
    # Episode 1 at idx=40 (valid); Episode 2 at idx=50 (recurrent after 35m eug)
    canon_bg[40:42] = 62.0
    canon_bg[50:52] = 64.0
    # Left-censored episode at idx=2 (< 60m from start) must be excluded
    canon_bg[2:4] = 65.0

    y_look = np.zeros(len(cutoffs))
    y_look[28:40] = 1.0
    y_look[42:50] = 1.0
    # Continuous alarm from idx=35..49 (1 merged alarm episode)
    probs = np.full(len(cutoffs), 0.05)
    probs[35:49] = 0.85

    res = evaluate_hypo_research(
        cutoffs,
        avail_bg,
        y_look,
        probs,
        np.zeros(len(cutoffs), dtype=bool),
        horizon_min=60,
        threshold=0.5,
        canonical_bg=canon_bg,
        min_episodes_for_inference=2,
    )
    assert res["n_episodes"] == 2  # idx=2 left-censored excluded
    assert res["n_recurrent"] == 1
    assert res["tp_episodes"] == 1  # 1 alarm cannot claim 2 outcome episodes
    assert res["event_sensitivity"] == 0.5
