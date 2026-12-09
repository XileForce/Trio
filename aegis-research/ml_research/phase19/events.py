"""Deterministic low-glucose episode matching.

A forecast issued after onset is recognition, not advance prediction.
Each episode takes at most one prediction, and each prediction is
spent on at most one episode. Thresholds are arguments. This module
does not search them.
"""

from __future__ import annotations

from typing import Any

import numpy as np

STEP_SECONDS = 300
LEAD_SECONDS = 60 * 60


def assert_partition_isolated(
    fit_rows: np.ndarray, holdout_rows: np.ndarray, label: str
) -> None:
    """Refuse a fit whose indexes meet the historical holdout."""
    left = np.asarray(fit_rows, dtype=np.int64)
    right = np.asarray(holdout_rows, dtype=np.int64)
    if left.size == 0:
        raise ValueError(f"{label} fit rows are empty.")
    shared = np.intersect1d(left, right)
    if shared.size:
        raise ValueError(
            f"{label} overlaps the historical holdout ({shared.size} rows)."
        )


def match_onsets(
    origins: np.ndarray,
    positive: np.ndarray,
    episodes: list[dict[str, Any]],
    *,
    lead_seconds: int = LEAD_SECONDS,
    step_seconds: int = STEP_SECONDS,
) -> dict[str, Any]:
    """1-to-1 match of positive origins to episodes.

    Categories, in priority order when several predictions could claim
    the same episode:

    * ``pre_onset``: cutoff is strictly before onset and onset falls
      inside the lead window.
    * ``at_onset``: onset falls in the first forecast step after cutoff.
    * ``during``: cutoff is after onset and at or before the episode end.

    ``during`` and ``at_onset`` are not advance predictions. Unmatched
    episodes are missed. Unmatched positive origins are false alarms.
    """
    origin = np.asarray(origins, dtype=np.int64)
    flag = np.asarray(positive, dtype=bool)
    if origin.shape[0] != flag.shape[0]:
        raise ValueError("Positive mask does not match the origins.")
    hits = np.flatnonzero(flag)
    used: set[int] = set()
    pre = 0
    at = 0
    during = 0
    missed = 0
    leads: list[float] = []
    for episode in sorted(episodes, key=lambda item: int(item["start_utc"])):
        start = int(episode["start_utc"])
        end = int(episode["end_utc"])
        chosen = _claim(
            origin, hits, used, start, end, lead_seconds, step_seconds
        )
        if chosen is None:
            missed += 1
            continue
        kind, lead = chosen
        if kind == "pre_onset":
            pre += 1
            leads.append(lead)
        elif kind == "at_onset":
            at += 1
        else:
            during += 1
    false_alarms = int(hits.size - len(used))
    n_episodes = len(episodes)
    return {
        "n_episodes": n_episodes,
        "n_positive_origins": int(hits.size),
        "pre_onset": pre,
        "at_onset": at,
        "during_episode": during,
        "missed": missed,
        "false_alarms": false_alarms,
        "advance_matches": pre,
        "recognition_matches": pre + at + during,
        "double_count": 0,
        "lead_minutes_median": (
            None if not leads else round(float(np.median(leads)), 4)
        ),
        "thresholds_tuned": False,
        "post_onset_counted_as_advance": False,
    }


def _claim(
    origin: np.ndarray,
    hits: np.ndarray,
    used: set[int],
    start: int,
    end: int,
    lead_seconds: int,
    step_seconds: int,
) -> tuple[str, float] | None:
    best_key: tuple[int, int, int] | None = None
    best_kind = ""
    best_lead = 0.0
    best_index = -1
    for index in hits:
        if int(index) in used:
            continue
        when = int(origin[int(index)])
        kind = _category(when, start, end, lead_seconds, step_seconds)
        if kind is None:
            continue
        rank = {"pre_onset": 0, "at_onset": 1, "during": 2}[kind]
        lead = max(0.0, (start - when) / 60.0)
        # Closest warning wins inside a category. Pre-onset outranks
        # recognition of an episode that has already started.
        key = (rank, abs(start - when), int(index))
        if best_key is None or key < best_key:
            best_key = key
            best_kind = kind
            best_lead = lead
            best_index = int(index)
    if best_key is None:
        return None
    if best_index in used:
        raise RuntimeError("Episode matching reused a prediction.")
    used.add(best_index)
    return best_kind, best_lead


def _category(
    when: int,
    start: int,
    end: int,
    lead_seconds: int,
    step_seconds: int,
) -> str | None:
    if when < start and (start - when) <= lead_seconds:
        if (start - when) >= step_seconds:
            return "pre_onset"
        return "at_onset"
    if 0 <= (start - when) < step_seconds:
        return "at_onset"
    if start < when <= end:
        return "during"
    return None
