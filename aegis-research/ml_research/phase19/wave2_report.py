"""Public Phase 1.9F–1.9I report. Scores are development-slice only."""

from __future__ import annotations

from typing import Any

from ml_research.phase19.report import assert_public_text


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if value != value:
            return ""
        return f"{value:.4f}"
    return str(value)


def _stable(value: Any) -> str:
    if value in (1, 1.0, True):
        return "yes"
    if value in (0, 0.0, False):
        return "no"
    return ""


def render_wave2_report(summary: dict[str, Any]) -> str:
    """Leaderboard and method notes. Personal paths and baselines stay out."""
    lines = [
        "# Phase 1.9F–1.9I feature registry and development screening",
        "",
        "Observational offline research. Treatment settings, live alerts,",
        "and live forecasts stay unchanged. The historical holdout was",
        "materialized for a later wave and was not used to fit baselines,",
        "weights, or the feature decision.",
        "",
        "## Screening partition",
        "",
        "Fit rows are the phase 1.8 full-history stride-6 train rows after",
        "the inner purge. Blend and parent weights use that inner",
        "validation only. Every selection metric uses the chronological",
        "calibration slice. Incremental skill is the retrained contextual",
        "LightGBM path MAE minus the candidate path MAE on that slice.",
        "The restored two-parent blend is a reference row, not the",
        "denominator of incremental skill. A family is retained only when",
        "skill is positive, the Benjamini-Hochberg adjusted p-value is at",
        "most 0.10, the sign is stable on at least three of four",
        "chronological folds, missingness is at most 0.95, and the family",
        "is not redundant with the baseline. Family F is rejected when it",
        "does not beat the simpler rate, z-score, and range-position",
        "columns. The combined set is fit after that decision and is not",
        "part of the family-wise test.",
        "",
        "Personal time-of-day, heart-rate, and activity baselines are fit",
        "on the train rows only. Their coefficients are not in this report.",
        "Missing meals, manual records, and sleep stay missing. They are",
        "not filled with zero. Native insulin-on-board and",
        "carbs-on-board series are not reconstructed.",
        "",
        "## Causal sleep",
        "",
        "Sleep rows in the export have a category and an empty numeric",
        "value. The sequence channel now counts overlap minutes of",
        "completed Asleep intervals that were already available. Awake and",
        "InBed stay out. An interval that has not ended is not used.",
        "Uncovered bins stay missing.",
        "",
        "| Quantity | Finite fraction on the calibration slice |",
        "| --- | ---: |",
    ]
    sleep = summary.get("sleep") or {}
    lines.append(
        "| Origin-bin asleep minutes | "
        f"{_cell(sleep.get('origin_bin_finite_fraction'))} |"
    )
    lines.append(
        "| Asleep minutes over 24 hours | "
        f"{_cell(sleep.get('mins_24h_finite_fraction'))} |"
    )
    lines.append(
        "| Stored numeric sleep value | "
        f"{_cell(sleep.get('numeric_value_finite_fraction'))} |"
    )
    lines.extend(
        [
            "",
            "The 24-hour total is the coverage of the category fix.",
            "A 5-minute origin bin is finite only when a completed",
            "Asleep interval overlaps that bin and was already",
            "available, so that fraction stays small.",
        ]
    )
    lines.extend(
        [
            "",
            "## Feature-family leaderboard",
            "",
            "Tail error is the 90th percentile of row-wise mean absolute",
            "error on the calibration slice. Runtime is wall-clock seconds",
            "to fit and score that control. Redundancy is the largest",
            "absolute correlation between an added column and the",
            "contextual baseline.",
            "",
            "| Control | Added | Dev MAE | Skill | Tail p90 | "
            "Runtime s | Missing | Redundancy | Stable | Decision |",
            "| --- | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | --- | --- |",
        ]
    )
    for row in summary.get("controls") or []:
        lines.append(
            "| {name} | {n_added} | {dev_mae} | {skill} | {p90} | "
            "{runtime_sec} | {missingness} | {redundancy} | {stable} | "
            "{decision} |".format(
                name=row.get("name", ""),
                n_added=_cell(row.get("n_added")),
                dev_mae=_cell(row.get("dev_mae")),
                skill=_cell(row.get("skill")),
                p90=_cell(row.get("p90")),
                runtime_sec=_cell(row.get("runtime_sec")),
                missingness=_cell(row.get("missingness")),
                redundancy=_cell(row.get("redundancy")),
                stable=_stable(row.get("stable")),
                decision=row.get("decision", ""),
            )
        )
    retained = summary.get("retained_families") or []
    rejected = [
        row.get("name", "").replace("baseline_plus_", "")
        for row in summary.get("controls") or []
        if row.get("decision") == "reject"
    ]
    inconclusive = [
        row.get("name", "").replace("baseline_plus_", "")
        for row in summary.get("controls") or []
        if row.get("decision") == "inconclusive"
    ]
    lines.extend(
        [
            "",
            "Retained families: "
            + (", ".join(retained) if retained else "none")
            + ".",
            "Rejected families: "
            + (", ".join(rejected) if rejected else "none")
            + ".",
            "Inconclusive families: "
            f"{', '.join(inconclusive) if inconclusive else 'none'}.",
            "",
            "Retrained contextual development MAE: "
            f"{_cell(summary.get('dev_contextual_mae'))} mg/dL.",
            "Restored blend development MAE: "
            f"{_cell(summary.get('restored_dev_mae'))} mg/dL.",
            "Selected-set skill versus the retrained contextual model is",
            "the selected_combined row. That row is fit after selection,",
            "so it is not an independent confirmation.",
            "",
            "## Family G profile",
            "",
        ]
    )
    profile = summary.get("family_g_profile") or {}
    lines.append(
        "Histogram entropy and trailing Haar energy are the materialized"
    )
    lines.append(
        "irregularity columns. Sample entropy was timed and not written"
    )
    lines.append("into the matrix.")
    lines.append(
        "Sample-entropy probe seconds: "
        f"{_cell(profile.get('sample_entropy_seconds'))}."
    )
    lines.append(
        "Histogram and Haar probe seconds: "
        f"{_cell(profile.get('histogram_haar_seconds'))}."
    )
    lines.append(
        "Optimized-versus-reference max abs on the probe windows: "
        f"{_cell(profile.get('optimized_reference_max_abs'))} mg/dL."
    )
    lines.extend(["", "## Importance on the selected graph", ""])
    for label, key in (
        ("Gain", "gain_top"),
        ("Split", "split_top"),
        ("TreeSHAP mean absolute contribution at 60 minutes", "shap_top"),
    ):
        rows = summary.get(key) or []
        if not rows:
            continue
        rendered = ", ".join(
            f"{item.get('name')} ({_cell(item.get('score'))})" for item in rows
        )
        lines.append(f"{label}: {rendered}.")
    ablation = summary.get("ablation_mae_increase") or {}
    perm = summary.get("permutation_mae_increase") or {}
    if ablation:
        rendered = ", ".join(
            f"{name} {_cell(value)}" for name, value in sorted(ablation.items())
        )
        lines.append(f"Grouped ablation MAE increase: {rendered}.")
    if perm:
        rendered = ", ".join(
            f"{name} {_cell(value)}" for name, value in sorted(perm.items())
        )
        lines.append(f"Block permutation MAE increase: {rendered}.")
    lines.extend(
        [
            "",
            "## Runtime",
            "",
            f"Wall-clock seconds: {_cell(summary.get('wall_clock_sec'))}.",
            f"Peak process RSS: {_cell(summary.get('peak_rss_mb'))} MB.",
            "Holdout used for selection: no.",
            "",
        ]
    )
    return assert_public_text("\n".join(lines))
