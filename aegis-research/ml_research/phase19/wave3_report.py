"""Public Phase 1.9J–1.9N report. Aggregates only."""

from __future__ import annotations

from typing import Any

from ml_research.phase19.report import assert_public_text

_ROWS = (
    "equal_weight_baseline",
    "baseline_lightgbm",
    "baseline_lstm",
    "independent_plus_lstm",
    "short_horizon_lightgbm",
    "phase17_fixed_blend",
    "enhanced_lightgbm",
    "feature_lstm",
    "b_contextual",
    "b_cgm",
    "hybrid_lstm",
    "baseline_lgbm_plus_feature_lstm",
    "baseline_lgbm_plus_hybrid",
    "enhanced_lgbm_plus_baseline_lstm",
    "enhanced_lgbm_plus_feature_lstm",
    "enhanced_lgbm_plus_hybrid",
)


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _path(block: dict[str, Any] | None) -> dict[str, Any]:
    if not block:
        return {}
    return block.get("path") or {}


def render_wave3_report(summary: dict[str, Any]) -> str:
    """Leaderboard and method notes. Personal paths stay out."""
    lines = [
        "# Phase 1.9J–1.9N neural ensembles and 48-step calibration",
        "",
        "Observational offline research. Treatment settings, live alerts,",
        "and live forecasts stay unchanged. Architecture choice, ensemble",
        "weights, and interval parameters were fit on the calibration",
        "partition. The stride-1 historical holdout was scored only after",
        "those artifacts were reloaded.",
        "",
        "## Architectures",
        "",
        "Architecture A, the published contextual LSTM, stays the control.",
        "Architecture B appends the retained glucose and circadian channels",
        "at each sequence step. A step reads the feature that was knowable",
        "at that step. The origin vector is not copied backward. Architecture",
        "C keeps the 19-channel encoder, packed width 38 and context 288,",
        "and reads the origin feature vector through a small projection.",
        "The tabular input is values followed by an explicit missingness",
        "mask. Both new graphs stay under the modest parameter cap.",
        "",
    ]
    card = summary.get("architectures") or {}
    lines.extend(
        [
            "| Graph | Parameters |",
            "| --- | ---: |",
            f"| Control LSTM | {_cell(card.get('control_parameters'))} |",
            "| Architecture B | "
            f"{_cell(card.get('architecture_b_parameters'))} |",
            "| Architecture C | "
            f"{_cell(card.get('architecture_c_parameters'))} |",
            "",
            f"Primary feature LSTM chosen on the selection half: "
            f"{summary.get('primary_feature_lstm', '')}.",
            f"Development-selected candidate: {summary.get('candidate', '')}.",
            "",
            "## Holdout leaderboard",
            "",
            "Path MAE pools every finite step. Horizon columns are MAE.",
            "The Phase 1.7 fixed blend is not an independent control.",
            "The short-horizon row emits 30 and 60 minutes only.",
            "",
            "| Model | Path MAE | RMSE | Bias | P99 | "
            "15 | 30 | 60 | 120 | 180 | 240 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: |",
        ]
    )
    board = summary.get("leaderboard") or {}
    for name in _ordered(board):
        lines.append(_leader_row(name, board[name]))
    lines.extend(["", "## Ensemble schemes on the holdout", ""])
    lines.append(
        "Weights were frozen on the earlier calibration half. "
        "The table is the holdout path MAE of each prespecified scheme."
    )
    lines.append("")
    schemes = summary.get("scheme_holdout_mae") or {}
    if schemes:
        lines.extend(
            [
                "| Ensemble | Equal | Regularized | Horizon |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for name, row in schemes.items():
            lines.append(
                f"| {name} | {_cell(row.get('equal'))} | "
                f"{_cell(row.get('regularized'))} | "
                f"{_cell(row.get('horizon_regularized'))} |"
            )
    lines.extend(["", "## Paired skill versus the Phase 1.8 ensemble", ""])
    lines.append(
        "Improvement is baseline path MAE minus candidate path MAE. "
        "The interval is the 6-hour elapsed-time bootstrap."
    )
    lines.append("")
    lines.extend(
        [
            "| Model | Improvement | 6h low | 6h high |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for name, row in (summary.get("paired") or {}).items():
        six = row.get("elapsed_6h") or {}
        lines.append(
            f"| {name} | {_cell(row.get('improvement_mgdl'))} | "
            f"{_cell(six.get('ci95_lo'))} | {_cell(six.get('ci95_hi'))} |"
        )
    lines.extend(["", "## Complementarity", ""])
    comp = summary.get("complementarity") or {}
    corr = comp.get("enhanced_vs_feature_lstm") or {}
    overlap = comp.get("error_overlap") or {}
    shrink = comp.get("range_shrinkage") or {}
    lines.append(
        f"Residual correlation at 60 minutes: {_cell(corr.get('minute_60'))}. "
        f"Path-error correlation: {_cell(corr.get('path_mean'))}. "
        f"Worst-decile Jaccard: {_cell(overlap.get('jaccard_worst_decile'))}."
    )
    lines.append(
        f"Candidate range ratio: {_cell(shrink.get('range_ratio'))}. "
        f"Suppresses range: {shrink.get('suppresses_range')}."
    )
    lines.extend(["", "## Rapid change and rare events", ""])
    lines.append(
        "Thresholds stay at the published constants. They were not "
        "searched on previously inspected episodes. A forecast after "
        "onset is recognition, not advance prediction. Each episode "
        "takes one prediction. Exercise-associated rows are those with "
        "positive exercise minutes in the prior 30 minutes. The sequence "
        "workout flag is not that definition: it is true for every "
        "holdout origin."
    )
    lines.append("")
    rare = summary.get("rare_events") or {}
    lines.append(f"Episode status: {rare.get('status', '')}.")
    for label in ("point", "quantile_min", "conformal_min"):
        item = rare.get(label) or {}
        if not item:
            continue
        lines.append(
            f"{label}: episodes {_cell(item.get('n_episodes'))}, "
            f"pre-onset {_cell(item.get('pre_onset'))}, "
            f"at-onset {_cell(item.get('at_onset'))}, "
            f"during {_cell(item.get('during_episode'))}, "
            f"missed {_cell(item.get('missed'))}."
        )
    lines.extend(["", "### Subgroup path MAE", ""])
    subgroups = summary.get("subgroups") or {}
    if subgroups:
        header = sorted({name for row in subgroups.values() for name in row})
        lines.append("| Subgroup | " + " | ".join(header) + " |")
        lines.append("| --- | " + " | ".join(["---:"] * len(header)) + " |")
        for label, row in subgroups.items():
            cells = [
                _cell((row.get(name) or {}).get("mae")) for name in header
            ]
            lines.append("| " + label + " | " + " | ".join(cells) + " |")
    trio = summary.get("trio_era") or {}
    lines.extend(["", "## Trio-era holdout slice", ""])
    lines.append(f"Origins: {_cell(trio.get('n'))}.")
    for name, row in (trio.get("scores") or {}).items():
        lines.append(f"{name} path MAE {_cell(row.get('mae'))}.")
    lines.extend(["", "## Missing context", ""])
    lines.append(
        "Wearable inputs were hidden after the weights were frozen. "
        "Weights were not refit."
    )
    lines.append("")
    for name, row in (summary.get("missing_context") or {}).items():
        lines.append(f"{name} path MAE {_cell(row.get('mae'))}.")
    lines.extend(["", "## 48-step calibration", ""])
    lines.append(
        "Offsets, marginal pads, the simultaneous pad, and the "
        "missing-context floor were fit on the later calibration half "
        "for each finalist separately. The table is the holdout."
    )
    lines.append("")
    lines.extend(
        [
            "| Finalist | Raw MAE | Calibrated MAE | 60m coverage | "
            "60m width | Simultaneous |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, row in (summary.get("calibration") or {}).items():
        marginal = row.get("marginal_60") or {}
        simultaneous = row.get("simultaneous") or {}
        raw = (row.get("raw_path") or {}).get("mae")
        calibrated = (row.get("calibrated_path") or {}).get("mae")
        lines.append(
            f"| {name} | {_cell(raw)} | {_cell(calibrated)} | "
            f"{_cell(marginal.get('coverage'))} | "
            f"{_cell(marginal.get('width'))} | "
            f"{_cell(simultaneous.get('simultaneous_coverage'))} |"
        )
    gate = summary.get("gate") or {}
    lines.extend(
        [
            "",
            "## Feature intelligence gate",
            "",
            f"Verdict: {gate.get('verdict', '')}.",
            f"Adopted: {gate.get('adopted')}.",
        ]
    )
    for reason in gate.get("reasons") or []:
        lines.append(f"- {reason}")
    mobile = summary.get("mobile_candidate_features") or []
    lines.append(
        "Mobile-candidate features retained for a later portability "
        f"fixture: {len(mobile)}."
    )
    if not gate.get("adopted"):
        lines.append(
            "The screened families stay out of the portable contract "
            "until a later wave adopts them."
        )
    cost = summary.get("cost") or {}
    lines.extend(
        [
            "",
            "## Cost",
            "",
            f"Wall clock seconds: {_cell(summary.get('runtime_sec'))}.",
            f"Peak RSS MiB: {_cell(summary.get('peak_rss_mb'))}.",
            f"Peak VRAM MiB: {_cell(summary.get('peak_vram_mb'))}.",
            "Latency milliseconds per origin: "
            f"{_cell(cost.get('latency_ms_per_origin'))}.",
            "",
        ]
    )
    sanity = summary.get("baseline_sanity") or {}
    lines.append(
        "Restored baseline LightGBM path MAE "
        f"{_cell(sanity.get('lightgbm_mae'))} "
        f"(published {_cell(sanity.get('published_lightgbm_mae'))}). "
        "Restored equal-weight ensemble path MAE "
        f"{_cell(sanity.get('ensemble_mae'))} "
        f"(published {_cell(sanity.get('published_ensemble_mae'))})."
    )
    lines.append("")
    return assert_public_text("\n".join(lines))


def _ordered(board: dict[str, Any]) -> list[str]:
    names = [name for name in _ROWS if name in board]
    names.extend(name for name in board if name not in names)
    return names


def _leader_row(name: str, block: dict[str, Any]) -> str:
    path = _path(block)
    horizons = block.get("horizons") or {}
    cells = [
        name,
        _cell(path.get("mae")),
        _cell(path.get("rmse")),
        _cell(path.get("bias")),
        _cell(path.get("p99_ae")),
    ]
    for minute in ("15", "30", "60", "120", "180", "240"):
        cells.append(_cell((horizons.get(minute) or {}).get("mae")))
    return "| " + " | ".join(cells) + " |"
