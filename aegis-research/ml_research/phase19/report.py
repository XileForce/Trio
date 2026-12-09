"""Sanitized Phase 1.9 public report.

The text is aggregate methodology and scores. It is checked for personal
path markers before it is written.
"""

from __future__ import annotations

from typing import Any

_FORBIDDEN = (
    "C:\\Users",
    "C:/Users",
    "dataset_fingerprint",
)


def assert_public_text(text: str) -> str:
    """Reject a report that carries a personal path or a raw reading type."""
    for token in _FORBIDDEN:
        if token in text:
            raise ValueError(
                f"Public report contains a private marker: {token}"
            )
    return text


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _metric_row(name: str, block: dict[str, Any]) -> str:
    path = block.get("path") or {}
    cells = [
        name,
        _fmt(path.get("mae")),
        _fmt(path.get("rmse")),
        _fmt(path.get("bias")),
    ]
    for minute in ("15", "30", "60", "120", "180", "240"):
        item = block.get(minute) or {}
        cells.append(_fmt(item.get("mae")))
    return "| " + " | ".join(cells) + " |"


def render_public_report(public: dict[str, Any]) -> str:
    """Markdown for the repository report. Numbers come from ``public``."""
    parity = public["parity"]
    identity = public["identity"]
    lines = [
        "# Phase 1.9A–1.9E baseline, parity, and feature audit",
        "",
        "Historical holdout only. The executable baseline is the graph",
        "that was saved and loaded back. A stored prediction array is not",
        "that graph. Treatment settings, live alerts, and live switching",
        "stay off. Missing insulin is not stored as zero.",
        "",
        "## Executable identity",
        "",
        f"Identity: `{identity['name']}`.",
        f"Matches the stored Phase 1.8 blend array: "
        f"{identity['matches_stored_blend']}.",
        f"Full-history ensemble versus stored `union_pred` max abs: "
        f"{_fmt(parity.get('full_vs_stored_max_abs_mgdl'))} mg/dL.",
        f"Recent-60-day ensemble versus stored `union_pred` max abs: "
        f"{_fmt(parity.get('recent_vs_stored_max_abs_mgdl'))} mg/dL.",
        f"Executable blend versus stored blend holdout max abs: "
        f"{_fmt(parity.get('blend_vs_stored_holdout_max_abs_mgdl'))} mg/dL.",
        f"Reload parity max abs: "
        f"{_fmt(parity.get('reload_max_abs_mgdl'))} mg/dL "
        f"(tolerance {parity.get('reload_atol_mgdl')} mg/dL).",
        f"Material difference tolerance: "
        f"{parity.get('material_atol_mgdl')} mg/dL.",
        f"LSTM CPU replay versus cached holdout, 32 rows, max abs: "
        f"{_fmt(parity.get('lstm_probe_max_abs_mgdl'))} mg/dL "
        f"(tolerance {parity.get('lstm_probe_atol_mgdl')} mg/dL, "
        f"equivalent {parity.get('lstm_probe_equivalent')}).",
        f"Recovered blend coefficients regenerate the stored blend "
        f"from the stored parent arrays: "
        f"{identity.get('stored_parents_regenerate_blend')}.",
        "",
        "Independent boosters were read from the persisted model text.",
        "The horizon-conditioned booster, residual boosters, Ridge",
        "coefficients, median imputation, scales, column mask, and",
        "per-horizon weights were fit on the original training rows",
        "with the original bounded configuration. Holdout rows were",
        "excluded. The evaluated predictions come from the reloaded files.",
        "",
        "## Stride-1 controls",
        "",
        "Own-path MAE, RMSE, and bias, then MAE at 15/30/60/120/180/240",
        "minutes. Empty cells are steps that model does not emit.",
        "The short-horizon control emits 30 and 60 minutes only, so its",
        "path MAE is those steps rather than a 48-step path.",
        "",
        "| Control | Path MAE | RMSE | Bias | 15 | 30 | 60 | 120 | 180 | 240 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in public["controls"]:
        lines.append(_metric_row(row["control"], row["metrics"]))
    lines.extend(
        [
            "",
            f"Executable baseline path MAE: "
            f"{_fmt(public['baseline']['path_mae'])} mg/dL.",
            f"Raw versus calibrated common-cell path MAE: "
            f"{_fmt(public['baseline'].get('raw_common_path_mae'))} versus "
            f"{_fmt(public['baseline'].get('calibrated_common_path_mae'))}.",
            f"Baseline path bias: "
            f"{_fmt(public['baseline'].get('path_bias'))} mg/dL. "
            f"Upper tail absolute error p90/p95/p99: "
            f"{_fmt(public['baseline'].get('path_p90'))} / "
            f"{_fmt(public['baseline'].get('path_p95'))} / "
            f"{_fmt(public['baseline'].get('path_p99'))} mg/dL.",
            f"Matched 30-minute coverage: "
            f"{_fmt(public['baseline'].get('coverage_30'))}. "
            f"Matched 60-minute coverage: "
            f"{_fmt(public['baseline'].get('coverage_60'))}. "
            f"Simultaneous path coverage: "
            f"{_fmt(public['baseline'].get('simultaneous_coverage'))}.",
            f"Calibration holdout was not used to fit pads: "
            f"{public['baseline'].get('holdout_used_for_fit') is False}.",
            "Trio-era path MAE: "
            f"{_fmt(public['baseline'].get('trio_path_mae'))}.",
            f"Missing-context path MAE: "
            f"{_fmt(public['baseline'].get('missing_context_path_mae'))}.",
            "Paired path difference versus the short-horizon incumbent",
            "(incumbent MAE minus baseline MAE; positive means the",
            "baseline is lower). 48-observation interval: "
            f"{public['baseline'].get('paired_vs_incumbent_48')}.",
            f"Six-hour elapsed-time interval: "
            f"{public['baseline'].get('paired_vs_incumbent_6h')}.",
            "",
            "## Independence",
            "",
            public["independence_note"],
            "",
            "## Sleep channel",
            "",
            f"Root cause: `{public['sleep']['root_cause']}`.",
            f"Clean fix available for the next wave: "
            f"{public['sleep']['clean_fix_in_wave2']}.",
            public["sleep"].get("wave2_fix") or "",
            "",
            "## Feature inventory",
            "",
            public["feature_note"],
            "A constant zero on the active-workout columns means no",
            "cutoff in the sampled rows fell inside a workout. Workout",
            "records can still be present as minutes since the last",
            "completed workout. Manual columns with no finite values",
            "follow an empty manual stream, which is a different gap",
            "from the sleep channel.",
            "",
        ]
    )
    text = "\n".join(lines).rstrip() + "\n"
    return assert_public_text(text)
