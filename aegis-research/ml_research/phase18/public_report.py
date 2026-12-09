"""Sanitized Phase 1.8C/1.8D write-up. Metrics only.

The renderer drops paths, origin timestamps, and dataset fingerprints.
Holdout numbers are reported and are not described as selectors.
"""

from __future__ import annotations

from typing import Any

from ml_research.phase18.metrics import mae_of


def public_summary(full: dict[str, Any]) -> dict[str, Any]:
    """Copy the aggregates that may be written into the repository."""
    runs = []
    for row in full.get("runs", []):
        runs.append(
            {
                "family": row.get("family"),
                "role": row.get("role"),
                "strategy": row.get("strategy"),
                "stride": row.get("stride"),
                "context_length": row.get("context_length"),
                "eligible": row.get("eligible"),
                "parameter_count": row.get("parameter_count"),
                "epochs_ran": row.get("epochs_ran"),
                "stopped_early": row.get("stopped_early"),
                "runtime_sec": row.get("runtime_sec"),
                "peak_allocated_mb": row.get("peak_allocated_mb"),
                "calibration": row.get("calibration"),
                "holdout": row.get("holdout"),
                "train_subsample": row.get("train_subsample"),
                "fit_diagnosis": row.get("fit_diagnosis"),
                "diversity": row.get("diversity"),
                "status": row.get("status", "complete"),
                "run_label": row.get("run_label"),
                "run_id": row.get("run_id"),
            }
        )
    return {
        "phase": "1.8C-1.8D",
        "holdout_fixed": True,
        "holdout_used_for_selection": False,
        "live_model_switching": False,
        "n_parent": full.get("n_parent"),
        "n_train": full.get("n_train"),
        "n_calibration": full.get("n_calibration"),
        "n_holdout": full.get("n_holdout"),
        "trailing_overlap": full.get("trailing_overlap"),
        "regimes": full.get("regimes"),
        "availability": full.get("availability"),
        "history_diversity": full.get("history_diversity"),
        "runs": runs,
        "selected": full.get("selected"),
        "sensitivity_promotion": full.get("sensitivity_promotion") or {},
        "robustness": full.get("robustness"),
        "treatment_mask": full.get("treatment_mask"),
        "gpu_name": full.get("gpu_name"),
        "wall_seconds": full.get("wall_seconds"),
        "protected_unchanged": full.get("protected_unchanged"),
        "notes": list(full.get("notes", [])),
    }


def render_report(summary: dict[str, Any]) -> str:
    """Markdown for the repository. ``summary`` must already be public."""
    lines: list[str] = []
    add = lines.append
    add("# Phase 1.8C–1.8D broader training and contextual robustness")
    add("")
    add(
        "Wave 2 trains the retained contextual models on longer histories "
        "and scores them on one later calibration period and one stride-1 "
        "holdout. The holdout index does not change when the training "
        "history, the stride, or the missingness pattern changes. "
        "Calibration path MAE is the only selector. Holdout numbers are "
        "reported for Wave 3 and were not used to choose a candidate."
    )
    add("")
    add(
        "Personal windows, checkpoints, and per-origin predictions stay "
        "under data_local and models_local. This note has counts and "
        "aggregate errors only. No live fallback switches models when "
        "context is missing, and missing insulin or carbohydrate values "
        "are not replaced with zero."
    )
    add("")
    add("## Fixed evaluation")
    add("")
    add(
        f"Stride-1 eligible origins: {summary.get('n_parent')}. "
        f"Train rows: {summary.get('n_train')}. "
        f"Calibration rows: {summary.get('n_calibration')}. "
        f"Holdout rows: {summary.get('n_holdout')}."
    )
    add("")
    add(
        "A training history is the portion of the train split within a "
        "prespecified age before the first calibration origin: 60 days, "
        "91 days, 182 days, 365 days, or the full train split. Those "
        "cut points match the Phase 1.6 history screen, plus the 60-day "
        "control this phase adds. The trailing regime files materialized "
        "in Wave 1 run to the end of the series and overlap the holdout, "
        "so they are not training masks."
    )
    add("")
    overlap = summary.get("trailing_overlap") or {}
    if overlap:
        add("| Trailing index | Rows also in the holdout |")
        add("| --- | ---: |")
        for name, count in overlap.items():
            add(f"| {name} | {count} |")
        add("")
    _availability(add, summary.get("availability") or {})
    _regimes(add, summary.get("regimes") or {})
    _diversity(add, summary.get("history_diversity") or {})
    _runs(add, summary.get("runs") or [])
    _robustness(add, summary.get("robustness") or {})
    _treatments(add, summary.get("treatment_mask") or {})
    _selected(
        add,
        summary.get("selected") or {},
        summary.get("runs") or [],
        summary.get("sensitivity_promotion") or {},
    )
    add("## Notes")
    add("")
    for note in summary.get("notes") or []:
        add(f"- {note}")
    if summary.get("gpu_name"):
        add(f"- GPU: {summary['gpu_name']}.")
    if summary.get("wall_seconds") is not None:
        add(
            f"- Wall clock for this wave: "
            f"{summary['wall_seconds']} seconds."
        )
    if summary.get("protected_unchanged") is True:
        add(
            "- Prior freeze epochs and the Phase 1.5 Chronos-3 caches "
            "were not modified."
        )
    add("")
    return "\n".join(lines)


def _availability(add, table: dict[str, Any]) -> None:
    if not table:
        return
    add("## Data availability")
    add("")
    add(
        "Fractions are observed steps, not imputed zeros. "
        "Origin is the last step of the 288-step window."
    )
    add("")
    add(
        "| History | Windows | Glucose origin | Heart rate | "
        "Steps | Sleep | Workout |"
    )
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, row in table.items():
        add(
            (
                "| {name} | {n} | {g} | {hr} | {steps} | "
                "{sleep} | {workout} |"
            ).format(
                name=name,
                n=row.get("n_windows"),
                g=_fmt(row.get("glucose_origin")),
                hr=_fmt(row.get("hr_origin")),
                steps=_fmt(row.get("steps_origin")),
                sleep=_fmt(row.get("sleep_origin")),
                workout=_fmt(row.get("workout_origin")),
            )
        )
    add("")


def _regimes(add, table: dict[str, Any]) -> None:
    if not table:
        return
    add("## Controller regimes")
    add("")
    add(
        "Counts are provenance labels on the training history or the "
        "fixed holdout. They are not a reason to switch models in a "
        "live loop."
    )
    add("")
    names: list[str] = []
    for row in table.values():
        for key in row:
            if key not in names:
                names.append(key)
    header = "| Slice | " + " | ".join(names) + " |"
    add(header)
    add("| --- | " + " | ".join(["---:"] * len(names)) + " |")
    for slice_name, row in table.items():
        cells = " | ".join(str(row.get(name, 0)) for name in names)
        add(f"| {slice_name} | {cells} |")
    add("")


def _diversity(add, table: dict[str, Any]) -> None:
    if not table:
        return
    add("## Training density")
    add("")
    add(
        "Stride 6 and stride 3 keep every sixth or third train-split "
        "origin of that history. The calibration period and the holdout "
        "stay on the stride-1 grid. Independent days and 6-hour episodes "
        "count distinct coverage, not repeated windows."
    )
    add("")
    add(
        "| History | Stride | Windows | Independent days | "
        "Episodes (6 h gap) | Span days |"
    )
    add("| --- | ---: | ---: | ---: | ---: | ---: |")
    for key, row in table.items():
        add(
            "| {key} | {stride} | {n} | {days} | {episodes} | {span} |".format(
                key=key,
                stride=row.get("stride"),
                n=row.get("n_windows"),
                days=row.get("independent_days"),
                episodes=row.get("episodes_gap_6h"),
                span=row.get("span_days"),
            )
        )
    add("")


def _runs(add, runs: list[dict[str, Any]]) -> None:
    if not runs:
        add("## Fits")
        add("")
        add("No fits were recorded.")
        add("")
        return
    add("## Fits")
    add("")
    add(
        "Path MAE is the mean absolute error over finite 5-minute steps, "
        "in mg/dL. The 60-minute column is that single step. A short-delta "
        "head leaves later steps unemitted."
    )
    add("")
    add(
        "| Family | Role | History | Stride | Context | Params | "
        "Cal path | Cal 60 min | Holdout path | Holdout 60 min |"
    )
    add(
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for row in runs:
        if row.get("status") not in (None, "complete"):
            continue
        cal = row.get("calibration") or {}
        hold = row.get("holdout") or {}
        add(
            "| {family} | {role} | {strategy} | {stride} | {context} | "
            "{params} | {cal} | {cal60} | {hold} | {hold60} |".format(
                family=row.get("family"),
                role=row.get("role"),
                strategy=row.get("strategy"),
                stride=row.get("stride"),
                context=row.get("context_length"),
                params=row.get("parameter_count"),
                cal=_fmt(mae_of({"path": (cal.get("path") or {})})),
                cal60=_fmt(_endpoint(cal, "min_60")),
                hold=_fmt(mae_of({"path": (hold.get("path") or {})})),
                hold60=_fmt(_endpoint(hold, "min_60")),
            )
        )
    add("")
    add("## Optimization checks")
    add("")
    add(
        "Learning rate, weight decay, seed, fixed-epoch duration, and "
        "recency weights were scored on a named history. They do not "
        "replace the history candidate unless the same history and stride "
        "improve calibration path MAE by at least 1 mg/dL. The one-layer "
        "LSTM does not apply dropout between recurrent layers, so "
        "regularization here is weight decay plus wearable context dropout."
    )
    add("")
    for row in runs:
        if row.get("role") != "optimization":
            continue
        diagnosis = row.get("fit_diagnosis") or {}
        tags = ", ".join(diagnosis.get("tags") or []) or "n/a"
        gap = diagnosis.get("generalization_gap_mgdl")
        cal_mae = mae_of(
            {"path": (row.get("calibration") or {}).get("path") or {}}
        )
        add(
            f"- `{row.get('run_id')}`: calibration path "
            f"{_fmt(cal_mae)}, gap {_fmt(gap)}, {tags}."
        )
    add("")


def _robustness(add, block: dict[str, Any]) -> None:
    if not block:
        return
    add("## Contextual robustness")
    add("")
    add(
        "Scenarios clear observation flags. They do not write a numeric "
        "zero into a value channel. The CGM-only column is an independently "
        "trained 4-channel LSTM, not a masked copy of the contextual "
        "network and not a runtime switch."
    )
    add("")
    scenarios = block.get("scenarios") or []
    full = (block.get("calibration_mae") or {}).get("full_context") or {}
    dropped = (block.get("calibration_mae") or {}).get("context_dropout") or {}
    cgm = (block.get("calibration_mae") or {}).get("cgm_only") or {}
    add(
        "Calibration path MAE. The same holdout block is stored with "
        "the run and is not a selector."
    )
    add("")
    add(
        "| Scenario | Full-context train | Context-dropout train | "
        "CGM-only train |"
    )
    add("| --- | ---: | ---: | ---: |")
    for name in scenarios:
        add(
            "| {name} | {full} | {drop} | {cgm} |".format(
                name=name,
                full=_fmt(full.get(name)),
                drop=_fmt(dropped.get(name)),
                cgm=_fmt(cgm.get(name, cgm.get("native"))),
            )
        )
    add("")
    hold = block.get("holdout_mae") or {}
    if hold:
        add("Holdout path MAE on the same scenarios:")
        add("")
        add(
            "| Scenario | Full-context train | Context-dropout train | "
            "CGM-only train |"
        )
        add("| --- | ---: | ---: | ---: |")
        h_full = hold.get("full_context") or {}
        h_drop = hold.get("context_dropout") or {}
        h_cgm = hold.get("cgm_only") or {}
        for name in scenarios:
            add(
                "| {name} | {full} | {drop} | {cgm} |".format(
                    name=name,
                    full=_fmt(h_full.get(name)),
                    drop=_fmt(h_drop.get(name)),
                    cgm=_fmt(h_cgm.get(name, h_cgm.get("native"))),
                )
            )
        add("")
    widths = block.get("width_60_calibration") or {}
    if widths:
        add("Mean 60-minute quantile width on the calibration rows:")
        add("")
        for name, value in widths.items():
            add(f"- {name}: {_fmt(value)}")
        add("")
    corr = block.get("missing_width_correlation")
    if corr is not None:
        add(
            "Correlation of wearable missing fraction with 60-minute "
            f"interval width, on the mixed-row calibration check: {_fmt(corr)}."
        )
        add("")
    helped = block.get("dropout_helps_missingness")
    add(
        "Context-dropout training "
        + (
            "lowered missing-context calibration error by at least "
            "1 mg/dL without giving up more than 1 mg/dL on full context."
            if helped
            else "did not clear the prespecified 1 mg/dL missing-context "
            "gain while staying within 1 mg/dL on full context."
        )
    )
    add("")


def _treatments(add, rates: dict[str, Any]) -> None:
    if not rates:
        return
    add("## Treatment missingness")
    add("")
    add(
        "Unlogged meals and incomplete insulin streams are stored as "
        "missing in the LightGBM matrix. A real zero delivery stays "
        "only when the coverage code says the insulin stream is complete."
    )
    add("")
    for key, value in rates.items():
        add(f"- {key}: {_fmt(value)}")
    add("")


def _selected(
    add,
    selected: dict[str, Any],
    runs: list[dict[str, Any]],
    promotions: dict[str, Any],
) -> None:
    add("## Dev candidates")
    add("")
    add(
        "Each family keeps the eligible run with the lowest calibration "
        "path MAE. Holdout MAE is not an input."
    )
    add("")
    by_id = {row.get("run_label"): row for row in runs}
    if not selected:
        add("No eligible run was selected.")
        add("")
        return
    for family, label in selected.items():
        row = by_id.get(label) or {}
        cal_path = (row.get("calibration") or {}).get("path") or {}
        cal = mae_of({"path": cal_path})
        add(f"- {family}: {label}, calibration path {_fmt(cal)}.")
        noted = promotions.get(family)
        if noted:
            add(
                f"  Same-history sensitivity run {noted} improves "
                "calibration path MAE by at least 1 mg/dL. "
                "The eligible candidate above remains the selected run."
            )
    add("")


def _endpoint(block: dict[str, Any], name: str) -> float | None:
    endpoint = (block.get("endpoints") or {}).get(name) or {}
    value = endpoint.get("mae")
    if value is None:
        return None
    return float(value)


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)
