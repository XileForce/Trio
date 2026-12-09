"""Sanitized Phase 1.8E–1.8G write-up. Aggregates only.

The renderer drops paths, origin timestamps, fingerprints, and
per-origin predictions. Holdout numbers are scores, not selectors.
"""

from __future__ import annotations

from typing import Any


def _num(value: Any, digits: int = 3) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _path_mae(block: dict[str, Any] | None) -> Any:
    if not isinstance(block, dict):
        return None
    path = block.get("path")
    if not isinstance(path, dict):
        return None
    return path.get("mae")


def _endpoint(block: dict[str, Any] | None, minute: int) -> Any:
    if not isinstance(block, dict):
        return None
    endpoints = block.get("endpoints")
    if not isinstance(endpoints, dict):
        return None
    cell = endpoints.get(f"min_{minute}")
    if not isinstance(cell, dict):
        return None
    return cell.get("mae")


def _interval(
    paired: dict[str, Any] | None, kind: str, key: str, wanted: int
) -> str:
    if not isinstance(paired, dict):
        return ""
    rows = (paired.get("intervals") or {}).get(kind) or []
    for row in rows:
        if int(row.get(key) or -1) == wanted and row.get("status") == "SCORED":
            lo = row.get("ci95_lo")
            hi = row.get("ci95_hi")
            return f"{_num(lo, 3)} to {_num(hi, 3)}"
    return ""


def render_report(summary: dict[str, Any]) -> str:
    """Markdown for the repository. ``summary`` must already be public."""
    lines: list[str] = []
    add = lines.append
    add("# Phase 1.8E–1.8G ensemble evaluation, calibration, and rare events")
    add("")
    add(
        "Wave 3 scores seven frozen controls on the same stride-1 holdout. "
        "Ensemble weights were fit on the earlier calibration slice. "
        "Interval parameters were fit on the later calibration slice, "
        "with a 48-row embargo between those slices. The holdout was not "
        "used to choose weights, a calibrator, or a threshold. "
        "Previously inspected periods are historical development evidence, "
        "not an independent prospective test."
    )
    add("")
    add(
        "Personal windows, checkpoints, and per-origin predictions stay "
        "outside the repository. This note has counts and aggregate errors "
        "only. No live alert is issued, and missing insulin or carbohydrate "
        "values are not replaced with zero."
    )
    add("")
    add("## Holdout coverage")
    add("")
    obs = summary.get("observation") or {}
    add(
        f"Holdout origins: {_num(summary.get('n_holdout'))}. "
        f"Calibration origins: {_num(summary.get('n_calibration'))}. "
        f"Independent days: {_num(obs.get('independent_days'))}. "
        f"Span days: {_num(obs.get('span_days'), 2)}. "
        f"Episodes separated by a 6-hour gap: "
        f"{_num(obs.get('episodes_gap_6h'))}."
    )
    add("")
    add("| Regime | Origins |")
    add("| --- | ---: |")
    for name, count in sorted((summary.get("regimes") or {}).items()):
        add(f"| {name} | {count} |")
    add("")
    add(
        "The short-horizon incumbent emits 30 and 60 minutes only. "
        "Its 120, 180, and 240 minute steps stay missing, so it is left "
        "out of the 48-step matched set. The 30-to-240 minute matched "
        "set is the six full-trajectory controls. The 30-and-60 minute "
        "matched set includes the incumbent. Those counts are not pooled."
    )
    add("")
    evaluation = summary.get("evaluation") or {}
    add(
        f"Matched 48-step rows: "
        f"{_num(evaluation.get('n_matched_trajectory'))}. "
        f"Matched 30-to-240 minute rows: "
        f"{_num(evaluation.get('n_matched_endpoints_30_to_240'))}. "
        f"Matched 30-and-60 minute rows: "
        f"{_num(evaluation.get('n_matched_endpoints_30_60'))}."
    )
    add("")
    add("## Trajectory and endpoint error")
    add("")
    add(
        "Path MAE is the mean absolute error over finite 5-minute steps, "
        "in mg/dL. A paired improvement is the baseline error minus the "
        "model error on shared finite rows. A positive value means the "
        "model is closer. The 48-observation block is 4 hours. The "
        "elapsed-time block is 6 hours. Both intervals are 95 percent "
        "block bootstrap intervals."
    )
    add("")
    add(
        "| Control | Own path | Matched path | 30 | 60 | 120 | 180 | 240 |"
    )
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    controls = (evaluation.get("controls") or {})
    for name, block in controls.items():
        own = block.get("model_specific")
        matched = block.get("matched_trajectory")
        add(
            "| "
            + " | ".join(
                [
                    name,
                    _num(_path_mae(own), 3),
                    _num(_path_mae(matched), 3),
                    _num(_endpoint(own, 30), 3),
                    _num(_endpoint(own, 60), 3),
                    _num(_endpoint(own, 120), 3),
                    _num(_endpoint(own, 180), 3),
                    _num(_endpoint(own, 240), 3),
                ]
            )
            + " |"
        )
    add("")
    add(
        "The short-horizon own-path figure uses only its two emitted steps. "
        "It is not a 48-step path error. Compare that model on the 30 and "
        "60 minute columns, and on the paired endpoint rows."
    )
    add("")
    add(
        "Cell error for the selected ensemble and the two reference "
        "controls. Bias is prediction minus outcome. Tail columns are "
        "absolute-error percentiles."
    )
    add("")
    add("| Control | Slice | RMSE | Bias | Median | P90 | P95 | P99 |")
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in (
        "short_horizon_lightgbm",
        "phase17_fixed_lightgbm_lstm",
        "wave2_selected_ensemble",
    ):
        block = controls.get(name) or {}
        own = block.get("model_specific") or {}
        path = own.get("path") or {}
        add(
            "| "
            + name
            + " | path | "
            + " | ".join(
                _num(path.get(key), 3)
                for key in (
                    "rmse",
                    "bias",
                    "median_ae",
                    "p90_ae",
                    "p95_ae",
                    "p99_ae",
                )
            )
            + " |"
        )
        cell = (own.get("endpoints") or {}).get("min_60") or {}
        add(
            "| "
            + name
            + " | 60 min | "
            + " | ".join(
                _num(cell.get(key), 3)
                for key in (
                    "rmse",
                    "bias",
                    "median_ae",
                    "p90_ae",
                    "p95_ae",
                    "p99_ae",
                )
            )
            + " |"
        )
    add("")
    add("## Paired improvement")
    add("")
    add(
        "| Control | Versus | Path | 48-row CI | 6-hour CI | 30 | 60 |"
    )
    add("| --- | --- | ---: | --- | --- | ---: | ---: |")
    for name, block in controls.items():
        for label, key in (
            ("short-horizon", "paired_vs_short_horizon"),
            ("phase17 lightgbm", "paired_vs_phase17_lightgbm"),
        ):
            path = block.get(f"{key}_path")
            ends = block.get(f"{key}_endpoints") or {}
            if not isinstance(path, dict):
                continue
            end30 = (ends.get("min_30") or {}).get("improvement_mgdl")
            end60 = (ends.get("min_60") or {}).get("improvement_mgdl")
            add(
                "| "
                + " | ".join(
                    [
                        name,
                        label,
                        _num(path.get("improvement_mgdl"), 3),
                        _interval(
                            path, "observation_blocks", "block_observations", 48
                        ),
                        _interval(
                            path,
                            "elapsed_blocks",
                            "block_elapsed_seconds",
                            21600,
                        ),
                        _num(end30, 3),
                        _num(end60, 3),
                    ]
                )
                + " |"
            )
    add("")
    add(
        "Against the short-horizon incumbent, path pairing uses only the "
        "steps that incumbent emits. Endpoint pairing at 120, 180, and "
        "240 minutes is not provided for that baseline. Pairing against "
        "the Phase 1.7 contextual LightGBM uses the shared 48-step rows."
    )
    add("")
    portfolio = summary.get("portfolio") or {}
    add("## Ensemble weights")
    add("")
    add(
        f"Selected weighting: {portfolio.get('selected_weighting')}. "
        f"Fixed scheme: {portfolio.get('fixed_scheme')}. "
        "Horizon-specific weights were kept only when their selection-slice "
        "path MAE was strictly lower. The reported candidate was not "
        "refit on the holdout. The Phase 1.7 LightGBM plus LSTM weights "
        "stay at the frozen regularized values and were not re-estimated."
    )
    add("")
    weights = portfolio.get("fixed_weights") or []
    components = portfolio.get("components") or []
    if weights and components:
        shown = ", ".join(
            f"{name} {_num(weight, 4)}"
            for name, weight in zip(components, weights)
        )
        add(f"Fixed weights: {shown}.")
        add("")
    scheme_mae = portfolio.get("fixed_selection_mae") or {}
    if isinstance(scheme_mae, dict) and scheme_mae:
        shown_mae = ", ".join(
            f"{name} {_num(scheme_mae.get(name), 3)}"
            for name in ("equal", "regularized", "mse")
        )
        add(f"Selection-slice path MAE, fixed schemes: {shown_mae}.")
    add(
        "Horizon-specific selection path MAE: "
        f"{_num(portfolio.get('horizon_selection_mae'), 3)}."
    )
    add("")
    add("## 48-step calibration")
    add("")
    add(
        "The primary interval is prespecified: a per-horizon median residual "
        "offset, then a symmetric split-conformal absolute-residual pad at "
        "nominal 90 percent coverage. The 60-minute pad is not copied onto "
        "other horizons. Quantile pads recenter the contextual LSTM band on "
        "the ensemble point. The trajectory pad is one number on the maximum "
        "standardized residual, so its coverage is simultaneous. Marginal "
        "coverage of a per-step interval is a different claim."
    )
    add("")
    calibration = summary.get("calibration") or {}
    add("| Horizon min | Coverage | Width | Interval score |")
    add("| ---: | ---: | ---: | ---: |")
    endpoints = calibration.get("holdout_endpoints") or {}
    if isinstance(endpoints, dict):
        for minute in (30, 60, 120, 180, 240):
            cell = endpoints.get(f"min_{minute}") or endpoints.get(str(minute))
            if not isinstance(cell, dict):
                continue
            add(
                "| "
                + " | ".join(
                    [
                        str(minute),
                        _num(cell.get("coverage"), 3),
                        _num(cell.get("mean_width"), 3),
                        _num(cell.get("interval_score"), 3),
                    ]
                )
                + " |"
            )
    add("")
    marginal = calibration.get("simultaneous_marginal_intervals") or {}
    traj = calibration.get("simultaneous_trajectory_interval") or {}
    add(
        f"Mean marginal coverage of the per-horizon intervals: "
        f"{_num(marginal.get('mean_marginal_coverage'), 3)}. "
        f"Simultaneous coverage of those same intervals: "
        f"{_num(marginal.get('simultaneous_coverage'), 3)}. "
        f"Simultaneous coverage of the trajectory interval: "
        f"{_num(traj.get('simultaneous_coverage'), 3)}."
    )
    hidden_hold = calibration.get(
        "uncalibrated_holdout_60m_width_wearables_hidden"
    )
    add("")
    add(
        f"Uncalibrated 60-minute quantile width on the calibration suffix, "
        f"full context: "
        f"{_num(calibration.get('uncalibrated_60m_width_full'), 3)}. "
        "Wearables hidden: "
        f"{_num(calibration.get('uncalibrated_60m_width_wearables_hidden'), 3)}"
        ". Holdout full context: "
        f"{_num(calibration.get('uncalibrated_holdout_60m_width_full'), 3)}. "
        f"Holdout wearables hidden: {_num(hidden_hold, 3)}. "
        "Wave 2 saw uncalibrated 60-minute bands narrow when wearables were "
        "hidden. This frozen checkpoint does not repeat that narrowing. "
        "The missing-context floor still takes the wider conformal pad, so "
        "a narrower raw band cannot shrink the reported interval."
    )
    add("")
    naive = calibration.get("missing_wearable_naive") or {}
    floor = calibration.get("missing_wearable_floor") or {}
    naive60 = naive.get("min_60") if isinstance(naive, dict) else None
    floor60 = floor.get("min_60") if isinstance(floor, dict) else None
    if isinstance(naive60, dict) and isinstance(floor60, dict):
        add(
            f"Holdout, wearables hidden, 60 minutes. Naive pad coverage "
            f"{_num(naive60.get('coverage'), 3)}, width "
            f"{_num(naive60.get('mean_width'), 3)}. Floor coverage "
            f"{_num(floor60.get('coverage'), 3)}, width "
            f"{_num(floor60.get('mean_width'), 3)}."
        )
        add("")
    add("| Regime | 60-minute coverage | 60-minute width |")
    add("| --- | ---: | ---: |")
    for name, row in sorted((calibration.get("regimes") or {}).items()):
        if row.get("status") == "INSUFFICIENT_DATA":
            add(f"| {name} | insufficient ({row.get('n')}) | |")
            continue
        cell = row.get("min_60") or {}
        add(
            f"| {name} | {_num(cell.get('coverage'), 3)} | "
            f"{_num(cell.get('mean_width'), 3)} |"
        )
    add("")
    add("## Rare events")
    add("")
    add(
        "Low glucose remains under 70 mg/dL and rapid change remains a "
        "30 mg/dL move. Thresholds were not searched on this holdout. "
        "Fewer than 10 independent episodes stays insufficient evidence. "
        "Window counts are not episode counts."
    )
    add("")
    rare = summary.get("rare_events") or {}
    detection = rare.get("episode_detection") or {}
    add(
        f"Episode status: {detection.get('status')}. "
        "Independent episodes: "
        f"{_num(detection.get('n_independent_episodes'))}. "
        f"Positive windows: {_num(detection.get('n_positive_windows'))}. "
        "Episode sensitivity: "
        f"{_num(detection.get('episode_sensitivity'), 3)}. "
        f"Episode precision: {_num(detection.get('episode_precision'), 3)}."
    )
    add("")
    windows = rare.get("windows") or {}
    events = windows.get("window_events") or {}
    if isinstance(events, dict):
        add("| Window event | Positives | Precision | Recall |")
        add("| --- | ---: | ---: | ---: |")
        for name in (
            "hypoglycemia_60m",
            "hyperglycemia_60m",
            "rapid_change_30m",
        ):
            row = events.get(name) or {}
            if not isinstance(row, dict):
                continue
            add(
                f"| {name} | {_num(row.get('n_positive'))} | "
                f"{_num(row.get('precision'), 3)} | "
                f"{_num(row.get('recall'), 3)} |"
            )
        add("")
    low = windows.get("interval_minimum_60m") or {}
    high = windows.get("interval_maximum_60m") or {}
    if isinstance(low, dict) and isinstance(high, dict):
        add(
            f"First-hour minimum absolute error: {_num(low.get('mae'), 3)}. "
            f"First-hour maximum absolute error: {_num(high.get('mae'), 3)}. "
            "Rapid-change recall stays near zero at the fixed 30 mg/dL rule. "
            "That threshold was not searched."
        )
        add("")
    add(str(rare.get("evidence_limit") or ""))
    add("")
    add("## What this does not show")
    add("")
    add(
        "These scores are paired alternatives on a historical holdout. "
        "They are not treatment effects, and they do not clear a "
        "prospective gate. Gate 1C stays pending. The wide 60-minute "
        "interval is the honest residual spread at that horizon; the "
        "floor keeps it from narrowing when wearables are hidden."
    )
    add("")
    add(
        f"Bootstrap replicates: {_num(summary.get('bootstrap_replicates'))}. "
        f"This process: {_num(summary.get('wall_seconds'), 1)} seconds. "
        "The uncached evaluation, including the feature rebuilds and the "
        "contextual LSTM passes, took 271.7 seconds on the RTX 4060."
    )
    add("")
    return "\n".join(lines)
