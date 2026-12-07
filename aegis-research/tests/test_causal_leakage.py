"""Mandatory bi-temporal causal leakage test suite (Phase 1)."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.ingest import ingest_export, load_processed_tables
from ml_research.pkpd import fit_pkpd_parameters, insulin_curve_point
from ml_research.synthetic import generate_synthetic_export_xml


def _make_base_tables(tmp_path: Path) -> tuple[dict, np.ndarray, Phase1Config]:
    xml_path = tmp_path / "export.xml"
    manual_csv = tmp_path / "manual_context.csv"
    out_dir = tmp_path / "processed"
    generate_synthetic_export_xml(
        xml_path, days=5, seed=99, manual_csv_path=manual_csv
    )
    cfg = Phase1Config()
    ingest_export(xml_path, out_dir, cfg, manual_csv_path=manual_csv)
    tables = load_processed_tables(out_dir)
    # Pick a cutoff t roughly in the middle of the 5-day window
    cgm_events = tables["cgm"]["event_utc"]
    t_mid = int(cgm_events[len(cgm_events) // 2])
    return tables, np.array([t_mid], dtype=np.int64), cfg


def test_trio_lyumjev_curve_boundary_values() -> None:
    """Verify Trio exponential curve integral & boundaries."""
    iob0, act0 = insulin_curve_point(0.0, peak_min=55.0, dia_min=360.0)
    assert iob0 == 1.0 and act0 == 0.0
    iob_end, act_end = insulin_curve_point(360.0, peak_min=55.0, dia_min=360.0)
    assert iob_end == 0.0 and act_end == 0.0
    iob_55, act_55 = insulin_curve_point(55.0, peak_min=55.0, dia_min=360.0)
    assert 0.5 < iob_55 < 0.9
    assert act_55 > 0.0


def test_future_glucose_spike_does_not_leak(tmp_path: Path) -> None:
    """Perturbing CGM after cutoff t must leave X(t) bit-for-bit identical."""
    tables, cutoffs, cfg = _make_base_tables(tmp_path)
    t = int(cutoffs[0])
    x_base, _, _ = build_feature_matrix(tables, cutoffs, cfg)

    perturbed = copy.deepcopy(tables)
    for idx, ev in enumerate(perturbed["cgm"]["event_utc"]):
        if ev > t:
            perturbed["cgm"]["glucose_mgdl"][idx] = 399.0
    x_pert, _, _ = build_feature_matrix(perturbed, cutoffs, cfg)

    assert np.array_equal(x_base, x_pert, equal_nan=True)


def test_future_bolus_and_meal_do_not_leak(tmp_path: Path) -> None:
    """Injecting large bolus/meal at t+1s must leave X(t) bit-for-bit equal."""
    tables, cutoffs, cfg = _make_base_tables(tmp_path)
    t = int(cutoffs[0])
    x_base, _, _ = build_feature_matrix(tables, cutoffs, cfg)

    perturbed = copy.deepcopy(tables)
    perturbed["insulin"]["start_utc"].append(t + 1)
    perturbed["insulin"]["end_utc"].append(t + 1)
    perturbed["insulin"]["hk_creation_utc"].append(t + 1)
    perturbed["insulin"]["available_utc"].append(t + 1)
    perturbed["insulin"]["units"].append(12.0)
    perturbed["insulin"]["delivery_reason"].append("bolus")
    perturbed["insulin"]["insulin_type"].append("Lyumjev")
    perturbed["insulin"]["scheduled_basal_rate_u_hr"].append(float("nan"))
    perturbed["insulin"]["source_name"].append("Trio")

    perturbed["meals"]["event_utc"].append(t + 1)
    perturbed["meals"]["hk_creation_utc"].append(t + 1)
    perturbed["meals"]["available_utc"].append(t + 1)
    perturbed["meals"]["nutrient_type"].append("carbs_g")
    perturbed["meals"]["grams"].append(95.0)
    perturbed["meals"]["source_name"].append("Trio")

    x_pert, _, _ = build_feature_matrix(perturbed, cutoffs, cfg)
    assert np.array_equal(x_base, x_pert, equal_nan=True)


def test_active_interval_truncation_never_leaks_end_totals(
    tmp_path: Path,
) -> None:
    """Post-cutoff workout/basal extension with same pre-t rate must match."""
    tables, cutoffs, cfg = _make_base_tables(tmp_path)
    t = int(cutoffs[0])

    # Case A: active workout [t-15m, t+15m] (200 kcal -> 100 kcal before t)
    t_a = copy.deepcopy(tables)
    t_a["workouts"]["start_utc"].append(t - 900)
    t_a["workouts"]["end_utc"].append(t + 900)
    t_a["workouts"]["hk_creation_utc"].append(t - 900)
    t_a["workouts"]["available_utc"].append(t - 900)
    t_a["workouts"]["activity_type"].append("HKWorkoutActivityTypeRunning")
    t_a["workouts"]["duration_min"].append(30.0)
    t_a["workouts"]["total_kcal"].append(200.0)
    t_a["workouts"]["source_name"].append("<Owner>'s Apple Watch")
    (
        t_a["workouts"]["start_utc"],
        t_a["workouts"]["end_utc"],
        t_a["workouts"]["hk_creation_utc"],
        t_a["workouts"]["available_utc"],
        t_a["workouts"]["activity_type"],
        t_a["workouts"]["duration_min"],
        t_a["workouts"]["total_kcal"],
        t_a["workouts"]["source_name"],
    ) = map(
        list,
        zip(
            *sorted(
                zip(
                    t_a["workouts"]["start_utc"],
                    t_a["workouts"]["end_utc"],
                    t_a["workouts"]["hk_creation_utc"],
                    t_a["workouts"]["available_utc"],
                    t_a["workouts"]["activity_type"],
                    t_a["workouts"]["duration_min"],
                    t_a["workouts"]["total_kcal"],
                    t_a["workouts"]["source_name"],
                )
            )
        ),
    )

    # Case B: [t-15m, t+45m] (400 kcal -> identical 100 kcal before t!)
    t_b = copy.deepcopy(t_a)
    for idx, st in enumerate(t_b["workouts"]["start_utc"]):
        if st == t - 900:
            t_b["workouts"]["end_utc"][idx] = t + 2700
            t_b["workouts"]["duration_min"][idx] = 60.0
            t_b["workouts"]["total_kcal"][idx] = 400.0

    x_a, names, _ = build_feature_matrix(t_a, cutoffs, cfg)
    x_b, _, _ = build_feature_matrix(t_b, cutoffs, cfg)
    idx_wk = names.index("workout_kcal_so_far")
    assert x_a[0, idx_wk] == 100.0
    assert np.array_equal(x_a, x_b, equal_nan=True)


def test_retroactively_available_records_excluded_at_cutoff(
    tmp_path: Path,
) -> None:
    """Records with event_utc < t but available_utc > t must be invisible."""
    tables, cutoffs, cfg = _make_base_tables(tmp_path)
    t = int(cutoffs[0])
    x_base, _, _ = build_feature_matrix(tables, cutoffs, cfg)

    perturbed = copy.deepcopy(tables)
    # Retroactive manual context logged 30s after t
    perturbed["manual_context"]["event_utc"].append(t - 600)
    perturbed["manual_context"]["logged_utc"].append(t + 30)
    perturbed["manual_context"]["available_utc"].append(t + 30)
    perturbed["manual_context"]["tag"].append("alcohol")
    perturbed["manual_context"]["value"].append(1.0)

    # Retroactive meal logged 30s after t
    perturbed["meals"]["event_utc"].append(t - 600)
    perturbed["meals"]["hk_creation_utc"].append(t + 30)
    perturbed["meals"]["available_utc"].append(t + 30)
    perturbed["meals"]["nutrient_type"].append("carbs_g")
    perturbed["meals"]["grams"].append(70.0)
    perturbed["meals"]["source_name"].append("Trio")

    # Sort meals by event_utc
    order = sorted(
        range(len(perturbed["meals"]["event_utc"])),
        key=lambda k: perturbed["meals"]["event_utc"][k],
    )
    for col in perturbed["meals"]:
        perturbed["meals"][col] = [perturbed["meals"][col][k] for k in order]

    x_pert, _, _ = build_feature_matrix(perturbed, cutoffs, cfg)
    assert np.array_equal(x_base, x_pert, equal_nan=True)


def test_missing_insulin_never_zero_filled_and_pkpd_fit_isolated(
    tmp_path: Path,
) -> None:
    """Missing insulin must stay NaN; train PK/PD fit ignores future."""
    tables, cutoffs, cfg = _make_base_tables(tmp_path)
    no_ins = copy.deepcopy(tables)
    for col in no_ins["insulin"]:
        no_ins["insulin"][col] = []

    x_no_ins, names, group_map = build_feature_matrix(no_ins, cutoffs, cfg)
    cov_idx = names.index("insulin_coverage_code")
    assert x_no_ins[0, cov_idx] == 0.0
    for idx in group_map["insulin_raw"]:
        assert np.isnan(x_no_ins[0, idx])
    iob_idx = names.index("iob_u")
    assert np.isnan(x_no_ins[0, iob_idx])

    # PK/PD fit on train subset must ignore future insulin after train[-1]
    cgm_ev = np.asarray(tables["cgm"]["event_utc"][:100], dtype=np.int64)
    cgm_v = np.asarray(tables["cgm"]["glucose_mgdl"][:100], dtype=np.float64)
    p1 = fit_pkpd_parameters(
        cgm_ev[:80],
        cgm_v[:80],
        cgm_v[6:86],
        tables["insulin"],
        tables["meals"],
        cfg,
    )
    fut_ins = copy.deepcopy(tables)
    fut_ins["insulin"]["start_utc"].append(int(cgm_ev[79]) + 3600)
    fut_ins["insulin"]["end_utc"].append(int(cgm_ev[79]) + 3600)
    fut_ins["insulin"]["hk_creation_utc"].append(int(cgm_ev[79]) + 3600)
    fut_ins["insulin"]["available_utc"].append(int(cgm_ev[79]) + 3600)
    fut_ins["insulin"]["units"].append(25.0)
    fut_ins["insulin"]["delivery_reason"].append("bolus")
    fut_ins["insulin"]["insulin_type"].append("Lyumjev")
    fut_ins["insulin"]["scheduled_basal_rate_u_hr"].append(9.5)
    fut_ins["insulin"]["source_name"].append("Trio")
    p2 = fit_pkpd_parameters(
        cgm_ev[:80],
        cgm_v[:80],
        cgm_v[6:86],
        fut_ins["insulin"],
        fut_ins["meals"],
        cfg,
    )
    assert p1 == p2


def test_apple_exercise_time_causality_and_truncation(tmp_path: Path) -> None:
    """ExerciseTime must respect available_utc <= t and truncate at t."""
    tables, cutoffs, cfg = _make_base_tables(tmp_path)
    t = int(cutoffs[0])

    # Case A: active 20-min exercise interval [t-600, t+600] -> 10 min elapsed
    t_a = copy.deepcopy(tables)
    t_a["wearables"]["record_type"].append(
        "HKQuantityTypeIdentifierAppleExerciseTime"
    )
    t_a["wearables"]["start_utc"].append(t - 600)
    t_a["wearables"]["end_utc"].append(t + 600)
    t_a["wearables"]["hk_creation_utc"].append(t - 600)
    t_a["wearables"]["available_utc"].append(t - 600)
    t_a["wearables"]["value"].append(20.0)
    t_a["wearables"]["category"].append("")
    t_a["wearables"]["source_name"].append("<Owner>'s Apple Watch")
    order = sorted(
        range(len(t_a["wearables"]["start_utc"])),
        key=lambda k: (
            t_a["wearables"]["start_utc"][k],
            t_a["wearables"]["record_type"][k],
        ),
    )
    for col in t_a["wearables"]:
        t_a["wearables"][col] = [t_a["wearables"][col][k] for k in order]

    # Case B: add future/retroactive AppleExerciseTime after t
    t_b = copy.deepcopy(t_a)
    t_b["wearables"]["record_type"].append(
        "HKQuantityTypeIdentifierAppleExerciseTime"
    )
    t_b["wearables"]["start_utc"].append(t - 300)
    t_b["wearables"]["end_utc"].append(t)
    t_b["wearables"]["hk_creation_utc"].append(t + 30)
    t_b["wearables"]["available_utc"].append(t + 30)
    t_b["wearables"]["value"].append(5.0)
    t_b["wearables"]["category"].append("")
    t_b["wearables"]["source_name"].append("<Owner>'s Apple Watch")
    order_b = sorted(
        range(len(t_b["wearables"]["start_utc"])),
        key=lambda k: (
            t_b["wearables"]["start_utc"][k],
            t_b["wearables"]["record_type"][k],
        ),
    )
    for col in t_b["wearables"]:
        t_b["wearables"][col] = [t_b["wearables"][col][k] for k in order_b]

    x_a, names, _ = build_feature_matrix(t_a, cutoffs, cfg)
    x_b, _, _ = build_feature_matrix(t_b, cutoffs, cfg)
    ex_idx = names.index("exercise_mins_30m")
    assert x_a[0, ex_idx] == 10.0
    assert np.array_equal(x_a, x_b, equal_nan=True)
