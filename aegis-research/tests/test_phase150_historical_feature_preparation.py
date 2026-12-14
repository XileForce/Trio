"""Phase 1.50: Native historical feature prep & causality differential tests."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.phase17.neural_data import (
    apply_channel_stats,
    observation_mask,
    pack_typed,
)
from ml_research.phase17.typed_channels import channel_names_for, roles_for
from ml_research.phase18.masking import mask_unobserved_treatments
from ml_research.phase18.sequence_builder import IndexedSequenceBuilder
from ml_research.phase129.reference_kit_builder import (
    EXTENDED_72_FEATURE_NAMES,
    RESIDUAL_46_FEATURE_NAMES,
    SHORT_44_FEATURE_NAMES,
    _empty_tables,
)
from ml_research.phase147.run_owner_authorized_parity import (
    evaluate_preprocessing_acceptance,
)

UNSUPPORTED_RAW_TREATMENT_FEATURES = frozenset(
    {
        "iob_u",
        "insulin_activity_u_min",
        "cob_g",
        "carb_activity_g_min",
        "est_bgi_5m",
        "est_bgi_15m",
        "est_bgi_30m",
        "est_bgi_60m",
        "est_pkpd_delta_15m",
        "est_pkpd_delta_30m",
        "est_pkpd_delta_60m",
        "basal_u_30m",
        "basal_u_2h",
        "basal_u_6h",
        "bolus_u_30m",
        "bolus_u_2h",
        "bolus_u_6h",
        "mins_since_last_bolus",
        "carbs_g_1h",
        "carbs_g_3h",
        "carbs_g_6h",
        "fat_g_3h",
        "protein_g_3h",
        "mins_since_last_carb",
        "insulin_coverage_code",
    }
)


def _parity_binary() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    pkg = repo_root / "aegis-offline-parity"
    subprocess.run(
        ["swift", "build", "--package-path", str(pkg)],
        check=True,
        capture_output=True,
        text=True,
    )
    res = subprocess.run(
        ["swift", "build", "--package-path", str(pkg), "--show-bin-path"],
        check=True,
        capture_output=True,
        text=True,
    )
    exe = Path(res.stdout.strip()) / "aegis-offline-parity"
    assert exe.is_file()
    return exe


def _synthetic_historical_tables(
    base_ts: int = 1_800_000_000,
) -> dict[str, Any]:
    tbl = _empty_tables()
    cgm_rows = []
    # 20 CGM points with a 2.5h gap before index 10 to exercise warmup/TZ shift
    for i in range(20):
        ev = (
            (base_ts - 18_000 + i * 300)
            if i < 10
            else (base_ts - 3_000 + (i - 10) * 300)
        )
        avail = ev + (900 if i == 18 else 15)  # i==18 delayed arrival
        tz_shift = i == 12
        cgm_rows.append(
            {
                "event_utc": ev,
                "event_end_utc": ev,
                "hk_creation_utc": avail,
                "record_created_utc": avail,
                "first_observed_utc": avail,
                "available_utc": avail,
                "availability_source": "synthetic",
                "availability_confidence": "high",
                "availability_assumption": "synthetic",
                "record_revision": 1,
                "creation_delay_sec": avail - ev,
                "glucose_mgdl": 115.0 + float(i * 2.5),
                "source_name": "synthetic_cgm",
                "source_priority": 1,
                "local_hour": (10.0 + i * 5.0 / 60.0) % 24.0,
                "day_of_week": 3,
                "utc_offset_min": -480 if i < 12 else -420,
                "is_tz_shift": tz_shift,
                "prev_gap_sec": 300,
                "is_sensor_gap": False,
                "is_post_gap_warmup": False,
                "is_anomalous_jump": False,
            }
        )
    # Duplicate/revision at index 14: lower source_priority wins
    rev = dict(cgm_rows[14])
    rev["available_utc"] = rev["event_utc"] + 30
    rev["glucose_mgdl"] = 148.0
    rev["source_priority"] = 0
    rev["record_revision"] = 2
    cgm_rows.append(rev)
    cgm_rows.sort(key=lambda row: (row["event_utc"], -row["source_priority"]))

    for r in cgm_rows:
        for k in tbl["cgm"]:
            tbl["cgm"][k].append(r[k])
            tbl["cgm_canonical"][k].append(r[k])
        for k in tbl["cgm_raw"]:
            tbl["cgm_raw"][k].append(r[k])

    wear_rows = [
        (
            "HKQuantityTypeIdentifierHeartRate",
            base_ts - 600,
            base_ts - 600,
            base_ts - 550,
            74.0,
            "",
        ),
        (
            "HKQuantityTypeIdentifierHeartRate",
            base_ts - 180,
            base_ts - 180,
            base_ts - 150,
            78.0,
            "",
        ),
        (
            "HKQuantityTypeIdentifierActiveEnergyBurned",
            base_ts - 300,
            base_ts,
            base_ts - 10,
            12.5,
            "",
        ),
        (
            "HKQuantityTypeIdentifierStepCount",
            base_ts - 300,
            base_ts,
            base_ts - 10,
            0.0,
            "",
        ),
        (
            "HKQuantityTypeIdentifierAppleExerciseTime",
            base_ts - 900,
            base_ts - 300,
            base_ts - 10,
            10.0,
            "",
        ),
        (
            "HKQuantityTypeIdentifierHeartRateVariabilitySDNN",
            base_ts - 3600,
            base_ts - 3600,
            base_ts - 3500,
            42.0,
            "",
        ),
        (
            "HKQuantityTypeIdentifierRestingHeartRate",
            base_ts - 7200,
            base_ts - 7200,
            base_ts - 7100,
            58.0,
            "",
        ),
        (
            "HKCategoryTypeIdentifierSleepAnalysis",
            base_ts - 14400,
            base_ts - 7200,
            base_ts - 7000,
            0.0,
            "AsleepCore",
        ),
        # Duplicate sleep interval should be deduplicated
        (
            "HKCategoryTypeIdentifierSleepAnalysis",
            base_ts - 14400,
            base_ts - 7200,
            base_ts - 7000,
            0.0,
            "AsleepCore",
        ),
    ]
    wear_rows.sort(key=lambda item: item[1])
    for rtype, s, e, av, val, cat in wear_rows:
        row = {
            "record_type": rtype,
            "start_utc": s,
            "end_utc": e,
            "event_end_utc": e,
            "hk_creation_utc": av,
            "record_created_utc": av,
            "first_observed_utc": av,
            "available_utc": av,
            "availability_source": "synthetic",
            "availability_confidence": "high",
            "availability_assumption": "synthetic",
            "record_revision": 1,
            "value": val,
            "category": cat,
            "source_name": "synthetic_watch",
        }
        for k in tbl["wearables"]:
            tbl["wearables"][k].append(row[k])

    work_row = {
        "start_utc": base_ts - 1200,
        "end_utc": base_ts + 600,  # active workout at base_ts
        "event_end_utc": base_ts + 600,
        "hk_creation_utc": base_ts - 1150,
        "record_created_utc": base_ts - 1150,
        "first_observed_utc": base_ts - 1150,
        "available_utc": base_ts - 1150,
        "availability_source": "synthetic",
        "availability_confidence": "high",
        "availability_assumption": "synthetic",
        "record_revision": 1,
        "activity_type": "Running",
        "duration_min": 30.0,
        "total_kcal": 180.0,
        "source_name": "synthetic_watch",
    }
    for k in tbl["workouts"]:
        tbl["workouts"][k].append(work_row[k])

    man_row = {
        "event_utc": base_ts - 1800,
        "logged_utc": base_ts - 1750,
        "available_utc": base_ts - 1750,
        "tag": "high_fat_meal",
        "value": 1.0,
        "confirmed_state": "confirmed",
        "is_retrospective_entry": False,
    }
    for k in tbl["manual_context"]:
        tbl["manual_context"][k].append(man_row[k])

    return tbl


def _to_swift_preparation(tbl: dict[str, Any]) -> dict[str, Any]:
    wear_kind_map = {
        "HKQuantityTypeIdentifierHeartRate": "hr",
        "HKQuantityTypeIdentifierActiveEnergyBurned": "energy",
        "HKQuantityTypeIdentifierStepCount": "steps",
        "HKQuantityTypeIdentifierAppleExerciseTime": "exercise",
        "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": "hrv",
        "HKQuantityTypeIdentifierRestingHeartRate": "resting",
        "HKCategoryTypeIdentifierSleepAnalysis": "sleep",
    }
    glucose = [
        {
            "event": int(ev),
            "available": int(av),
            "glucose": float(bg),
            "priority": int(pr),
            "localHour": float(lh),
            "day": int(dow),
            "timeZoneShift": bool(tz),
            "offset": int(off),
        }
        for ev, av, bg, pr, lh, dow, tz, off in zip(
            tbl["cgm_raw"]["event_utc"],
            tbl["cgm_raw"]["available_utc"],
            tbl["cgm_raw"]["glucose_mgdl"],
            tbl["cgm_raw"]["source_priority"],
            tbl["cgm_raw"]["local_hour"],
            tbl["cgm_raw"]["day_of_week"],
            tbl["cgm_raw"]["is_tz_shift"],
            tbl["cgm_raw"]["utc_offset_min"],
            strict=True,
        )
    ]
    wearables = [
        {
            "kind": wear_kind_map[rt],
            "start": int(s),
            "end": int(e),
            "available": int(av),
            "value": float(val),
            "category": str(cat),
        }
        for rt, s, e, av, val, cat in zip(
            tbl["wearables"]["record_type"],
            tbl["wearables"]["start_utc"],
            tbl["wearables"]["end_utc"],
            tbl["wearables"]["available_utc"],
            tbl["wearables"]["value"],
            tbl["wearables"]["category"],
            strict=True,
        )
    ]
    workouts = [
        {
            "kind": str(act),
            "start": int(s),
            "end": int(e),
            "available": int(av),
            "value": float(kcal),
            "category": str(act),
        }
        for s, e, av, act, kcal in zip(
            tbl["workouts"]["start_utc"],
            tbl["workouts"]["end_utc"],
            tbl["workouts"]["available_utc"],
            tbl["workouts"]["activity_type"],
            tbl["workouts"]["total_kcal"],
            strict=True,
        )
    ]
    manual = [
        {
            "kind": str(tag),
            "start": int(ev),
            "end": int(ev),
            "available": int(av),
            "value": float(val),
            "category": str(tag),
        }
        for ev, av, tag, val in zip(
            tbl["manual_context"]["event_utc"],
            tbl["manual_context"]["available_utc"],
            tbl["manual_context"]["tag"],
            tbl["manual_context"]["value"],
            strict=True,
        )
    ]
    return {
        "glucose": glucose,
        "wearables": wearables,
        "workouts": workouts,
        "manual": manual,
    }


def test_historical_feature_and_unsupported_contracts_differential() -> None:
    exe = _parity_binary()
    base_ts = 1_800_000_000
    tbl = _synthetic_historical_tables(base_ts)
    cutoffs = np.array([base_ts, base_ts - 900], dtype=np.int64)

    assert len(SHORT_44_FEATURE_NAMES) == 44
    assert len(EXTENDED_72_FEATURE_NAMES) == 72
    assert len(RESIDUAL_46_FEATURE_NAMES) == 46
    assert set(SHORT_44_FEATURE_NAMES).issubset(EXTENDED_72_FEATURE_NAMES)
    assert set(RESIDUAL_46_FEATURE_NAMES).issubset(EXTENDED_72_FEATURE_NAMES)

    mat, py_names, _ = build_feature_matrix(tbl, cutoffs, Phase1Config())
    assert list(py_names) == list(EXTENDED_72_FEATURE_NAMES)

    # Prepared conditional masking check on 72-feature matrix
    masked_py = mask_unobserved_treatments(mat.copy(), list(py_names))
    mask_rows_input = [
        [None if np.isnan(v) else float(v) for v in row] for row in mat
    ]

    with tempfile.TemporaryDirectory() as td:
        req_path = Path(td) / "prep_req.json"
        req_path.write_text(
            json.dumps(
                {
                    "preparation": _to_swift_preparation(tbl),
                    "cutoffs": cutoffs.tolist(),
                    "maskTest": {
                        "schemaIdentity": "extended_72",
                        "expectedNames": list(py_names),
                        "expectedUnits": ["unit"] * len(py_names),
                        "suppliedNames": list(py_names),
                        "rows": mask_rows_input,
                    },
                }
            ),
            encoding="utf-8",
        )
        res = subprocess.run(
            [str(exe), "--prepare-offline", str(req_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    out = json.loads(res.stdout)
    assert out["mode"] == "NATIVE_SWIFT_OFFLINE_PREPARATION"
    supported = set(out["supportedRawFeatures"])
    assert len(supported) == 47
    assert supported.isdisjoint(UNSUPPORTED_RAW_TREATMENT_FEATURES)
    assert supported | UNSUPPORTED_RAW_TREATMENT_FEATURES == set(py_names)

    for row_idx in range(len(cutoffs)):
        swift_row = out["featureRows"][row_idx]
        for col_idx, name in enumerate(py_names):
            if name in UNSUPPORTED_RAW_TREATMENT_FEATURES:
                assert name not in swift_row
                continue
            py_val = float(mat[row_idx, col_idx])
            if np.isnan(py_val):
                assert name not in swift_row, f"Expected nil for {name}"
            else:
                assert name in swift_row, f"Missing {name} in Swift row"
                assert abs(float(swift_row[name]) - py_val) <= 1e-5, name

        swift_masked = out["maskedRows"][row_idx]
        for col_idx in range(len(py_names)):
            py_m = float(masked_py[row_idx, col_idx])
            sw_m = swift_masked[col_idx]
            if np.isnan(py_m):
                assert sw_m is None
            else:
                assert sw_m is not None
                assert abs(float(sw_m) - py_m) <= 1e-9


def test_contextual_sequence_construction_and_packing_differential() -> None:
    exe = _parity_binary()
    base_ts = 1_800_000_000
    tbl = _synthetic_historical_tables(base_ts)
    cutoffs = np.array([base_ts, base_ts - 900], dtype=np.int64)

    seq = IndexedSequenceBuilder(tbl).build(
        cutoffs, contract="contextual", context_len=288
    )
    ch_names = list(channel_names_for("contextual"))
    assert len(ch_names) == 19
    assert seq.values.shape == (2, 288, 19)

    roles = roles_for(ch_names)
    name_to_idx = {n: i for i, n in enumerate(ch_names)}
    swift_roles = [
        {
            "name": r.name,
            "kind": r.kind,
            "observationPartnerIndex": (
                name_to_idx[r.observation]
                if r.observation is not None
                else None
            ),
        }
        for r in roles
    ]
    stats_list = [
        {
            "center": 100.0 if name == "glucose" else 0.0,
            "scale": 30.0 if name == "glucose" else 1.0,
            "method": "identity" if r.kind == "indicator" else "robust",
        }
        for name, r in zip(ch_names, roles, strict=True)
    ]

    py_masks = observation_mask(seq.values, roles)
    py_normed = apply_channel_stats(seq.values, py_masks, roles, stats_list)
    py_packed = pack_typed(py_normed, py_masks)
    assert py_packed.shape == (2, 288, 38)

    with tempfile.TemporaryDirectory() as td:
        req_path = Path(td) / "ctx_req.json"
        req_path.write_text(
            json.dumps(
                {
                    "preparation": _to_swift_preparation(tbl),
                    "cutoffs": cutoffs.tolist(),
                    "channelRoles": swift_roles,
                    "channelStats": stats_list,
                }
            ),
            encoding="utf-8",
        )
        res1 = subprocess.run(
            [str(exe), "--prepare-offline", str(req_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        res2 = subprocess.run(
            [str(exe), "--prepare-offline", str(req_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    assert res1.stdout == res2.stdout  # deterministic repeatability
    out = json.loads(res1.stdout)
    assert out["contextChannelNames"] == ch_names

    raw_swift = np.array(
        [
            [[np.nan if v is None else float(v) for v in row] for row in win]
            for win in out["rawContextWindows"]
        ],
        dtype=np.float64,
    )
    assert raw_swift.shape == (2, 288, 19)
    raw_py = seq.values.astype(np.float64)
    assert np.array_equal(np.isnan(raw_swift), np.isnan(raw_py))
    raw_max_diff = float(np.nanmax(np.abs(raw_swift - raw_py)))
    assert raw_max_diff <= 1e-4

    packed_swift = np.asarray(out["packedWindows"], dtype=np.float64)
    pre_acc = evaluate_preprocessing_acceptance(
        packed_swift,
        py_packed.astype(np.float64),
        expected_origins=2,
        tolerance=1e-5,
    )
    assert pre_acc["status"] == "PREPROCESSING_PARITY_PASS"
    assert pre_acc["mask_mismatches"] == 0


def test_causality_regression_python_and_swift() -> None:
    exe = _parity_binary()
    base_ts = 1_800_000_000
    cutoff = base_ts - 600
    tbl_orig = _synthetic_historical_tables(base_ts)
    tbl_mut = _synthetic_historical_tables(base_ts)

    # Mutate all future/unavailable CGM and wearable records after cutoff
    for i, (ev, av) in enumerate(
        zip(
            tbl_mut["cgm_raw"]["event_utc"],
            tbl_mut["cgm_raw"]["available_utc"],
            strict=True,
        )
    ):
        if ev > cutoff or av > cutoff or av < 0:
            tbl_mut["cgm"]["glucose_mgdl"][i] = 399.0
            tbl_mut["cgm_canonical"]["glucose_mgdl"][i] = 399.0
            tbl_mut["cgm_raw"]["glucose_mgdl"][i] = 399.0
    # Add a delayed historical record only available after cutoff
    tbl_mut["cgm_raw"]["event_utc"].append(cutoff - 120)
    tbl_mut["cgm_raw"]["available_utc"].append(cutoff + 600)
    tbl_mut["cgm_raw"]["glucose_mgdl"].append(250.0)
    tbl_mut["cgm_raw"]["source_priority"].append(0)
    tbl_mut["cgm_raw"]["local_hour"].append(12.0)
    tbl_mut["cgm_raw"]["day_of_week"].append(3)
    tbl_mut["cgm_raw"]["utc_offset_min"].append(-480)
    tbl_mut["cgm_raw"]["is_tz_shift"].append(False)
    for k in tbl_mut["cgm_raw"]:
        if len(tbl_mut["cgm_raw"][k]) < len(tbl_mut["cgm_raw"]["event_utc"]):
            tbl_mut["cgm_raw"][k].append(tbl_mut["cgm_raw"][k][-1])
    for k in tbl_mut["cgm"]:
        tbl_mut["cgm"][k].append(
            tbl_mut["cgm_raw"][k][-1]
            if k in tbl_mut["cgm_raw"]
            else tbl_mut["cgm"][k][-1]
        )
        tbl_mut["cgm_canonical"][k] = list(tbl_mut["cgm"][k])

    for i, av in enumerate(tbl_mut["wearables"]["available_utc"]):
        if av > cutoff:
            tbl_mut["wearables"]["value"][i] = 999.0

    origins = np.array([cutoff], dtype=np.int64)
    mat_o, _, _ = build_feature_matrix(tbl_orig, origins, Phase1Config())
    mat_m, _, _ = build_feature_matrix(tbl_mut, origins, Phase1Config())
    np.testing.assert_allclose(mat_o, mat_m, equal_nan=True)

    seq_o = IndexedSequenceBuilder(tbl_orig).build(
        origins, contract="contextual", context_len=288
    )
    seq_m = IndexedSequenceBuilder(tbl_mut).build(
        origins, contract="contextual", context_len=288
    )
    np.testing.assert_allclose(seq_o.values, seq_m.values, equal_nan=True)

    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "orig.json"
        p2 = Path(td) / "mut.json"
        p1.write_text(
            json.dumps(
                {
                    "preparation": _to_swift_preparation(tbl_orig),
                    "cutoffs": [cutoff],
                }
            ),
            encoding="utf-8",
        )
        p2.write_text(
            json.dumps(
                {
                    "preparation": _to_swift_preparation(tbl_mut),
                    "cutoffs": [cutoff],
                }
            ),
            encoding="utf-8",
        )
        r1 = subprocess.run(
            [str(exe), "--prepare-offline", str(p1)],
            check=True,
            capture_output=True,
            text=True,
        )
        r2 = subprocess.run(
            [str(exe), "--prepare-offline", str(p2)],
            check=True,
            capture_output=True,
            text=True,
        )
    assert json.loads(r1.stdout) == json.loads(r2.stdout)


def test_preprocessing_acceptance_enforcement() -> None:
    good = np.zeros((2, 288, 38), dtype=np.float64)
    good[:, :, 19:] = 1.0
    ok = evaluate_preprocessing_acceptance(
        good, good.copy(), expected_origins=2
    )
    assert ok["status"] == "PREPROCESSING_PARITY_PASS"
    assert ok["total_cells"] == 2 * 288 * 38

    # Reject broadcasting / shape mismatch
    bad_shape = np.zeros((1, 288, 38), dtype=np.float64)
    res_shape = evaluate_preprocessing_acceptance(
        bad_shape, good, expected_origins=2
    )
    assert res_shape["status"] == "PREPROCESSING_PARITY_FAIL"
    assert any("SHAPE_MISMATCH" in r for r in res_shape["reasons"])

    # Reject nonfinite
    bad_nan = good.copy()
    bad_nan[0, 0, 0] = np.nan
    res_nan = evaluate_preprocessing_acceptance(
        bad_nan, good, expected_origins=2
    )
    assert res_nan["status"] == "PREPROCESSING_PARITY_FAIL"
    assert "NONFINITE_SWIFT_PREPROCESSING_OUTPUT" in res_nan["reasons"]

    # Reject tolerance exceeded
    bad_tol = good.copy()
    bad_tol[0, 0, 0] = 2e-6
    res_tol = evaluate_preprocessing_acceptance(
        bad_tol, good, expected_origins=2
    )
    assert res_tol["status"] == "PREPROCESSING_PARITY_FAIL"
    assert any(
        "PREPROCESSING_TOLERANCE_EXCEEDED" in r for r in res_tol["reasons"]
    )

    # Reject mask mismatch
    bad_mask = good.copy()
    bad_mask[0, 0, 19] = 0.0
    res_mask = evaluate_preprocessing_acceptance(
        bad_mask, good, expected_origins=2
    )
    assert res_mask["status"] == "PREPROCESSING_PARITY_FAIL"
    assert any(
        "PREPROCESSING_MASK_MISMATCHES" in r for r in res_mask["reasons"]
    )
