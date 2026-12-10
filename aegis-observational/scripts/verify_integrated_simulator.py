"""Independently verify simulator results and v2 archive generations."""
import argparse
import json
import math
import statistics
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "aegis-research"))

from native_validation_report import read, require

IDENTITY = "synthetic_tree_lstm_ensemble_v1"
HORIZONS = list(range(5, 241, 5))


def validate(output, fixtures):
    from ml_research.manifest import sha256_file
    from ml_research.phase121.shadow_archive import (
        merge_archive_generation, reconcile_archive_with_outcomes, verify_shadow_archive,
    )

    tree_fixture = fixtures / "representative_trajectory_ensemble_v1.json"
    tree = read(tree_fixture)["cases"]
    native = next(case for case in read(fixtures / "context.json") if case["id"] == "fully_observed")
    tree_sha = sha256_file(tree_fixture)
    runs = read(output / "runs.json")
    expected_names = {"forecast", "diagnostics", "missing-context", "unavailable", "invalid", "interrupted",
                      "storage-failure"}
    require(set(runs) == expected_names and len({r["process"] for r in runs.values()}) == 7,
            "Expected seven distinct launched simulator processes")
    evidence = {}
    max_diff = {"point": 0.0, "low": 0.0, "high": 0.0}
    for name, (scenario, has_forecast, archives, status) in {
        "forecast": ("ordinary", True, 1, "FP32 inference available"),
        "diagnostics": ("ordinary", True, 2, "FP32 inference available"),
        "missing-context": ("missingContext", False, 1, "Missing context"),
        "unavailable": ("unavailableModel", False, 1, "Model unavailable"),
        "invalid": ("invalidArtifact", False, 1, "Invalid artifact rejected"),
        "storage-failure": ("storageFailure", True, 0, "FP32 inference available"),
    }.items():
        result = read(output / name / f"result-{scenario}.json")["result"]
        require(result["scenario"] == scenario and result["contextStatus"] == status and
                result["missingContextCells"] == (5472 if scenario == "missingContext" else 0) and
                result["contextIdentity"] == "lstm_typed_step_v1" and
                result["treeIdentity"] == "synthetic_representative_ensemble_v1", f"{name}: component identity")
        require(result["tree"] == [row["expected"]["point"] for row in tree] and
                [f["horizon"] for f in result["forecasts"]] == HORIZONS, f"{name}: component parity")
        history = result["observationHistory"]
        require([cell["minute"] for cell in history] == list(range(-180, 1, 30)) and
                [cell["glucoseMgDl"] for cell in history] ==
                [113, 116, 110, 104, 107, 103, tree[0]["features"][0]], f"{name}: display observation history")
        generations = sorted((output / name / "archives").glob("*"))
        require(len(generations) == archives and all(g.is_dir() and not g.name.startswith(".") for g in generations),
                f"{name}: generation inventory")
        require(result["archiveStatus"] == ("Archive checksums verified" if archives else
                "Research storage failed; no archive published"), f"{name}: export state")
        digests = []
        for generation in generations:
            record, = verify_shadow_archive(generation, allowed_model_identities={IDENTITY})
            manifest_path = generation / "archive_manifest.json"
            forecast_path = generation / "shadow_forecasts.jsonl"
            before = (sha256_file(manifest_path), sha256_file(forecast_path))
            manifest = read(manifest_path)
            require(manifest["schema_version"] == "aegis_shadow_archive_v2" and
                    manifest["snapshot_id"] == generation.name and record["record_id"].startswith(f"sim-synthetic-{scenario}-") and
                    record["supported_horizons_min"] == HORIZONS and record["forecast_units"] == "mg/dL" and
                    record["evidence_classification"] == "synthetic_fixture" and
                    record["feature_contract_id"] == "synthetic_affine_context288_v1" and
                    record["calibration_identity"] == "synthetic_plus2_methodc_v1" and
                    record["component_identities"] == {"lgbm": result["treeIdentity"], "lstm": result["contextIdentity"]} and
                    record["synthetic_lstm_weight_sha256"] == read(fixtures / "fp32.manifest.json")["synthetic_weight_sha256"] and
                    record["freeze_receipt_sha256"] == tree_sha and record["native_trio_scenarios"] == {} and
                    not any("outcome" in key for key in record), f"{name}: record contract")
            uuid.UUID(record["record_id"].removeprefix(f"sim-synthetic-{scenario}-"))
            digests.append({"archive_sha256": manifest["archive_sha256"], "record_digests": manifest["record_digests"]})
            for index, horizon in enumerate(HORIZONS):
                key = f"{horizon}m"
                cell = result["forecasts"][index]
                actual = record["ml_forecasts"][key]
                require(record["forecast_availability"][key] is has_forecast, f"{name}/{key}: availability")
                if has_forecast:
                    tree_point = tree[index]["expected"]["point"]
                    lstm = 110 + 12 * native["expected"][3 * index + 1]
                    point = 0.75 * tree_point + 0.25 * lstm + 2
                    half = (3 + 0.125 * abs(lstm - tree_point)) * 1.5
                    interval = record["uncertainty"][key]
                    require(interval["low"] <= actual == interval["point"] <= interval["high"],
                            f"{name}/{key}: invalid interval")
                    require(all(abs(interval[k] - cell[k]) < 1e-10 for k in ("low", "point", "high")),
                            f"{name}/{key}: display/archive mismatch")
                    for field, reference in {"point": point, "low": point - half, "high": point + half}.items():
                        max_diff[field] = max(max_diff[field], abs(interval[field] - reference))
                else:
                    require(actual is None and key not in record["uncertainty"] and cell.get("point") is None and
                            cell.get("low") is None and cell.get("high") is None, f"{name}/{key}: missingness")
            if has_forecast:
                times = [record["origin_utc"] + 60 * horizon for horizon in HORIZONS]
                outcome = reconcile_archive_with_outcomes(generation, {"event_utc": times,
                    "available_utc": [t + 1 for t in times], "glucose_mgdl": [120.0] * 48},
                    source_id="phase125_separate_synthetic_constant_120")
                require(outcome["n_scored_predictions"] == 48 and not outcome["prospective_claim_permitted"],
                        "Separate synthetic outcome reconciliation")
            require(before == (sha256_file(manifest_path), sha256_file(forecast_path)), "Archive mutated by reconciliation")
        require(result.get("archiveSHA256") in [r["archive_sha256"] for r in digests] if archives else
                result.get("archiveSHA256") is None, f"{name}: reported digest")
        evidence[name] = {"available_cells": 48 if has_forecast else 0,
                          "uncertainty_cells": 48 if has_forecast else 0, "archives": digests,
                          "context_status": status, "archive_status": result["archiveStatus"]}
    ordinary = output / "forecast" / "archives"
    for file in ordinary.glob("*/*"):
        require(file.read_bytes() == (output / "diagnostics" / "archives" / file.relative_to(ordinary)).read_bytes(),
                "Original generation changed after a later app export")
    first, = ordinary.iterdir()
    regenerated, = (g for g in (output / "diagnostics" / "archives").iterdir() if g.name != first.name)
    replay, = (output / "diagnostics" / "reexports").iterdir()
    original_record, = verify_shadow_archive(first)
    new_record, = verify_shadow_archive(regenerated)
    replay_record, = verify_shadow_archive(replay)
    require(original_record["record_id"] != new_record["record_id"] and original_record == replay_record and
            (first / "shadow_forecasts.jsonl").read_bytes() == (replay / "shadow_forecasts.jsonl").read_bytes(),
            "Independent and repeated archive identities")
    merge_root = output / "phase128-python-merged"
    merged = merge_archive_generation(merge_root, first, [new_record, replay_record],
                                      snapshot_id="phase128_synthetic_replay", compress=False)
    require(len(verify_shadow_archive(Path(merged["generation_dir"]))) == 2, "Python replay de-duplication")
    try:
        merge_archive_generation(merge_root, first,
            [original_record | {"inference_perf_ms": original_record["inference_perf_ms"] + 1}],
            snapshot_id="phase128_conflict_must_fail", compress=False)
    except ValueError as exc:
        require("Conflicting duplicate record_id" in str(exc), "Expected identity conflict")
    else:
        raise RuntimeError("Conflicting duplicate record unexpectedly merged")
    interrupted = output / "interrupted"
    require(sorted(p.name for p in interrupted.iterdir()) == ["interrupted.txt"] and
            (interrupted / "interrupted.txt").read_text() == "Interrupted; no archive published",
            "Interruption left persisted output")
    require(max_diff["point"] <= 0.003 and max(max_diff["low"], max_diff["high"]) <= 0.00525,
            "Integrated fixture comparison failed")
    report = read(output / "forecast" / "result-ordinary.json")
    structural = report.get("structural")
    offline = report.get("offline")
    offline_kit = fixtures / "phase130_v2"
    fixture_path = offline_kit / "integration.json" if offline is not None else fixtures / "native_contract_phase128_v1.json"
    structural_archive_count = 0
    if fixture_path.is_file():
        require(structural and structural["fixtureSHA256"] == sha256_file(fixture_path) and
                structural["repetitions"] == 20 and structural["maxDifferences"]["packed"] == 0,
                "Measured structural app verification unavailable")
        fixture = read(fixture_path)
        origins = fixture.get("integratedOrigins", [fixture["cutoffs"][i] for i in (0, 3, 5)])
        snapshots = list((output / "forecast" / "structural-archives").iterdir())
        require(len(snapshots) == 63, "Structural snapshot repetitions")
        for snapshot in snapshots:
            record, = verify_shadow_archive(snapshot, allowed_model_identities={"synthetic_structural_equal_v1"})
            index = origins.index(record["origin_utc"])
            require(record["freeze_receipt_sha256"] == structural["fixtureSHA256"] and
                    record["supported_horizons_min"] == HORIZONS and record["evidence_classification"] == "synthetic_fixture",
                    "Structural provenance")
            for step, horizon in enumerate(HORIZONS):
                key = f"{horizon}m"
                point = fixture["corrected"][index][step]
                actual = record["ml_forecasts"][key]
                if point is None:
                    require(actual is None and key not in record["uncertainty"], "Structural archive missingness")
                else:
                    require(abs(actual - point) <= fixture["tolerance"]["arithmetic"] and
                            all(abs(record["uncertainty"][key][side] - fixture[expected][index][step]) <=
                                fixture["tolerance"]["arithmetic"] for side, expected in
                                (("low", "methodLow"), ("high", "methodHigh"))), "Structural archive parity")
            structural_archive_count += 1
    short_count = 0
    if offline is not None:
        expected = {"synthetic_short_30_v2_frozen_phase1_3", "synthetic_short_60_v2_frozen_phase1_3"}
        seen = set()
        require(len(offline["coverage"]["raw"]) == 47 and len(offline["coverage"]["preparedConditional"]) == 23,
                "Phase 1.30 offline coverage")
        for snapshot in (output / "forecast" / "short-archives").iterdir():
            record, = verify_shadow_archive(snapshot, allowed_model_identities=expected)
            rid = record["record_id"]
            require(rid not in seen and record["feature_contract_id"] == "phase129_short44" and
                    record["freeze_receipt_sha256"] == sha256_file(offline_kit / "models.json"),
                    "Short archive identity")
            seen.add(rid)
            short_count += 1
        require(short_count == 129, "Short horizon archive sweep")
    parity = report["parity"]
    cases = {case["id"] for case in read(fixtures / "context.json")}
    precision_summary = {}
    for precision, limit in {"fp32": 0.001, "fp16": 0.05}.items():
        rows = {key.split("/")[1]: value for key, value in parity.items() if key.startswith(f"{precision}/")}
        require(set(rows) == cases and all(0 <= r["meanAbs"] <= r["maxAbs"] <= limit for r in rows.values()),
                f"Swift Core ML {precision}: incomplete parity")
        precision_summary[precision] = {"max_abs": max(r["maxAbs"] for r in rows.values()),
                                        "mean_abs": statistics.mean(r["meanAbs"] for r in rows.values())}
    samples = report["warmSamples"]
    require(len(samples) == 30, "Warm repetition count")
    timing = {}
    for key in ("preprocessing_ms", "tree_ms", "lstm_ms", "ensemble_uncertainty_ms", "serialization_ms", "complete_ms"):
        values = sorted(s[key] for s in samples)
        require(all(math.isfinite(v) and v >= 0 for v in values), f"Invalid timing {key}")
        timing[key] = {"median": statistics.median(values), "p95": values[math.ceil(0.95 * len(values)) - 1]}
    return {"status": "SIMULATOR_SYNTHETIC_PASS", "runs": runs, "scenarios": evidence,
            "interruption": "Verified no archive published", "archive_reexport_immutable": True,
            "archive_identity": {"independent_distinct": True, "repeat_bytes_unchanged": True,
                                 "python_merged_record_count": 2, "conflicting_duplicate_rejected": True},
            "structural_verification": structural,
            "structural_archives_verified": structural_archive_count,
            "offline_verification": offline, "short_archives_verified": short_count,
            "reference_max_abs_mgdl": max_diff, "swift_coreml": precision_summary, "swift_coreml_cases": parity,
            "initialization_ms": report["initialization"], "first_workflow_ms": report["result"]["timings"],
            "warm_repetitions": len(samples), "warm_ms": timing,
            "memory_before_bytes": report["memoryBefore"], "memory_after_bytes": report["memoryAfter"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator_output", type=Path)
    parser.add_argument("fixtures", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.simulator_output, args.fixtures), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
