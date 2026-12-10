"""Content checks and final report for the synthetic native handoff."""
from __future__ import annotations

import json
import math
import platform
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "aegis-research"))


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_archive(run: Path) -> dict:
    from ml_research.manifest import sha256_file
    from ml_research.phase121.shadow_archive import (
        SHADOW_ARCHIVE_SCHEMA_V2, reconcile_archive_with_outcomes, verify_shadow_archive,
    )

    archive = run / "synthetic_archive"
    manifest = read(archive / "archive_manifest.json")
    require(manifest["schema_version"] == SHADOW_ARCHIVE_SCHEMA_V2, "Expected v2 archive")
    full_id, short_id = "synthetic_representative_ensemble_v1", "synthetic_short_horizon_v1"
    records = verify_shadow_archive(archive, max_records=3, allowed_model_identities={full_id, short_id})
    expected = {
        "swift_synth_001": (full_id, range(5, 241, 5), 48, 1800000000),
        "swift_synth_002": (full_id, range(5, 241, 5), 24, 1800000300),
        "swift_synth_003": (short_id, [30, 60], 2, 1800000600),
    }
    require({r["record_id"] for r in records} == expected.keys(), "Unexpected archive inventory")
    fixtures = ROOT / "Tests/Fixtures"
    fixture = fixtures / "representative_trajectory_ensemble_v1.json"
    fixture_sha = sha256_file(fixture)
    require(fixture_sha == read(fixtures / "lightweight_fixtures_manifest_v1.json")["files"][fixture.name]["sha256"],
            "Python reference fixture checksum mismatch")
    cases = read(fixture)["cases"]
    counts = {}
    max_gap = 0.0
    targets = set()
    for record in records:
        rid = record["record_id"]
        identity, horizons, available, origin = expected[rid]
        require(record["model_identity"] == identity and record["origin_utc"] == origin
                and record["evidence_classification"] == "synthetic_fixture"
                and record["freeze_receipt_sha256"] == fixture_sha
                and record["supported_horizons_min"] == list(horizons),
                f"{rid}: wrong record identity, provenance or horizons")
        require(not any(s["available"] for s in record["native_trio_scenarios"].values()),
                f"{rid}: unexpected native scenario")
        expected_available = {f"{h}m" for h in list(horizons)[:available]}
        actual = {k for k, v in record["forecast_availability"].items() if v}
        require(actual == record["uncertainty"].keys() == expected_available,
                f"{rid}: wrong availability/uncertainty")
        counts[rid] = available
        for h in horizons:
            targets.add(origin + h * 60)
            key = f"{h}m"
            point = record["ml_forecasts"][key]
            if key not in actual:
                require(point is None, f"{rid}/{key}: missing point must stay null")
                continue
            reference = cases[h // 5 - 1]["expected"]
            bounds = record["uncertainty"][key]
            max_gap = max(max_gap, abs(point - reference["point"]),
                          abs(bounds["low"] - reference["q05"]),
                          abs(bounds["high"] - reference["q95"]),
                          abs(bounds["point"] - reference["point"]))
    require(max_gap == 0, f"Tree parity requires exact equality; max gap {max_gap}")
    events = sorted(targets)
    reconciliation = reconcile_archive_with_outcomes(
        archive, {"event_utc": events, "available_utc": [t + 1 for t in events],
                  "glucose_mgdl": [120.0] * len(events)}, source_id="synthetic_constant_120",
    )
    require(reconciliation["n_records"] == 3 and reconciliation["n_scored_predictions"] == 74
            and reconciliation["trajectory_status_counts"]["complete"] == 3
            and reconciliation["prospective_claim_permitted"] is False
            and sha256_file(archive / "shadow_forecasts.jsonl") == manifest["archive_sha256"],
            "Synthetic reconciliation count or archive integrity changed")
    lines = (run / "synth-harness.log").read_text(encoding="utf-8").splitlines()
    summary = json.loads(next(line for line in reversed(lines) if line.startswith("{")))
    require(summary["status"] == "OK" and summary["record_count"] == 3
            and summary["archive_sha256"] == manifest["archive_sha256"]
            and summary["method_c_synthetic_valid"] == 48, "Invalid synthetic harness summary")
    points = [case["expected"]["point"] for case in cases]
    expected_method_c = {
        "err_hat": [4.5] * 48, "half_width": [6.75] * 48,
        "low": [p - 6.75 for p in points], "high": [p + 6.75 for p in points],
    }
    method_c_gaps = [
        abs(a - b) for k, reference in expected_method_c.items()
        for a, b in zip(summary[f"method_c_{k}"], reference, strict=True)
    ]
    require(all(math.isfinite(gap) and gap <= 1e-12 for gap in method_c_gaps), "Method C arithmetic mismatch")
    return {"evidence_classification": "synthetic_fixture", "manifest": manifest, "forecast_counts": counts,
            "tree_max_abs_vs_python": max_gap, "method_c_max_abs_vs_python": max(method_c_gaps),
            "scored_predictions": reconciliation["n_scored_predictions"], "harness": summary}


def simulator(run: Path) -> str:
    if not all((run / name).is_file() for name in ("simulator-destinations.log", "simulator-devices.log")):
        return ""
    destinations = (run / "simulator-destinations.log").read_text().split("Ineligible destinations")[0]
    available = set(re.findall(r"platform:iOS Simulator[^\n]*?id:([0-9A-Fa-f-]{36})", destinations))
    try:
        groups = read(run / "simulator-devices.log")["devices"]
    except (ValueError, KeyError):
        return ""
    devices = [d for runtime, values in groups.items() if ".iOS-" in runtime for d in values
               if d["isAvailable"] and d["udid"] in available]
    devices.sort(key=lambda d: (d["state"] != "Booted", not d["name"].startswith("iPhone")))
    return devices[0]["udid"] if devices else ""


def write_report(run: Path, revision: str, udid: str) -> int:
    from validate_coreml_lstm import verify_validation_report

    steps = {}
    for line in (run / "steps.tsv").read_text().splitlines():
        name, exit_code, seconds = line.split("\t")
        steps[name] = {"exit": int(exit_code), "wall_seconds": int(seconds), "log": f"{name}.log"}

    def status(*names: str) -> str:
        if not all(name in steps for name in names):
            return "UNAVAILABLE"
        return "PASSED" if all(steps[name]["exit"] == 0 for name in names) else "FAILED"

    darwin = platform.system() == "Darwin"
    capabilities = {
        "macos_observational_swift_tests": status("obs-swift-test"),
        "macos_telemetry_swift_tests": status("tel-swift-test"),
        "synthetic_harness_and_archive": status("synth-harness", "archive"),
        "coreml_conversion_and_inference": status("coreml") if darwin else "HOST_GATED",
        "ios_simulator_build": status("ios-simulator-build"),
        "ios_simulator_test": status("ios-simulator-test"),
    }
    evidence_errors = {}
    if darwin and capabilities["coreml_conversion_and_inference"] == "PASSED":
        try:
            verify_validation_report(run / "coreml")
        except (ValueError, TypeError, OSError, KeyError) as exc:
            evidence_errors["coreml"] = str(exc)
            capabilities["coreml_conversion_and_inference"] = "FAILED"
    all_ok = all(value == "PASSED" for value in capabilities.values())
    report = {
        "complete_validation_disposition": (
            "COMPLETE_VALIDATION_PASSED" if all_ok else "INCOMPLETE_OR_FAILED_VALIDATION"
            if darwin else "APPLE_NATIVE_VALIDATION_BLOCKED_BY_HOST"
        ),
        "source_revision": revision, "validation_run_id": run.name,
        "source_dirty": bool((run / "source_status.log").read_text().strip()),
        "host_system": platform.system(), "host_machine": platform.machine(), "python": platform.python_version(),
        "capabilities": capabilities, "steps": steps, "evidence_errors": evidence_errors,
        "ios_simulator_udid": udid or None, "physical_iphone_execution": "NOT_PERFORMED",
        "iphone_compatibility_claimed": False, "ane_execution_claimed": False,
    }
    body = json.dumps(report, indent=2, sort_keys=True) + "\n"
    (run / "native_validation.json").write_text(body, encoding="utf-8")
    print(body, end="")
    return 0 if all_ok else 1 if darwin else 2


if __name__ == "__main__":
    command, path, *args = sys.argv[1:]
    run_dir = Path(path)
    if command == "archive":
        body = json.dumps(verify_archive(run_dir), indent=2, allow_nan=False) + "\n"
        (run_dir / "archive_validation.json").write_text(body, encoding="utf-8")
        print(body, end="")
    elif command == "simulator":
        print(simulator(run_dir))
    elif command == "report":
        raise SystemExit(write_report(run_dir, *args))
