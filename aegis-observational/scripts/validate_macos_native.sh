#!/usr/bin/env bash
# Reproducible synthetic Apple-native validation handoff for macOS + Xcode.
# Does not install onto any device, does not use signing identities, and
# does not modify production Trio.

set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(cd "$ROOT/.." && pwd)"
TELEMETRY_ROOT="$REPO/aegis-telemetry"
PYTHON="${AEGIS_PYTHON:-python3}"
REPORT_DIR="${AEGIS_VALIDATION_DIR:-/tmp/aegis-native-validation}"
rm -rf "$REPORT_DIR"
mkdir -p "$REPORT_DIR"
REPORT="$REPORT_DIR/native_validation.json"

if [[ "$(uname -s)" != "Darwin" ]]; then
  set +e
  "$PYTHON" "$ROOT/scripts/validate_coreml_lstm.py" "$REPORT_DIR/coreml" >"$REPORT_DIR/coreml.log" 2>&1
  COREML_EXIT=$?
  set -e
  "$PYTHON" - <<PY
import json, platform, shutil
from pathlib import Path

rep = {
    "complete_validation_disposition": "APPLE_NATIVE_VALIDATION_BLOCKED_BY_HOST",
    "host_system": platform.system(),
    "host_machine": platform.machine(),
    "macos_observational_swift_tests": "UNAVAILABLE",
    "macos_telemetry_swift_tests": "UNAVAILABLE",
    "synthetic_harness_and_archive": "UNAVAILABLE",
    "coreml_conversion_and_inference": "HOST_GATED",
    "ios_simulator_build": "UNAVAILABLE",
    "ios_simulator_test": "UNAVAILABLE",
    "physical_iphone_execution": "NOT_PERFORMED",
    "iphone_compatibility_claimed": False,
    "ane_execution_claimed": False,
    "toolchain": {
        "xcodebuild": shutil.which("xcodebuild"),
        "xcrun": shutil.which("xcrun"),
        "sw_vers": shutil.which("sw_vers"),
        "python": platform.python_version(),
    },
    "coreml_probe_exit": $COREML_EXIT,
    "logs": {"coreml": "$REPORT_DIR/coreml.log"},
}
p = Path("$REPORT")
p.write_text(json.dumps(rep, indent=2, sort_keys=True), encoding="utf-8")
print(p.read_text(encoding="utf-8"))
PY
  exit 2
fi

run_step() {
  local log_file="$1"
  shift
  set +e
  "$@" >"$log_file" 2>&1
  local rc=$?
  set -e
  return $rc
}

# 1. macOS observational Swift tests
run_step "$REPORT_DIR/obs-swift-test.log" \
  swift test --package-path "$ROOT" -Xswiftc -warnings-as-errors
OBS_TEST_EXIT=$?

# 2. macOS telemetry Swift tests
run_step "$REPORT_DIR/tel-swift-test.log" \
  swift test --package-path "$TELEMETRY_ROOT" -Xswiftc -warnings-as-errors
TEL_TEST_EXIT=$?

# 3. Synthetic harness + archive v2 generation
run_step "$REPORT_DIR/synth-harness.log" \
  swift run --package-path "$ROOT" AegisSyntheticHarness \
  --fixtures-dir "$ROOT/Tests/Fixtures" \
  --out-dir "$REPORT_DIR/synthetic_archive" --reps 25
HARNESS_EXIT=$?

# 4. Core ML conversion & synthetic LSTM parity
run_step "$REPORT_DIR/coreml.log" \
  "$PYTHON" "$ROOT/scripts/validate_coreml_lstm.py" "$REPORT_DIR/coreml"
COREML_EXIT=$?

# 5. iOS Simulator build (explicit working directory)
SIM_BUILD_EXIT=127
SIM_TEST_EXIT=127
SIM_UDID=""
if command -v xcodebuild >/dev/null 2>&1 && command -v xcrun >/dev/null 2>&1; then
  if xcodebuild -showsdks 2>/dev/null | grep -q iphonesimulator; then
    set +e
    (
      cd "$ROOT" && xcodebuild \
        -scheme AegisObservational-Package \
        -destination 'generic/platform=iOS Simulator' \
        CODE_SIGNING_ALLOWED=NO \
        -skipPackagePluginValidation \
        build
    ) >"$REPORT_DIR/ios-simulator-build.log" 2>&1
    SIM_BUILD_EXIT=$?
    set -e
    if [[ $SIM_BUILD_EXIT -eq 0 ]]; then
      SIM_UDID=$("$PYTHON" - <<'PY'
import json, subprocess
try:
    raw = subprocess.check_output(
        ["xcrun", "simctl", "list", "devices", "available", "-j"],
        text=True,
    )
    data = json.loads(raw)
    for rt, devs in sorted(data.get("devices", {}).items(), reverse=True):
        if "iOS" not in rt:
            continue
        for d in devs:
            if d.get("isAvailable") and "iPhone" in d.get("name", ""):
                print(d["udid"])
                raise SystemExit(0)
except Exception:
    pass
PY
)
      if [[ -n "$SIM_UDID" ]]; then
        set +e
        (
          cd "$ROOT" && xcodebuild \
            -scheme AegisObservational-Package \
            -destination "platform=iOS Simulator,id=$SIM_UDID" \
            CODE_SIGNING_ALLOWED=NO \
            -skipPackagePluginValidation \
            test
        ) >"$REPORT_DIR/ios-simulator-test.log" 2>&1
        SIM_TEST_EXIT=$?
        set -e
      fi
    fi
  fi
fi

"$PYTHON" - <<PY
import json, platform, subprocess
from pathlib import Path

def _cmd(args):
    try:
        return subprocess.check_output(args, text=True).strip()
    except Exception:
        return None

arch_ok = (
    Path("$REPORT_DIR/synthetic_archive/shadow_forecasts.jsonl").is_file()
    and Path("$REPORT_DIR/synthetic_archive/archive_manifest.json").is_file()
)
coreml_json = Path("$REPORT_DIR/coreml/coreml_validation.json")
coreml_ok = ($COREML_EXIT == 0) and coreml_json.is_file()

statuses = {
    "macos_observational_swift_tests": "PASSED" if $OBS_TEST_EXIT == 0 else "FAILED",
    "macos_telemetry_swift_tests": "PASSED" if $TEL_TEST_EXIT == 0 else "FAILED",
    "synthetic_harness_and_archive": (
        "PASSED" if ($HARNESS_EXIT == 0 and arch_ok) else "FAILED"
    ),
    "coreml_conversion_and_inference": "PASSED" if coreml_ok else "FAILED",
    "ios_simulator_build": "PASSED" if $SIM_BUILD_EXIT == 0 else "FAILED",
    "ios_simulator_test": (
        "PASSED"
        if $SIM_TEST_EXIT == 0
        else ("UNAVAILABLE_NO_SIMULATOR" if not "$SIM_UDID" else "FAILED")
    ),
}
all_ok = all(v == "PASSED" for v in statuses.values())
rep = {
    "complete_validation_disposition": (
        "COMPLETE_VALIDATION_PASSED"
        if all_ok
        else "INCOMPLETE_OR_FAILED_VALIDATION"
    ),
    "host_system": platform.system(),
    "host_machine": platform.machine(),
    "capabilities": statuses,
    "physical_iphone_execution": "NOT_PERFORMED",
    "iphone_compatibility_claimed": False,
    "ane_execution_claimed": False,
    "discovered_simulator_udid": "$SIM_UDID" or None,
    "toolchain": {
        "swift": _cmd(["swift", "--version"]),
        "xcode": _cmd(["xcodebuild", "-version"]),
        "sw_vers": _cmd(["sw_vers"]),
        "python": platform.python_version(),
    },
    "exit_codes": {
        "macos_observational_swift_tests": $OBS_TEST_EXIT,
        "macos_telemetry_swift_tests": $TEL_TEST_EXIT,
        "synthetic_harness_and_archive": $HARNESS_EXIT,
        "coreml_conversion_and_inference": $COREML_EXIT,
        "ios_simulator_build": $SIM_BUILD_EXIT,
        "ios_simulator_test": $SIM_TEST_EXIT,
    },
    "logs": {
        "obs_swift_test": "$REPORT_DIR/obs-swift-test.log",
        "tel_swift_test": "$REPORT_DIR/tel-swift-test.log",
        "synth_harness": "$REPORT_DIR/synth-harness.log",
        "coreml": "$REPORT_DIR/coreml.log",
        "ios_sim_build": "$REPORT_DIR/ios-simulator-build.log",
        "ios_sim_test": "$REPORT_DIR/ios-simulator-test.log",
    },
}
Path("$REPORT").write_text(json.dumps(rep, indent=2, sort_keys=True), encoding="utf-8")
print(json.dumps(rep, indent=2, sort_keys=True))
raise SystemExit(0 if all_ok else 1)
PY
