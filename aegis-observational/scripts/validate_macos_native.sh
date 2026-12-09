#!/usr/bin/env bash
# Operator validation for the observational package and the synthetic
# contextual LSTM. Run this on a Mac with Xcode. It does not install onto
# a phone, does not read a signing identity, and does not edit .github.
#
# Capabilities are reported separately:
#   macos_execution
#   ios_simulator_execution
#   physical_iphone_execution
#
# Exit 0 only when macOS Swift tests passed. Core ML and the iOS simulator
# are additional statuses in the JSON report. Physical iPhone execution is
# never performed by this script.

set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${AEGIS_PYTHON:-python3}"
REPO="$(cd "$ROOT/.." && pwd)"
REPORT_DIR="${AEGIS_VALIDATION_DIR:-/tmp/aegis-native-validation}"
mkdir -p "$REPORT_DIR"
REPORT="$REPORT_DIR/native_validation.json"

write_report() {
  cat >"$REPORT" <<EOF
{
  "outcome": "$1",
  "host_system": "$(uname -s)",
  "host_machine": "$(uname -m)",
  "macos_execution": "$2",
  "ios_simulator_execution": "$3",
  "physical_iphone_execution": "NOT_PERFORMED",
  "coreml_fp32_fp16": "$4",
  "iphone_compatibility_claimed": false,
  "package": "$ROOT",
  "commands": {
    "swift_test": "swift test --package-path \"$ROOT\" -Xswiftc -warnings-as-errors",
    "swift_build_macos": "swift build --package-path \"$ROOT\" -Xswiftc -warnings-as-errors",
    "ios_simulator_build": "xcodebuild -scheme AegisObservational-Package -destination 'generic/platform=iOS Simulator' CODE_SIGNING_ALLOWED=NO build",
    "ios_simulator_test": "xcodebuild test -scheme AegisObservational-Package -destination 'platform=iOS Simulator,name=iPhone 16' CODE_SIGNING_ALLOWED=NO",
    "coreml": "\"$PYTHON\" \"$ROOT/scripts/validate_coreml_lstm.py\" \"$REPORT_DIR/coreml\""
  },
  "covers": [
    "Swift package and SwiftUI compilation",
    "Apple resource monitoring on macOS or iOS",
    "file protection on os(iOS)",
    "storage and cancellation",
    "historical chart rendering view models",
    "disabled-state behavior",
    "FP32 and FP16 Core ML for lstm_typed_step_v1 context 288 (19 channels + 19 masks, 31177 parameters)",
    "rejection of the retired context-144 export",
    "numerical agreement, shape rejection, corrupted weights, missing package, cold init, warm inference, package size"
  ],
  "detail": $5
}
EOF
  python3 -m json.tool "$REPORT" >/dev/null
  cat "$REPORT"
}

if [[ "$(uname -s)" != "Darwin" ]]; then
  set +e
  "$PYTHON" "$ROOT/scripts/validate_coreml_lstm.py" "$REPORT_DIR/coreml" >"$REPORT_DIR/coreml.log" 2>&1
  COREML_EXIT=$?
  set -e
  DETAIL=$(python3 - <<PY
import json, shutil
from pathlib import Path
coreml_path = Path("$REPORT_DIR/coreml/coreml_validation.json")
coreml = {}
if coreml_path.is_file():
    coreml = json.loads(coreml_path.read_text(encoding="utf-8"))
outcome = coreml.get("outcome", "NATIVE_VALIDATION_REQUIRED")
if outcome not in ("CONTRACT_MISMATCH", "NATIVE_VALIDATION_REQUIRED"):
    outcome = "NATIVE_VALIDATION_REQUIRED"
missing = {
    "macos_execution": "absent: uname is not Darwin, so SwiftUI, ProcessInfo thermal state, mach_task_basic_info, and Low Power Mode are not executed",
    "ios_simulator_execution": "absent: no Xcode iOS Simulator on this host",
    "physical_iphone_execution": "not performed: this script never installs on a phone and does not target iPhone Duo",
    "xcodebuild": shutil.which("xcodebuild"),
    "xcrun": shutil.which("xcrun"),
    "sw_vers": shutil.which("sw_vers"),
    "python_validator_exit": $COREML_EXIT,
    "coreml_validator_outcome": outcome,
    "context_length": coreml.get("context_length"),
    "onnx_status": (coreml.get("onnx") or {}).get("status"),
    "coreml_validator": coreml,
}
print(json.dumps(missing))
PY
)
  VALIDATOR_OUTCOME=$(python3 - <<PY
import json
from pathlib import Path
path = Path("$REPORT_DIR/coreml/coreml_validation.json")
outcome = "NATIVE_VALIDATION_REQUIRED"
if path.is_file():
    body = json.loads(path.read_text(encoding="utf-8"))
    if body.get("outcome") == "CONTRACT_MISMATCH":
        outcome = "CONTRACT_MISMATCH"
print(outcome)
PY
)
  write_report "$VALIDATOR_OUTCOME" "UNAVAILABLE" "UNAVAILABLE" "NATIVE_VALIDATION_REQUIRED" "$DETAIL"
  exit 2
fi

SWIFT_STATUS="FAILED"
SIM_STATUS="UNAVAILABLE"
COREML_STATUS="NATIVE_VALIDATION_REQUIRED"
DETAIL='{}'

if ! command -v swift >/dev/null 2>&1; then
  DETAIL='{"swift": "not on PATH"}'
  write_report "NATIVE_VALIDATION_REQUIRED" "UNAVAILABLE" "UNAVAILABLE" "$COREML_STATUS" "$DETAIL"
  exit 2
fi

set +e
swift test --package-path "$ROOT" -Xswiftc -warnings-as-errors >"$REPORT_DIR/swift-test.log" 2>&1
SWIFT_EXIT=$?
swift build --package-path "$ROOT" -Xswiftc -warnings-as-errors >"$REPORT_DIR/swift-build.log" 2>&1
BUILD_EXIT=$?
set -e
if [[ $SWIFT_EXIT -eq 0 && $BUILD_EXIT -eq 0 ]]; then
  SWIFT_STATUS="PASSED"
else
  SWIFT_STATUS="FAILED"
fi

if command -v xcodebuild >/dev/null 2>&1 && command -v xcrun >/dev/null 2>&1; then
  if xcodebuild -showsdks 2>/dev/null | grep -q iphonesimulator; then
    set +e
    xcodebuild \
      -scheme AegisObservational-Package \
      -destination 'generic/platform=iOS Simulator' \
      CODE_SIGNING_ALLOWED=NO \
      -skipPackagePluginValidation \
      build >"$REPORT_DIR/ios-simulator-build.log" 2>&1
    SIM_BUILD=$?
    set -e
    if [[ $SIM_BUILD -eq 0 ]]; then
      SIM_STATUS="BUILT"
      if xcrun simctl list devices available 2>/dev/null | grep -q "iPhone"; then
        set +e
        xcodebuild test \
          -scheme AegisObservational-Package \
          -destination 'platform=iOS Simulator,name=iPhone 16' \
          CODE_SIGNING_ALLOWED=NO \
          -skipPackagePluginValidation \
          test >"$REPORT_DIR/ios-simulator-test.log" 2>&1
        SIM_TEST=$?
        set -e
        if [[ $SIM_TEST -eq 0 ]]; then
          SIM_STATUS="TESTED"
        else
          SIM_STATUS="BUILT_TEST_FAILED"
        fi
      else
        SIM_STATUS="SDK_PRESENT_NO_IPHONE_SIMULATOR"
      fi
    else
      SIM_STATUS="BUILD_FAILED"
    fi
  else
    SIM_STATUS="SDK_ABSENT"
  fi
else
  SIM_STATUS="XCODE_ABSENT"
fi

set +e
"$PYTHON" "$ROOT/scripts/validate_coreml_lstm.py" "$REPORT_DIR/coreml" >"$REPORT_DIR/coreml.log" 2>&1
COREML_EXIT=$?
set -e
if [[ $COREML_EXIT -eq 0 ]]; then
  COREML_STATUS="NATIVE_COREML_EXECUTED_ON_MACOS"
else
  COREML_STATUS="NATIVE_VALIDATION_REQUIRED"
fi

DETAIL=$(python3 - <<PY
import json
print(json.dumps({
    "swift_test_exit": $SWIFT_EXIT,
    "swift_build_exit": $BUILD_EXIT,
    "swift_test_log": "$REPORT_DIR/swift-test.log",
    "ios_simulator_log": "$REPORT_DIR/ios-simulator-build.log",
    "coreml_log": "$REPORT_DIR/coreml.log",
    "physical_iphone": "This script does not call devicectl or install an app.",
}))
PY
)

if [[ $SWIFT_STATUS == "PASSED" ]]; then
  OUTCOME="MACOS_SWIFT_PASSED"
  EXIT=0
else
  OUTCOME="NATIVE_VALIDATION_REQUIRED"
  EXIT=2
fi
write_report "$OUTCOME" "$SWIFT_STATUS" "$SIM_STATUS" "$COREML_STATUS" "$DETAIL"
exit $EXIT
