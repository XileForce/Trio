#!/usr/bin/env bash
# Reproducible synthetic Apple-native validation; no device installation.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(cd "$ROOT/.." && pwd)"
PYTHON="${AEGIS_PYTHON:-python3}"
BASE="${AEGIS_VALIDATION_DIR:-$HOME/aegis-native-validation}"
mkdir -p "$BASE" || exit 1
BASE="$(cd "$BASE" && pwd)" || exit 1
REPORT_DIR="$(mktemp -d "$BASE/run.XXXXXXXX")" || exit 1
REVISION="$(git -C "$REPO" rev-parse HEAD)" || exit 1
git -C "$REPO" status --porcelain >"$REPORT_DIR/source_status.log"
git -C "$REPO" diff --binary HEAD >"$REPORT_DIR/source_diff.patch"
printf 'Validation run: %s\n' "$REPORT_DIR"

# complete_validation_disposition and APPLE_NATIVE_VALIDATION_BLOCKED_BY_HOST
# are emitted by the report writer after all independent checks.
run_step() {
  local name="$1" rc start
  shift
  start=$SECONDS
  if "$@" >"$REPORT_DIR/$name.log" 2>&1; then rc=0; else rc=$?; fi
  printf '%s\t%s\t%s\n' "$name" "$rc" "$((SECONDS - start))" >>"$REPORT_DIR/steps.tsv"
}

run_simulator() (
  cd "$ROOT" && xcodebuild -scheme AegisObservational-Package \
    -derivedDataPath "${AEGIS_SIM_DERIVED_DATA:-$REPORT_DIR/simulator-derived}" \
    CODE_SIGNING_ALLOWED=NO SWIFT_TREAT_WARNINGS_AS_ERRORS=YES -skipPackagePluginValidation "$@"
)

: >"$REPORT_DIR/steps.tsv"
SIM_UDID=""
if [[ "$(uname -s)" == "Darwin" ]]; then
  run_step obs-swift-test swift test --package-path "$ROOT" -Xswiftc -warnings-as-errors
  run_step tel-swift-test swift test --package-path "$REPO/aegis-telemetry" -Xswiftc -warnings-as-errors
  run_step synth-harness swift run --package-path "$ROOT" AegisSyntheticHarness \
    --fixtures-dir "$ROOT/Tests/Fixtures" --out-dir "$REPORT_DIR/synthetic_archive" --reps 50
  run_step archive "$PYTHON" "$ROOT/scripts/native_validation_report.py" archive "$REPORT_DIR"
fi
run_step coreml "$PYTHON" "$ROOT/scripts/validate_coreml_lstm.py" "$REPORT_DIR/coreml"

if [[ "$(uname -s)" == "Darwin" ]] && command -v xcodebuild >/dev/null && command -v xcrun >/dev/null; then
  run_step simulator-sdks xcodebuild -showsdks
  if grep -q iphonesimulator "$REPORT_DIR/simulator-sdks.log"; then
    run_step ios-simulator-build run_simulator -destination 'generic/platform=iOS Simulator' build
    run_step simulator-destinations run_simulator -showdestinations
    run_step simulator-devices xcrun simctl list devices available -j
    SIM_UDID="$("$PYTHON" "$ROOT/scripts/native_validation_report.py" simulator "$REPORT_DIR")"
    if [[ -n "$SIM_UDID" ]]; then
      run_step ios-simulator-test run_simulator -destination "platform=iOS Simulator,id=$SIM_UDID" \
        -parallel-testing-enabled NO -resultBundlePath "$REPORT_DIR/simulator.xcresult" test
    fi
  fi
fi

"$PYTHON" "$ROOT/scripts/native_validation_report.py" report "$REPORT_DIR" "$REVISION" "$SIM_UDID"
