# Phase 1.23A — Apple Validation Handoff Corrections

**Phase:** 1.23A (`aegis` branch, baseline `6e7defc7060fa3636ac377092d124619c03d6b12`)  
**Status:** Bounded corrections complete; Apple-native runtime execution remains `APPLE_NATIVE_VALIDATION_BLOCKED_BY_HOST`.

## 1. Bounded Corrections Implemented

1. **Strict Cached Evaluation Integrity ([new_export_eval.py](file:///C:/Github/Trio/aegis-research/ml_research/phase120/new_export_eval.py)):**
   - Removed all fabricated `origins` (`np.arange`) and `bg_now` (`120.0`) fallbacks from `--mode evaluate-cached`.
   - Requires `targets_48.npz` (`targets_48`, `origins`, `bg_now`) and `targets_48_manifest.json` (`targets_sha256`, `origins_sha256`, `bg_now_sha256`, `freeze_receipt_sha256`, `evaluation_protocol_id`, `evidence_classification`).
   - Verifies embedded prediction `origins` against `targets_48.npz` and verifies `intervals_48.npz` (`intervals_48_sha256`) and `Method_C_uncertainty_48.npz` (`method_c_sha256`).
   - Distinguishes `COMPLETE_VERIFIED_BUNDLE` from `PARTIAL_LEGACY_EVIDENCE`, reusing `_compute_full_scorecard()` with `fits=0`, `recalibrations=0`, `inference_calls=0`.
2. **Archive Outcome Eligibility ([shadow_archive.py](file:///C:/Github/Trio/aegis-research/ml_research/phase121/shadow_archive.py)):**
   - Rejects `available_utc < event_utc` and never silently substitutes `event_utc` when `available_utc` is absent (`availability_provenance: "unverified_availability_absent"`, `matched_available_utc: null`).
   - Separates `outcome_status` (maturity) from `forecast_available` and records `scored_prediction` / `n_scored_predictions` so unavailable forecast cells are never counted as scored predictions.
3. **Complete Synthetic Method C Validation ([MethodCReliability.swift](file:///C:/Github/Trio/aegis-observational/Sources/AegisObservationalCore/MethodCReliability.swift)):**
   - Made `forecastComponentIDs` and `normalizationID` required parameters on `predictUncertainty(...)`.
   - Added `MethodCReliabilityError.invalidCoefficients` for empty/mismatched/non-finite/negative coefficient arrays.
   - Preserves valid finite `pointForecast` independently when uncertainty cannot be computed, and checks finiteness on `errHat`, `halfWidth`, `low`, and `high` before setting `validMask[h] = true`.
4. **Fail-Closed Mac Handoff ([validate_macos_native.sh](file:///C:/Github/Trio/aegis-observational/scripts/validate_macos_native.sh)):**
   - Cleans stale files in `$REPORT_DIR`, discovers available iPhone simulator UDIDs dynamically via `xcrun simctl list devices available -j`, and executes all 6 checks (`macos_observational_swift_tests`, `macos_telemetry_swift_tests`, `synthetic_harness_and_archive`, `coreml_conversion_and_inference`, `ios_simulator_build`, `ios_simulator_test`).
   - Emits `complete_validation_disposition`: `APPLE_NATIVE_VALIDATION_BLOCKED_BY_HOST` (exit `2`) on non-Darwin hosts, `COMPLETE_VALIDATION_PASSED` (exit `0`) only if all 6 checks pass with fresh artifacts, and `INCOMPLETE_OR_FAILED_VALIDATION` (exit `1`) otherwise.

## 2. Reproducible Synthetic-Only Apple Handoff Specification

- **Revision:** Branch `aegis` (post-`6e7defc7060fa3636ac377092d124619c03d6b12` Phase 1.23A commit).
- **Required Synthetic Fixtures:** `aegis-observational/Tests/Fixtures/` (zero PHI, zero personalized weights).
- **Python Dependencies (macOS Core ML validator):** Python `>=3.10`, `numpy`, `torch`, `coremltools`, `onnx`.
- **Entry Point:**
  ```bash
  bash aegis-observational/scripts/validate_macos_native.sh
  ```
- **Expected Report & Tolerances:** JSON written to `${AEGIS_VALIDATION_DIR:-/tmp/aegis-native-validation}/native_validation.json` with `complete_validation_disposition`, per-capability `capabilities`, `exit_codes`, `toolchain`, `logs` (`obs-swift-test.log`, `tel-swift-test.log`, `synth-harness.log`, `coreml.log`, `ios-simulator-build.log`, `ios-simulator-test.log`), `ane_execution_claimed: false`, and `iphone_compatibility_claimed: false`. Core ML FP32/FP16 parity tolerances are enforced inside `validate_coreml_lstm.py`.

## 3. Validation Results & Final Statuses

| Check | Result |
|---|---|
| Ruff (`ruff format --check` & `ruff check aegis-research`) | `10 files already formatted`, `All checks passed!` |
| Full Python test suite (`pytest -q aegis-research/tests`) | `443` passed, `5` skipped, `0` failed |
| `aegis-observational` Swift tests (WSL2) | `88` passed, `0` failed |
| `aegis-telemetry` Swift tests (WSL2) | `3` passed, `0` failed |
| iOS cross-compilation (`AegisObservationalCore`, `arm64-apple-ios`) | `exit 0` (`3.86s`, `iphoneos27.3`) |
| Gate 1A (`ml_research.phase16.gate1a.execute_gate1a()`) | `overall_status: PASS` |
| Production Trio isolation (`git diff main --name-only -- Trio/ LoopKit/ TrioTests/ .github/`) | Empty (zero files modified) |

- **Existing glucose portfolio:** `RETAINED` | **New training / Model promotion / Production changes:** `NONE`
- **Apple-native runtime:** `APPLE_NATIVE_VALIDATION_BLOCKED_BY_HOST` (awaiting external macOS + Xcode + Core ML + iOS Simulator evidence)
- **Gate 1C:** `PROSPECTIVE_VALIDATION_PENDING` | **Real Trio complementarity:** `NOT_MEASURED` | **Treatment:** `PROHIBITED`
