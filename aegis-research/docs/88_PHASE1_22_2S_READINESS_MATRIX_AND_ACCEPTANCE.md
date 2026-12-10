# Phase 1.22 & 2S — Native Readiness Matrix & Final Acceptance

**Phase:** 1.22 & 2S (`aegis` branch, baseline `36cb55114e5689190f5161b3b38af64dafc69816`)

## 1. Native Platform Readiness Matrix (Section 21)

| # | Capability / Platform Dimension | Measured Status | Evidence & Notes |
|---:|---|---|---|
| 1 | Python reference inference | **VERIFIED** | `phase19_baseline_epoch` + `new_export_eval`; warm single-origin median `30.113 ms`, batch-32 median `41.096 ms` |
| 2 | Linux Swift synthetic inference | **VERIFIED** | `AegisSyntheticHarness` (`CompiledLightweightModel` x3) in WSL2; warm single-origin median `0.541 ms`, 48-step batch `26.642 ms`, `85` `aegis-observational` tests pass |
| 3 | iOS-target compilation (`arm64-apple-ios`) | **VERIFIED (CROSS-COMPILE)** | `swift build --build-system native --swift-sdk darwin --triple arm64-apple-ios` exits `0` for `AegisObservationalCore`, `AegisObservationalHarness`, and `aegis-telemetry` against `iphoneos27.3` |
| 4 | macOS-native compilation (`arm64-apple-macosx`) | **VERIFIED (CROSS-COMPILE)** | `swift build --build-system native --swift-sdk darwin --triple arm64-apple-macosx --target AegisObservationalCore` exits `0` |
| 5 | Apple-native inference (ANE / CPU / GPU) | **HOST_GATED** | `APPLE_NATIVE_VALIDATION_BLOCKED_BY_HOST` (no macOS host, Xcode, or Apple runtime) |
| 6 | Core ML numerical parity (`.mlpackage`) | **HOST_GATED** | `APPLE_NATIVE_VALIDATION_BLOCKED_BY_HOST` (requires macOS `coremltools` / Core ML runtime) |
| 7 | Swift-to-Python archive parity | **VERIFIED** | `aegis_shadow_archive_v2` emitted by Swift `AegisSyntheticHarness`, verified & 48-step reconciled in Python (`0.0` mg/dL max diff vs fixture) |
| 8 | Disconnected physical-device validation | **NOT_PERFORMED** | No disconnected iPhone test device connected; battery/thermal unmeasured |
| 9 | Personal observational study authorization | **NOT_AUTHORIZED** | Gate 1C `PROSPECTIVE_VALIDATION_PENDING`; treatment & live collection prohibited |

## 2. External Apple Validation Requirements (Section 22)

To advance beyond `APPLE_NATIVE_VALIDATION_BLOCKED_BY_HOST`, an external macOS + Xcode environment (or disconnected macOS CI runner + dedicated test iPhone) is required to:
1. Compile and execute `aegis-observational` and `aegis-telemetry` natively on macOS/iOS Simulator (`xcodebuild` / `swift test` on Darwin).
2. Convert and validate Core ML `.mlpackage` artifacts for the Context-288 LSTM (`31,177` parameters) and verify numerical parity across Apple Neural Engine, GPU, and CPU.
3. Verify HealthKit read-only authorization/queries and `FileProtectionType.completeUntilFirstUserAuthentication` runtime behavior in Simulator / disconnected test hardware.
4. Measure physical-device battery and thermal impact on a disconnected test iPhone before any observational study authorization.

## 3. Validation Summary (Section 24)

| Check | Result |
|---|---|
| Ruff (`ruff check aegis-research`) | `All checks passed!` (exit `0`) |
| Full Python test suite (`pytest -q aegis-research/tests`) | `436` passed, `5` skipped, `0` failed |
| Phase 1.22 harness & archive tests (`test_phase122_harness_and_archive.py`) | `5` passed, `0` failed |
| `aegis-observational` Swift tests (WSL2) | `85` passed, `0` failed |
| `aegis-telemetry` Swift tests (WSL2) | `3` passed, `0` failed |
| Gate 1A (`ml_research.phase16.gate1a.execute_gate1a()`) | `overall_status: PASS` |
| Production Trio isolation (`git diff main --name-only -- Trio/ LoopKit/ TrioTests/ .github/`) | Empty (zero files modified) |

## 4. Final Phase Statuses (Section 26)

- **Existing champion:** `RETAINED`
- **Research candidates:** `FROZEN`
- **New glucose-model training / reliability fitting / recalibration / model promotion:** `NONE`
- **Production changes:** `NONE`
- **Cross-platform synthetic archive:** `VERIFIED` (`aegis_shadow_archive_v2`, `0.0` mg/dL diff)
- **Native synthetic inference:** `VERIFIED_ON_LINUX_SWIFT_TREE_ENSEMBLE` (`UNAVAILABLE_HOST_FRAMEWORK_BLOCKED` for Apple Core ML LSTM)
- **iOS compilation:** `VERIFIED_VIA_XTOOL_DARWIN_SDK` (`arm64-apple-ios`, `iphoneos27.3`, exit `0`)
- **Apple-native inference:** `APPLE_NATIVE_VALIDATION_BLOCKED_BY_HOST`
- **Physical-device validation:** `NOT_PERFORMED`
- **Live observational collection:** `NOT_AUTHORIZED`
- **Gate 1A:** `PASS` (fresh verification)
- **Gate 1C:** `PROSPECTIVE_VALIDATION_PENDING`
- **Real Trio complementarity:** `NOT_MEASURED` (`IOB`/`COB`/`UAM`/`ZT` kept separate)
- **Treatment:** `PROHIBITED`
