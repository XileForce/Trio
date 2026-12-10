# Phase 1.22 — Toolchain Audit, Native Compatibility & Synthetic Harness

**Phase:** 1.22 & 2S (`aegis` branch, baseline `36cb55114e5689190f5161b3b38af64dafc69816`)  
**Status:** Strictly offline, synthetic, and observational. Zero new training, zero production Trio changes, `APPLE_NATIVE_VALIDATION_BLOCKED_BY_HOST` for Apple runtime execution.

## 1. Real `xtool` and Darwin SDK Audit (WSL2)

Inspected directly in WSL2 (`Linux 6.6.87.2-microsoft-standard-WSL2`, `Swift version 6.4.2`):

- **`xtool`:** `xtool testflight-9abafdd` (`/home/ryan/.local/bin/xtool`)
- **Installed Swift SDK (`xtool sdk status`):** `darwin` (`/home/ryan/.swiftpm/swift-sdks/darwin.artifactbundle`)
  - **Flavor:** `slim`
  - **Version:** `epoch=4,darwinTools=1.1.0,oam=1.4.1`
  - **SDK Metadata (`xtool-sdk-info.json`):** `sdkName: iphoneos27.3`, `platformVersion: 27.3`, `sdkBuild: 24C5049b`, `xcodeVersion: 27.3`, `xcodeBuild: 27C5035i`
  - **Target Triples (`swift-sdk.json`):** `x86_64-apple-ios-simulator`, `arm64-apple-ios`, `arm64-apple-ios-simulator`, `arm64-apple-macosx`, `x86_64-apple-macosx`

## 2. Disconnected Cross-Compilation Probes

Fixed an iOS-only compilation defect in [ResearchStorage.swift](file:///C:/Github/Trio/aegis-observational/Sources/AegisObservationalCore/ResearchStorage.swift#L681-L689) where `#if os(iOS)` assigned to the get-only `URLResourceValues.fileProtection` property; replaced with `FileManager.default.setAttributes([.protectionKey: FileProtectionType.completeUntilFirstUserAuthentication], ofItemAtPath: url.path)`.

Verified with `swift build --build-system native --swift-sdk darwin --triple ...`:

| Package / Target | Target Triple | Result |
|---|---|---|
| `aegis-observational` / `AegisObservationalCore` | `arm64-apple-ios` | Build complete (`exit 0`, `4.83s`) |
| `aegis-observational` / `AegisObservationalHarness` | `arm64-apple-ios` | Build complete (`exit 0`, `3.57s`) |
| `aegis-observational` / `AegisObservationalCore` | `arm64-apple-macosx` | Build complete (`exit 0`, `3.28s`) |
| `aegis-telemetry` (`AegisTelemetryCore` + `AegisResearchApp`) | `arm64-apple-ios` | Build complete (`exit 0`, `29.96s`) |

> **Scope Distinction:** Successful `swift build --build-system native --swift-sdk darwin` cross-compilation verifies Swift type-checking and object/module compilation against `iphoneos27.3` / `MacOSX.sdk` headers on Linux. It does **not** execute binaries on macOS, iOS Simulator, Core ML / Apple Neural Engine, HealthKit runtime, or a physical iPhone.

## 3. Native Model Compatibility Matrix

| Capability | Status | Details |
|---|---|---|
| Native Tree Inference (`CompiledLightweightModel`) | **IMPLEMENTED** | Walks flat tree arrays (`lightgbm_direct`, `lightgbm_hybrid_ridge`, quantile heads `0.05`/`0.95`), verified `0.0` diff vs fixture |
| Missingness Masks & Sentinels | **IMPLEMENTED** | `NaN`, `nil`, and `missing_sentinel` handled deterministically |
| Ensemble Arithmetic & Calibration | **IMPLEMENTED** | Weighted blend + quantile interval ordering (`q05 <= point <= q95`) |
| Context-288 LSTM Contract Validation | **IMPLEMENTED** | Verifies `context_steps=288`, `channels=19`, `observation_masks=19`, `packed_width=38`, `parameters=31177`; rejects `144` |
| Native Apple Core ML Contextual LSTM Execution | **BLOCKED_BY_HOST** | Requires macOS/Xcode Core ML `.mlpackage` compilation and Apple runtime (`UNAVAILABLE_HOST_FRAMEWORK_BLOCKED`) |
| Reliability Method C (`DisagreementReliabilityArtifact`) | **PYTHON_ONLY** | Executed in offline Python (`ml_research.phase115.reliability_estimator`); not ported to Swift |
| Archive Serialization (`aegis_shadow_archive_v2`) | **IMPLEMENTED** | Canonical sorted-key JSONL + per-record SHA-256 + manifest invariants in Swift and Python |

## 4. Isolated Native Harness (`AegisSyntheticHarness`) & Corrected Benchmarks

Added executable target `AegisSyntheticHarness` ([main.swift](file:///C:/Github/Trio/aegis-observational/Sources/AegisSyntheticHarness/main.swift)) to `aegis-observational/Package.swift`. On `Tests/Fixtures`:

- **Linux Swift (`AegisSyntheticHarness` in WSL2):**
  - Cold initialization (`CompiledLightweightModel` x3): `443.924 ms`
  - Warm single-origin latency (`n=50`): median `0.541 ms`, p95 `0.594 ms`
  - Warm 48-step trajectory batch (`n=20`): median `26.642 ms`, p95 `28.623 ms`
  - Archive v2 serialization: `19.428 ms`
  - Contextual LSTM: `UNAVAILABLE_HOST_FRAMEWORK_BLOCKED`
- **Desktop Windows Python (`ml_research.phase122.audit_and_benchmark.benchmark_python_corrected`, `phase19_baseline_epoch` `17.14 MB` on disk):**
  - Artifact load: `0.0016 s` | Model initialization (LightGBM + PyTorch LSTM + Method C): `0.1986 s` | Feature prep: `2.453 ms`
  - Warm single-origin latency (`n=50`, reusing initialized models): median `30.113 ms`, p95 `30.742 ms`, max `31.076 ms`
  - Warm batch-32 latency (`n=20`): median `41.096 ms`, p95 `41.965 ms`
  - Archive v2 compressed serialization: `13.276 ms` | Failure path: `4.854 ms`
  - Memory: `tracemalloc` peak `24.04 MB`, process RSS `956.7 MB`, process peak working set `3143.8 MB`

> Desktop Windows and WSL2 Linux measurements are not extrapolated to iPhone latency, memory, thermal, or battery performance.
