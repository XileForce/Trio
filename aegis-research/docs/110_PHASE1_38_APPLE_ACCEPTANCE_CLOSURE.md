# Phase 1.38 — Apple Acceptance Closure & Personalized Verification Readiness

**Branch:** `aegis` (baseline `4339ecbc332412098cf96a4bf5b00ec0631d6729`)  
**Hardware:** Physical MacBook Pro, Apple M5 Pro (18-core CPU, 20-core GPU, 16-core Neural Engine, 24 GB unified memory)  
**OS / Toolchains:** macOS 27.2.1 (Build `26B8132`), Swift 6.4.2 (`swiftlang-6.4.2.1.9`), Python 3.12.12 (`.venv`), Restic 0.20.0  
**Developer Directory:** `/Applications/Xcode.app/Contents/Developer` (Xcode 27.2, Build `27B52`)

---

## 1. Stage A — Xcode & Simulator Status

Verification commands executed on host after Xcode installation:
- `xcode-select -p` -> `/Applications/Xcode.app/Contents/Developer`
- `xcodebuild -version` -> `Xcode 27.2` (Build `27B52`)
- `xcodebuild -showsdks` -> `macosx27.2`, `iphoneos27.2`, `iphonesimulator27.2` (plus tvOS, visionOS, watchOS, DriverKit 27.2)
- `xcrun simctl list runtimes` -> `iOS 27.2 (27.2 - 24B8117)`
- `xcrun simctl list devicetypes` -> lists `iPhone Duo` (`com.apple.CoreSimulator.SimDeviceType.iPhone-Duo`) and `iPhone 17` (`com.apple.CoreSimulator.SimDeviceType.iPhone-17`)
- `xcrun simctl list devices available` -> `iPhone 17` (`0ADAAB66-E091-4EA8-960C-306FD1C64B26`) available; `xcrun simctl create "iPhone Duo" com.apple.CoreSimulator.SimDeviceType.iPhone-Duo com.apple.CoreSimulator.SimRuntime.iOS-27-2` failed with `SimError` code 403 (`Incompatible device` for iOS 27.2 runtime).
- `xcrun xctrace list templates` -> available, including `Core ML`, `Core AI`, `Allocations`, `Leaks`, `Power Profiler`, `CPU Profiler`, `Time Profiler`.
- `SwiftUIMacros` and `XCTest`: available and verified via `swift test` and `xcodebuild test`.

---

## 2. Stage B — Phase 1.37 Implementation Defects Corrected

1. **B1 — XCTest throwing signature (`ComputeUnitComparisonTests.swift`):**
   - `testPortableComputeUnitParityEvaluatorAcceptanceAndRejections()` was missing `throws`, causing `try JSONEncoder().encode(overflow)` to fail compilation. Updated to `throws` without suppressing serialization errors.
2. **B2 — Suite-level acceptance completeness (`SyntheticComputeUnitComparison.swift`, `PhysicalHardwareProfile.swift`):**
   - Added `SuiteAcceptanceReport` and `ComputeUnitParityEvaluator.evaluateSuite(...)` validating expected precision, expected policies, expected repetitions, expected case counts, comparison coverage, missing policies, unexpected policies, duplicate/conflicting `measurementID` values, numerical failures, capability gaps, and missing reference outputs.
   - Partial successful result sets return `INCOMPLETE_OR_INVALID_SUITE`, never `NUMERICAL_PARITY_PASS`.
   - Retained tolerances: `fp32: 0.001`, `fp16: 0.05` (comparison only).
   - Added targeted unit tests in `ComputeUnitComparisonTests.swift`.
3. **B3 — Cross-precision FP16 reference labeling (`SyntheticComputeUnitComparison.swift`, `PhysicalHardwareProfile.swift`):**
   - Separated same-precision CPU-only comparison (`maxAbsDiffVsCPUOnly`: FP32 vs CPU-only FP32, FP16 vs CPU-only FP16) from canonical CPU-only FP32 comparison (`maxAbsDiffVsCanonicalCPUOnlyFP32`).
   - Verified in `phase138_suite.json`:
     - `fp32` cold & warm: `maxAbsDiffVsCPUOnly = 0.0`, `maxAbsDiffVsCanonicalCPUOnlyFP32 = 0.0`, `maxAbsDiffVsPythonReference = 1.192e-7`.
     - `fp16` cold & warm: `maxAbsDiffVsCPUOnly = 0.0`, `maxAbsDiffVsCanonicalCPUOnlyFP32 = 9.177e-4` (measured, not reported as 0), `maxAbsDiffVsPythonReference = 9.176e-4`.
4. **B4 — Warm output verification (`PhysicalHardwareProfile.swift`):**
   - Added deterministic post-timed-loop `warmOutputs` evaluation across all fixture cases (outside timed inference intervals), validating output shape (`144`), finiteness, `modelIdentity` consistency (`inputs=[features]|outputs=[var_102]`), and `warmDriftMaxAbsDiff` vs initial output (`0.0`).
   - Added `warmParity` and `warmSuiteAcceptance` to `AggregatePlan`; both `fp32` and `fp16` warm suites passed (`NUMERICAL_PARITY_PASS`, 0 errors).
5. **B5 — Forecast-cycle publication & archive verification (`SyntheticIntegratedResearch.swift`, `PhysicalHardwareProfile.swift`):**
   - Exposed `archiveRecordID: String?` on `SyntheticIntegratedResearch.Result`.
   - `measureCycles` now validates every cycle for `archiveStatus == "Archive checksums verified"`, 64-char `archiveSHA256`, unique `archiveRecordID`, and runs `SyntheticShadowArchive.verifyIntegrity(root:)` to report `verifiedArchiveGenerations`, `sealedGenerations`, `sealingPendingGenerations`, `neverCommittedGenerations`, and `archiveIntegrityStatus`.
   - Verified on 20 warmup + 100 measured cycles: `publications = 100`, `failedPublications = 0`, `verifiedArchiveGenerations = 120`, `sealedGenerations = 0`, `sealingPendingGenerations = 120`, `neverCommittedGenerations = 0`, `error = nil`.
6. **B6 — Runtime `xctrace` capability detection (`PhysicalHardwareProfile.swift`):**
   - Replaced hardcoded unavailable string with `detectInstrumentsCapability()`, which executes `/usr/bin/xcode-select -p` and `/usr/bin/xcrun xctrace list templates` at runtime and reports `instrumentsAvailable`, `developerDirectory`, and `ACCELERATOR_EXECUTION_NOT_MEASURED`.

---

## 3. Stage C — Apple-Native Regression Status

- **macOS `AegisObservationalTests` (`swift test` with `AEGIS_INTEGRATED_FIXTURES`):** **170 executed, 0 skipped, 0 failed** (4.023s; includes all 168 baseline tests + 2 new/updated `ComputeUnitComparisonTests` tests).
- **macOS `AegisTelemetryTests` (`swift test`):** **3 executed, 0 skipped, 0 failed** (0.004s).
- **iOS Simulator `AegisObservationalTests` (`iPhone 17`, iOS 27.2, `xcodebuild test -scheme AegisObservational-Package`):** **170 executed, 165 passed, 5 skipped (fixture-env-gated inside simulator sandbox), 0 failed** (`** TEST SUCCEEDED **`, 135.96s). Fixed `#if os(macOS)` guards in `PhysicalHardwareProfile.swift` and `iOS 17.4` availability check in `AegisSyntheticHarness/main.swift` for iOS Simulator compatibility.
- **Official `iPhone Duo` Simulator:** **UNAVAILABLE** (`com.apple.CoreSimulator.SimDeviceType.iPhone-Duo` rejected by `iOS 27.2` runtime with `SimError` 403 `Incompatible device`).
- **Release `AegisSyntheticHarness` (`AegisObservationalCore` + `AegisSyntheticHarness`):** Built cleanly in Debug and Release (`swift build -c release --product AegisSyntheticHarness`).
- **Full-scale synthetic prediction digest (`--point-scale`):** `3129d7cc4d22fd75981224d9195c6177297468f2b621989edad7710e9e5f566e` (exact match; 2 graphs, 194 boosters, 5,840 trees, 356,240 compiled nodes, 22,288,564 bytes, cold 467.5 ms, warm median 3.56 ms).
- **Hardware-profile suite (`--hardware-profile --mode suite`):** `fp32` and `fp16` cold (`NUMERICAL_PARITY_PASS`) and warm (`NUMERICAL_PARITY_PASS`) complete with 0 errors.

---

## 4. Stage D — Mac Python Discrepancies & Dependency Reproducibility

### Failure & Exclusion Classification (Initial Mac Baseline: 10 failed, 2 excluded)

| Test / Module | Classification | Resolution / Disposition |
|---|---|---|
| `tests/test_privacy.py::test_enforces_private_output_path_guard` | **Actual implementation defect** | `_symlink_escapes()` in `ml_research/privacy.py` permitted symlinks inside `tempfile.gettempdir()` on macOS (`/private/var/folders/...`). Fixed `_symlink_escapes()` to reject symlinks whose parent is inside allowed private/temp/workspace roots. **Now PASSES.** |
| `tests/test_phase16_privacy.py::test_symlink_and_traversal_stay_inside_private_roots` | **Actual implementation defect** | Same `_symlink_escapes()` defect in `ml_research/privacy.py`. **Now PASSES.** |
| `tests/test_phase127_artifact_portability.py::test_failure_04_corrupted_backup_content` | **Invalid test assumption (POSIX perms)** | Restic creates pack files `0444`; test attempted `write_bytes` without `chmod` on the isolated disposable `tmp_path` repo. Added `chmod(st_mode \| 0o200)` on the disposable test pack file while preserving the `verify_repository(..., read_data=True)` corruption-detection assertion. **Now PASSES.** |
| `tests/test_phase123_portfolio_and_handoff.py::test_lineage_and_multi_record_swift_parity` | **Unsupported platform-specific test** | Invoked `wsl` directly on macOS, raising `FileNotFoundError` instead of skipping. Added `shutil.which("wsl") is None` check before subprocess call so it cleanly calls `pytest.skip("WSL2 swift toolchain unavailable")`. **Now SKIPS cleanly.** |
| `tests/test_phase119_training_and_parity.py::test_causal_125_blocks_future_spike_delayed_avail_and_late_revision` | **Missing private artifact prerequisite** | Requires `data_local/cache/phase19_wave2/selected_contract.json` (absent on MacBook prior to private restoration). |
| `tests/test_phase120_freeze_and_integrity.py::test_eval_history_registry_and_new_export_eval_synthetic` | **Missing private artifact prerequisite** | Requires `data_local/processed/cgm.parquet` (absent on MacBook prior to private restoration). |
| `tests/test_phase16_wave2_training.py` (4 tests) | **Missing optional dependency** | Historical Phase 16 Chronos experiment requires `chronos-forecasting` (not installed in Mac core/mobile `.venv`). |
| `tests/test_phase17_chronos_personalization.py` (collection error) | **Missing optional dependency** | Historical Phase 17 Chronos fine-tuning requires `transformers`. |
| `tests/test_phase18_cache_contract.py` (collection error) | **Missing optional dependency** | Historical Phase 18 HPO cache contract requires `optuna`. |

### Reproducible Mac Dependency Overlay
- Updated `aegis-research/pyproject.toml` `[tool.uv.sources]` with `marker = "sys_platform == 'win32' or sys_platform == 'linux'"` on the `pytorch-cu128` index so `uv` on macOS resolves Apple Silicon PyTorch without breaking Windows/CUDA.
- Exported exact tested Mac `.venv` lockfile to `aegis-research/requirements-macos.lock.txt` (`torch==2.11.0`, `coremltools==9.0`, `onnx==1.18.0`, `onnxruntime==1.22.1`, `lightgbm==4.7.0`, `xgboost==3.4.1`, `scikit-learn==1.9.1`, `numpy==2.5.5`, `pandas==3.1.2`, `polars==2.2.0`, `pyarrow==26.0.1`, `pytest==9.2.0`, `ruff==0.17.6`).
- Reproducible Mac setup:
  ```bash
  cd aegis-research
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements-macos.lock.txt
  ```

---

## 5. Stage E — Forecast-Cycle & Archive Memory Investigation

### E1. Isolated 5-Condition Memory Study (Fresh Processes, 512 Cycles)

| Study | Condition | Autorelease Pool | Writer | After Init RSS | Cycle 512 RSS | Peak RSS | Malloc In-Use (512) |
|---|---|---|---|---:|---:|---:|---:|
| 1 | Persistent model load only | `false` | `false` | 44.02 MiB | 44.03 MiB | 44.09 MiB | 6.25 MiB |
| 2 | Repeated inference (no archive) | `false` | `false` | 44.02 MiB | 45.25 MiB | 45.25 MiB | 6.54 MiB |
| 3 | Serialization (no filesystem) | `false` | `false` | 44.02 MiB | 45.31 MiB | 45.31 MiB | 6.57 MiB |
| 4 | Archive pub (no Core ML) | `false` | `false` | 6.56 MiB | **738.16 MiB** | 738.16 MiB | **723.10 MiB** |
| 4 | Archive pub (no Core ML) | **`true`** | `false` | 6.59 MiB | **13.64 MiB** | 13.64 MiB | **0.58 MiB** |
| 5 | Complete forecast cycles | `false` | `false` | 44.02 MiB | **2,667.03 MiB** | 2,667.03 MiB | **2,583.55 MiB** |
| 5 | Complete forecast cycles | **`true`** | `false` | 44.09 MiB | **49.70 MiB** | 54.20 MiB | **6.60 MiB** |
| 5 | Complete forecast cycles | **`true`** | **`true`** | 44.02 MiB | **57.25 MiB** | 57.25 MiB | **7.22 MiB** |

**Root Cause:** Core ML inference and JSON encoding are memory-stable (+1.29 MiB over 512 cycles). The Phase 1.37 memory growth (`46.3 MB -> 199.3 MB` over 120 cycles) was caused by **Objective-C/Foundation autoreleased objects** (`NSData`, `NSDictionary`, `NSString` from `JSONSerialization` and `FileManager` inside `SyntheticShadowArchive.publish`) accumulating on the CLI main thread without an `autoreleasepool`, compounded by `writer: nil` re-verifying all $N$ prior generations per cycle ($O(N^2)$).

**Targeted Fix Applied:**
- Wrapped per-generation verification in `autoreleasepool` inside `SyntheticShadowArchive.publish` (`writer == nil` path).
- Wrapped per-cycle `research.run` in `autoreleasepool` and reused `SyntheticShadowArchive.Writer(root:)` inside `PhysicalHardwareProfile.measureCycles`.
- **Verified post-fix 120-cycle (`warmup=20, iterations=100`) RSS:** `rssAfterInit = 44.22 MiB`, `rssAfter = 48.48 MiB`, `peakRSSBytes = 48.48 MiB` (down from 192.55 MiB).

### E2. Long-Duration APFS Archive Benchmarks (Fresh Processes)

| Generations | Historical Baseline RSS | Measured Peak RSS | Malloc In-Use | Phys Footprint (Post-Warm) | Reconstruction (ms) | Warm Publish Median (ms) | Integrity Status |
|---:|---:|---:|---:|---:|---:|---:|---|
| 512 | 41.4 MB | **27.15 MB** (25.89 MiB) | 1.10 MB | 19.91 MB | 199.97 | 2.01 | `consistentWithoutIndependentInventory` (525 verified, 1 segment) |
| 2,048 | 82.8 MB | **68.99 MB** (65.80 MiB) | 2.55 MB | 44.01 MB | 919.76 | 7.12 | `consistentWithoutIndependentInventory` (2,061 verified, 4 segments) |
| 8,064 | 242.4 MB | **228.57 MB** (218.00 MiB) | 8.23 MB | 23.53 MB | 6,211.17 | 32.64 | `consistentWithoutIndependentInventory` (8,077 verified, 15 segments) |

Retained heap (`mallocInUseBytes`) scales modestly with generation metadata (1.10 MB -> 8.23 MB at 8,064 generations); higher RSS during 8,064-generation cold reconstruction reflects macOS mapped/filesystem page cache during directory traversal.

---

## 6. Stage F — Physical Hardware Profiling

- **F1 (Accelerator attribution):** `xcrun xctrace` is installed (`Core ML` template present); `DevToolsSecurity -status` reported `Developer mode is currently disabled`, which is the current profiling authorization obstacle for non-interactive `xctrace record` traces. `MLComputePlan` previously established `ios18.lstm` unsupported on Neural Engine. Runtime attribution remains `ACCELERATOR_EXECUTION_NOT_MEASURED`.
- **F2 (Energy measurement):** Improved `measureEnergy` to use monotonic `ContinuousClock`, validate `ExternalConnected == false`, `IsCharging == false`, signed `Amperage < 0`, and account for `ioreg` sampling overhead (`0.870s`). Host MacBook was connected to AC power (`charging`, 94%), so energy remains `ENERGY_DIFFERENCE_INCONCLUSIVE` (`external_or_charging`).

---

## 7. Stage G — Trusted Personalized Offline Verification Readiness

### G1. Local Security Verification
- **FileVault:** `FileVault is On.`
- **Git isolation:** `aegis-research/.gitignore` excludes `data_local/`, `models_local/`, `exports/`, `apple_health_export/`, `*.parquet`, `*.mlpackage`, `*_PRIVATE.*`.
- **Workspace location:** `/Users/ryan/Documents/GitHub/Trio` (local APFS, not iCloud/cloud-synced).
- **Restic binary:** `restic 0.20.0` at `/Users/ryan/.local/bin/restic`.

### G2. Owner-Operated Migration & Restoration Procedure (Status: `PENDING_OWNER_TRANSFER`)
Known frozen baseline: receipt `94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4`, 41 bound files, 302-file sealed epoch, 478-file verified backup profile, 14 backup roots (~111.58 MiB).

1. **Encrypted transfer:** Transfer the Restic repository (or encrypted archive) from the Windows workstation to a local non-synced directory on the MacBook (e.g., `~/aegis_restic_mirror`) via encrypted SSH/SCP or encrypted external drive, with owner approval. Never upload to external cloud services.
2. **Verify repository integrity (read-only):**
   ```bash
   restic -r ~/aegis_restic_mirror --password-file <owner_pw_file> check --read-data
   ```
3. **Staging-first restoration with pinned receipt verification:**
   ```bash
   cd aegis-research
   .venv/bin/python -m ml_research.phase127.artifact_manager restore \
     --repo ~/aegis_restic_mirror \
     --dest . \
     --profile frozen_portfolio \
     --password-file <owner_pw_file> \
     --verify-repo
   ```
   `restore_snapshot` stages into `.aegis_restore_staging_*`, verifies `TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256` (`94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4`), detects missing/unexpected files, and preserves the original backup repository.

### G3. Independent Personalized Verification Review Package
- **Frozen artifact identity:** Pinned receipt `94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4` covering dedicated short-horizon LightGBM, broad LightGBM, recent LightGBM, parent LightGBM ensemble, contextual LSTM (`lstm_typed_step_v1`), 50/50 extended ensemble, frozen calibration, and Method C uncertainty.
- **Independent numerical references:** Python reference predictions generated offline from the restored frozen models on held-out private evaluation windows; native Swift/Core ML (`cpuOnly` FP32) must match Python references within `0.001` mg/dL (FP16 comparison only `<= 0.05`).
- **Feature schema & missingness contracts:** `context288` causal feature contract (`288` 5-minute steps, observation masks, strict causal availability cutoffs, missingness propagation through Method C `validMask`).
- **Known reference limitations:** Dedicated short-horizon LightGBM lineage and Method C uncertainty calibration remain bound to the frozen Phase 1.20/1.23 Windows baseline until personalized artifacts are restored and re-verified on Apple hardware.
- **Privacy & provenance boundaries:** Synthetic provenance guard (`synthetic_fixture` vs private) must never be weakened; no private data in Git, logs, coding-agent context, or mobile deployment packages.
- **Failure isolation:** Any missing artifact, digest mismatch, nonfinite output, or tolerance exceedance halts acceptance without fallback or silent regeneration.

---

## 8. Dispositions & Retained Invariants

```text
Xcode environment: VERIFIED (Xcode 27.2 Build 27B52, macOS/iOS/iOS Simulator 27.2 SDKs, SwiftUIMacros, XCTest, xctrace)
Official Duo simulator: UNAVAILABLE_INCOMPATIBLE_RUNTIME (SimDeviceType.iPhone-Duo rejected by iOS-27-2 with SimError 403)
Apple-native XCTest: VERIFIED (macOS AegisObservationalTests 170/170 passed; macOS AegisTelemetryTests 3/3 passed; iPhone 17 Simulator 165 passed, 5 fixture-env skipped, 0 failed)
Compute-unit acceptance completeness: VERIFIED (strict evaluateSuite implemented and passing)
Cross-precision reference verification: VERIFIED (FP32 vs CPU-only FP32, FP16 vs CPU-only FP16, FP16 vs canonical CPU-only FP32 separated)
Warm inference parity: VERIFIED (post-timed-loop warmOutputs, shape, finiteness, identity, drift checked and passing)
Archive publication verification: VERIFIED (status, SHA-256, recordID, and verifyIntegrity checked per cycle)
APFS archive integrity: VERIFIED (512 / 2,048 / 8,064 generation benchmarks passed)
Mac Python regression: VERIFIED_WITH_EXPLICIT_EXCLUSIONS (4 symlink/restic/wsl defects fixed; remaining 6 failures + 2 uncollected modules are missing private caches or optional Chronos/transformers/optuna)
Memory growth root cause: VERIFIED_AND_FIXED (undrained autoreleasepool + uncached Writer-less JSONSerialization; 120-cycle RSS reduced 192.55 MiB -> 48.48 MiB)
Physical Mac accelerator attribution: ACCELERATOR_EXECUTION_NOT_MEASURED (xctrace installed; DevToolsSecurity authorization disabled)
Physical Mac energy: ENERGY_DIFFERENCE_INCONCLUSIVE (external AC power connected)
Private artifact migration: PENDING_OWNER_TRANSFER
Personalized native numerical parity: PENDING_PRIVATE_ARTIFACTS
Independent safety review: PENDING_OWNER_AND_CLINICAL_REVIEW
Physical iPhone validation: PENDING_PHYSICAL_DEVICE_AND_AUTHORIZATION (full Xcode 27.2 is installed; disconnected research device and separate authorization remain outstanding)
Prospective validation: PENDING

Portfolio: RETAINED
Candidates: FROZEN
Training: NONE
Recalibration: NONE
Model promotion: NONE
Production modifications: NONE
Gate 1C: PROSPECTIVE_VALIDATION_PENDING
Live observation: NOT_AUTHORIZED
Treatment: PROHIBITED
```
