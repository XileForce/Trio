# Phase 1.21 & 2R — Native Inventory, Host Audit & Isolated Benchmarks

**Phase:** 1.21 & 2R (`aegis` branch)  
**Apple Native Validation Status:** `APPLE_NATIVE_VALIDATION_BLOCKED_BY_HOST`

## 1. Existing Native Swift Package Inventory

- **`aegis-observational/`**: 23 Swift source files (`21` under `Sources/AegisObservationalCore/`, `2` under `AegisObservationalHarness/`).
- **`aegis-telemetry/`**: 5 Swift source files under `Sources/`.
- Production Trio (`Trio/`, `LoopKit/`, `TrioTests/`, `.github/`) remains untouched (`git diff main --name-only -- Trio/ LoopKit/ TrioTests/ .github/` is empty).

## 2. Host & Toolchain Audit

Recorded by `ml_research.phase121.readiness_audit.audit_host_and_native_env`:

- **Windows Host:** `Windows-11-10.0.26300-SP0`, Python `3.12.12`
- **WSL2 Kernel:** `Linux 6.6.87.2-microsoft-standard-WSL2`
- **WSL2 Swift:** `Swift version 6.4.2 (swift-6.4.2-RELEASE)`
- **WSL2 `xtool`:** `/home/ryan/.local/bin/xtool`

## 3. Explicit Apple Native Blockers

The local Windows + WSL2 environment cannot execute or claim Apple-device validation for the following items:

1. No macOS host, Xcode, or iOS SDK available locally.
2. Core ML (`.mlpackage`) compilation and Apple Neural Engine / CPU / GPU numerical parity unexecuted.
3. HealthKit runtime queries, `NSFileProtectionComplete` storage enforcement, and iPhone Simulator runs unexecuted.
4. Disconnected physical-device battery and thermal profiling `NOT_PERFORMED`.

## 4. Isolated Synthetic Benchmarks

Measured by `ml_research.phase121.readiness_audit.benchmark_isolated_inference`:

- **Desktop Python (`phase19_baseline_epoch`, synthetic batch of 32 origins):**
  - Cold model load: `0.1457 s`
  - Warm inference median: `24.32 ms`
  - Warm inference p95: `67.05 ms`
  - Warm inference max: `77.71 ms`
  - Failure-path latency (invalid tensor shape): `0.021 ms`
  - Peak RSS: `1082.2 MB`
- **Linux Swift (`aegis-observational` via WSL2 `swift test`):**
  - Exit code: `0`
  - Wall time: `43.418 s`

> **Scope Note:** These are desktop Python and WSL2 Linux Swift measurements on synthetic inputs only; iPhone battery, thermal, and Apple Neural Engine performance are not extrapolated from these results.
