# Phase 1.36 / 2AG — Duo Compatibility and Hardware Research Preparation (interim)

Baseline: `237c8140e`. Machine: macOS 26.6.2 (25G83), Apple M4 Pro virtual machine, no nested virtualization.

## Status

| Item | Status |
|---|---|
| Xcode 27.2 (27B52) | BLOCKED: official download via `xcodes` reached Apple two-factor authentication; awaiting owner code. Xcode 26.6 (17F113) and 27.0 RC kept |
| iOS 27.2 runtime / Duo device type | NOT_INSTALLED (depends on Xcode 27.2) |
| Duo harness, folded/unfolded screenshots | PENDING |
| Linux archive metadata | LINUX_IMPLEMENTATION_UPDATED_RUNTIME_VERIFICATION_PENDING |
| Core ML compute-unit comparison | Implemented; ACCELERATOR_EXECUTION_NOT_MEASURED |
| Hardware requirements | Added to `aegis-research/docs/107_...` section 3 |

## Portable archive metadata

`SyntheticShadowArchive.swift` previously returned no file stamp on non-Darwin platforms, which caused the 26 WSL failures. On Glibc/Musl it now uses non-following `lstat`, regular-file and directory checks, inode, device, size and nanosecond `st_ctim`. Generations are ordered by `st_ctim`, then name. Publication uses the same `flock` lock as Darwin. Other platforms still return no stamp, so the cache always re-verifies; stamps are never fabricated. Darwin code is unchanged. This VM cannot run Linux, so Linux compilation and runtime are unverified.

## Compute-unit comparison

`SyntheticComputeUnitComparison.swift` compares `.cpuOnly`, `.cpuAndGPU`, `.cpuAndNeuralEngine` and `.all` on the existing 5 synthetic cases. The reference loader stays `.cpuOnly`. Each policy completing only shows that the policy was accepted. It does not prove which device ran the model.

| Platform | Reported devices | Policies initialized / predicted | FP32 max diff vs Python | FP16 max diff vs Python |
|---|---|---|---:|---:|
| macOS 26.6.2 | cpu, Apple Paravirtual GPU | 4 / 4 | 1.19e-7 | 6.50e-4 |
| iPhone 17 simulator, iOS 26.5 | cpu, iOS simulator GPU | 4 / 4 | 1.19e-7 | 6.50e-4 |

No Neural Engine device is reported in either environment. Raw records are in `phase136-evidence/`.

## Regressions (Xcode 26.6)

| Suite | Passed | Failed | Skipped |
|---|---:|---:|---:|
| macOS observational Swift | 168 | 0 | 0 |
| macOS telemetry Swift | 3 | 0 | 0 |
| iPhone 17 simulator, iOS 26.5 | 168 | 0 | 0 |
| Python archive/segment tests (phase121, phase122, phase134a) | 23 | 0 | 3 |
| Ruff on Phase 1.34A/1.36 files | pass | | |

The Ruff run on all of `aegis-research` still reports 124 pre-existing errors in files this phase didn't touch (120 line-length).

The isolation test now allows the libc modules `Glibc` and `Musl`, and allows `CoreML` only in the comparison file. No production Trio, LoopKit, TrioTests, signing or CI files changed. No HealthKit, pump or treatment references were added. No models were trained, recalibrated or promoted.

Portfolio RETAINED, candidates FROZEN, Gate 1C PROSPECTIVE_VALIDATION_PENDING, treatment PROHIBITED, live observation NOT_AUTHORIZED. Personalized native inference, physical-device validation and independent safety review: NOT_PERFORMED. Neural Engine execution: NOT_MEASURED.
