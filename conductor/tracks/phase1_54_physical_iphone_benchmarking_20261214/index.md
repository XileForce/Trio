# Track: Phase 1.54 — Isolated Physical iPhone Benchmarking

- **Status:** Complete
- **Branch:** `aegis`
- **Baseline:** `9440f1b0ab91f29a4bae3c96b7d314dce012f9a8`
- **Report:** [128_PHASE1_54_PHYSICAL_IPHONE_BENCHMARKING.md](../../../aegis-research/docs/128_PHASE1_54_PHYSICAL_IPHONE_BENCHMARKING.md)

## Deliverables

- `aegis-observational/SyntheticResearchApp/App.swift`: Added `--compute-units` device benchmark mode (`compareComputeUnits`, per-policy cold/warm latencies, `thermalState`, `batteryLevel`, `memory`).
- `aegis-observational/SyntheticResearchApp/AegisSyntheticResearch.xcodeproj/project.pbxproj` & `aegis-observational/.gitignore`: Bundled `SyntheticFixtures` (`6.3M`, gitignored) without committing signing credentials or device identifiers.
- `aegis-research/docs/128_PHASE1_54_PHYSICAL_IPHONE_BENCHMARKING.md`: Physical iPhone Duo (`iPhone19,4`, iOS `27.3`) benchmark, `xctrace` placement, failure-isolation, and performance decision report.

## Verification

- Physical iPhone Duo (`org.aegis.syntheticresearch`):
  - `--compute-units`: `8/8` (`cpuOnly`, `cpuAndGPU`, `cpuAndNeuralEngine`, `all` x `fp32`/`fp16`) `NUMERICAL_PARITY_PASS`, `0.0` diff vs `cpuOnly`, warm median `0.15 ms` (`fp32`) / `0.10 ms` (`fp16`).
  - `--fixture ordinary --benchmark --diagnostics`: `30` warm cycles median `21.702 ms`, p95 `27.690 ms`, peak RSS `80.7 MiB`.
  - `xcrun xctrace record --template 'Core ML'`: `0` `ane-hw-intervals` rows, `0` `metal-application-encoders-list` rows (verified CPU-only execution).
  - Failure-isolation runs (`missingContext`, `unavailableModel`, `invalidArtifact`, `storageFailure`): all 4 handled explicitly.
