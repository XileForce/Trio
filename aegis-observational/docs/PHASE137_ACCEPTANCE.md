# Phase 1.37 — Local Apple hardware validation

Baseline: `7c4c85851bef43d73f609f1e2a59ef6c691d155a` on `aegis`. Machine: MacBook Pro (Mac17,12), Apple M5 Pro, 18 CPU cores (`18:6:12:0`), 20-core GPU, 16-core Neural Engine, 24 GB unified memory, macOS 27.2.1 (26B8132), arm64. FileVault is On. Desktop and Documents iCloud is off.

Phase 1.36B has no track, document, or commit. It was never executed and is superseded by this phase. This report does not invent an earlier completion.

## Dispositions

| Item | Status |
|---|---|
| Local Apple environment | READY. Native arm64 CPython 3.12.12, uv 0.13.15, restic 0.20.0. Command Line Tools for Xcode 27.2. Swift 6.4.2 |
| Xcode.app | XCODE_NOT_INSTALLED. `softwareupdate` listed no Xcode product. No Apple Account prompt was reached |
| Official Duo simulator | OFFICIAL_DUO_SIMULATOR_UNAVAILABLE |
| Folded/unfolded compatibility | NOT_PERFORMED |
| iPhone 17 simulator regression | NOT_RUN. Historical 168/168 stands as a prior result |
| Apple-native XCTest | NOT_RUN. The test bundle fails to compile: the SwiftUI `State` macro plugin is absent from Command Line Tools |
| Compute-unit numerical parity | NUMERICAL_PARITY_PASS for FP32 and FP16 on the release harness. XCTest cases that encode the stricter evaluator were not executed |
| Physical Mac accelerator execution | ACCELERATOR_EXECUTION_NOT_MEASURED. Devices are present. `xctrace` is absent |
| Physical Mac energy | ENERGY_DIFFERENCE_INCONCLUSIVE. External power was connected |
| Complete forecast-cycle performance | MEASURED on the synthetic cycle |
| APFS archive integrity | NOT_REEXECUTED. Archive code was unchanged. The XCTest bundle does not compile here |
| Private artifact migration | PRIVATE_ARTIFACT_MIGRATION_PENDING |
| Personalized native numerical parity | NOT_PERFORMED |
| Physical iPhone validation | NOT_PERFORMED. A MacBook result is not an iPhone result |
| Independent safety review | NOT_PERFORMED |
| Prospective validation | Gate 1C remains PROSPECTIVE_VALIDATION_PENDING |

Portfolio RETAINED. Candidates FROZEN. Training NONE. Recalibration NONE. Model promotion NONE. Production modifications NONE. Live observation NOT_AUTHORIZED. Treatment PROHIBITED.

CPU-only FP32 remains the canonical reference. The default `MLModel` load policy remains `.cpuOnly`.

## Numerical result

Release binary, synthetic `lstm_typed_step_v1` fixtures, five cold process launches per policy. Worst absolute difference versus CPU-only FP32 outputs was 0 for every policy and both precisions. Worst absolute difference versus the Python reference was `1.192e-7` (FP32, tolerance 0.001) and `9.176e-4` (FP16, comparison tolerance 0.05). Overall acceptance was `NUMERICAL_PARITY_PASS` for both precisions. The full-scale LightGBM digest remained `3129d7cc4d22fd75981224d9195c6177297468f2b621989edad7710e9e5f566e`.

`MLComputePlan` reports an ML Program of 58 operations. Nineteen operations that declare a preferred device prefer CPU under every requested policy, including `.cpuAndGPU`, `.cpuAndNeuralEngine`, and `.all`. Thirty-nine operations have unknown placement. `ios18.lstm` is listed as Neural Engine unsupported. Identical outputs are consistent with that CPU preference. They do not attribute execution to the GPU or the Neural Engine.

## What changed

- `ComputeUnitParityEvaluator` rejects empty vectors, length mismatches, unsupported policy or precision, and non-finite differences before any JSON number is emitted. Tolerances are unchanged. An accelerated policy that misses the tolerance fails overall acceptance.
- `PhysicalHardwareProfile` measures compile, load, first prediction, warm prediction, the forecast cycle, `MLComputePlan` placement, and battery current. Charging forces `ENERGY_DIFFERENCE_INCONCLUSIVE`.
- The synthetic harness gained `--hardware-profile` and `--point-scale`. The default path is unchanged.
- Compact measurements: `docs/phase137-evidence/hardware_aggregate.json`.
- Narrative: `aegis-research/docs/109_PHASE1_37_LOCAL_APPLE_HARDWARE_REPORT.md`.

No file under `Trio/`, `LoopKit/`, `TrioTests/`, or `.github/` changed. No dosing, pump, treatment, HealthKit, or entitlement change. Committed Phase 1.24 manifests were left in place. Golden references were not regenerated.

Applicable Python, excluding two modules that cannot collect without `transformers` or `optuna`: 449 passed, 10 failed, 21 skipped (281 s). The 10 failures are missing private caches, a missing `wsl` binary, missing `chronos-forecasting`, a symlink check that did not raise, and one Restic corruption check that could not rewrite a read-only pack. No Python source was modified. Historical Windows and simulator totals were not re-run.
