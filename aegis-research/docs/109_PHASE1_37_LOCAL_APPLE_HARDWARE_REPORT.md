# Phase 1.37 — Local Apple hardware report

**Branch:** `aegis`  
**Starting commit:** `7c4c85851bef43d73f609f1e2a59ef6c691d155a`  
**Machine:** MacBook Pro, model identifier Mac17,12, Apple M5 Pro, 18 CPU cores reported as `18:6:12:0`, 20-core GPU, 16-core Neural Engine, 24 GB unified memory, macOS 27.2.1 build 26B8132, arm64.

Phase 1.36B was never executed. There is no 1.36B track, document, or commit. This phase supersedes it. Nothing here is a reconstructed 1.36B completion.

## 1. Environment

Command Line Tools for Xcode 27.2 are installed and selected. Swift is 6.4.2 (`swiftlang-6.4.2.1.9`). `xcodebuild`, `simctl`, and `xctrace` require Xcode.app, which is not installed. `softwareupdate --list` offered no Xcode product, and this session did not open an Apple Account prompt.

The research environment is a project-local uv virtualenv on CPython 3.12.12, macos-aarch64. The lock still pins `torch==2.11.0+cu128`. That CUDA wheel has no macOS build, so this machine installed the macOS wheel `torch==2.11.0` and left the lock file unchanged. Additional Apple pins, taken from the existing Phase 1.24 requirements and not upgraded, are `coremltools==9.0`, `onnx==1.18.0`, and `onnxruntime==1.22.1`. LightGBM 4.7.0 loaded after its OpenMP dependency was satisfied from the scikit-learn wheel already in the environment. Homebrew was not installed. MPS reports available. No GPU training was run.

coremltools warns that the installed scikit-learn 1.9.1, XGBoost 3.4.1, and Torch 2.11.0 are newer than the versions it has tested. The synthetic LSTM export still completed. `transformers` and `optuna` are outside this lock and were not installed.

Restic 0.20.0 (darwin/arm64, go1.27.4) is installed for the local user and is not part of the repository. FileVault is On. `models_local/` and `data_local/` are gitignored. The only `data_local` content created here is synthetic Phase 1.37 fixture output. Desktop and Documents iCloud is off (`current=NO`).

## 2. Numerical parity

CPU-only FP32 is the canonical reference. Tolerances stay 0.001 for FP32 and 0.05 for FP16 comparison. The evaluator now fails closed:

- An unknown policy is `UNSUPPORTED_POLICY` before precision is considered. An unknown precision uses the same status with `unsupported_precision`, which is separate from a numerical miss.
- An empty case list is `EMPTY_RESULT_SET`. An empty vector is `EMPTY_OUTPUT_VECTOR` and is not truncated into a length mismatch.
- A length mismatch is `OUTPUT_SHAPE_MISMATCH`.
- A non-finite input is `NONFINITE_OUTPUT`. A difference that overflows from finite inputs is `NONFINITE_DIFFERENCE` with both difference fields omitted, so the JSON stays finite.
- Initialization and prediction failures stay `INITIALIZATION_FAILED` and `PREDICTION_FAILED`.
- `overallAcceptance` returns `NUMERICAL_PARITY_FAIL` when any numerical status fails, including an accelerated policy over tolerance. Capability gaps beside real passes are `NUMERICAL_PASS_WITH_EXPLICIT_CAPABILITY_GAPS`.

The architecture is unchanged: `lstm_typed_step_v1`, 31,177 parameters, context 288, 19 raw features plus 19 missingness features, input `[1, 288, 38]`, output `[1, 48, 3]`. The synthetic weight digest and `weight.bin` matched the committed Phase 1.24 package. `model.mlmodel` and `Manifest.json` bytes differ because this coremltools wrote a new container. Those committed manifests were not replaced, and the golden reference was not regenerated. Local fixtures used the manifests that match the newly written package. The reference npz digest matched.

Python Core ML outcome: `NATIVE_COREML_EXECUTED_ON_MACOS`. Advertised devices: CPU, GPU (Apple M5 Pro), Neural Engine (16 cores). FP32 max absolute difference versus eager execution `1.192e-7`. FP16 `9.176e-4`. The CPU-only request is labeled `CPU_ONLY_REQUESTED`. The other three policies are `NOT_ATTRIBUTED`.

Release-harness parity, five independent launches per policy, five synthetic cases:

| Precision | Policies | Worst vs CPU-only | Worst vs Python | Overall |
|---|---|---:|---:|---|
| FP32 | cpuOnly, cpuAndGPU, cpuAndNeuralEngine, all | 0 | 1.192e-7 | NUMERICAL_PARITY_PASS |
| FP16 | same four | 0 | 9.176e-4 | NUMERICAL_PARITY_PASS |

The XCTest file that locks these evaluator cases did not run. Command Line Tools cannot compile the SwiftUI harness (`SwiftUIMacros.StateMacro` plugin not found). The release executable, which does not need that plugin, did run the comparison.

## 3. Placement versus execution

`MLComputePlan` on the FP32 and FP16 packages:

| Requested policy | Structure | Ops | Preferred | Placement unknown | NE-unsupported count | NE-unsupported includes |
|---|---|---:|---|---:|---:|---|
| cpuOnly, cpuAndGPU | program | 58 | cpu: 19 | 39 | 19 (FP32 and FP16) | `ios18.lstm` plus elementwise and index ops |
| cpuAndNeuralEngine, all | program | 58 | cpu: 19 | 39 | 18 FP32; 1 FP16 | FP16 list is `ios18.lstm` only |

Estimated cost weights sum to about 1.0, or about 0.990 for the FP32 Neural Engine and `all` plans. Every operation that reports a preferred device prefers CPU, under every policy. Thirty-nine operations report no placement. `xctrace` is unavailable, so observed execution stays `ACCELERATOR_EXECUTION_NOT_MEASURED`. Latency is not used as a substitute for that attribution.

## 4. Latency

Method: five fresh processes per policy for cold compile, load, and first prediction; then three fresh processes per policy with 20 warmup iterations and 100 measured warm predictions (300 samples). Policy order rotates. One policy model is loaded at a time. Times are milliseconds. RSS is the median peak of those processes.

FP32 cold, five launches:

| Policy | Compile median | Load median | First prediction median | Peak RSS median |
|---|---:|---:|---:|---:|
| cpuOnly | 17.53 | 35.24 | 1.041 | 26.39 MB |
| cpuAndGPU | 17.40 | 37.11 | 1.028 | 27.66 MB |
| cpuAndNeuralEngine | 17.47 | 42.67 | 1.094 | 27.28 MB |
| all | 17.50 | 45.42 | 1.075 | 28.54 MB |

FP32 warm prediction, 300 samples. Compile and load still happen once per batch process and are not part of the warm prediction sample.

| Policy | Median | p95 | p99 | Min | Max | Peak RSS median |
|---|---:|---:|---:|---:|---:|---:|
| cpuOnly | 0.246 | 0.262 | 0.282 | 0.239 | 0.290 | 26.46 MB |
| cpuAndGPU | 0.245 | 0.264 | 0.277 | 0.240 | 0.291 | 27.72 MB |
| cpuAndNeuralEngine | 0.250 | 0.267 | 0.280 | 0.246 | 0.290 | 27.34 MB |
| all | 0.251 | 0.269 | 0.287 | 0.244 | 0.310 | 28.59 MB |

FP16 warm medians are 0.247 to 0.250 ms, with p95 from 0.258 to 0.265 ms. The per-policy tables are in `aegis-observational/docs/phase137-evidence/hardware_aggregate.json`.

The default policy stays `.cpuOnly`. Warm LSTM time does not improve under the other policies, and the placement plan prefers CPU.

LightGBM stays on CPU. The existing point-only scale benchmark (six predictions, drop the first, median is the middle of the remaining five, p95 is the largest of those five) produced:

| Metric | This run | Prior macOS baseline |
|---|---:|---:|
| Prediction SHA-256 | `3129d7cc4d22fd75981224d9195c6177297468f2b621989edad7710e9e5f566e` | same digest |
| Encoded bytes | 22,288,564 | 22,288,564 |
| Cold init | 466 ms | 606 ms |
| Warm median | 5.465 ms | 4.43 ms |
| Warm p95 | 5.654 ms | 4.63 ms |
| Peak RSS | 62.0 MB | about 77.28 MB |

The digest and encoded size match. The warm sample is five points, so the higher warm time is not treated as a correctness regression. Trees were not moved to the GPU or the Neural Engine.

## 5. Forecast cycle and energy

`SyntheticIntegratedResearch` loads the FP32 and FP16 models once. One hundred measured cycles after twenty warmup iterations, models kept resident:

| Stage | Median ms | p95 ms |
|---|---:|---:|
| Preprocessing | 0.211 | 0.229 |
| Trees | 2.937 | 3.033 |
| LSTM | 0.304 | 0.346 |
| Ensemble and uncertainty | 0.019 | 0.022 |
| Serialization | 11.151 | 18.633 |
| Complete cycle | 14.645 | 22.221 |

Complete-cycle p99 was 22.877 ms, min 7.057 ms, max 23.021 ms. Initialization was 167.3 ms and loaded two models. The measured loop published 100 records, one per cycle. RSS was 6.46 MB before, 46.3 MB after initialization, and 199.3 MB after the hundred publications. That growth follows archive retention. Serialization is the largest stage because each cycle publishes a record. Preprocessing at 0.21 ms did not justify a cache. The archive writer was not rewritten.

Energy used IORegistry battery voltage and current, about twice a second. External power was connected, so amperage is charge current. Idle mean was 99.3 W (stdev 2.76 W, 32 samples). Active mean was 96.7 W across 38.5 s and 585 forecast cycles (56 samples). The active mean sits below the idle mean, inside the idle spread, so there is no load delta to convert into joules. Status: `ENERGY_DIFFERENCE_INCONCLUSIVE`. `powermetrics` needs a superuser, and non-interactive `sudo` is not available. No daily watt-hour figure is reported. The cadence that would apply to a real per-cycle joule figure is 12 cycles per hour, 288 per day, and 8,064 per 28 days. This MacBook measurement does not establish iPhone battery drain, and the aspirational bound of under one additional percentage point of daily battery is not claimed.

Thermal state during the suite was nominal.

## 6. Archive

The segmented archive still seals the oldest unsealed generations when the active working set reaches the segment size. Generations in the active working set stay unsealed until that seal. This phase does not change that design.

Swift archive tests and the 512 / 2,048 / 8,064 generation memory benches did not run, because the XCTest bundle does not compile without the SwiftUI macro plugin. Prior fresh-process RSS figures of 41.4 / 82.8 / 242.4 MB are historical and were not reproduced. Twenty-four gigabytes of unified memory is not a mobile limit.

Python segment checks are included in the regression section below. They exercise the Python verifier. They do not replace the APFS Swift benches.

## 7. Private artifacts and the trusted receipt

No private snapshot was present, and none was transferred. `models_local/` is absent. Migration status: `PRIVATE_ARTIFACT_MIGRATION_PENDING`.

The pinned receipt remains `94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4` (41 bound files, a 302-file sealed epoch, a 478-file verified backup, 14 roots, about 111.58 MiB). `restore_snapshot` restores an accepted encrypted Restic snapshot into a staging directory and then calls `verify_research_freeze`. That function recomputes the canonical receipt hash, compares it with the pinned digest, requires the bound-file set, and checks each bound file hash. A sidecar manifest is not accepted in place of that receipt. This machine did not run a restore.

| Gap | Status |
|---|---|
| Historical Python restoration | NOT_PERFORMED |
| Synthetic native numerical parity | PASS on this machine, synthetic fixtures only |
| Personalized native numerical parity | NOT_PERFORMED |
| Short-horizon independent parity | NOT_PERFORMED |
| Method C independent numerical verification on personal data | NOT_PERFORMED |

Synthetic provenance was not bypassed. Personalized mobile deployment was not implemented.

## 8. Portfolio

Retained, with no training, selection, feature engineering, or promotion:

- Dedicated short-horizon LightGBM
- Broad LightGBM graph
- Recent LightGBM graph
- Parent LightGBM ensemble
- Contextual LSTM
- Equal-weight extended ensemble, 50/50
- Frozen calibration
- Method C disagreement uncertainty

Candidates stay frozen. Gate 1C stays `PROSPECTIVE_VALIDATION_PENDING`. Live observation stays `NOT_AUTHORIZED`. Treatment stays prohibited.

## 9. Regression

Historical results, not executed again on this machine: Windows Python 496 passed / 6 skipped; portable Swift 161; previous macOS observational Swift 168; previous iPhone 17 simulator 168; telemetry Swift 3.

This machine:

| Suite | Result |
|---|---|
| Release hardware suite and point-scale benchmark | Completed. Counts are measurements, not XCTest |
| Observational and telemetry `swift test` | 0 run. Build failed on the SwiftUI macro plugin |
| iPhone 17 and official Duo simulator | NOT_RUN |
| Python, excluding two modules that cannot collect | 449 passed, 10 failed, 21 skipped, in 281 s |
| Ruff on modified Python | No Python source changed |

The two omitted modules are `test_phase17_chronos_personalization.py` (`transformers` is not installed) and `test_phase18_cache_contract.py` (`optuna` is not installed). The 10 failures are preconditions on this machine: a missing private training cache, a missing local cohort file, no `wsl` binary, no `chronos-forecasting` package, two symlink guards that did not raise `PermissionError`, and a Restic corruption check that could not rewrite a read-only pack. No Python source in this phase was modified, so those failures are recorded and left in place.

`git diff origin/main --name-only -- Trio/ LoopKit/ TrioTests/ .github/` is empty.

## 10. Stage time

America/Los_Angeles, 13 December 2026.

| Stage | Wall clock |
|---|---|
| Inventory, FileVault, CLT check | CLT was already installed. Not a separate timed install |
| uv, CPython 3.12.12, locked environment, restic | Completed earlier in the session. Not one stopwatched interval |
| Synthetic Core ML export | About 5 s |
| Release hardware suite | 55.49 s real, 26.49 s user, 10.78 s system |
| LightGBM point-scale, existing release binary | 0.91 s |
| `swift test` | Failed in compilation. No tests ran |
| Xcode download, simulator, Instruments, APFS population benches, private restore | Not started |
| Applicable Python regression | 281 s |

## 11. Recommendation

Keep the next milestone on owner-authenticated official Xcode, so the iPhone Duo simulator, Instruments attribution, and the SwiftUI test bundle can run. Physical iPhone research-device validation stays a separate authorization, and it is never the treatment phone. Private artifact migration stays pending until an authorized snapshot and the trusted-receipt restore are available. Phase 1.38 was not started.

The default execution policy stays CPU-only FP32.
