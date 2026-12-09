# Phase 2E Native Verification and Retrospective Visualization

**Phase:** 2E sections 12 and 13
**Repository:** XileForce/Trio
**Reviewed baseline:** `b02aab0425cf4adc4b01a0e527f7c1afc6e5b8a8` on `aegis`
**Package:** `aegis-observational/` (the merged tree, not a sum of earlier pull-request heads)
**Operating mode:** Observational research only
**Installation authorization:** None
**Production Trio, LoopKit, TrioTests, signing, CI, and TestFlight:** Not modified

Synthetic weights and synthetic archives only. No personal health record, no personalized checkpoint, and no live experimental overlay.

---

## 1. Merged Swift suite

**Result: 64 tests, 0 failures, 0 compiler warnings.**

| Item | Value |
|---|---|
| Command | `swift test --package-path aegis-observational -Xswiftc -warnings-as-errors` |
| Toolchain | Swift 6.2.3 (`swift-6.2.3-RELEASE`), target `x86_64-unknown-linux-gnu` |
| Host | Ubuntu Linux, `x86_64` |
| Started | 9:09 PM Pacific on Dec 8, 2026 (`2026-12-09 05:09:56Z`) |
| Finished | 9:10 PM Pacific on Dec 8, 2026 (`2026-12-09 05:10:11Z`) |
| Exit | 0 |
| Diagnostics | No `warning:` lines. `-warnings-as-errors` stayed green. |

The runner reported 64 XCTest cases. Three of them are new in this change: `RepresentativeEnsembleParityTests` (1) and `RetrospectiveVisualizationTests` (2). The other 61 are the merged `aegis` suite, executed together from this tree.

## 2. Apple and Core ML status

**Result: `NATIVE_VALIDATION_REQUIRED`.**

This host is not a Mac. The three execution targets stay separate:

| Capability | Status on this host | What would prove it |
|---|---|---|
| macOS execution | **Unavailable.** `uname` is Linux. `xcodebuild`, `xcrun`, and `sw_vers` are absent. SwiftUI, `ProcessInfo` thermal state and Low Power Mode, and `mach_task_basic_info` were not executed. | `swift test` and `swift build` on Darwin, which compile the SwiftUI harness and the Darwin resource sampler. |
| iOS simulator execution | **Unavailable.** No iPhone Simulator SDK or runtime. | `xcodebuild` for `generic/platform=iOS Simulator`, then `xcodebuild test` on an available iPhone simulator. File protection (`completeUntilFirstUserAuthentication`) is compiled only for `os(iOS)`. |
| Physical iPhone execution | **Not performed.** | This change does not install an app, call `devicectl`, or attach an observer to a phone. |

Linux `swift test` proves the package logic, the compiled LightGBM walk, storage, cancellation, disabled-state gates, and the retrospective view models. It does not prove Apple framework behavior or Core ML `predict`.

Operator command, from `aegis-observational/`:

```bash
bash scripts/validate_macos_native.sh
```

The script writes a JSON report with `macos_execution`, `ios_simulator_execution`, and `physical_iphone_execution` as separate fields. On Linux it exits 2 with `outcome: NATIVE_VALIDATION_REQUIRED`. On a Mac it runs `swift test` and `swift build`, attempts an unsigned iOS simulator build when the SDK exists, and calls `scripts/validate_coreml_lstm.py`.

That Python helper rebuilds the synthetic `lstm_typed_step_v1` graph (context 144, packed width 38, hidden 64, output `batch x 48 x 3`) and, only when `MLModel.predict` actually runs, checks FP32 and FP16 agreement with the eager float32 reference (tolerances `1e-3` and `5e-2`), bad input shape, a corrupted `weight.bin`, a missing `.mlpackage`, cold `MLModel` init, warm inference, and tracemalloc peak. A successful macOS Core ML run is `NATIVE_COREML_EXECUTED_ON_MACOS`. It is still not an iPhone result. `iphone_compatibility_claimed` stays false.

Running the shell script on this Linux host produced `NATIVE_VALIDATION_REQUIRED` with macOS and iOS simulator `UNAVAILABLE` and physical iPhone `NOT_PERFORMED`.

## 3. Representative LightGBM parity

The selected contextual trajectory ensemble (`TrajectoryTrainConfig` defaults) is 48 direct 5-minute steps, 40 independent trees, 40 horizon-conditioned trees, 25 residual trees, and 31 leaves. A distinct forest at every horizon would be **3,160 trees**. The fixture stores **one forest per member** at that tree count and depth, evaluates it at all 48 horizons, and combines the members with per-horizon non-negative weights. Leaf values and weights are synthetic. The residual member is `lightgbm_hybrid_ridge` with a zero coefficient vector and intercept 128, so the compiled hybrid path runs. Quantile heads `0.05` and `0.95` are synthetic companions required by the lightweight contract. `training_learning_rate` is the selected 0.05 and is not applied a second time; the formula multiplier is 1.

| Member | Trees | Leaves | Nodes per tree | Depth | Family | Nodes walked (3 heads) |
|---|---|---|---|---|---|---|
| `independent_horizon` | 40 | 31 | 61 | 5 | `lightgbm_direct` | 7,320 |
| `horizon_conditioned` | 40 | 31 | 61 | 5 | `lightgbm_direct` (61st feature `horizon_minutes`) | 7,320 |
| `statistical_residual` | 25 | 31 | 61 | 5 | `lightgbm_hybrid_ridge` | 4,575 |

Total compiled nodes: **19,215**. Feature width of the contextual rows: **60**. Horizon: **48 steps, 5 minutes, through 240 minutes**.

Shared fixture `representative_trajectory_ensemble_v1.json`:

| Copy | SHA-256 | Bytes |
|---|---|---|
| `aegis-research/tests/fixtures/` | `1a33b89783a11d660d22d7364ec87208ea388a7f0a6da3a38f566698a0770e40` | 5,205,243 |
| `aegis-observational/Tests/Fixtures/` | same digest | same length |

`lightweight_fixtures_manifest_v1.json` records that digest in both trees. The older golden and malformed fixture digests are unchanged.

**Exact parity.** Python `evaluate_lightweight` and `CompiledLightweightModel`, and Swift `CompiledLightweightModel`, agree on every member output and on the weighted ensemble. Maximum absolute error is **0** for point, `q05`, and `q95` across 48 steps. The 48 ensemble points are not a single repeated value.

Python tracemalloc timing on this host (one member at a time, 48 rows):

| Member | Cold init | Warm single | Warm batch | Peak bytes | Parity |
|---|---|---|---|---|---|
| independent | 0.123 s | 0.283 ms | 10.2 ms | 1,714,004 | 0 |
| conditioned | 0.113 s | 0.216 ms | 8.6 ms | 1,742,852 | 0 |
| residual | 0.071 s | 0.189 ms | 7.6 ms | 986,408 | 0 |

Swift, after the artifacts are decoded, in the same XCTest process:

| Measure | Value |
|---|---|
| Cold init of all three compiled models | 798,307 µs |
| Warm 48-step ensemble | 38,496 µs |
| `VmRSS` before and after that walk | 100,032 KiB |
| Process `VmHWM` | 173,336 KiB |

The high-water mark is the whole test process, which had already decoded the larger golden fixture. It is not an iPhone measurement.

## 4. Retrospective visualization

The existing chart, dashboard, and multi-epoch gate stay in place. `EvidenceProvenance.resolve(synthetic:)` is now part of both view models. A synthetic archive is labeled `synthetic`, `mayDisplayAsPersonalEvidence` is false, and the label is: "Synthetic research archive. These results are not personal research evidence." A `synthetic: false` fixture is labeled `personal` and stays offline. The two labels are not interchangeable. SwiftUI prints `model.evidenceProvenance.label` and the forecast origin. Those view bodies remain behind `canImport(SwiftUI)` and were not typechecked on this host.

`RetrospectiveVisualizationTests` checks three synthetic epochs (`training-2024-01`, `training-2024-03`, `independent-eval-2024-06`):

| Requirement | What the test locks |
|---|---|
| Native Trio scenarios | IOB `[100, 102]` and COB `[108, 109]` at the trajectory timestamps. UAM is the missing-scenario curve `native-missing-UAM`. |
| Frozen Aegis trajectories | `frozen-contextual-lgb` / `ensemble-v1` points `[110, 120]`. `frozen-contextual-lstm` / `lstm-v3` points `[100, 100]`. |
| Artifact versions | Curve ids contain model id, artifact version, and calibration version. An unfiltered chart keeps two point curves and reports no blended error. |
| Matured glucose | January matured curve is `[100, 100]` at `12:05Z` and `12:10Z`. Chart MAE is 15 mg/dL and RMSE is `sqrt(250)` for the LightGBM version, and 0 for the LSTM version. |
| Forecast origins | `forecastOriginUTC` is the record origin. A non-matching origin yields an empty chart and a nil origin. March and June origins differ from January. |
| Trajectory timing | Available native and Aegis curves use `trajectoryTiming` (`future_only`, first step 300 seconds). |
| Calibrated bands | LightGBM `0.05`/`0.95` draw lower `[90, 100]` and upper `[130, 140]`, coverage 1. The LSTM version with no quantiles is `uncertainty_unavailable` and coverage is nil. |
| Missing or expired native forecasts | UAM is unavailable and empty. ZT is `expired` with empty plotted points while the archive still holds `[1, 1]`. |
| Provenance | Synthetic charts and dashboards cannot be displayed as personal research evidence. A personal-flagged fixture gets the other label and is still offline. |
| No live overlay | `offlineReadOnly` is true. Live overlay, alerts, widgets, Live Activities, dosing advice, and a live observer are false. Evidence is not pooled across epochs. |

## 5. Boundary

| Category | Items |
|---|---|
| Shown on this host | Linux `swift test` of the merged package, 64/64, warnings as errors. Exact Python-to-Swift parity on the representative synthetic ensemble. Retrospective view models on synthetic epochs. The validation script's Linux refusal. |
| Not shown | macOS or iOS compilation, SwiftUI typechecking, Mach resource reads, file protection on a device, Core ML FP32/FP16 `predict`, any phone installation. |
| Prohibited | Edits under `Trio/`, `LoopKit/`, `TrioTests/`, or `.github/`. Production signing, TestFlight, live experimental forecasts, and treatment commands. |
