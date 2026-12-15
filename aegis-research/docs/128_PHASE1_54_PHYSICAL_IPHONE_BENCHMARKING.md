# Phase 1.54 — Isolated Physical iPhone Benchmarking

## 1. Scope & Baseline

- **Repository:** `XileForce/Trio`
- **Branch:** `aegis`
- **Starting Baseline:** `9440f1b0ab91f29a4bae3c96b7d314dce012f9a8`
- **Development Hardware:** Apple M5 Pro, 24GB unified memory, Xcode 27.2
- **Physical Device:** Owner-authorized iPhone Duo (`iPhone19,4`, iOS `27.3`, `arm64e.x1`), paired and Developer Mode enabled (`org.aegis.syntheticresearch`, sandboxed and disconnected from Trio/HealthKit/pump).
- **Primary Objective:** Execute bounded synthetic benchmarking of `AegisSyntheticResearch` on the physical iPhone Duo across Core ML compute policies (`cpuOnly`, `cpuAndGPU`, `cpuAndNeuralEngine`, `all`), measure cold/warm latency, memory stability, `xctrace` accelerator placement, thermal/battery state, and synthetic failure isolation.

## 2. Test Host & Fixture Packaging

- Staged synthetic Core ML & LightGBM fixtures (`6.3M`) via `aegis-observational/scripts/stage_synthetic_fixtures.py` and bundled `SyntheticFixtures` into `AegisSyntheticResearch.xcodeproj` (`aegis-observational/.gitignore` updated so `SyntheticResearchApp/SyntheticFixtures/` stays untracked; signing team IDs kept outside Git).
- Installed and launched `org.aegis.syntheticresearch` on the physical iPhone Duo without touching Trio, pump communication, HealthKit, or private glucose records.

## 3. Physical-Device Compute-Policy Benchmark (`--compute-units`)

Executed `SyntheticIntegratedResearch.compareComputeUnits` (`fp32` and `fp16`) plus isolated per-policy cold compile/load, first prediction, and 20 warm iterations on `lstm_typed_step_v1_fp32.mlpackage` and `lstm_typed_step_v1_fp16.mlpackage`:

| Precision | Policy | Status | Max Diff vs CPUOnly | Max Diff vs Python | Cold Compile+Load (ms) | First Pred (ms) | Warm Median (ms) | Warm p95 (ms) | Warm p99 (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | `cpuOnly` | `NUMERICAL_PARITY_PASS` | `0.0` | `1.192e-07` | `24.01` | `0.41` | `0.15` | `0.15` | `0.15` |
| `fp32` | `cpuAndGPU` | `NUMERICAL_PARITY_PASS` | `0.0` | `1.192e-07` | `24.84` | `0.43` | `0.15` | `0.15` | `0.15` |
| `fp32` | `cpuAndNeuralEngine` | `NUMERICAL_PARITY_PASS` | `0.0` | `1.192e-07` | `30.20` | `0.44` | `0.15` | `0.16` | `0.16` |
| `fp32` | `all` | `NUMERICAL_PARITY_PASS` | `0.0` | `1.192e-07` | `31.72` | `0.45` | `0.15` | `0.15` | `0.15` |
| `fp16` | `cpuOnly` | `NUMERICAL_PARITY_PASS` | `0.0` | `9.176e-04` | `23.04` | `0.23` | `0.10` | `0.11` | `0.11` |
| `fp16` | `cpuAndGPU` | `NUMERICAL_PARITY_PASS` | `0.0` | `9.176e-04` | `23.85` | `0.24` | `0.10` | `0.11` | `0.11` |
| `fp16` | `cpuAndNeuralEngine` | `NUMERICAL_PARITY_PASS` | `0.0` | `9.176e-04` | `33.21` | `0.26` | `0.11` | `0.11` | `0.11` |
| `fp16` | `all` | `NUMERICAL_PARITY_PASS` | `0.0` | `9.176e-04` | `33.58` | `0.31` | `0.10` | `0.12` | `0.12` |

- **Memory (`--compute-units`):** `current_rss_bytes` `28,737,536` (`27.4 MiB`) -> `65,142,784` (`62.1 MiB`); `peak_rss_bytes` `28,770,304` -> `65,814,528` (`62.8 MiB`).

## 4. Complete Synthetic Research Cycle (`--fixture ordinary --benchmark --diagnostics`)

Executed `1` cold cycle + `30` warm synthetic cycles on the physical iPhone Duo (`cpuOnly_fp32`):

- **Initialization (`total_ms` = `207.43 ms`):** `fp32_verify_compile_load_ms = 54.36 ms`, `fp16_verify_compile_load_ms = 28.30 ms`, `tree_and_fixture_ms = 124.73 ms`.
- **First run (`complete_ms` = `18.15 ms`):** `preprocessing_ms = 1.44 ms`, `lstm_ms = 0.68 ms`, `tree_ms = 12.00 ms`, `ensemble_uncertainty_ms = 0.19 ms`, `serialization_ms = 3.82 ms`.
- **30 warm cycles:**
  - `complete_ms`: median `21.702 ms`, p95 `27.690 ms`, max `30.196 ms`
  - `tree_ms`: median `11.996 ms`, p95 `14.085 ms`, max `17.244 ms`
  - `lstm_ms`: median `0.763 ms`, p95 `0.877 ms`, max `0.921 ms`
  - `preprocessing_ms`: median `1.383 ms`, p95 `1.490 ms`, max `1.987 ms`
  - `ensemble_uncertainty_ms`: median `0.130 ms`, p95 `0.143 ms`, max `0.168 ms`
  - `serialization_ms`: median `7.204 ms`, p95 `10.226 ms`, max `16.396 ms`
- **Memory across 30 warm cycles:** `current_rss_bytes` `45,547,520` (`43.4 MiB`) -> `84,623,360` (`80.7 MiB`); `peak_rss_bytes` `45,563,904` -> `84,623,360` (`80.7 MiB`).
- **On-device parity (`5` cases each):** `fp32/*` maxAbs = `1.192e-07`; `fp16/*` maxAbs <= `9.176e-04`.

## 5. Verified Accelerator Placement (`xcrun xctrace` Core ML Template)

Recorded a `6.0 s` `Core ML` Instruments trace (`xcrun xctrace record --template 'Core ML'`) on the physical iPhone Duo while running `--compute-units` across all 4 policies (`cpuOnly`, `cpuAndGPU`, `cpuAndNeuralEngine`, `all`):

- `ane-hw-intervals` table: **`0` rows** (no ANE hardware execution).
- `metal-application-encoders-list` table: **`0` rows** (no GPU Metal compute encoders).
- Combined with `maxAbsDiffVsCPUOnly = 0.0` and identical warm medians (`0.15 ms` FP32, `0.10 ms` FP16) across all 4 policies, **verified actual execution placement is CPU-only across all requested compute policies**.

## 6. Energy, Thermal & Form-Factor Assessment

- **Thermal state (`ProcessInfo.thermalState`):** `0` (`nominal`) before -> `0` (`nominal`) after.
- **Battery / charging state (`UIDevice`):** `batteryState = 2` (`charging` via wired USB), `batteryLevel = 0.80 -> 0.80` (`80%`).
- **Energy measurement status:** `UNMEASURED_USB_CHARGING_SHORT_WORKLOAD` (genuine battery impact is unmeasured while USB-charging over a short bounded run).
- **Projected daily compute time (288 cycles/day @ 5-min cadence):** `288 * 21.702 ms = 6.25 seconds/day` (`0.043 seconds/day` for standalone LSTM at `0.15 ms`).
- **Duo form-factor / hinge transitions:** `UNMEASURED_INTERACTIVE_HINGE_TRANSITION` (launched headlessly via `devicectl`; interactive folded/unfolded hinge transitions were not exercised).

## 7. Failure-Isolation Scenarios on Physical iPhone Duo

Executed all 4 synthetic failure fixtures via `devicectl device process launch`:

| Scenario | Observed `contextStatus` | Observed `archiveStatus` | Notes |
|---|---|---|---|
| `missingContext` | `Missing context` | `Archive checksums verified` | `missingContextCells = 5472` |
| `unavailableModel` | `Model unavailable` | `Archive checksums verified` | Explicit abstention |
| `invalidArtifact` | `Invalid artifact rejected` | `Archive checksums verified` | Invalid fixture rejected |
| `storageFailure` | `FP32 inference available` | `Research storage failed; no archive published` | Explicit storage failure |

## 8. Performance Decision

- **Recommendation:** Retain canonical **`cpuOnly_fp32`**. With warm LSTM inference at `0.15 ms` and a complete synthetic research cycle at `21.702 ms` (`6.25 s/day` projected at 288 cycles/day), CPU-only FP32 is already computationally inexpensive and matches Python to `1.192e-07` on synthetic fixtures. No model redesign or compute-policy promotion is warranted.

## 9. Preserved Desktop & Evaluation Baselines

- **Desktop baseline (Phase 1.53):** Preserved (`11/11` components, `20,352` cells, `max_abs_error = 4.658330408346956e-05` mg/dL, `47` native + `25` Python-prepared features, `cpuOnly_fp32`).
- **Independent evaluation (`phase120a_eval_protocol_v1`):** `READY_AWAITING_NEW_OBSERVATIONS` (`0` eligible new origins).

```text
Portfolio: RETAINED
Candidates: FROZEN
Training: NONE
Recalibration: NONE
Model promotion: NONE
Production modifications: NONE
Personalized mobile deployment: NONE
Gate 1C: PROSPECTIVE_VALIDATION_PENDING
Live observation: NOT_AUTHORIZED
Treatment: PROHIBITED
```
