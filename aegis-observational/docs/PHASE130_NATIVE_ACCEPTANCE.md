# Phase 1.30 / 2AA — isolated native research acceptance

Synthetic, retrospective engineering evidence only. Starting revision: `a2db2fa540310b55d9467a4f6df8d30439e43d1b`. The original Phase 1.29 kit is unchanged. The [versioned v2 kit](../../aegis-research/native_reference_kit/phase130_v2/) and [feature coverage matrix](PHASE130_NATIVE_FEATURE_COVERAGE.md) describe the public source contracts and provenance. LightGBM 4.7.0 was already present in the pinned environment; no install or fitting was needed.

## Measured dispositions

Maximum absolute differences are macOS / iPhone 17 iOS 26.5 Simulator unless otherwise noted.

| Capability | Disposition | Difference / limitation |
|---|---|---|
| Bounded numeric LightGBM v4 representation | `SYNTHETIC_STRUCTURAL_PARITY_VERIFIED` | Independent LightGBM structural/prediction checks: regression and quantile, numeric ≤, NaN/None, both default directions, constant leaves, multiple trees and depth 21; native probe max 0 / 0 vs 1e−9. |
| Dedicated 30- and 60-minute heads, calibration and gate | `SYNTHETIC_STRUCTURAL_PARITY_VERIFIED` | Each horizon: four valid and five unavailable cases, exact reasons, output max 0 / 0 vs 1e−9 synthetic mg/dL. Separate lineage identities were checked; neither frozen lineage was selected. |
| Raw 72-feature preparation | `PARTIAL_SYNTHETIC_COMPATIBILITY` | 47/72 populated raw slots, max 0 / 0 vs 1e−8. 23 different slots verified for conditional masking of prepared inputs, max 0 / 0; two more slots are prepared controls. 25/72 unsupported raw. |
| Context-288 raw, observation masks, normalization and packing | `SYNTHETIC_STRUCTURAL_PARITY_VERIFIED` | Seven full 288 × 19 windows and 288 × 38 packed tensors: max 0 / 0 vs 1e−7; masks exact. Context 144 rejected. Verified for the supported synthetic streams only. |
| Independent, conditioned, residual and broad/recent graph composition | `SYNTHETIC_STRUCTURAL_PARITY_VERIFIED` | Components 0 / 0; graph and parent max 2.8422e−14 / 2.8422e−14 vs 1e−9 synthetic mg/dL. Batch test: a nonfinite residual in the second row makes the whole batch unavailable at that horizon, even when the first row alone is valid. |
| Core ML FP32 CPU-only | `SYNTHETIC_STRUCTURAL_PARITY_VERIFIED` | Three new inputs: 0 / 2.3842e−7 vs 0.001. Preserved simulator five-case max/mean 1.1921e−7 / 2.1386e−8. Raw model-output units. |
| Core ML FP16 comparison only | `SYNTHETIC_STRUCTURAL_PARITY_VERIFIED` | Three new inputs: 1.5982e−3 on both platforms vs 0.05. Preserved simulator five-case max/mean 6.5025e−4 / 1.4144e−4. Raw model-output units, no promotion. |
| Inverse target transform | `SYNTHETIC_STRUCTURAL_PARITY_VERIFIED` | 0 / 1.5497e−6 vs 0.013 synthetic mg/dL. |
| Equal blend and horizon calibration | `SYNTHETIC_STRUCTURAL_PARITY_VERIFIED` | 2.8422e−14 / 7.7486e−7 vs 0.02 synthetic mg/dL. Negative pads and invalid graph weights rejected. |
| Method C uncertainty | `SYNTHETIC_STRUCTURAL_PARITY_VERIFIED` | 5.6844e−14 / 1.0654e−6 vs 0.02 synthetic mg/dL; valid masks matched. Existing coefficient, nonfinite-arithmetic and dependency-identity tests run unchanged. |
| Integrated offline engine and v2 archive | `SYNTHETIC_STRUCTURAL_PARITY_VERIFIED` | Seven harness launches. Python verified 63 extended and 129 dedicated short-horizon generations, with distinct model identities. Existing archive replay, conflict rejection and missingness checks ran. Interrupted and storage-failure paths published no archive. |
| Frozen personalized artifacts and fitted values | `BLOCKED_PRIVATE_METADATA_REQUIRED` | No access, no transfer, no validation; see below. |
| Other native representations | `UNSUPPORTED_NATIVE_REPRESENTATION` | Swift does not ingest raw model text. The offline converter verifies the bounded synthetic form via LightGBM; categorical splits, zero-as-missing in this converter, linear leaves, other objectives and trees outside native resource bounds are unsupported here. |
| Personalized inference, physical-device validation and other research arms | `NOT_PERFORMED` | No device installation, accelerator attribution, or device performance/lock-state conclusion. |

The fixture probabilities, calibration pads, intervals and any gate cutoffs are synthetic engineering values only. Short-horizon abstention: `ABSTAIN_SCHEMA_MISMATCH`, `MISSING_ARTIFACT`, `ABSTAIN_STALE_OR_MISSING_CGM`, `ABSTAIN_POST_GAP_WARMUP`, `ABSTAIN_OOD_INPUT`, and `ABSTAIN_INTERVAL_TOO_WIDE`. Artifact metadata or unsupported format rejects at compilation (e.g., `short_horizon_metadata` and `unsupported_representation`); overflow produces `NONFINITE_OUTPUT`, and crossed bounds produce `INVALID_UNCERTAINTY_BOUNDS`. The Phase 1.29 batch audit was a 32-origin sample, not proof of historical invariance; no historical benchmark was rerun.

## Performance

Times are milliseconds. Extended warm timings are median / p95 of five macOS and 20 simulator iterations, each with three windows. These are observed debug-run measurements, not device projections. The macOS trials overlapped simulator activity.

| Stage | macOS | iOS Simulator |
|---|---:|---:|
| Offline kit load, integrity and compile | 520.029 | 413.437 |
| Extended artifact load and compilation | 236.484 | 147.114 |
| Extended offline preparation and packing | 7.888 / 22.545 | 6.124 / 6.648 |
| Extended tree graph | 1.849 / 11.440 | 1.610 / 1.806 |
| Extended FP32 Core ML | 4.400 / 45.806 | 6.156 / 7.409 |
| Ensemble/calibration/Method C | 0.407 / 0.847 | 0.350 / 0.384 |
| Archive publication, three records | Not timed on this path | 25.532 / 29.715 |
| Extended total excluding publication | 16.140 / 79.177 | 13.901 / 16.171 |
| Extended total including publication | Not timed on this path | 40.477 / 44.402 |

Dedicated short-horizon inference median was **0.0386 / 0.0360 ms**, after feature preparation. Simulator cold harness initialization was **3,043.350 ms** (tree/fixture **2,817.180**, FP32 verify/compile/load **136.600**, FP16 **89.494**). macOS extended RSS was **152,092,672 → 153,223,168 bytes**, process peak **291,340,288**. Simulator extended RSS was **379,650,048 → 386,007,040 bytes**; whole harness RSS **269,303,808 → 387,432,448 bytes**, peak **387,432,448**.

**Structural-scale macOS benchmark:** two graphs, each with 97 boosters, 2,920 trees and 178,120 point nodes, with a two-row synthetic batch. Each graph has 48 direct boosters, one conditioned booster, and 48 residual boosters. The synthetic 61-node template repeats solely to exercise structural scale. Load/seal/validation/compile **97,447.384 ms** (includes compatibility quantile slots required by the existing artifact envelope, not counted in the evaluated graph sizes); five warm iterations **37.425 / 42.585 ms** median/p95. RSS **172,507,136 → 204,521,472 bytes**; process peak **291,340,288 bytes** includes preceding tests. This benchmark measures sized graph execution, not personalized accuracy, cold deployment suitability or simulator scale performance.

**Single-record publication after existing generations**, not generation creation throughput:

| Existing generations | 0 | 16 | 64 | 128 |
|---|---:|---:|---:|---:|
| Simulator | 2.543 | 2.837 | 6.809 | 12.956 |
| macOS | 208.413 | 4.750 | 25.366 | 12.137 |

These are single samples, not percentile estimates; macOS elapsed times were noisy. The simulator showed increasing publication cost. The writer enumerates existing generations and opens each manifest for conflict detection; the sweep did not separately profile time inside that scan. If repeat profiling isolates it, measure a verifier-owned bounded in-memory digest cache built from immutable manifests under a single-writer contract, invalidate/rebuild on external changes or restart, and retain a full-scan fallback. Require equivalent replay/conflict/corruption behavior before adopting it. No mutable index was added.

## Recorded test runs

```text
Executed 99 tests, with 0 failures (0 unexpected) in 129.081 (129.105) seconds
Executed 3 tests, with 0 failures (0 unexpected) in 0.012 (0.014) seconds
** TEST BUILD SUCCEEDED **
** BUILD SUCCEEDED **
Executed 99 tests, with 0 failures (0 unexpected) in 24.881 (24.928) seconds
** TEST EXECUTE SUCCEEDED **
..ss....s......s.....s                                                   [100%]
"status": "SIMULATOR_SYNTHETIC_PASS",
"short_archives_verified": 129,
"structural_archives_verified": 63,
```

Swift: macOS observational 99, telemetry 3, simulator observational 99, no skips; the simulator test bundle staged existing synthetic Core ML packages. Portable Python: 17 passed, five skipped (three missing local frozen model sets, one missing frozen epoch, one missing local processed history); the command exited 0. Core ML logged simulator home-directory warnings and the existing Core ML tools compatibility warning for XGBoost 3.4.1 on fixture generation; neither changed measured results. The all-missing OOD probe triggers the Python reference's existing all-NaN reduction warning.

## Remaining requirements and safety boundaries

- **Private metadata:** verify sealed 30/60-minute boosters and lineage receipts; broad/recent boosters and graph/ridge/imputer/scaler/residual/weight manifests; parent blend weights and identities; Context-288 checkpoint, channel statistics and target transform; fitted horizon calibration offsets and floor pads; fitted Method C coefficients with provenance and dependencies. Require independent local parity against frozen references before any trust claim.
- **Unsupported preparation:** 25/72 raw inputs listed in the coverage matrix. Context-288 parity covers seven synthetic windows, not all real source recording or retroactive correction patterns.
- **Future boundary:** independent observational safety review, disconnected-device storage/resource/interruption validation, and separately authorized read-only Trio interfaces remain prerequisites. No production integration was added.
- Existing portfolio **RETAINED**; candidates **FROZEN**; training, new fitting, promotion and production changes **NONE**. Live observation **NOT_AUTHORIZED**; Gate 1C **PROSPECTIVE_VALIDATION_PENDING**; Trio complementarity **NOT_MEASURED**; treatment **PROHIBITED**.

## Screenshots for planning review

Four simulator captures were visually reviewed. The forecast remains the older explicitly nonphysiologic toy chart. The diagnostics badge describes the separate Phase 1.30 verification path, not the toy forecast.

- [Forecast](phase130-native-evidence/forecast.png)
- [Diagnostics](phase130-native-evidence/diagnostics.png)
- [Missing context](phase130-native-evidence/missing-context.png)
- [Storage failure](phase130-native-evidence/storage-failure.png)
- [Machine-readable simulator measurements](phase130-native-evidence/simulator-verification.json)
