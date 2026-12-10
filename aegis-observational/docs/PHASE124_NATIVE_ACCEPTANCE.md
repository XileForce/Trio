# Trio Aegis Phase 1.24 / 2U — Apple-native acceptance

**Measured PASS for isolated macOS Swift, the synthetic Swift-to-Python archive, both Core ML precisions, and iOS Simulator build and execution.** The Core ML evidence is CPU-native; successful broader configurations do not establish GPU or Neural Engine execution. These results do not validate personalized models, clinical performance, or use on a treatment device.

- Branch: `aegis`; required baseline: `0de57526f7837f1b8625674f455d96bd665a2642`.
- Measured source: `169a4ad72d578fc8e2bf72fe2dffdb6882917df0`, clean. Run ID: `run.r25YnLfl`.
- [Environment and dependency inventory](PHASE124_NATIVE_MACOS_ENVIRONMENT.md) · [machine-readable handoff](phase124-native-evidence/native_validation.json) · [archive verification](phase124-native-evidence/archive_validation.json) · [Core ML measurements](phase124-native-evidence/coreml_validation.json).

## Acceptance matrix

| Capability | Disposition | Evidence |
|---|---|---|
| macOS observational Swift execution | **Measured PASS** | 89 executed, 0 failures, 0 skips; XCTest 12.049 s; command wall time ~14 s |
| macOS telemetry Swift execution | **Measured PASS** | 3 executed, 0 failures, 0 skips; XCTest 0.007 s; command wall time ~1 s |
| Native synthetic tree inference | **Measured PASS** | Python reference maximum absolute difference 0 for point, lower and upper outputs |
| Native synthetic uncertainty | **Measured PASS** | 48/48 valid Method C cells; maximum absolute difference 0 for error estimate, half-width and bounds |
| Swift-to-Python archive verification | **Measured PASS** | V2 schema, 3 expected records and digests, 74 scored synthetic cells |
| Core ML FP32 conversion | **Measured PASS** | 156,054 bytes; [artifact manifest](phase124-native-evidence/fp32.manifest.json) |
| Core ML FP32 inference parity | **Measured PASS** | CPU-only max / mean absolute difference: 1.19209290e-7 / 2.20033043e-8; max tolerance 0.001 |
| Core ML FP16 conversion | **Measured PASS** | 83,917 bytes; [artifact manifest](phase124-native-evidence/fp16.manifest.json) |
| Core ML FP16 inference parity | **Measured PASS** | CPU-only max / mean absolute difference: 6.50249422e-4 / 1.41436032e-4; max tolerance 0.05 |
| iOS simulator build | **Measured PASS** | Generic iOS Simulator destination; signing disabled; command wall time ~2 s |
| iOS simulator execution | **Measured PASS** | iPhone 17 / iOS 26.5; 89 executed, 0 failures, 0 skips; XCTest 12.323 s, xcresult action 16.030 s, command wall time ~17 s |
| Hardware-specific execution | **CPU-only verified by explicit configuration** | CPU+GPU and ALL passed; GPU not attributed. CPU+Neural Engine unavailable: this runtime did not enumerate a Neural Engine device. |
| Physical-device validation | **NOT_PERFORMED** | Simulator is not an iPhone result |
| Personalized native inference parity | **NOT_PERFORMED** | No private checkpoints, exports or evaluation timestamps |
| Live observational collection | **NOT_AUTHORIZED** | No HealthKit collection or writes, or pump integration |

The observational Swift run used warnings-as-errors and exercised lightweight inference and abstention, archive integrity, research-only controls, storage and cancellation failures, resource sampling, Method C and retrospective view models. The simulator additionally rendered the synthetic SwiftUI comparison chart to a nonempty image via `ImageRenderer`; this is a runtime smoke test, not a visual design review. Its storage calls accepted the file-protection API writes, but Foundation returned no protection attribute on readback for either `manifest.json` or `records/1.json`. Device data protection and lock-state semantics remain unverified. The independent telemetry suite exercised only the existing isolated research package, without real HealthKit queries.

## Handoff and bounded fixes

- The shell records each command's real exit, elapsed whole seconds and separate log without changing global `errexit`. A POSIX regression injects a first-command exit of 42 and confirms later commands and final disposition still run. Each invocation creates a new child run directory, leaves previous or user-owned files alone, and records its source revision and working-tree state.
- Archive validation invokes the existing Python v2 verifier for checksums and invariants, then requires the expected identities, horizons, explicit nulls, evidence classification and exact Python fixture forecast/interval matches. Core ML validation checks the frozen architecture, shape, nonfinite counts, metrics, runtime classification, artifact checksums and genuine rejection outcomes; existence alone cannot pass.
- Cached evaluation checks model IDs and freeze-bound digests, actual embedded origins and applicable uncertainty digests. Legacy arrays with missing provenance stay `PARTIAL_LEGACY_EVIDENCE`; contradictions fail instead of being filled in. New Phase 1.20 evaluation bundles embed origins at write time. Method C applies Python's coefficient lower bounds (1, 0, 1e-6), preserves mandatory dependency identity checks and preserves independently valid points when uncertainty is unavailable or overflows.
- Native execution exposed two host assumptions: the Swift profile test was reading Linux-only `/proc/self/status` and requiring a nonzero peak, and the Python archive test always dispatched through WSL. The profile tests now use Darwin Mach RSS and `getrusage` peak independently; the existing archive check runs Swift directly on POSIX and retains WSL dispatch on Windows. The existing export test now recognizes that successful native prediction can happen on macOS without implying that the legacy export probe established parity.

## Synthetic Swift archive and timings

The complete, partial and short records contain **48/48**, **24/48**, and **2/2** available cells, respectively. The partial tail remains null with no uncertainty. Each available cell has ordered quantiles. The archive and each exact serialized record digest passed; the archive SHA-256 is `23947fbb74993fb0acd050afe3d337b018ab3451a258f66bfc68aabc84d71663`. Synthetic constant-outcome reconciliation used verified availability timestamps, scored 74 cells, and left the source archive unchanged. These are fixture outputs, not plausible clinical predictions or scorecards. Method C used a deterministic synthetic disagreement; it was not a personalized reliability check.

| Swift debug harness workload | Repetitions | Median or single (ms) | p95 (ms) |
|---|---:|---:|---:|
| Initialize three compiled tree members | 1 | 671.327 | — |
| Warm three-member single horizon | 50 | 0.486 | 0.524 |
| Warm 48-step ensemble | 50 | 23.274 | 27.559 |
| Method C arithmetic, 48 steps | 50 | 0.01633 | 0.01988 |
| Encode, hash and atomically write archive and manifest | 50 | 8.436 | 10.435 |

The separate macOS representative Swift test observed current RSS 140,512 → 141,120 KiB and process-lifetime peak RSS 284,800 KiB. These are process measurements, not model-exclusive memory.

## Synthetic contextual LSTM

The selected export uses the unchanged `lstm_typed_step_v1` contract: context 288, 19 values plus 19 masks, width 38, 31,177 parameters, and 48 steps by 3 quantiles. The fixed Core ML package input is `[1,288,38]` and output is `[1,48,3]`. Five deterministic batch-one inputs (fully observed, missing masks, alternate masked pattern, all missing, boundary pattern) were compared against identical eager FP32 PyTorch references regenerated from the same seed. Every output shape matched and there were zero nonfinite outputs. Differences are in **native model-output units**, not mg/dL. ONNX opset 18 was also measured: maximum absolute difference 1.19209290e-7 for both single and batch-two inference.

Synthetic weight SHA-256: `0cf3db6e2401c2282473f664bae0d9a31a5d592adda976c9a4a642cb5d433cb5`. Reference tensor NPZ SHA-256: `53e5a20c01090ea43cdd0df40b102444a78b0ef719d75be97043bf59e7c1a603`. The machine-readable report records the ONNX, sidecar and reference checksums, and package manifests record each file's checksum. The checksums establish consistency with artifacts generated by the synthetic run, not third-party provenance authentication.

| Precision | Core ML configuration | Initialization (ms) | First predict (ms) | Warm median (ms) | Warm p95 (ms) |
|---|---|---:|---:|---:|---:|
| FP32 | CPU_ONLY | 45.704 | 0.556 | 0.233 | 0.261 |
| FP32 | CPU_AND_GPU | 39.645 | 0.516 | 0.222 | 0.233 |
| FP32 | ALL (default) | 45.054 | 0.575 | 0.231 | 0.323 |
| FP16 | CPU_ONLY | 40.720 | 0.452 | 0.150 | 0.201 |
| FP16 | CPU_AND_GPU | 58.284 | 0.499 | 0.153 | 0.169 |
| FP16 | ALL (default) | 41.891 | 0.478 | 0.157 | 0.221 |

Each valid configuration used 50 warm predictions, rotating through the five cases; the table shows descriptive timings, not formal comparisons. Initialization measures construction of a new `MLModel` from the package in an already-running export process; earlier conversion/probes may have warmed system caches. For each precision, max and mean error were identical across the three executed configurations. For CPU-only, current RSS before → after was 494,108,672 → 494,911,488 bytes (FP32) and 494,977,024 → 495,403,008 bytes (FP16). Process-lifetime peaks observed at those stages were 494,911,488 and 495,648,768 bytes. Python allocator peaks were 30,160 and 29,666 bytes; these omit native allocations. None of these figures predicts physical-device battery life.

**Negative checks:** Both packages rejected invalid shape, context 144 and a missing package; artifact verification rejected an incompatible package manifest, an invalid evidence manifest, incorrect expected identity, and tampered weights. When the tampered packages deliberately bypassed the artifact gate, Core ML accepted both: FP32 had no detected output change and FP16 changed output. Neither counts as runtime rejection. The retained exporter additionally probed truncated weights and emitted BNNS diagnostics for those intentionally malformed packages; those are not failures of the intact packages.

## Reproduction and evidence

After setting up the isolated environment above, run from the repository root:

```bash
WORK="$HOME/aegis-native-1.24"
AEGIS_VALIDATION_DIR="$WORK" AEGIS_PYTHON="$WORK/venv/bin/python" \
  AEGIS_SIM_DERIVED_DATA="$WORK/simulator-derived" \
  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  aegis-observational/scripts/validate_macos_native.sh

(cd aegis-research && OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  "$WORK/venv/bin/python" -m pytest -o addopts='' -q -ra \
  tests/test_phase123a_handoff_corrections.py tests/test_phase120a_eval_completion.py \
  tests/test_phase119_cache_and_modes.py::test_prediction_bundle_checksum_and_matched_portfolio_eval \
  tests/test_phase121_readiness_and_archive.py tests/test_phase122_harness_and_archive.py \
  tests/test_phase17_native_export.py)
```

The Python acceptance command reported `18 passed, 6 skipped, 13 warnings in 7.91s`. The six skips require private frozen models or the private historical epoch and remain local-validation requirements. An earlier exploratory invocation ran the existing cache-key unit test's fit on random arrays with a mathematical target; it did not train on glucose or produce any retained research model, and this test was excluded from the acceptance command. Full raw logs, `simulator.xcresult`, generated synthetic models and reference tensors remain outside this repo under `$HOME/aegis-native-1.24/run.r25YnLfl`. [Log excerpts](phase124-native-evidence/validation-log-excerpts.txt) and JSON evidence are retained here; no model binaries or virtual environments are tracked.

## Remaining requirements

A separately reviewed disconnected-device phase still needs an authorized isolated device, a scoped study and data-handling review, local-only verification of private frozen artifact and normalization provenance, measured physical-device Core ML execution and resource budgets, and lock-state data-protection checks. Do not interpret synthetic compatibility, archive integrity, or simulator behavior as the ability to make treatment decisions.

Existing glucose portfolio **RETAINED**; candidates **FROZEN**. New glucose-model training, reliability training, recalibration, model promotion and production changes: **NONE**. Gate 1C: **PROSPECTIVE_VALIDATION_PENDING**. Real Trio complementarity: **NOT_MEASURED**. Treatment: **PROHIBITED**.
