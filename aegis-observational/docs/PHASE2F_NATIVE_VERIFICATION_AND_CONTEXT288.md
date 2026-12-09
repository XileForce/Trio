# Phase 2F Native Verification and Context-288 Export Contract

**Phase:** 2F section 18
**Repository:** XileForce/Trio
**Reviewed baseline:** `43a9a551ec63d763d0b395924d00800f00e5fd91` on `aegis`
**Package:** `aegis-observational/` (the merged tree)
**Operating mode:** Observational research only
**Installation authorization:** None
**Production Trio, LoopKit, TrioTests, signing, CI, and TestFlight:** Not modified

Synthetic weights and synthetic archives only. No personal health record, no personalized checkpoint, and no live observer.

---

## 1. Merged Swift suite

**Result: 67 tests, 0 failures, 0 compiler warnings.**

| Item | Value |
|---|---|
| Command | `swift test --package-path aegis-observational -Xswiftc -warnings-as-errors` |
| Toolchain | Swift 6.2.3 (`swift-6.2.3-RELEASE`), target `x86_64-unknown-linux-gnu` |
| Host | Ubuntu 24.04.5 LTS, kernel `6.18.67+`, `x86_64` |
| Started | 2:05 AM Pacific on Dec 9, 2026 (`2026-12-09 10:05:31Z`) |
| Finished | 2:05 AM Pacific on Dec 9, 2026 (`2026-12-09 10:05:46Z`) |
| Exit | 0 |
| Diagnostics | No `warning:` lines. `-warnings-as-errors` stayed green. |

The runner reported 67 XCTest cases. Three are new in this change: `Context288ContractTests` (1) and `ObservationalStudyProtocolTests` (2). The other 64 are the merged `aegis` suite, including representative LightGBM parity and the retrospective view models, executed together from this tree.

## 2. Apple and Core ML status

**Result: `NATIVE_VALIDATION_REQUIRED`.**

This host is not a Mac. The three execution targets stay separate. iPhone Duo was not used.

| Capability | Status on this host | What would prove it |
|---|---|---|
| macOS execution | **Unavailable.** `uname` is Linux. `xcodebuild`, `xcrun`, and `sw_vers` are absent. SwiftUI, `ProcessInfo` thermal state and Low Power Mode, and `mach_task_basic_info` were not executed. | `swift test` and `swift build` on Darwin, which compile the SwiftUI harness and the Darwin resource sampler. |
| iOS simulator execution | **Unavailable.** No iPhone Simulator SDK or runtime. | `xcodebuild` for `generic/platform=iOS Simulator`, then `xcodebuild test` on an available iPhone simulator. File protection (`completeUntilFirstUserAuthentication`) is compiled only for `os(iOS)`. |
| Physical iPhone execution | **Not performed.** | This change does not install an app, call `devicectl`, or attach an observer to a phone, including iPhone Duo. |

Linux `swift test` proves the package logic, the compiled LightGBM walk, storage, cancellation, disabled-state gates, the retrospective view models, the context-288 contract fixture, and the synthetic study workflow. It does not prove Apple framework behavior or Core ML `predict`.

Operator command, from `aegis-observational/`:

```bash
bash scripts/validate_macos_native.sh
```

On this host the ONNX measurement used `AEGIS_PYTHON` pointing at a virtualenv with PyTorch, ONNX Runtime, and coremltools, because the system `python3` does not have those packages. The script still defaults to `python3`.

The script writes a JSON report with `macos_execution`, `ios_simulator_execution`, and `physical_iphone_execution` as separate fields. On Linux it exits 2. This run's outcome is `NATIVE_VALIDATION_REQUIRED`, with macOS and iOS simulator `UNAVAILABLE` and physical iPhone `NOT_PERFORMED`. `iphone_compatibility_claimed` stays false.

## 3. Context-288 export contract

The selected Phase 1.8 graph is `lstm_typed_step_v1`. Context length does not add LSTM parameters. The export input is the 288-step window, not the retired context-144 export.

| Field | Contract |
|---|---|
| Context | 288 steps |
| Channels | 19 |
| Observation masks | 19 |
| Packed input | `batch × 288 × 38` |
| Output | `batch × 48 × 3` quantiles `(0.05, 0.5, 0.95)` |
| Hidden / layers | 64 / 1 |
| Parameters | 31,177 |
| Weights | Synthetic. Not the published checkpoint. |
| Rejected input | Context 144, and any other width that is not 288 |

Shared fixture `context288_lstm_contract_v1.json` is byte-identical under `aegis-research/tests/fixtures/` and `aegis-observational/Tests/Fixtures/`. Swift `Context288ContractTests` locks those fields. Python `test_phase2f_context288_contract.py` checks the same file against `contract_facts()` and an eager example of shape `(1, 288, 38)`.

### ONNX measurement on this host

`export_selected_contextual_lstm` traced the synthetic graph and executed it with ONNX Runtime on CPU. Status: `MEASURED`.

| Check | Result |
|---|---|
| ONNX input dims | `batch`, 288, 38 |
| Eager output | `[1, 48, 3]` and batch 2 `[2, 48, 3]` |
| Parameters | 31,177 |
| ORT vs eager FP32 max abs | `1.192e-7` (batch 1 and batch 2) |
| Context-144 input | Rejected |
| Bad shape `(1, 10, 38)` | Rejected |
| Truncated ONNX | Rejected |
| Corrupted graph | Rejected or changes the output |
| Missing external data | Rejected |
| Truncated external data | Rejected |
| Embedded ONNX | 130,944 bytes |
| External ONNX package | 131,588 bytes (larger than the embedded file) |
| ORT cold init | 0.00881 s |
| ORT warm inference (median of 10) | 0.000278 s |
| tracemalloc peak during the ORT loop | 13,518 bytes |

The tracemalloc peak is the Python allocator during the timed loop. It is not an iPhone measurement and does not include all native ONNX Runtime allocations.

Eager PyTorch `.half()` on CPU differs from the FP32 reference by max abs `4.661e-4`, inside the `5e-2` FP16 tolerance. That comparison is CPU float16 in PyTorch. It is not Core ML FP16 and not the Apple Neural Engine.

### Core ML packages

coremltools 9 converted FP32 and FP16 ML Programs on this Linux host. `MLModel.predict` then failed with: `Model prediction is only supported on macOS version 10.13 or later.`

| Package | Bytes | `predict` | Truncated spec rejected | Missing package rejected |
|---|---|---|---|---|
| `lstm_typed_step_v1_fp32.mlpackage` | 156,064 | Not executed | Yes | Yes |
| `lstm_typed_step_v1_fp16.mlpackage` | 83,927 | Not executed | Yes | Yes |

FP16 is 72,137 bytes smaller than FP32. Numerical FP32/FP16 agreement against the eager reference was not run, because `predict` did not run. `fp16_numerical_parity` and `native_execution` stay `NATIVE_VALIDATION_REQUIRED`. A later macOS run that actually calls `predict` would be `NATIVE_COREML_EXECUTED_ON_MACOS`. That result would still not be an iPhone result.

`test_phase17_native_export.py` and `scripts/validate_coreml_lstm.py` both encode this split: ONNX can be measured off a Mac; Core ML execution cannot.

## 4. Representative LightGBM parity

The existing representative ensemble test stayed green inside the 67-test run. Synthetic leaf values, one forest per member, 48 steps, depth 5, 31 leaves, 61 nodes per tree, 60 contextual features. Python and Swift maximum absolute error is **0** on point, `q05`, and `q95`.

| Measure | This run |
|---|---|
| Nodes walked | 19,215 |
| Cold init of the three compiled models | 789,055 µs |
| Warm 48-step ensemble | 38,405 µs |
| `VmRSS` before and after | 100,564 KiB |
| Process `VmHWM` | 173,788 KiB |

The high-water mark is the XCTest process. It is not an iPhone measurement.

## 5. Boundary

| Category | Items |
|---|---|
| Shown on this host | Linux `swift test`, 67/67, warnings as errors. Context-288 contract fixture. ONNX shape, FP32 parity, rejection of context 144, corrupted and missing files, cold and warm timing, and package size. Core ML packages converted, then `predict` refused. Representative LightGBM parity at max abs 0. |
| Not shown | macOS or iOS compilation, SwiftUI typechecking, Mach resource reads, file protection on a device, Core ML FP32/FP16 `predict`, any phone installation. |
| Prohibited | Edits under `Trio/`, `LoopKit/`, `TrioTests/`, or `.github/`. Production signing, TestFlight, live experimental forecasts, and treatment commands. |
