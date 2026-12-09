# Phase 2G Native Verification

**Phase:** 2G, Wave 4 of the Phase 1.10 track
**Repository:** XileForce/Trio
**Reviewed baseline:** `34bbe6c2825a607f3eecc4b311adbd92c0b8a372` on `aegis`
**Package:** `aegis-observational/`
**Operating mode:** Observational research only
**Installation authorization:** None
**Production Trio, LoopKit, TrioTests, signing, CI, and TestFlight:** Not modified

Synthetic fixtures only. No personal health record, no personalized checkpoint, and no live observer. Gate 1C is not passed.

---

## 1. Host

| Item | Value |
|---|---|
| OS | Ubuntu 24.04.5 LTS |
| Kernel | `6.18.67+` |
| Machine | `x86_64` |
| `uname -s` | Linux |
| `xcodebuild` | Absent |
| `xcrun` | Absent |
| `sw_vers` | Absent |
| Swift | 6.2.3 (`swift-6.2.3-RELEASE`), target `x86_64-unknown-linux-gnu` |

This host is not a Mac. `scripts/validate_macos_native.sh` was not run. That script also drives Core ML conversion, and Core ML prediction is not supported here.

## 2. Status of each native surface

**Overall outcome: `NATIVE_VALIDATION_REQUIRED`.**

| Surface | Status | What this run did |
|---|---|---|
| Linux Swift | **PASSED** | `swift test --package-path aegis-observational -Xswiftc -warnings-as-errors`. 85 tests, 0 failures, exit 0. |
| ONNX | **NOT_MEASURED** | `onnxruntime`, `onnx`, and `torch` are not installed. No graph was traced and no ORT session was executed. |
| macOS | **UNAVAILABLE** | `uname` is Linux. SwiftUI, `ProcessInfo` thermal state, Low Power Mode, and `mach_task_basic_info` were not executed. |
| Core ML | **NATIVE_VALIDATION_REQUIRED** | `coremltools` is not installed. `MLModel.predict` was not called. FP32/FP16 numerical parity was not measured. |
| iOS simulator | **UNAVAILABLE** | No iPhone Simulator SDK or runtime. |
| Physical device | **NOT_PERFORMED** | No app install, no `devicectl`, no phone observer. |

Linux Swift passing does not prove Apple framework behavior or Core ML `predict`. A later Mac run of `bash scripts/validate_macos_native.sh` is what would separate macOS execution from the simulator build and from Core ML `predict`. A Mac result would still not be a physical-device result. `iphone_compatibility_claimed` stays false.

## 3. Linux Swift suite

| Item | Value |
|---|---|
| Command | `swift test --package-path aegis-observational -Xswiftc -warnings-as-errors` |
| Started | 9:21 AM Pacific on Dec 9, 2026 (`2026-12-09T17:21:08Z`) |
| Finished | 9:21 AM Pacific on Dec 9, 2026 (`2026-12-09T17:21:24Z`) |
| Executed | 85 tests, 0 failures |
| Diagnostics | `-warnings-as-errors` stayed green |

Eighteen of those tests are new: `EvidenceContractTests`. The other 67 are the existing `aegis` suite, including context-288 contract lock, the synthetic study workflow, and representative LightGBM parity.

On this run the representative ensemble test reported maximum absolute error **0** on the synthetic fixture, 19,215 nodes walked, cold init 811,358 µs, warm trajectory 39,733 µs, `VmRSS` 101,640 KiB before and after, and process `VmHWM` 175,268 KiB. Those figures are the XCTest process on this Linux host. They are not an iPhone measurement.

## 4. Python contract tests

| Item | Value |
|---|---|
| Command | `pytest aegis-research/tests/test_phase2g_evidence_contract.py -q` |
| Pytest | 9.2.0 on Python 3.12 |
| Started | 9:23 AM Pacific on Dec 9, 2026 (`2026-12-09T17:23:01Z`) |
| Finished | 9:23 AM Pacific on Dec 9, 2026 (`2026-12-09T17:23:02Z`) |
| Executed | 20 tests, 0 failures |

The 20 tests are the 17 shared cases plus byte-identity of the two fixture copies, builder parity with the committed fixture, and the selected LSTM constants.

## 5. Export contract that this phase did not change

`lstm_typed_step_v1` stays the selected graph. Context length does not add parameters. Context 144 stays rejected.

| Field | Contract |
|---|---|
| Context | 288 steps |
| Channels | 19 |
| Observation masks | 19 |
| Packed input | `batch × 288 × 38` |
| Output | `batch × 48 × 3` |
| Parameters | 31,177 |
| Weights | Synthetic. Not a published checkpoint. |
| Ensemble weights | Unchanged at 0.5 / 0.5. Not retuned. |
| Rejected input | Context 144, and any other context that is not 288 |

`EvidenceContractTests.testContext144StaysRejected` and the Python case `rejected_context_144` both stop with `export_contract` when the descriptor hash matches a context-144 epoch. A matching hash does not make the retired width acceptable.

No rejected feature family was added. `phase19_baseline_epoch` was not opened or rewritten.

## 6. Boundary

| Category | Items |
|---|---|
| Shown on this host | Linux Swift 85/85 with warnings as errors. Python evidence contract 20/20. Context 288 remains the only accepted LSTM width. Context 144 is rejected. |
| Not shown | ONNX Runtime execution, macOS or iOS compilation, SwiftUI typechecking, Mach resource reads, file protection on a device, Core ML FP32/FP16 `predict`, any phone installation. |
| Prohibited | Edits under `Trio/`, `LoopKit/`, `TrioTests/`, or `.github/`. Production signing, TestFlight, live forecasts, and treatment commands. |
