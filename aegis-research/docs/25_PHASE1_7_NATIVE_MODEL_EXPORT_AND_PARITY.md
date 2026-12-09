# Native model export and raw-input parity (Phase 1.7, Section 14)

Measured on Linux (kernel 6.18.67+, Python 3.12.3, Swift 6.2.3, CPU only) on 8 December 2026 at about 6:15 PM Pacific Time. The parent commit is `3cb3b6b1efd4c6aedee070a5157c76adabad9918`. Weights are synthetic. Archive rows are synthetic. No phone was installed. No private health data was loaded.

**iPhone compatibility is unestablished.** This host is not macOS. `coremltools.libcoremlpython` does not import, `coremlcompiler` did not run, and every `MLModel.predict` call stopped with `Model prediction is only supported on macOS version 10.13 or later.` A converted ML Program or an ONNX file is not an iPhone result. Core ML native execution and FP16 numerical parity are **`NATIVE_VALIDATION_REQUIRED`**.

The Wave 3 portfolio exported here is the contextual LSTM `lstm_typed_step_v1` and the contextual LightGBM multi-horizon ensemble. The LightGBM member stays on the native compiled evaluator, `CompiledLightweightModel`. PatchTST, the CGM-only neural finalists, Chronos-2 Small LoRA, and Chronos-3 Mini are not selected members and were not exported as ensemble models.

## Isolated conversion environment

`aegis-research/requirements-export.txt` pins the optional conversion stack:

| Package | Pin |
| --- | --- |
| coremltools | 9.0 |
| onnx | 1.23.2 |
| onnxruntime | 1.32.0 |
| onnxmltools | 1.16.0 |
| skl2onnx | 1.20.0 |
| protobuf | 7.36.2 |

The export virtualenv resolved the same versions already recorded in `aegis-research/requirements-export.lock.json`: torch 2.15.0+cpu, numpy 2.5.5, scipy 1.18.1, lightgbm 4.7.0, scikit-learn 1.9.1, plus the pins above. The lock was left unchanged. coremltools 9 disables its scikit-learn converter above scikit-learn 1.5.1 and documents torch 2.7.0 as its tested ceiling. Those warnings printed during conversion. The LSTM path uses the PyTorch converter, which completed.

When `coremltools`, `onnx`, `onnxruntime`, `onnxmltools`, or `skl2onnx` is missing, `export_selected_contextual_lstm` returns `status: BLOCKED`, `ok: false`, and `iphone_compatibility_claimed: false`. `pytest tests/test_phase17_native_export.py` in the research virtualenv then skips that test with a reason that starts with `BLOCKED`. A skip is not a pass. The same file in the export virtualenv runs the conversion and the parity checks. The lightweight JSON exporter does not import the conversion packages.

`ruff check` passed on `ml_research/phase17/native_contextual.py`, `ml_research/phase17/raw_trajectory.py`, `ml_research/mobile_export/selected_lstm_export.py`, `ml_research/mobile_export/chronos_recheck.py`, `tests/test_phase17_native_export.py`, and `scripts/generate_phase17_raw_trajectory_fixture.py`.

| Environment | `tests/test_phase17_native_export.py` |
| --- | --- |
| Research virtualenv, conversion packages absent | 3 passed, 1 skipped (`BLOCKED`) |
| Export virtualenv | 4 passed |

`.onnx` and `.mlpackage` files are gitignored. The measured binaries stayed in a temporary directory.

## Selected contextual LSTM

The exported graph is the trainable `TypedLSTM` (`lstm_typed_step_v1`), with the published Wave 2B scaling sidecar copied in and not re-estimated. It is not `LSTMCompactFinalist` and it is not the CGM-only finalist.

| Contract | Value |
| --- | --- |
| Parameters | 31,177 |
| Input | `batch × 144 × 38` (`packed_values_observed`, 19 channels × value and mask) |
| Hidden / layers | 64 / 1 |
| Output | `batch × 48 × 3` quantiles `0.05 / 0.50 / 0.95` |
| Target reconstruction | `median * 61.61469826965501 + 174.8958537818625` |
| Sleep channel | center 0, scale 1, method `zscore` (the published fallback) |
| Synthetic weight SHA-256 | `0cf3db6e2401c2282473f664bae0d9a31a5d592adda976c9a4a642cb5d433cb5` |
| Published checkpoint SHA-256 | `079825301b377b731b4f94d3ae6cc55c698c575ce011b362fa80ba5c3b5453a5` (not loaded) |

The published digest is recorded so a later run can see that these weights are a fresh synthetic draw of the same architecture. The sidecar JSON written beside the ONNX file is 4,603 bytes.

### ONNX and ONNX Runtime

Export used the legacy TorchScript ONNX path (`dynamo=False`, opset 18) with a dynamic batch axis. Torch 2.15 warns that this path is deprecated. The batch-size warning from the LSTM symbolic export did not change the batch-2 result: both batches match PyTorch within one float32 ulp.

| Measurement | Value |
| --- | --- |
| Operators | `Add`, `And`, `Concat`, `Constant`, `ConstantOfShape`, `Gather`, `Gemm`, `LSTM`, `Less`, `Mul`, `Reshape`, `Shape`, `Slice`, `Softplus`, `Sub`, `Transpose`, `Unsqueeze`, `Where` |
| Unsupported operators | none |
| ORT max abs, batch 1 | `1.1920928955078125e-7` |
| ORT max abs, batch 2 | `1.1920928955078125e-7` |
| Embedded `.onnx` | 130,944 bytes |
| External graph | 6,861 bytes |
| External weight data | 124,727 bytes, SHA-256 `979485e03bf615fa51aaa1aeeeffca1be67f77d0f9d2086eda5976d22acc095f` |
| Complete external package | 131,588 bytes (graph + data) |
| Cold `InferenceSession` | 0.004783 s |
| First inference | 0.000209 s |
| Warm inference, median of 10 | 0.000170 s |
| Warm-loop tracemalloc peak | 13,109 bytes |
| Warm-loop RSS delta | 65,536 bytes |
| Process VmHWM at the sample | 486,526,976 bytes |

The process high-water mark includes torch, ONNX Runtime, and coremltools already imported in the export process. It is the host footprint at measurement time, not an isolated model allocation. The tracemalloc peak and the RSS delta are the warm-loop figures after the session exists. Provider: `CPUExecutionProvider`.

Eager CPU `model.half()` max abs against the FP32 eager output is `4.7647953033447266e-4`. That number is a PyTorch CPU reference. It is not Apple Neural Engine output and it is not Core ML FP16 parity.

### Load failures

| Case | Result |
| --- | --- |
| Input shape `(1, 10, 38)` | ONNX Runtime `INVALID_ARGUMENT` (axis 1 expected 144) |
| ONNX truncated to 32 bytes | `INVALID_PROTOBUF` |
| One byte flipped at offset 64 | session load failed (`UnicodeDecodeError` on the protobuf) |
| External ONNX copied without its `.onnx.data` sibling | external-data path validation failed |
| External data truncated to 1 byte | initializer read out of bounds |
| Missing `.mlpackage` | `FileNotFoundError` |
| `model.mlmodel` replaced with two bytes | `DecodeError`: Core ML spec wire format corrupt |
| `weight.bin` replaced with two bytes | `MLModel()` returned on this Linux host |

The truncated `weight.bin` result is a Linux limitation. Without `coremltools.libcoremlpython`, the constructor does not read the weight blob, so a two-byte weight file is not rejected here. The spec protobuf is rejected. Native rejection of a bad weight blob remains part of **`NATIVE_VALIDATION_REQUIRED`**.

### Core ML FP32 and FP16

Both precisions converted to an iOS 18 ML Program. Neither was compiled to `.mlmodelc` and neither was executed.

| | FP32 | FP16 |
| --- | --- | --- |
| Package bytes | 145,120 | 78,486 |
| `Manifest.json` | 617 | 617 |
| `model.mlmodel` | 9,015 | 9,805 |
| `weight.bin` | 135,488 | 68,064 |
| Package bytes contain `float16` or `fp16` | no | yes |
| `predict` | macOS-only exception | macOS-only exception |
| Numerical parity | `NATIVE_VALIDATION_REQUIRED` | `NATIVE_VALIDATION_REQUIRED` |

FP16 is 66,634 bytes smaller. The spec grew by 790 bytes while the weight blob shrank from 135,488 to 68,064. The file layout is the same three paths. Outcome for the pair: **`NATIVE_VALIDATION_REQUIRED`**.

## Raw archive to LightGBM trajectory

The shared fixture is `phase17_raw_trajectory_parity_v1.json`.

| | |
| --- | --- |
| Schema | `aegis.phase17_raw_trajectory.v1` |
| Generator | `aegis.phase17_raw_trajectory.generator.v1`, seed 1701 |
| Bytes | 2,381,880 |
| SHA-256 | `a8a8b4488cc96fc4c380c3262379ae65e606ddbfae537ee4ed9991e1f7abd46f` |

The same bytes are in `aegis-research/tests/fixtures/` and `aegis-observational/Tests/Fixtures/`. `scripts/generate_phase17_raw_trajectory_fixture.py` is the writer. The Python test compares the two working-tree files directly.

The archive is eight synthetic days starting at Unix time `1700000100`: CGM every five minutes (2,305 rows), plus heart rate, steps, active energy, sleep, and workouts. One CGM row at the last origin is stored in `leak_archive` with glucose 999 mg/dL and `available_utc` ten days later. Causal `bg_now` at that origin is `104.69460829344199`. Revealing the same row (`available_utc` equal to the event) makes `bg_now` 999. The future-unavailable reading does not enter the feature.

Feature contract `aegis.phase17_native_contextual.v1` keeps thirteen columns of `build_feature_matrix`: `bg_now`, `bg_delta_5m`, `bg_roc_15m`, `bg_mean_30m`, `hr_latest`, `steps_1h`, `active_kcal_30m`, `sleep_mins_last_24h`, `workout_elapsed_min`, `local_hour_sin`, `local_hour_cos`, `dow_sin`, `dow_cos`. A row is visible only when `available_utc` is inside `[0, cutoff]`. On this archive the native columns match the research matrix with max abs 0, including the archive that hides the 999 mg/dL point. Insulin, carbohydrate, and the rest of the research matrix are outside this contract.

Origins are every two hours from 26 hours after the start through the last origin that still has a 48-step future. The fit uses a synthetic chronological 60/20/20 split. That split is not the 30-hour purge protocol used for the Phase 1.7 leaderboard. Development rows alone fit the NNLS simplex weights (`weight_source: dev_nnls_simplex`). Three holdout origins are stored: first, middle, and last.

Each horizon is an independent LightGBM direct model and a residual hybrid (RidgeAR plus residual LightGBM), 4 trees, 7 leaves, learning rate 0.05, quantile heads on, `random_state` 42, one thread. One extra direct model sees `horizon_minutes`. Exported `learning_rate` in the JSON is 1 because shrinkage is already in the leaves. Calibration method is `none`. Abstention bounds are wide enough that these finite synthetic rows do not abstain. The point trajectory is the weighted blend of the three JSON evaluators.

| Check | Max abs |
| --- | --- |
| Native features vs `build_feature_matrix` | 0 |
| JSON evaluator vs the LightGBM library blend | `5.684341886080802e-14` |
| Python rescore of the stored trajectory | 0 |
| Swift features vs the stored row | 0 |
| Swift `CompiledLightweightModel` trajectory vs the stored trajectory | 0 |

Swift 6.2.3 (`swift test` in `aegis-observational`) rebuilt the thirteen features from the raw records, walked `CompiledLightweightModel` for all 48 steps, and matched the stored trajectory exactly on all three holdout cases. The suite executed 57 tests, with 0 failures. The compiler log contains no warning lines.

## Chronos recheck

`recheck_chronos_mobile_conversion` reran the existing micro-op probe in the export virtualenv. It did not download the Chronos-3 Mini checkpoint (Phase 1.5H: 46,430,990 parameters, 92,882,932-byte safetensors) and it did not export Chronos-2 Small.

| Item | Status |
| --- | --- |
| Chronos-2 Small | `MOBILE_EXPORT_BLOCKED` |
| Chronos-3 Mini | `MOBILE_EXPORT_BLOCKED` |
| Probe | `MEASURED` |
| Full checkpoint converted | false |
| Blocker unchanged | true |
| `dynamic_rank2_pad` | false. `TypeError: only 0-dimensional arrays can be converted to Python scalars` |
| `gather_floor_long`, `asinh_log_sqrt_graph`, `fixed_shape_rank2_pad` | graph converted, not executed |

The same blockers recorded in Phase 1.5H still apply: the rewritten full graph stopped on `gather_along_axis` with an fp32 index, native macOS execution was not run, 4-bit palettization stays rejected, and the `log(x + sqrt(x^2 + 1))` identity is not parity-safe at large negative values. A micro-op that converts does not clear either model.

Selected members remain `lightgbm_multi_horizon_ensemble` and `lstm_typed_step_v1`. Not exported: `patchtst_typed_channel_mha_v1`, `lstm_cgm_only`, `patchtst_cgm_only`, `chronos2_small_lora`, `chronos3_mini`.
