# Lightweight export and mobile portability (Phase 1.6M / 1.6N)

Measured on Linux (kernel 6.18.66+, Python 3.12.3, CPU only) on 8 December 2026 at about 9:56 AM Pacific Time. The reviewed baseline is `e7b78a05375f59d3336ec051e341a24c2a91ceac`. Inputs are synthetic. No phone was installed. No private health data was loaded.

**iPhone compatibility is unestablished.** This host is not macOS. `coremltools.libcoremlpython` does not import, and every `MLModel.predict` call stopped with `Model prediction is only supported on macOS version 10.13 or later.` A converted ML Program, a TreeEnsemble spec, or an ONNX file is not an iPhone result.

Foundation-model outcome for Chronos-3 Mini: **`MOBILE_EXPORT_BLOCKED`**. The pinned weights are not in this checkout, so the full graph was not converted again. Compact LSTM and the explicit PatchTST graph convert and still need a Mac before anyone can call them native: **`NATIVE_VALIDATION_REQUIRED`**. The stock `nn.TransformerEncoder` PatchTST does not convert: **`MOBILE_EXPORT_BLOCKED`**.

## Isolated conversion environment

`aegis-research/requirements-export.txt` pins the optional conversion stack and nothing else:

| Package | Pin |
| --- | --- |
| coremltools | 9.0 |
| onnx | 1.23.2 |
| onnxruntime | 1.32.0 |
| onnxmltools | 1.16.0 |
| skl2onnx | 1.20.0 |
| protobuf | 7.36.2 |

coremltools 9 disables its scikit-learn converter above scikit-learn 1.5.1 and documents torch 2.7.0 as its tested ceiling. This probe used torch 2.15.0+cpu, lightgbm 4.7.0, scikit-learn 1.9.1, and numpy 2.5.5. The research lock's torch pin was not changed. Install the file into a separate virtualenv.

When `coremltools`, `onnx`, `onnxruntime`, `onnxmltools`, or `skl2onnx` is missing, `run_lightgbm_export_feasibility` and `run_sequence_export_feasibility` return `status: BLOCKED`, `ok: false`, and `iphone_compatibility_claimed: false`. The pytest file skips those tests with a reason that starts with `BLOCKED`. A hidden-import test checks the same shape while the packages are installed, so a missing converter cannot become a pass. The lightweight JSON exporter does not import any of those packages. Its tests passed in this run without needing them for the parity checks.

`pytest tests/test_mobile_export_feasibility.py`: 8 passed, 1 skipped. The skip is the Chronos checkpoint test, because `models_local/chronos-3-mini/model.safetensors` is absent. `ruff check` on the mobile-export modules, the script, and that test file passed.

## `aegis.lightweight_model.v1`

The native research path for RidgeAR and LightGBM is a bounded JSON document, not ONNX and not Core ML. The pure-Python evaluator is `ml_research.mobile_export.lightweight_contract`. It matches the research classes with max abs under `1e-12` on synthetic float32-grid inputs, including missing rows. There is no output rounding.

Swift should implement this formula and these rules. `learning_rate` is the multiplier. It is **1**. `training_learning_rate` is the fit hyperparameter (0.05 in the fixtures) and is **not** applied again. LightGBM 4.7's dumped `leaf_value` is already the contribution `predict` adds. The model file's per-tree `shrinkage` (1 on the first tree, 0.05 on later trees) is not a second multiplier. Dividing leaves by the training rate is not bit-exact.

```
output = base_score + learning_rate * sum(leaf_value)
```

`base_score` is 0 for these regression and quantile boosters. The initial score is already inside the first tree's leaves.

### Families

| Family | Point | Quantiles |
| --- | --- | --- |
| `ridge_ar` | Impute medians, then `(x - mean) / std`, then `intercept + dot(coefficients, x)`. A std of 0 is treated as 1. | `fixed_offset`: q05 = point - 25, q95 = point + 25. That is `RidgeARModel`. |
| `lightgbm_direct` | Sum the point trees. Medians are stored and **not** applied. | Raw heads, then `q05 = min(q05, point)`, `q95 = max(q95, point)`, then calibration. |
| `lightgbm_hybrid_ridge` | Ridge point plus residual point tree. | Cross the residual heads first (`min` / `max` against the residual point), then add the ridge point. That is `ResidualOverStatisticalModel`. |

### Splits

Left is `value <= threshold` in float64. Missing values follow LightGBM:

| `missing_type` | Rule |
| --- | --- |
| `NaN` | `default_left` selects the branch. |
| `None` | NaN becomes 0, then the threshold compare runs. `default_left` is not used. |
| `Zero` | NaN becomes 0. A value with absolute value at most `1e-35` takes the `default_left` branch. Other values use the threshold. |

Categorical splits and any `decision_type` other than `<=` are rejected. The artifact also rejects a bad schema version, a bad integrity digest, a coefficient-length mismatch, and a cyclic walk.

### Calibration and abstention

Calibration runs after composition.

| Method | Effect |
| --- | --- |
| `none` or absent | Keep the composed quantiles. |
| `fixed_offset` | Replace the interval with `point + lower_offset` and `point + upper_offset`. |
| `additive` | Add the offsets to the composed quantiles. The point is unchanged. |
| `split_conformal` | `point - q_hat` and `point + q_hat`. |

Abstention, when present, uses the raw row before imputation:

- Abstain when the finite count is below `min_finite_features`.
- Abstain when `missing_count / n_features` is **strictly greater** than `max_missing_fraction`. Equality does not abstain.
- The CGM feature is `bg_now` when that name exists, otherwise index 0. A finite value outside `[min_cgm_mg_dl, max_cgm_mg_dl]` abstains. The endpoints are inside the allowed range. A missing CGM value does not by itself range-abstain.

An abstained row returns null point, q05, and q95.

### Integrity

`integrity_sha256` is the SHA-256 hex of the UTF-8 JSON object with that field removed. Keys are sorted. Separators are comma and colon with no spaces. Non-finite numbers are rejected. The evaluator checks the digest before it runs.

## Golden fixtures

`aegis-research/tests/fixtures/lightweight_golden_fixtures_v1.json` (339,596 bytes, generator seed 1002) holds three real synthetic fits of the research classes, 30 input rows, and two branch probes.

| Model | Class | What is frozen |
| --- | --- | --- |
| `synthetic-ridge-ar-h60-seed1002` | `RidgeARModel(alpha=10)` | Medians, scaler, intercept, coefficients, ±25 band |
| `synthetic-lightgbm-direct-h60-seed1002` | `LightGBMForecaster`, 12 trees, learning rate 0.05, 7 leaves | Point and 0.05 / 0.95 heads, additive calibration of ±1.25 after crossing |
| `synthetic-lightgbm-hybrid-h60-seed1002` | `ResidualOverStatisticalModel`, 8 residual trees | Ridge plus residual heads, calibration `none` |

Features are `bg_now`, `bg_lag_1`, `bg_roc_15m`, `hr`, `sin_tod`, `cos_tod`. Horizon label is 60 minutes. Cases cover a normal row, missing features, a threshold equal to a split, the next float above that threshold, CGM 40 and 400 (kept), CGM 20 and 450 (abstain), a missing fraction of exactly 0.5 (kept), and four missing features (abstain). Non-abstaining cases also store the research-class output. The evaluator matches those stored library values within `1e-12`, and it matches the stored expected values exactly after JSON round-trip.

The branch probes walk one real direct-model split from that node. One probe has `default_left: true` and one has `default_left: false`. The missing input's leaf equals the default side, and the two finite sides differ. A separate test fits LightGBM with `zero_as_missing=True` and matches the class, including the `Zero` rule, within `1e-12`.

The same JSON is copied for the Swift evaluator at `internal/lightweight_golden_fixtures_v1.json` in the project store.

## ONNX and Core ML for compact sequence models

Synthetic weights. Batch 1. Opset 18. onnxruntime CPU parity is against eager float32. Core ML is an iOS 18 ML Program. FP16 ML Programs were created where conversion succeeded and were **not executed**. The eager CPU float16 column is PyTorch `.half()`, not Apple Neural Engine.

| Model | Params | ONNX bytes | ORT max abs | Core ML FP32 | Core ML FP16 | Eager CPU FP16 max abs | Outcome |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| Compact LSTM (4 features, hidden 8, 12 steps, horizon 4) | 484 | 4,743 | 2.98e-8 | Converted | Converted | 1.27e-4 | `NATIVE_VALIDATION_REQUIRED` |
| PatchTST, `nn.TransformerEncoder` (context 16, patch 4, d_model 16, 1 layer) | 2,628 | 25,917 | 2.38e-7 | Failed | Failed | 4.15e-4 | `MOBILE_EXPORT_BLOCKED` |
| PatchTST, explicit matmul attention, same sizes | 2,628 | 13,931 | 2.38e-7 | Converted | Converted | 4.12e-4 | `NATIVE_VALIDATION_REQUIRED` |

LSTM operators: Concat, Constant, Expand, Gather, Gemm, LSTM, Shape, Squeeze, Transpose, Unsqueeze.

Stock PatchTST also needs Cast, Div, Erf, LayerNormalization, MatMul, Mod, Mul, Reshape, Slice, Softmax, Sqrt. Conversion stops at the `int` op with `TypeError: only 0-dimensional arrays can be converted to Python scalars`. That is the same length-1 scalar cast Phase 1.5H hit inside coremltools. FP16 is never reached for that graph.

The explicit module keeps the patch, one attention block, a feed-forward, and a direct head, with batch and patch count baked as constants. It is the graph that converts. It is not a claim that `nn.TransformerEncoder` exports.

Predict on the converted LSTM and explicit PatchTST both fail with the macOS runtime error above. There is no Core ML FP32 or FP16 parity number.

Forcing ONNX external data (`size_threshold=0`) writes a sibling `.onnx.data` file. The default compact files inline their weights (the LSTM file is 4,743 bytes and has no sibling until forced). An iOS app that uses external initializers has to ship the data file on a path ONNX Runtime can open. That packaging was not loaded by an iOS build.

## iOS ONNX Runtime

This host's Linux `onnxruntime` 1.32.0 package is 79,871,150 bytes. That number is the Linux CPU wheel. It is not an iOS framework size. No Xcode archive and no ONNX Runtime mobile build ran here, so the app-size impact is unmeasured.

The compact graphs need the operators listed above, including `LSTM`, `LayerNormalization`, `Softmax`, `Erf`, and `Gather`. A custom iOS build can drop unused operators. This run did not produce that build.

Parity used `CPUExecutionProvider` only. iOS builds are expected to offer CPU and Core ML execution providers. CUDA and TensorRT are not iOS providers. The provider list inside an iOS binary was not inspected. Desktop CPU parity is not on-device parity.

## Core ML trees, bypassing scikit-learn 1.9.1

The Phase 1.5H sklearn path is unchanged and still fails. coremltools 9 has no LightGBM converter, and `ct.converters.sklearn.convert` is disabled because scikit-learn 1.9.1 is above 1.5.1. The feasibility test still requires that failure when the conversion packages are installed.

The bypass writes a `TreeEnsembleRegressor` spec from the lightweight JSON, using `BranchOnValueLessThanEqual` and `missingValueTracksTrueChild = default_left`. On the golden direct point head that is 12 trees, 156 nodes, and a 3,284-byte `.mlmodel`. `save_spec` succeeds. `MLModel.predict` does not run on this host. Outcome: **`NATIVE_VALIDATION_REQUIRED`**.

The spec is not numerically equivalent to LightGBM. 37 of those nodes have `missing_type` `None` or `Zero`. Core ML's missing flag only matches `missing_type: NaN`. `None` turns NaN into 0 before the compare, and `Zero` treats a near-zero value as missing. Those rows stay on the JSON evaluator. Finite rows might match after a Mac run. That run was not done, so no tree parity is claimed.

## Chronos-3 Mini, time-boxed

The full checkpoint was not loaded. Phase 1.5H remains the measurement of the real graph: 46,430,990 parameters, 92,882,932-byte safetensors, gather_along_axis refusing an fp32 index from `pos.floor().long()`, and a 4,057,252-byte dynamo ONNX file. The size gap against the safetensors file was not rechecked for an external `.onnx.data` sibling, because the weights are absent. 4-bit palettization stays rejected (Phase 1.5H max abs 2.79 mg/dL). It was not repeated.

Two contracts, neither exported in this run:

| Contract | Context | Rows | Horizon |
| --- | ---: | --- | --- |
| 24-hour CGM only | 288 steps (5 minutes) | 1 | 12 steps |
| 7-day contextual | 2,016 steps | target, past covariates, and known-future calendar | 12 steps |

Parameter count does not grow with context. Activation memory does. The 7-day trace was not run. The context ratio versus 24 hours is 7.

Micro-ops on torch 2.15.0+cpu and coremltools 9, which is outside the converter's tested torch 2.7.0 ceiling:

| Probe | Result |
| --- | --- |
| `floor().long()` then `gather` | ML Program conversion succeeded. Not executed. This does not clear the Phase 1.5H Chronos graph, which was measured on torch 2.11. |
| `log(x + sqrt(x^2 + 1))` graph | Conversion succeeded. Not executed. |
| Same identity versus `torch.asinh`, float32, −50 to 50 | max abs 2.91e-4, RMSE 4.45e-5 |
| Stable `sign(x) * log(|x| + sqrt(x^2 + 1))` | max abs 4.77e-7 |
| Existing `export_safe_numerics` log1p form | max abs 4.77e-7 |
| Large negative float64 (`-1e6`, `-1e8`) | The raw identity overflows. It does not replace the stable rewrite. |
| Fixed-width rank-2 `pad` | Conversion succeeded. |
| Rank-2 pad whose width is `8 - tensor.shape[-1]` | `TypeError: only 0-dimensional arrays can be converted to Python scalars` |

No further Chronos graph rewrites were attempted. The research environment was not downgraded to torch 2.7. Outcome: **`MOBILE_EXPORT_BLOCKED`**.

## What this does not say

No result above is iPhone compatibility, Apple Neural Engine parity, or Core ML FP16 parity. The numbers that exist are desktop CPU comparisons and converter diagnostics. The JSON contract is the path that can be checked against Swift without a Mac. The converted LSTM, the explicit PatchTST, and the TreeEnsemble spec still need that Mac, and the TreeEnsemble spec still disagrees with LightGBM on non-NaN missing rules.
