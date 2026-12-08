# Mobile export feasibility (Phase 1.5H)

Measured on Linux (kernel 6.18.66+, Python 3.12.3, CPU only) against the `aegis` branch of XileForce/Trio at baseline `fc6f91cc7f3252f7986c91a36bc3b0afdc660c2b`. The run finished at about 4:35 PM Pacific Time on December 7, 2026. Inputs are synthetic. No phone was installed. No private health data was loaded.

**iPhone compatibility is unestablished.** This host is not macOS. `coremlcompiler` is not on `PATH`. `coremltools.libcoremlpython` does not import, so the Apple `MLModel` runtime never executed a model. A PyTorch trace, an ONNX file, or a Linux `coremltools` conversion attempt is not an iPhone result. No `.mlpackage` was saved, because conversion stopped before `save`.

Recommended impact on the Chronos decision: **`MOBILE_EXPORT_BLOCKED`** for on-device Chronos-3 Mini. The eager research path on desktop CPU still matches the pinned checkpoint. LightGBM Direct and Hybrid export to ONNX and to LightGBM's text format with numerical parity, and they do not convert to Core ML on this toolchain.

## Pins and host

| Item | Value |
| --- | --- |
| Checkpoint | `amazon/chronos-3-mini` |
| Revision | `5cb6b99d5bc3d8c2817dd54045e683835aba4746` |
| Weights SHA-256 | `dc42c2b3f18cfac3838af76fc325a54a88ddf44b170268a80f719b133504ca4c` |
| Weights file | 92,882,932 bytes, 46,430,990 parameters, loaded as float32 |
| Trained quantiles | 103 levels from 0.001 to 0.999 |
| Context limit | 32,768 |
| Output patch | 16 |
| Text tower | present (frame token is always prepended) |
| torch | 2.11.0+cpu (lockfile pins `torch==2.11.0+cu128`; this VM has no NVIDIA GPU) |
| chronos-forecasting | 3.0.0 |
| coremltools | 9.0 (its tested torch ceiling is 2.7.0) |
| onnx / onnxruntime | 1.23.2 / 1.32.0 |
| lightgbm | 4.7.0 |
| scikit-learn | 1.9.1 |

coremltools prints, on import: sklearn conversion is disabled above 1.5.1, and torch 2.11.0+cpu has not been tested.

## Research conventions the wrapper matches

`Chronos3MiniForecaster.predict_quantiles_batched` uses `cross_learning=False`, quantiles `[0.05, 0.10, 0.50, 0.90, 0.95]` (indices `[6, 11, 51, 91, 96]`), default context 288 (24 h of 5-minute steps), and horizon 12 (60 minutes). The pipeline, unless the research call turns a flag off, also upsamples by 4 when the history is at most 1024 and `4 * horizon` fits in one forward (64 × 16 = 1024), averages the forecast with a sign-flipped copy (skipped only when the context minimum is exactly 0), clips nonnegative series at 0, snaps near-integer series, and replaces an all-missing context with zeros. The research wrapper then sorts quantiles and writes NaN over an all-NaN target. Trend differencing stays off for this 5-minute path.

Covariate rows follow Chronos-2 order: target, then past-only covariates by name, then known-future covariates by name. The target's future row is NaN. Calendar future keys are `tod_sin`, `tod_cos`, `dow_sin`, `dow_cos`. Measured row counts on the synthetic windows: CGM-only 1, calendar 5, calendar plus past-only heart rate 6.

Aggregation names in the model are `sum`, `max`, and `min`, in that order.

LightGBM matches the research classes on synthetic 800 × 60 matrices (640 train, 160 test). The 60 columns are the count of names registered in `ml_research.features.build_feature_matrix`. Direct is `LightGBMForecaster("LightGBM_Direct")`: 200 trees, learning rate 0.05, 31 leaves, `min_child_samples` 20, point plus quantiles 0.05 and 0.95, with crossing protection `lo = min(q05, point)` and `hi = max(q95, point)`. Hybrid is `ResidualOverStatisticalModel` / `LightGBM_Over_RidgeAR`: RidgeAR `alpha=10` fit on the first 70% of train, residual LightGBM with 150 trees on the full train.

## Fixed-shape Chronos wrapper

`ml_research.mobile_export.chronos_fixed.FixedShapeChronos3` runs the pinned module at a baked context and horizon. Modes:

- `core`: one forward, pipeline adjustments off.
- `research_default`: upsample ×4, two signed forwards, quantile-axis flip, clip, snap, and the zero fallback, then the five research quantile indices.
- `aggregation`: one forward with a mask of ones, then the sum/max/min index.

Eager parity against the real pipeline and against `Chronos3MiniForecaster` (the already-loaded pipeline injected, weight hash check skipped) is exact on the synthetic windows below. Max abs is 0.0 and RMSE is 0.0 for: core single forward, research default, NaN context, explicit attention mask versus the same NaNs (one un-upsampled forward), calendar known-future covariates, past-only heart rate plus calendar, aggregation `min`, context 72, integer snap, and the research forecaster's five quantiles. The research all-NaN policy matches (both NaN). The raw pipeline all-NaN output is zero.

Calendar covariates change the CGM-only forecast: max abs 5.54 mg/dL, RMSE 1.87, on 120 finite values. That is a real covariate effect, measured on synthetic series.

One research-default window (batch 1, context 288, horizon 12, including upsample and the symmetric pair) took 30.9 ms on this CPU.

## Export-only rewrites

`export_safe_numerics` installs replacements for the duration of a trace or a parity check, then restores the originals. They exist so the converter can be driven past ops it rejects, and so the next real blocker is visible. Eager Chronos outside that block is unchanged.

| Rewrite | Why |
| --- | --- |
| `nanmean` as masked sum / count | No `aten::nanmean` converter. Instance norm. |
| `cummax` unrolled with `maximum` on the 103-quantile axis | No dynamo decomposition for real `aten.cummax`. `int(size)` during trace emits `aten::Int`. |
| Patch as reshape | Stride equals patch size. No left-NaN pad, so the export context must be a multiple of 16. Context 72 stays on the original `Patch` and is eager-only. |
| First observed index without `scatter_reduce` | No `scatter_reduce` converter. |
| Bool `\|` as `logical_or` | No `aten::__or__` converter. Instance norm `constant \| (scale == 0)`. |
| `new_ones` / `new_zeros` / `new_full` as `ones` / `zeros` / `full` | No `new_ones` converter. Attention-mask extension. |
| `arcsinh` as `sign(x) * log1p(\|x\| + \|x\|² / (1 + sqrt(1 + x²)))` | The registered torch converter calls `mb.asinh`. MIL `Builder` has no `asinh` (it has `sinh`, `log`, and `sqrt`) and raises `AttributeError`. Identity versus `torch.arcsinh` on 10,001 points from −50 to 50: max abs 4.8e-7. |
| Zero-width `pad` skipped; nonzero width reissued as a Python constant | Dynamic pad of a rank-2 tensor is refused. See below. |
| `isfinite` as `~isnan` and a finite magnitude bound | No `isfinite` converter. Frame token. `isnan` has a converter. |
| `clamp_min` as same-dtype `maximum` | Converter asserts the bound dtype matches the tensor. A Python int bound does not. |
| Length-1 constant `aten::Int` squeezed before `int()` | coremltools 9 `_cast` does `int(x.val)` and raises `TypeError: only 0-dimensional arrays can be converted to Python scalars` when `val` is a length-1 NumPy array. `Var.val` has no setter, so the cast function is replaced for that case only. |
| Traced `aten::arcsinh` pointed at the existing `asinh` converter | Torch's op name is `arcsinh`. The converter is registered as `asinh`. The body still calls the missing `mb.asinh`, which is why the identity rewrite is required. |

Wrapper shape math uses `flatten` and Python constants. Reading `tensor.shape` in the wrapper becomes `aten::Int` during `jit.trace`, and that was the first conversion failure before those reads were removed.

With the rewrites active, research-default versus eager max abs is 3.05e-5 (RMSE 4.97e-6) on the feasibility window, and the traced graph versus eager is 1.53e-5. The gap is the arcsinh identity, in mg/dL on the quantile output.

## PyTorch and ONNX

Export candidate: CGM-only `research_default`, batch 1, context 288, horizon 12.

| Pathway | Result |
| --- | --- |
| `torch.jit.trace` | Succeeds. Max abs versus eager 1.53e-5. Bakes batch 1, row count, context length, upsample, and the symmetric branch. Another row count or context needs a new trace. `torch.jit.trace` is deprecated in this torch. |
| `torch.export` | Succeeds. Dialect stays `TRAINING` until `run_decompositions()`. |
| `run_decompositions()` | Succeeds. |
| ONNX torchscript, opset 18, `dynamo=False` | Fails. `UnsupportedOperatorError: Exporting the operator 'aten::sinh' to ONNX opset version 18 is not supported.` `sinh` is the decode inverse of arcsinh. The arcsinh rewrite does not remove it. |
| ONNX dynamo (`torch.export` path) | Succeeds. File 4,057,252 bytes. onnxruntime CPU max abs versus eager 1.53e-5, RMSE 6.75e-6. |

Before the cummax rewrite, dynamo ONNX failed with `No ONNX function found for aten.cummax.default` (no decomposition for real inputs). That op is gone from the rewritten graph. The torchscript exporter still stops on `aten::sinh`.

Dynamic-shape restrictions that are baked, not solved:

- Batch, row count, context, and the upsample/symmetric branches are constants of the trace.
- Context 72 is not a multiple of 16. Eager research-default parity holds. The reshape patch rewrite does not apply; that graph still needs a left-NaN pad (`aten::unfold` / pad), which was not exported.
- Frame-token window `width = min(L, ceil(f * L))` in `text_layers.py` converts `L` to a Python float during trace, so the window width is a constant of this context.
- Boolean checks in `model.py` (`group_ids` shape, rank, future length) and `layers.py` (query count versus mask rows) are baked the same way.
- coremltools warns `Saving value type of int64 into a builtin type of int32, might lose precision` on scalar integer casts. Indices into a 1,152-step upsampled context fit in int32. The warning is still a toolchain limit.

## Core ML (Linux conversion)

`ct.convert(..., convert_to="mlprogram", minimum_deployment_target=iOS18, compute_precision=FLOAT32)` was run on three programs. None saved a package. FP16 `compute_precision` was therefore never reached. Native macOS compile and `MLModel` execution were not run.

### Unmodified graph

Stops at the first missing op, inside instance norm:

`NotImplementedError: PyTorch convert function for op 'nanmean' not implemented.`

That is the stock Chronos graph. Later ops in the same graph are also missing or rejected; conversion never reaches them because `nanmean` is first.

### Export-safe `jit.trace` graph

Conversion walks past instance norm, the arcsinh identity, and the frame-token setup, then stops in the frame token (`text_layers.py` quantile `gather`, converter node `model/frame/477`):

`ValueError: Op "477" (op_type: gather_along_axis) Input indices="476" expects tensor or scalar of dtype from type domain ['int32', 'int16', 'uint16', 'int8', 'uint8'] but got tensor[1,1,fp32]`

The index is `pos.floor().long()`. The trace records `aten::to.dtype` (tensor, ScalarType constant, two bools, `memory_format=None`). coremltools 9's `to` converter leaves that value as fp32, and MIL `gather_along_axis` refuses a floating index. This is the blocking op of the rewritten graph.

Ops the stock converter rejects, encountered on the way and either rewritten or still blocking:

1. `aten::nanmean` — no converter. Unmodified graph stops here. Instance norm location and scale.
2. `aten::Int` — `TypeError: only 0-dimensional arrays can be converted to Python scalars` in `ops.py` `_cast` (`int(x.val)` on a length-1 ndarray). Sources include `text_layers.py` `finite.int().argmax(-1)` and `torch.floor(n * f).long()`, plus any traced `tensor.shape` read. A length-1 constant can be squeezed; a symbolic size cannot.
3. `aten::__or__` — no converter. `layers.py` instance norm: `constant | (scale == 0)`. `logical_or` has a converter.
4. `aten::arcsinh` — converter is registered as `asinh` and calls `mb.asinh`. `Builder` has no `asinh` (`AttributeError`; the suggestion in the message is `asin`, which is a different function). Location `model/instance_norm/scaled.1`. MIL does have `sinh`.
5. `aten::new_ones` — no converter. `model.py` extends the attention mask with `attention_mask.new_ones(...)`. `ones` has a converter.
6. Dynamic `aten::pad` on a rank-2 tensor — `NotImplementedError: Dynamic padding for n-dimensional tensors is not supported. Received 2 padding values. Only 1D dynamic padding (2 values) is supported.` Source: `model.py` `_prepare_patched_future`, `pad = horizon - future_covariates.shape[-1]`, then `F.pad(..., (0, pad))`. The converter's own comment says Core ML's `mb.pad` fails at runtime for dynamic padding of an n-dimensional tensor, including padding only the last dimension of a 2D tensor. The fixed-shape wrapper already aligns the future to the output horizon, so this width is 0 for the exported shape. A context that is not a multiple of 16 still needs a real pad.
7. `aten::isfinite` — no converter. Frame token `context_scale_features`. `isnan` has a converter.
8. `aten::clamp_min` — `assert x.dtype == y.dtype` fails when the bound is a Python int or float and the tensor is another dtype (`count.clamp_min(1)`, `(count - 1).clamp_min(0)`, `scale.clamp_min(1e-12)`).
9. `aten::gather` indices stay fp32 after `.long()` — blocking error above. Also `aten::sort` in the same frame-token IQR. Sort itself was accepted far enough for conversion to reach the gather.
10. `aten::unfold` and `aten::scatter_reduce` have no converters. They are rewritten away only for the multiple-of-16 export graph.
11. Decomposed `torch.export` program: `NotImplementedError: Unsupported fx node alias, kind alias`. Core ML never starts lowering that graph.

`aten::sinh` is still in the decode path. ONNX torchscript rejects it. Core ML's torch frontend does register `sinh` (`mb.sinh`). Conversion did not reach a `sinh` node before the gather failure, so `sinh` is not cleared for Core ML either.

### What was not executed

- `coremlcompiler`
- `MLModel.predict` / `_MLModelProxy`
- FP16 or FLOAT16 ML Program compute precision (conversion fails before save)
- Apple Neural Engine
- Any iPhone or iOS device

Eager CPU float16, a second pipeline loaded in float16, versus the float32 research-default pipeline: max abs 0.00803, RMSE 0.00255, on 120 finite quantile values. That is CPU float16, not ANE.

## Compression

4-bit post-training palettization of supported `Linear` weights through `coremltools.optimize.torch`, compared in eager PyTorch on one synthetic window: max abs 2.79 mg/dL, RMSE 1.41. It was not lowered into an ML Program. That error is large enough that 4-bit palettization is not a free compression of this checkpoint.

## LightGBM

Same host. Synthetic features only. Crossing protection held on the test split for Direct and Hybrid.

| Model | ONNX bytes | Text bytes | onnxruntime max abs | RMSE |
| --- | ---: | ---: | ---: | ---: |
| Direct point (200 trees) | 365,476 | 487,040 | 3.08e-7 | 4.64e-8 |
| Direct q05 | 172,416 | 248,991 | 5.03e-7 | 9.93e-8 |
| Direct q95 | 167,532 | 244,319 | 3.45e-7 | 1.06e-7 |
| Hybrid residual point (150 trees) | 269,183 | 363,597 | 2.37e-8 | 6.98e-9 |
| Hybrid residual q05 | 149,075 | 213,853 | 1.88e-7 | 7.10e-8 |
| Hybrid residual q95 | 127,712 | 188,728 | 1.58e-7 | 5.00e-8 |
| Hybrid Ridge (imputer, scaler, Ridge) | 1,650 | — | 2.98e-7 | 7.58e-8 |

Direct latency is 0.017 ms/row. Hybrid is 0.021 ms/row. The sum of Ridge point and residual point matches `hybrid.predict` with max abs 0, and the same holds for both quantile heads.

ONNX comes from `onnxmltools.convert_lightgbm` plus onnxruntime, and the Ridge pipeline from `skl2onnx`. The text file is LightGBM `save_model`. Those are portable tree artifacts. They are not Core ML models and they were not compiled for iPhone.

Core ML sklearn conversion:

- `ct.converters.lightgbm` is absent.
- `ct.converters.onnx` is absent.
- Documented sklearn families in this coremltools build include `LinearRegression`, `Ridge`, `GradientBoostingRegressor`, `DecisionTreeRegressor`, and `RandomForestRegressor`. LightGBM is not among them.
- sklearn 1.9.1 is above `_SKLEARN_MAX_VERSION` 1.5.1, so the sklearn conversion API is disabled on import. Calling `ct.converters.sklearn.convert` on the Direct LightGBM estimator and on the Hybrid Ridge pipeline then raises `NameError: name '_tree' is not defined`, because the converter still references the sklearn tree module it refused to import.

## Tests

`pytest tests/test_mobile_export_feasibility.py` under the venv with `PYTHONPATH=.`: 2 passed. The Chronos test loads the pinned weights, checks the SHA-256, requires eager parity under the thresholds above, requires the unmodified Core ML graph to fail, requires dynamo ONNX parity under 1e-3 when that export succeeds, and requires `iphone_compatibility_claimed` to stay false. The LightGBM test requires ONNX parity under 1e-5, an exact hybrid sum, and a failed sklearn Core ML conversion.

Public code lives in `aegis-research/ml_research/mobile_export/`, `aegis-research/scripts/run_mobile_export_feasibility.py`, and `aegis-research/tests/test_mobile_export_feasibility.py`. Weights stay in gitignored `models_local/`. Existing Phase 1.5 benchmark, context, and cache modules were not edited.
