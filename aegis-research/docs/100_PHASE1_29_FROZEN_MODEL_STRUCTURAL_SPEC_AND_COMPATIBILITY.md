# Phase 1.29 — Frozen Model Structural Spec & Native Compatibility Matrix

**Phase:** 1.29 & 2Z (`aegis` branch, baseline `a7cd0bc2816fc29e00699e55f1e0834472962a04`)  
**Sanitized Reference Kit:** [phase129_v1](../native_reference_kit/phase129_v1/structural_spec.json) (`PUBLIC_STRUCTURAL_METADATA_ONLY`)

## 1. Exact Ordered Schemas (Verified Against Frozen Artifacts)

- **Short-horizon 44 (`frozen_phase1_3` 30m/60m & `phase15_epoch` 30m/60m):** All 4 bundles share the **exact same** 44 causal CGM/wearable/sleep/clock/availability feature names (`aegis_lgbm_bundle_v2`, `pt_model_str`, `lo_model_str`, `hi_model_str`, `calibrator` [`alpha`, `q_hat`], `gate` [`abstention_cfg`, `max_width_mgdl`, `ood_col_indices`, `requires_insulin`, `train_median`, `train_scale`], `mg/dL` output). None contain sensitive names.
- **Extended 72 (`broad_full_s6` & `recent_60d_s1`):** Identical 72-feature ordering matching `build_feature_matrix` (`ml_research.features`). Horizon-conditioned booster appends `horizon_minutes` (`73` inputs). Residual Ridge + booster projects `46` non-masked columns (`residual_keep` mask).
- **Contextual LSTM (`lstm_typed_step_v1`):** `context_length = 288`, `19` channels + `19` observation masks = `38` packed width, `31,177` parameters, `[1, 48, 3]` output (`median_tensor * target_scale + target_center`). All 12 value channels use `zscore` normalization; all 7 `*_observed` flags use `identity`.
- **Composition & Method C:** `parent_blend_weights` `(48, 2)` -> `0.5/0.5` ensemble -> `48` residual `offsets` + symmetric `floor` pads -> Method C `err_hat = max(a + b * |lgbm - lstm|, 1.0)`, `half_width = q * err_hat` bound to `lgbm_parent`, `contextual_lstm`, `sealed_epoch_sidecar`.
- **Inventoried Candidates Only:** `Arm B` (`125` features) and `Arm C` (`132` features) remain frozen research candidates (`INVENTORIED_NOT_NATIVE_SCOPE`).

## 2. Actual LightGBM Representation Inventory (206 Retained Boosters)

| Model Family | Boosters | Total Trees | Total Nodes | Max Depth | Feature Widths | Objectives | Format | Operators & Missingness |
|---|---:|---:|---:|---:|---|---|---|---|
| `broad_full_s6` | 97 | 2,920 | 178,120 | 15 | 46, 72, 73 | `regression` | `v4` | `<=` only, `NaN`/`None`, `default_left` T/F, no linear leaves, no categorical |
| `recent_60d_s1` | 97 | 2,920 | 178,120 | 16 | 46, 72, 73 | `regression` | `v4` | `<=` only, `NaN`/`None`, `default_left` T/F, no linear leaves, no categorical |
| `frozen_phase1_3` (30m / 60m) | 3 / 3 | 600 / 600 | 36,600 / 36,600 | 21 / 18 | 44 | `regression`, `quantile` | `v4` | `<=` only, `NaN`/`None`, `default_left` T/F, no linear leaves, no categorical |
| `phase15_epoch` (30m / 60m) | 3 / 3 | 600 / 600 | 36,600 / 36,600 | 18 / 19 | 44 | `regression`, `quantile` | `v4` | `<=` only, `NaN`/`None`, `default_left` T/F, no linear leaves, no categorical |

## 3. Compatibility Matrix & 72-Feature Preprocessing Summary

- **Supported (`SUPPORTED_BY_EXISTING_NATIVE_CONTRACT`):** Numeric `<=` splits (`NaN`/`None`), extended 72-feature graph (`NativeExtendedResearchGraph`), 25 CGM/clock features (`NativeCausalResearchFeatures`), Context-288 packing (`ResearchContext288`), and `ResearchComposition` / `MethodCReliability`.
- **Unsupported & Unneeded (`UNSUPPORTED_REPRESENTATION`):** Categorical splits and linear leaves (`0` occurrences across all `206` retained boosters).
- **Requires Native Implementation (`REQUIRES_NATIVE_IMPLEMENTATION`):** Short-horizon 44-feature gate/calibrator/quantile-head wrapper, LightGBM text-to-JSON exporter, and remaining 47 non-CGM feature builders (grouped in `structural_spec.json::preprocessing_72_matrix` across `pkpd` [11], `insulin` [7], `carbs` [6], `activity_hr` [14], `sleep` [2], `quality_flags` [3], `manual` [4]).
- **Blocked Private (`BLOCKED_PRIVATE_VERIFICATION`):** Personalized weights/centers/offsets stay local until owner-authorized Mac verification.
- **Contextual Window Contract:** 288 × 5-min backward causal grid ending at `origin_utc`, `available_utc <= origin_utc`, duplicate/revision resolution by lower `source_priority` / higher `record_revision`, explicit `*_observed` masks (`0.0` when missing, never fabricated `0`), and `tz_offset_min` provenance supplied by caller.
