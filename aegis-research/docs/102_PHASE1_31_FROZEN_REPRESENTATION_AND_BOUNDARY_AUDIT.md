# Phase 1.31 — Frozen Representation & Boundary Audit

**Phase:** 1.31 & 2AB (`aegis` branch, baseline `717f5ed45ee1d46d5a4d40f50b9d26b62592714d`)  
**Pinned Freeze Receipt:** `94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4` (`verified: true`, `epoch_tree_verified: true`, `41` bound files)

## 1. Exact Schema & 206-Booster Representation Verification

- **Schema Equality (`exact_equality_verified: true`, `contradictions: []`):**  
  All `4` short-horizon bundles (`frozen_phase1_3` 30m/60m, `phase15_epoch` 30m/60m), both extended graphs (`broad_full_s6`, `recent_60d_s1`), `residual_keep` (`46` columns), `horizon_minutes` (`73` columns), and `lstm/model.sidecar.json` (`19` channels) match [phase129_v1](../native_reference_kit/phase129_v1/structural_spec.json) and [phase130_v2](../native_reference_kit/phase130_v2/structural_spec.json) in exact element-by-element order.
- **Booster Internal Naming Finding:** Across all `206` retained LightGBM boosters, `booster.feature_name()` is positional (`Column_0..Column_{W-1}`) because models were trained on NumPy arrays. Native exporters **must** bind semantic feature names from the wrapper (`bundle["feature_names"]` or `graph["feature_names"]`), never from `booster.feature_name()`.
- **Bounds & Operator Compliance (`206/206` within `LightweightModelLimits`):**  
  `max_depth_observed: 21` (`<= 64`), `max_tree_nodes_observed: 61` (`<= 65,536`), `max_booster_nodes_observed: 12,200` (`<= 1,000,000`), `max_raw_text_bytes_observed: 596,102` B (`<= 16 MiB`), `total_trees_across_206: 8,240`, `total_nodes_across_206: 502,640`, `all_finite_params: true`, `decision_types: ["<="]`, `missing_types: ["NaN", "None"]`, `objectives: ["quantile", "regression"]`, `format_versions: ["v4"]`, `any_linear_leaves: false`, `any_categorical_splits: false`.  
  *(Note: frozen research candidate `Arm C` has width `132 > 128`, remaining outside native deployment scope.)*

## 2. Short-Horizon Gate & Manifest Compatibility Matrix

| Property | Frozen Bundles (`phase1_3` & `phase15`) | Phase 1.30 `SyntheticShortHorizon` | Gap / Status |
|---|---|---|---|
| `feature_names` (`44`) & `mg/dL` | Exact match | Exact match | `SUPPORTED` |
| `pt` / `lo` / `hi` + `calibrator` (`alpha`, `q_hat`) | Exact match | Exact match | `SUPPORTED` |
| `abstention_cfg` (`max_cgm_age_sec`, `ood_bg_min`, `ood_bg_max`, `ood_z_max`) | Present | Present | `SUPPORTED` |
| `ood_col_indices` (`4` cols) & `max_width_mgdl` (`160.0` / `220.0`) | Present | Present | `SUPPORTED` |
| `requires_insulin` | `False` on all 4 frozen bundles | Not explicitly checked | `NON_BLOCKING_NOW / ADD_GUARD` |

## 3. Treatment-Input & Integrated Masking Boundaries

- **Remaining 25/72 raw slots:** `23` conditional-mask columns (`16` insulin/PKPD masked when `insulin_coverage_code < 2` or missing; `7` meal/COB masked when `mins_since_last_carb >= 998` or missing) plus the `2` control fields (`insulin_coverage_code`, `mins_since_last_carb`).
- **Integrated Masking Boundary:** `NativeExtendedResearchGraph.predict()` consumes prepared rows directly and does **not** call `OfflineResearchPreparation.maskPrepared()` internally. Native callers must invoke `maskPrepared` prior to `NativeExtendedResearchGraph.predict()`.

## 4. Bounded 32-Origin Restoration Audit

Re-verified via `audit_restoration_and_contracts(..., n_origins=32)` (`8.348 s` on CPU): all `8` components (`broad_lgbm`, `recent_lgbm`, `parent_lgbm`, `contextual_lstm`, `raw_ensemble`, `calibrated_point`, `calibrated_low`, `calibrated_high`) passed parity (`0` mask mismatches, `max_abs_diff <= 2.3e-5`). Method C bounds validation passed (`1,536/1,536` cells, ordered bounds, `frozen_floor_positive: true`), with historical Method C parity reported distinctly as `NO_HISTORICAL_REFERENCE_ARRAY_AVAILABLE`.
