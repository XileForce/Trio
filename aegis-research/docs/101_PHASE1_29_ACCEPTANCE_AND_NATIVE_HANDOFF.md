# Phase 1.29 — Acceptance & Native Handoff Report

**Phase:** 1.29 & 2Z (`aegis` branch, baseline `a7cd0bc2816fc29e00699e55f1e0834472962a04`)  
**Pinned Freeze Receipt:** `94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4` (`verified: true`, `epoch_tree_verified: true`, `41` bound files)

## 1. Wave 5 Audit Results (32-Origin Sample, Zero Fitted Arrays Disclosed)

- **Batch-Dependent Availability Audit (`broad_full_s6` & `recent_60d_s1`):** Comparing `n=32`, `4 x 8`, and `1 x 32` batches across `1,536` (`32 x 48`) cells yielded **0** affected components, **0** affected horizons, and **0** affected cells (`max_abs_diff <= 5.68e-14`); aggregate results are unaffected. Batch-horizon suppression in `_predict_ensemble()` remains a theoretical guard only for future graphs with nonfinite outputs.
- **Calibration & Composition Validity:** `broad_full_s6` & `recent_60d_s1` weights (`(48, 3)` finite, non-negative, row-sum `1.0`), `parent_blend_weights` (`(48, 2)` in `[0, 1]`, row-sum `1.0`), `offsets` (`(48,)` finite), `floor` (`(48,)` finite & `> 0`), and `Method C` (`48` finite intercepts/slopes/positive multipliers) all passed.
- **Restoration Input-Identity Parity:** `build_feature_matrix` names match `broad_full_s6` and `recent_60d_s1` `feature_names` identically; `IndexedSequenceBuilder` channel names (`[32, 288, 19]`) match `lstm/model.sidecar.json["names"]` identically.

## 2. Sanitized Reference Kit & Privacy Validation

Generated in `0.048 s` (booster inspection `2.862 s`, Wave 5 audits `4.829 s`) at [native_reference_kit/phase129_v1/](file:///c:/Github/Trio/aegis-research/native_reference_kit/phase129_v1/structural_spec.json):
- `structural_spec.json`, `preprocessing_fixtures.json`, `model_representation_fixtures.json`, `composition_fixtures.json`.
- `validate_sanitized_kit()` verified `PUBLIC_STRUCTURAL_METADATA_ONLY` and zero forbidden keys, private paths, or personal timestamps. Reproducible from a clean Git checkout without `models_local/` or `data_local/`.

## 3. Subsequent macOS / Native Implementation Requirements

1. Consume `native_reference_kit/phase129_v1/` directly in `AegisObservationalTests` (no private artifacts needed).
2. Implement short-horizon 44-feature gate (`ood_col_indices`, `max_width_mgdl`, `abstention_cfg`) + calibrator (`alpha`, `q_hat`) + `pt`/`lo`/`hi` booster wrapper in Swift.
3. Add a LightGBM text-to-`LightweightModelArtifact` JSON converter supporting `<=`, `NaN`/`None`, `default_left` T/F, and `regression`/`quantile` objectives (skip categorical splits and linear leaves).
4. Implement native builders for the remaining 47 non-CGM features and 19-channel Context-288 window respecting Trio observation boundaries (no HealthKit writes, no dosing/treatment hooks).

## 4. Final Statuses (Section 25)

| Item | Status |
|---|---|
| Existing forecasting portfolio | `RETAINED` |
| Research candidates (`Arm B`, `Arm C`) | `FROZEN` |
| New model training / recalibration / promotion / production changes | `NONE` |
| Actual frozen representation inventory | `VERIFIED` (`206` boosters inspected) |
| Exact structural feature contracts | `VERIFIED` (`44` / `72` / `46` / `19` exact match) |
| Sanitized native reference kit | `VERIFIED` (`6/6` tests passed) |
| Personalized Apple-native inference & physical-device verification | `NOT_PERFORMED` |
| Live observation | `NOT_AUTHORIZED` |
| Gate 1A | `PASS` (freshly verified) |
| Gate 1C | `PROSPECTIVE_VALIDATION_PENDING` |
| Native Trio complementarity | `NOT_MEASURED` |
| Treatment | `PROHIBITED` |
