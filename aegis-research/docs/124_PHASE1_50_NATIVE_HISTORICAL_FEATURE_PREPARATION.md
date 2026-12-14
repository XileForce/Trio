# Phase 1.50 — Native Historical Feature Preparation

## 1. Scope & Baseline

- **Repository:** `XileForce/Trio`
- **Branch:** `aegis`
- **Starting Baseline:** `667328f83523207688fb577141ebd5d4cf93e17e`
- **Environment:** Apple M5 Pro, 24GB unified memory, Xcode 27.2, Swift 6.4.2, Python 3.12.12
- **Primary Objective:** Complete historical input preparation verification by reusing existing native research primitives (`OfflineResearchPreparation`, `NativeCausalResearchFeatures`, `ResearchContext288`, `ResearchFeatureSchema`, and `NativeContextualLSTMPreprocessor`), executing genuine Python-to-Swift differential tests for tabular feature extraction, contextual sequence construction, and causality, enforcing preprocessing acceptance thresholds, and closing remaining provenance checks.

## 2. Existing Native Preparation Code Reused

- `aegis-observational/Sources/AegisObservationalCore/NativeResearchContracts.swift`: `NativeCausalResearchFeatures`, `ResearchFeatureSchema`, `ResearchContext288`.
- `aegis-observational/Sources/AegisObservationalCore/OfflineResearchPreparation.swift`: `OfflineResearchPreparation.features(cutoff:)`, `OfflineResearchPreparation.context(cutoff:)`, and `OfflineResearchPreparation.maskPrepared(schema:names:values:)`.
- `aegis-offline-parity/Sources/DesktopExecutionCandidate/NativePreprocessing.swift`: `NativeContextualLSTMPreprocessor.preprocess(rawWindow:roles:stats:)`.
- `aegis-offline-parity/Sources/AegisOfflineParityCLI/main.swift`: Added `--prepare-offline` linking `AegisObservationalCore` into the standalone macOS desktop CLI without introducing any dependency from `aegis-offline-parity` into Trio operational targets.

## 3. Historical Feature Compatibility Matrix

| Contract | Dimensions | Native Raw-Event Extraction | Prepared-Input Masking / Normalization | Notes |
|---|---:|---|---|---|
| Dedicated short-horizon features | 44 | Partial (subset of 47 raw features) | Supported | Treatment-derived columns remain unsupported from raw events |
| Extended features | 72 | Partial (47/72 raw features) | Supported (`maskPrepared`) | 25 insulin/carb/PKPD/coverage features explicitly unsupported from raw events |
| Conditioned features | 73 | Partial (47/72 + `horizon_minutes`) | Supported | Horizon-conditioned extension of the 72-feature contract |
| Residual projection | 46 | Partial (subset of 47 raw features) | Supported | Treatment-derived subset remains unsupported from raw events |
| Contextual raw channels | 19 | Supported (`OfflineResearchPreparation.context`) | Supported | 288-step historical window construction verified against `IndexedSequenceBuilder` |
| Contextual packed channels | 38 | Supported | Supported (`NativeContextualLSTMPreprocessor`) | Verified against `pack_typed(apply_channel_stats(...))` |
| Context history | 288 steps | Supported | Supported | Enforced in both `context(cutoff:)` and `NativeContextualLSTMPreprocessor` |

## 4. Genuine Python-to-Swift Feature & Contextual Window Results

- **Raw Historical Feature Extraction (`test_historical_feature_and_unsupported_contracts_differential`):**
  - Across synthetic historical CGM, wearable (`HKQuantityTypeIdentifierHeartRate`, `ActiveEnergyBurned`, `StepCount`, `AppleExerciseTime`, `HeartRateVariabilitySDNN`, `RestingHeartRate`, `HKCategoryTypeIdentifierSleepAnalysis`), workout, and `manual_context` fixtures, all `47` supported raw features extracted by `OfflineResearchPreparation.features(cutoff:)` matched `build_feature_matrix` within `1e-5` with exact `None`/`NaN` agreement.
  - Conditional treatment masking via `OfflineResearchPreparation.maskPrepared` matched `mask_unobserved_treatments` within `1e-9` across all `72` columns.
- **Contextual Raw Window Construction & Packing (`test_contextual_sequence_construction_and_packing_differential`):**
  - Raw `[2, 288, 19]` windows from `OfflineResearchPreparation.context(cutoff:)` matched `IndexedSequenceBuilder(tbl).build(..., contract="contextual", context_len=288)` with exact channel order, exact `NaN`/observation-flag agreement, raw-window tolerance `<= 1e-4`, and deterministic repeatability across repeated CLI invocations.
  - Packed `[2, 288, 38]` tensors from `NativeContextualLSTMPreprocessor` passed `evaluate_preprocessing_acceptance` (`PREPROCESSING_PARITY_PASS`, `0` mask mismatches).
- **Native Causality Regression (`test_causality_regression_python_and_swift`):**
  - Mutating future observations (`event_utc > cutoff`), unavailable observations (`available_utc > cutoff`), and adding delayed historical arrivals with `available_utc > cutoff` produced identical outputs in both Python (`build_feature_matrix`, `IndexedSequenceBuilder`) and Swift (`--prepare-offline`).

## 5. Preprocessing Acceptance Enforcement & Provenance Closure

- Added `evaluate_preprocessing_acceptance` in `aegis-research/ml_research/phase147/run_owner_authorized_parity.py`, enforcing exact `[N, 288, 38]` shape (no broadcasting), finiteness, complete `350,208` cell count, `0` mask mismatches, and `<= 1e-6` tolerance. Failure transitions `disposition` to `OWNER_AUTHORIZED_PREPROCESSING_FAIL` while keeping `preprocessing_status` separate from `parity_status`.
- Negative tests in `test_preprocessing_acceptance_enforcement` verify rejection of shape mismatch/broadcasting, `NaN` outputs, `> 1e-6` error, and mask mismatches.
- Closed provenance reporting with `conversion_manifest_sha256`, `reference_manifest_sha256`, `reference_archive_sha256`, `origin_count` (`32`), `dirty_diff_sha256`, `executable_sha256`, and `sourceSidecarSHA256` verification against `conversion_provenance_manifest.json`.

## 6. Personalized Offline Numerical Regression

Executed `run_owner_authorized_verification` over `models_local/phase147_desktop_research/` against `data_local/phase146_references/` (`32` origins, `11/11` components, `cpuOnly_fp32`):

| Metric | Result |
|---|---:|
| Disposition | `OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS` |
| Preprocessing status | `PREPROCESSING_PARITY_PASS` (`350,208` cells, `0.0` max abs diff, `0` mask mismatches) |
| Model parity status | `NUMERICAL_PARITY_PASS` (`11` components, `20,352` cells) |
| Maximum model numerical difference | `4.658330408346956e-05` mg/dL |
| Mean model numerical difference | `2.6356486946116082e-06` mg/dL |
| RMSE | `4.691933931653446e-06` mg/dL |
| Elapsed runtime | `6.15` s |

## 7. Explicit Unsupported Feature Contracts

The `25` treatment-derived features (`iob_u`, `insulin_activity_u_min`, `cob_g`, `carb_activity_g_min`, `est_bgi_5m`, `est_bgi_15m`, `est_bgi_30m`, `est_bgi_60m`, `est_pkpd_delta_15m`, `est_pkpd_delta_30m`, `est_pkpd_delta_60m`, `basal_u_30m`, `basal_u_2h`, `basal_u_6h`, `bolus_u_30m`, `bolus_u_2h`, `bolus_u_6h`, `mins_since_last_bolus`, `carbs_g_1h`, `carbs_g_3h`, `carbs_g_6h`, `fat_g_3h`, `protein_g_3h`, `mins_since_last_carb`, `insulin_coverage_code`) are **not** extracted from raw events by `OfflineResearchPreparation`. Tabular model inputs for those features remain Python-prepared during offline parity verification.

## 8. Test Counts & Stage Runtimes

| Check | Outcome | Timing |
|---|---|---|
| `swift test --package-path /Users/ryan/Documents/GitHub/Trio/aegis-offline-parity` | `13` executed, `13` passed, `0` failed, `0` skipped | `0.015s` |
| `swift test --package-path /Users/ryan/Documents/GitHub/Trio/aegis-observational --filter OfflineResearchVerificationTests` | `4` executed, `3` passed, `1` skipped (`Synthetic Core ML assets not staged`), `0` failed | `0.133s` |
| `.venv/bin/pytest -v tests/test_phase150_historical_feature_preparation.py` | `4` passed | `6.93s` |
| Targeted Python regression suite (`10` test files) | `39` passed, `0` failed, `1` LightGBM deprecation warning | `12.14s` |
| `run_owner_authorized_verification` (`cpuOnly_fp32`) | `OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS` | `6.15s` |

## 9. Dispositions & Evaluation Protocol

- **Native model-inference parity:** VERIFIED (`11/11` components, `20,352` cells, `max_abs_error = 4.658330408346956e-05` mg/dL, `cpuOnly_fp32`)
- **Native tensor preprocessing parity:** VERIFIED (`350,208` cells, `0.0` max abs diff, `0` mask mismatches, `PREPROCESSING_PARITY_PASS`)
- **Native historical feature preparation parity:** VERIFIED FOR 47 RAW FEATURES; 25 TREATMENT-DERIVED FEATURES UNSUPPORTED FROM RAW EVENTS
- **Native contextual sequence construction parity:** VERIFIED (`[288, 19]` raw window construction & `[288, 38]` packing against `IndexedSequenceBuilder`)
- **Complete offline end-to-end numerical equivalence:** VERIFIED FOR CONTEXTUAL LSTM INPUTS; TABULAR TREATMENT FEATURES REMAIN PYTHON-PREPARED
- **Independent forecasting evaluation readiness:** `phase120a_eval_protocol_v1` = `READY_AWAITING_NEW_OBSERVATIONS` (`0` eligible new origins)

```text
Portfolio: RETAINED
Candidates: FROZEN
Training: NONE
Recalibration: NONE
Model promotion: NONE
Production modifications: NONE
Mobile deployment: NONE
Gate 1C: PROSPECTIVE_VALIDATION_PENDING
Live observation: NOT_AUTHORIZED
Treatment: PROHIBITED
```
