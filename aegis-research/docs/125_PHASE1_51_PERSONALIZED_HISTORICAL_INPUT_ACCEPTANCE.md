# Phase 1.51 — Personalized Historical Input Acceptance

## 1. Scope & Baseline

- **Repository:** `XileForce/Trio`
- **Branch:** `aegis`
- **Starting Baseline:** `a9a4647cf82daaaef7895a555ce2257d040a53d4`
- **Environment:** Apple M5 Pro, 24GB unified memory, Xcode 27.2, Swift 6.4.2, Python 3.12.12
- **Primary Objective:** Extend personalized numerical verification to native historical input preparation across the exact 32 bounded historical origins used in Phases 1.47A–1.50 (`run_personalized_historical_acceptance` via `aegis-offline-parity --prepare-offline`), assess treatment-related prepared-input boundaries, expand historical edge-case differential coverage, harden preprocessing acceptance enforcement, and close the LSTM sidecar and origin-binding provenance gaps.

## 2. Actual Personalized Historical Feature Comparison (Priority 0)

Executed `run_personalized_historical_acceptance` (`aegis-research/ml_research/phase147/personalized_historical_acceptance.py`) across the exact 32 bounded historical origins against `build_feature_matrix`:

| Metric | Result |
|---|---:|
| Supported native raw-event features | `47 / 72` |
| Unsupported treatment-derived features | `25 / 72` |
| Expected cells (`32 * 47`) | `1,504` |
| Compared available cells | `1,382` |
| Missing cells (`NaN` / `nil`) | `122` |
| Missingness mismatches | `0` |
| Maximum absolute difference | `5.684341886080802e-14` (`sleep_mins_last_24h`) |
| Mean absolute difference | `5.758378176927006e-16` |

All private event records and individual feature values remained strictly in local gitignored storage and temporary directories.

## 3. Actual Personalized Contextual Sequence Comparison (Priority 1)

Executed `OfflineResearchPreparation.context(cutoff:)` (`[32, 288, 19]`) followed by `NativeContextualLSTMPreprocessor` (`[32, 288, 38]`) on the 32 bounded historical origins:

| Stage | Metric | Result |
|---|---|---:|
| Raw sequence (`[32, 288, 19]`) | Expected raw cells | `175,104` |
| Raw sequence (`[32, 288, 19]`) | Compared valid raw cells | `148,838` |
| Raw sequence (`[32, 288, 19]`) | Raw `NaN` / missingness mismatches | `0` |
| Raw sequence (`[32, 288, 19]`) | Maximum absolute difference | `4.086914060508207e-06` (`steps`) |
| Raw sequence (`[32, 288, 19]`) | Mean absolute difference | `1.2805644728950946e-08` |
| Packed tensor (`[32, 288, 38]`) | Status | `PREPROCESSING_PARITY_PASS` |
| Packed tensor (`[32, 288, 38]`) | Total cells | `350,208` |
| Packed tensor (`[32, 288, 38]`) | Maximum absolute difference | `0.0` |
| Packed tensor (`[32, 288, 38]`) | Mask discrepancies | `0` |

## 4. Supported & Unsupported Feature Inventory + Treatment Boundary (Priority 2)

- **Native raw-event extraction (`47/72`):** CGM history/lags/stats (`bg_now`, `cgm_age_sec`, `bg_delta_*`, `bg_roc_*`, `bg_accel_15m`, `bg_mean_*`, `bg_std_*`, `bg_min_60m`, `bg_max_60m`, `cgm_count_*`), circadian/TZ (`local_hour_*`, `dow_*`, `is_overnight_00_06`, `is_tz_shift_recent_24h`), quality (`is_post_gap_warmup`, `is_anomalous_jump`), wearables/sleep/workout (`hr_*`, `active_kcal_*`, `steps_*`, `workout_*`, `mins_since_last_workout_end`, `hrv_latest_ms`, `rhr_latest_bpm`, `exercise_mins_30m`, `sleep_mins_last_24h`, `hours_since_sleep_end`, `watch_worn_flag`, `sleep_available_flag`), and manual context (`manual_*`).
- **Unsupported from native raw-event extraction (`25/72`):** `iob_u`, `insulin_activity_u_min`, `cob_g`, `carb_activity_g_min`, `est_bgi_*`, `est_pkpd_delta_*`, `basal_u_*`, `bolus_u_*`, `mins_since_last_bolus`, `carbs_g_*`, `fat_g_3h`, `protein_g_3h`, `mins_since_last_carb`, `insulin_coverage_code`.
- **Treatment-related prepared-input boundary across the 32 origins:**
  - Total cells (`32 * 25`): `800`
  - Python-prepared observed cells: `800` (`0` missing before conditional masking)
  - Newly masked by conditional treatment contract (`mask_unobserved_treatments` / `OfflineResearchPreparation.maskPrepared`): `224` cells
  - `OfflineResearchPreparation.maskPrepared` mismatches across all `32 * 72 = 2,304` cells: `0`

## 5. Numerical Acceptance Enforcement & Edge-Case Causality (Priorities 3 & 4)

- **Hardened `evaluate_preprocessing_acceptance` (`run_owner_authorized_parity.py`):**
  - Enforces positive `expected_origins` (`INVALID_EXPECTED_ORIGINS`), exact `[N, 288, 38]` shape (no broadcasting), finiteness, binary observation masks (`0.0`/`1.0` only, rejecting non-binary masks via `NONBINARY_SWIFT_OBSERVATION_MASK` / `NONBINARY_PYTHON_OBSERVATION_MASK`), `0` mask mismatches, and `<= 1e-6` normalized-tensor tolerance.
  - Note on tolerance distinction: `OfflineResearchPreparation.context(cutoff:)` emits `Float32` raw channels (`raw_max_abs_diff = 4.0869e-06` on `steps`), whereas `NativeContextualLSTMPreprocessor` operating on identical raw inputs matches Python within `1e-6` (`0.0` max abs error on the 32 personalized origins).
- **Expanded Edge-Case Differential Coverage (`test_phase151_personalized_input_acceptance.py`):**
  - Verified irregular CGM sampling, `> 2h` gaps, conflicting `source_priority` duplicates, delayed `available_utc`, out-of-order records, TZ shifts, overlapping sleep intervals (`AsleepCore` + `AsleepDeep` + `InBed`), and workout end-boundary (`end == cutoff`) against Python `build_feature_matrix` and `IndexedSequenceBuilder`.

## 6. Artifact Provenance Corrections (Priority 5)

- Fixed the LSTM sidecar provenance mismatch in `run_owner_authorized_parity.py`: replaced the nonexistent `sidecar_sha256` lookup with mandatory verification of both `source_sidecar_sha256` (against `models_local/phase19_baseline_epoch/lstm/model.sidecar.json`) and `derived_sidecar_sha256` (against `models_local/phase147_desktop_research/contextual_lstm.sidecar.json`), failing explicitly if either field is missing or mismatched.
- Added exact `n_origins == 32` and `origin_binding_sha256` verification against `reference_manifest.json`.
- Preserved pinned source freeze receipt `94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4` without modification.

## 7. Personalized Model Numerical Regression (Priority 6)

Executed `run_owner_authorized_verification` (`cpuOnly_fp32`, `32` origins, `11/11` components, `20,352` cells):

| Metric | Result |
|---|---:|
| Disposition | `OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS` |
| Preprocessing status | `PREPROCESSING_PARITY_PASS` (`350,208` cells, `0.0` max abs diff, `0` mask mismatches) |
| Model parity status | `NUMERICAL_PARITY_PASS` |
| Maximum model numerical difference | `4.658330408346956e-05` mg/dL |
| Mean absolute difference | `2.6356486946116082e-06` mg/dL |
| RMSE | `4.691933931653446e-06` mg/dL |
| Elapsed runtime | `5.591` s |

## 8. Test Counts & Stage Runtimes

| Check | Outcome | Timing |
|---|---|---|
| `swift test --package-path /Users/ryan/Documents/GitHub/Trio/aegis-offline-parity` | `13` executed, `13` passed, `0` failed, `0` skipped | `0.018s` |
| `run_personalized_historical_acceptance` (`32` origins) | `47/47` raw features (`5.68e-14` max diff), `175,104` raw context cells (`0` NaN mismatches), `350,208` packed cells (`0.0` max diff) | `6.67s` |
| Targeted Python regression (`11` test files, incl. Phase 1.51) | `41` passed, `0` failed, `1` LightGBM deprecation warning | `13.01s` |
| `run_owner_authorized_verification` (`cpuOnly_fp32`) | `OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS` | `5.591s` |

## 9. Remaining Engineering Limitations

- Native raw-event extraction covers `47 / 72` tabular features; the `25` insulin/carb/PKPD/coverage features remain Python-prepared for offline tabular verification.
- Raw `Float32` contextual sequence construction (`steps` channel) differs from Python by up to `4.0869e-06` due to `Float32` precision, while normalized/packed LSTM tensor preprocessing matches Python with `0.0` error on the 32 origins.

## 10. Dispositions & Evaluation Protocol

- **Personalized native inference parity:** VERIFIED (`11/11` components, `20,352` cells, `max_abs_error = 4.658330408346956e-05` mg/dL, `cpuOnly_fp32`)
- **Personalized tensor preprocessing parity:** VERIFIED (`350,208` cells, `0.0` max abs diff, `0` mask mismatches, `PREPROCESSING_PARITY_PASS`)
- **Personalized historical feature preparation parity:** VERIFIED FOR `47/72` RAW FEATURES (`1,382` available + `122` missing cells, `0` missingness mismatches, `max_abs_diff = 5.684341886080802e-14`)
- **Personalized contextual sequence construction parity:** VERIFIED (`175,104` raw cells, `0` NaN mismatches, `raw_max_abs_diff = 4.086914060508207e-06`)
- **Treatment-related prepared-input compatibility:** VERIFIED (`800` cells, `224` masked by contract, `0` `maskPrepared` mismatches across `2,304` cells)
- **Complete native raw-event preparation coverage:** PARTIAL (`47/72` tabular features + `19/19` contextual channels; `25` treatment-derived features unsupported from raw events)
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
