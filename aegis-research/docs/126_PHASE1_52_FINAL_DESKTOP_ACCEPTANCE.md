# Phase 1.52 — Final Desktop Acceptance & Device Research Readiness

## 1. Scope & Baseline

- **Repository:** `XileForce/Trio`
- **Branch:** `aegis`
- **Starting Baseline:** `2c8191587eeba9fbe234ea0f4a360df95fed34f4`
- **Environment:** Apple M5 Pro, 24GB unified memory, Xcode 27.2, Swift 6.4.2, Python 3.12.12
- **Primary Objective:** Consolidate verified native historical preparation (`47/72` raw features + `[32, 288, 19]` contextual sequence construction + `[32, 288, 38]` normalization/packing) directly into the integrated offline inference workflow across all `11` portfolio components (`20,352` cells), enforce fail-closed historical acceptance criteria, close remaining material provenance checks, and assess isolated physical-device research readiness.

## 2. Integrated Hybrid Historical Preparation & Inference Evidence

`run_owner_authorized_verification` (`aegis-research/ml_research/phase147/run_owner_authorized_parity.py`) now executes `--prepare-offline` on the `32` bounded origins (`data_local/phase114_real_eval/artifacts/causal_prep.npz`) and feeds the resulting native-extracted `47` raw features (combined with `25` Python-prepared treatment features, masked via `mask_unobserved_treatments`) and native-constructed `[32, 288, 19]` contextual windows directly into `--execute-bundle` (`cpuOnly_fp32`):

| Stage | Metric | Result |
|---|---|---:|
| Historical preparation (`47/72` raw features) | Status | `HISTORICAL_PREPARATION_PASS` |
| Historical preparation (`47/72` raw features) | Cells (`1,382` available / `122` missing) | `1,504` |
| Historical preparation (`47/72` raw features) | Missingness mismatches | `0` |
| Historical preparation (`47/72` raw features) | Max abs diff vs Python | `5.684341886080802e-14` |
| Contextual sequence (`[32, 288, 19]`) | Raw cells (`148,838` valid) | `175,104` |
| Contextual sequence (`[32, 288, 19]`) | Raw `NaN` mismatches | `0` |
| Contextual sequence (`[32, 288, 19]`) | Raw `Float64` / `Float32` max diff | `4.086914060508207e-06` / `0.0` |
| Contextual packing (`[32, 288, 38]`) | Status | `PREPROCESSING_PARITY_PASS` |
| Contextual packing (`[32, 288, 38]`) | Cells (`0` mask mismatches) | `350,208` (`0.0` max diff) |
| Integrated hybrid inference (`11/11` components) | Disposition | `OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS` |
| Integrated hybrid inference (`11/11` components) | Parity status (`20,352` cells) | `NUMERICAL_PARITY_PASS` |
| Integrated hybrid inference (`11/11` components) | Max abs diff | `4.658330408346956e-05` mg/dL |
| Integrated hybrid inference (`11/11` components) | Mean abs diff | `2.635648694596945e-06` mg/dL |
| Integrated hybrid inference (`11/11` components) | RMSE | `4.691933931653446e-06` mg/dL |

**Cause of `4.086914060508207e-06` raw `steps` difference:** Direct inspection at `(origin=14, step=285)` confirmed `OfflineResearchPreparation.context` emits `Float32` (`172.14381`), matching Python `np.float32(172.14381)` (`172.14381408691406` in `float64`) with **`0.0` difference in `Float32`** (`raw_f32_max_abs_diff = 0.0`). The `4.0869e-06` value is solely `Float32` JSON decimal serialization vs `Float64` comparison.

## 3. Input Provenance by Component

| Component(s) | Tabular / Sequence Input Provenance |
|---|---|
| `phase1_3_30m`, `phase1_3_60m`, `phase1_5_30m`, `phase1_5_60m` | `HYBRID_NATIVE_47_PYTHON_TREATMENT_25` (47 native raw features + Python-prepared treatment subset) |
| `broad_lightgbm`, `recent_lightgbm` | `HYBRID_NATIVE_47_PYTHON_TREATMENT_25` (masked via `mask_unobserved_treatments`) |
| `contextual_lstm` | `NATIVE_SWIFT_CONTEXTUAL_SEQUENCE_288x19` -> `NATIVE_SWIFT_CONTEXTUAL_PREPROCESSING` (`[32, 288, 38]`) |
| `parent_lightgbm`, `extended_ensemble`, `calibrated_forecast`, `method_c_uncertainty` | Downstream native portfolio composition over the above component outputs |

## 4. Historical Acceptance Enforcement & Provenance Closure

- Added fail-closed `evaluate_historical_preparation_acceptance` in `aegis-research/ml_research/phase147/personalized_historical_acceptance.py`, rejecting unverified origin sources, zero available/valid cells, wrong feature/channel counts, nonfinite metrics, `NaN`/missingness mismatches, packed preprocessing failures, and `maskPrepared` mismatches (`test_phase152_final_desktop_acceptance.py`).
- Verified the `32` origins directly against `data_local/phase114_real_eval/artifacts/causal_prep.npz` (`origin_source_verified = True`).
- Replaced silent `0.0` fallback for non-finite `workouts.total_kcal` in `_slice_tables_for_swift` with an explicit `ValueError` (`0` workout NaNs present in the 32-origin window; synthetic negative test verified).
- Moved temporary staging inside restricted `0o700` gitignored local storage (`data_local/.tmp_phase152` / `data_local/.phase147a_run_*`).
- Preserved pinned source freeze receipt `94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4` and verified `conversion_provenance_manifest.json`, `source_sidecar_sha256`, `derived_sidecar_sha256`, `reference_manifest.json`, `reference_archive.json`, and `origin_binding_sha256`.

## 5. Explicit Unsupported Feature Contracts

The `25` treatment-derived features (`iob_u`, `insulin_activity_u_min`, `cob_g`, `carb_activity_g_min`, `est_bgi_*`, `est_pkpd_delta_*`, `basal_u_*`, `bolus_u_*`, `mins_since_last_bolus`, `carbs_g_*`, `fat_g_3h`, `protein_g_3h`, `mins_since_last_carb`, `insulin_coverage_code`) remain unsupported by native raw-event extraction and are supplied from Python-prepared historical inputs (`maskPrepared` verified with `0` mismatches across `2,304` cells).

## 6. Physical-Device Research Readiness Matrix (Synthetic Fixtures Only)

| Criterion | Readiness Status | Notes for Isolated iPhone Duo Experiment |
|---|---|---|
| Synthetic-only research harness (`aegis-observational`) | READY | Keep isolated from Trio; never install personalized weights on phone |
| Cold model loading & warm inference latency | READY TO MEASURE | Measure per-component & full-cycle latency on physical device |
| Memory usage & repeated-cycle stability | READY TO MEASURE | Track peak/resident RSS across repeated cycles (`cpuOnly_fp32` canonical) |
| CPU / GPU / Neural Engine execution evidence | PENDING DEVICE RUN | Distinguish configured compute policy from verified accelerator execution |
| Energy consumption & thermal behavior | PENDING DEVICE RUN | Measure on unplugged device under comparable idle vs active cycles |
| Folded vs unfolded device behavior | PENDING DEVICE RUN | Specific to iPhone Duo form factor; no simulator equivalent available |
| Failure isolation | READY | Synthetic provenance guards and abstention contracts active |

## 7. Actual Test Counts & Stage Runtimes

| Check | Outcome | Timing |
|---|---|---|
| `swift test --package-path /Users/ryan/Documents/GitHub/Trio/aegis-offline-parity` | `13` executed, `13` passed, `0` failed, `0` skipped | `0.017s` |
| `run_personalized_historical_acceptance` (`32` origins) | `HISTORICAL_PREPARATION_PASS` | `6.788s` |
| `run_owner_authorized_verification` (hybrid native, `cpuOnly_fp32`) | `OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS` | `8.866s` |
| Targeted Python regression (`12` test files, incl. Phase 1.52) | `43` passed, `0` failed, `1` LightGBM deprecation warning | `12.99s` |

## 8. Remaining Material Engineering Limitations

- Native raw-event extraction covers `47/72` tabular features; the `25` treatment-derived features remain Python-prepared in the hybrid offline research pipeline.
- Physical-device (iPhone Duo) synthetic latency, memory, energy, thermal, folded/unfolded, and accelerator-execution measurements remain pending isolated on-device testing.

## 9. Dispositions & Evaluation Protocol

- **Personalized native model-inference parity:** VERIFIED (`11/11` components, `20,352` cells, `max_abs_error = 4.658330408346956e-05` mg/dL, `cpuOnly_fp32`)
- **Personalized historical feature preparation parity:** VERIFIED FOR `47/72` RAW FEATURES (`1,504` cells, `0` missingness mismatches, `5.684341886080802e-14` max diff)
- **Personalized contextual sequence construction parity:** VERIFIED (`175,104` raw cells, `0` NaN mismatches, `0.0` `Float32` max diff)
- **Personalized normalization and packing parity:** VERIFIED (`350,208` cells, `0.0` max diff, `0` mask mismatches, `PREPROCESSING_PARITY_PASS`)
- **Integrated hybrid offline research execution:** VERIFIED (`OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS`, `HYBRID_NATIVE_47_PYTHON_TREATMENT_25` + `NATIVE_SWIFT_CONTEXTUAL_SEQUENCE_288x19`)
- **Complete native raw-event feature extraction:** PARTIAL (`47/72` tabular features + `19/19` contextual channels; `25` treatment features Python-prepared)
- **Physical-device research readiness:** READY FOR ISOLATED SYNTHETIC EXPERIMENTATION ONLY (NO PERSONALIZED MOBILE DEPLOYMENT)
- **Independent forecasting evaluation readiness:** `phase120a_eval_protocol_v1` = `READY_AWAITING_NEW_OBSERVATIONS` (`0` eligible new origins; minimum maturity: retrospective `14` days / `20` nonoverlapping 6h blocks, prospective `28` days / `50` nonoverlapping 6h blocks)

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
