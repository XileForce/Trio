# Phase 1.55 — Native Input Compatibility & Forecasting Research Readiness

## 1. Physical-Device Research Milestone Disposition (Priority 0)

The Phase 1.54 physical iPhone Duo (`iPhone19,4`, iOS `27.3`, `cpuOnly_fp32`) milestone is formally recorded as:

- **Synthetic device execution:** `PASSED` (`0.15 ms` FP32 LSTM warm median, `21.702 ms` complete cycle median, `27.690 ms` p95, `30.196 ms` max, `207.43 ms` init, `80.7 MiB` peak RSS, `6.25 s/day` projected @ 288 cycles/day)
- **Synthetic numerical agreement:** `PASSED` (`1.192e-07` FP32 LSTM max diff vs Python)
- **Short-duration latency:** `MEASURED`
- **Short-duration thermal behavior:** `MEASURED` (`nominal` before and after)
- **Long-term memory stability:** `NOT_ESTABLISHED`
- **Battery impact:** `UNMEASURED` (USB-charging during short workload)
- **Physical hinge transitions:** `UNMEASURED`
- **Accelerator placement:** `CPU_EXECUTION_SUPPORTED_BY_TRACE_EVIDENCE` (`0` ANE intervals, `0` Metal encoders in `xctrace`)
- **Personalized mobile inference:** `NOT_EXECUTED`

Note for future benchmark runs: distinguish cached Core ML compilation from genuinely cold loading and compute continuous linear-interpolated percentiles without repeating a device run here.

## 2. Exact Remaining Historical Input Dependency Inventory (Priority 1)

Audit of `aegis-research/ml_research/features.py`, `ml_research/pkpd.py`, `ml_research/phase18/masking.py`, and `Trio/Sources/Models/Determination.swift` / `IOBEntry.swift` (`contract_inventory()` in `treatment_input_compatibility.py`):

| Feature | Group | Unit | Type | Source & Curve / Window | Missingness / Masking | Trio Field Candidate (Equivalence Unestablished) |
|---|---|---|---|---|---|---|
| `iob_u` | `pkpd_iob_cob` | `U` | Derived model | `insulin` table + exponential curve (peak 55m, DIA 360m, net of 0.80 U/h) | `NaN` unless `coverage_code == 2` | `Determination.iob` / `IOBEntry.iob` (`False`) |
| `insulin_activity_u_min` | `pkpd_iob_cob` | `U/min` | Derived model | Same doses & exponential curve as `iob_u` | `NaN` unless `coverage_code == 2` | `IOBEntry.activity` (`False`) |
| `cob_g` | `pkpd_iob_cob` | `g` | Derived model | `meals` (`carbs_g > 0`) + triangle kernel (45m peak, 180m dur) | Masked to `NaN` when `mins_since_last_carb >= 998` | `Determination.cob` (`False`) |
| `carb_activity_g_min` | `pkpd_iob_cob` | `g/min` | Derived model | Same carbs & triangle kernel as `cob_g` | Masked to `NaN` when `mins_since_last_carb >= 998` | None (`False`) |
| `est_bgi_5m`, `15m`, `30m`, `60m` | `pkpd_iob_cob` | `mg/dL` | Derived model | Forward IOB absorption x fixed ISF (`50 mg/dL/U`) | `NaN` unless `coverage_code == 2` | None (`False`) |
| `est_pkpd_delta_15m`, `30m`, `60m` | `pkpd_iob_cob` | `mg/dL` | Derived model | `est_bgi` + forward carb absorption x fixed CSF (`4 mg/dL/g`) | `NaN` unless `coverage_code == 2` | None (`False`) |
| `basal_u_30m`, `2h`, `6h` | `insulin_raw` | `U` | Recorded aggregate | Recorded basal intervals prorated over window | Populated if `coverage > 0`; masked if `coverage < 2` | None (`False`) |
| `bolus_u_30m`, `2h`, `6h` | `insulin_raw` | `U` | Recorded aggregate | Recorded bolus units in window | Populated if `coverage > 0`; masked if `coverage < 2` | None (`False`) |
| `mins_since_last_bolus` | `insulin_raw` | `min` | Recorded aggregate | Time since latest bolus within 6h (`999.0` sentinel) | Masked if `coverage < 2` | None (`False`) |
| `carbs_g_1h`, `3h`, `6h` | `meals` | `g` | Recorded aggregate | Recorded `carbs_g` in window | `0.0` default; masked if `mins_since_last_carb >= 998` | None (`False`) |
| `fat_g_3h`, `protein_g_3h` | `meals` | `g` | Recorded aggregate | Recorded `fat_g` / `protein_g` in window | `0.0` default; masked if `mins_since_last_carb >= 998` | None (`False`) |
| `mins_since_last_carb` | `meals` | `min` | Recorded aggregate | Time since latest carb entry <=6h (`999.0` sentinel) | Never masked; drives `MEAL_GRAMS` masking | None (`False`) |
| `insulin_coverage_code` | `quality_missingness` | `{0,1,2}` | Derived quality | `assess_insulin_history_at_cutoff` state | Never masked; `< 2` masks all `INSULIN_COLUMNS` | None (`False`) |

## 3. Prepared-Input Compatibility Evidence (Priority 2)

Executed `run_treatment_input_compatibility` across the bounded `32`-origin sample (`800` total cells):

- **Feature identity & ordering:** All `25` treatment features are present in `EXTENDED_72_FEATURE_NAMES`, and `broad_lightgbm.json`, `recent_lightgbm.json`, `phase1_3_30m/60m.json`, and `phase1_5_30m/60m.json` match the frozen feature order (`frozen_order_consistent: true` for all 6).
- **Coverage & conditional masking:** All `32` origins have `insulin_coverage_code == 2.0` (`insulin_masking_contract_ok: true`) and `mins_since_last_carb >= 998.0` (`meal_masking_contract_ok: true`), masking all `7` meal/COB columns (`224` cells) to `NaN` while preserving genuine observed zeros (`basal_u_30m`: `1` zero; `bolus_u_30m`: `26` zeros; `bolus_u_2h`: `15` zeros).

## 4. Explicit Unsupported Feature Contracts

All `25` treatment-derived features remain **unsupported by native raw-event extraction** (`OfflineResearchPreparation`) and are supplied via the Python-prepared contract in the hybrid desktop pipeline (`47` native raw features + `25` Python-prepared treatment features).

## 5. Independent Forecasting Evaluation Readiness (Priority 3)

Read-only execution of `python -m ml_research.phase120.new_export_eval --mode check`:

- **Protocol:** `phase120a_eval_protocol_v1` (`min_independent_origin_utc = 1796973600`, `freeze_verified = true`, pinned receipt `94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4`).
- **Status:** `READY_AWAITING_NEW_OBSERVATIONS` (`n_candidate_origins = 0`, `n_matured_60m_origins = 0`, `fits = 0`, `recalibrations = 0`, `inference_calls = 0`, `runtime_sec = 0.878`).
- **Minimum maturity requirements preserved:** Retrospective `>= 14` days and `>= 20` nonoverlapping 6h blocks; Prospective `>= 28` days and `>= 50` nonoverlapping 6h blocks.

## 6. Required Recorded Baseline Prediction Evidence (Priority 4)

- **Audit of `data_local/processed_v2/*.parquet`:** Zero forecast-like columns (`pred`, `forecast`, `eventual`) are recorded in any parquet table (`native_trio_complementarity = "REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED"`).
- **Comparison scorecard readiness:** Existing evaluation modules (`_score_full`, `_evaluate_horizon_models`, `calibration_quality_analysis`, `evaluate_uncertainty_method`, `persistence_baseline`) compute MAE, RMSE, bias, directional accuracy, horizon breakdowns, uncertainty coverage, mean width, interval/Winkler score, abstention rates, high-disagreement/large-movement (`>= 50 mg/dL`) strata, and block-bootstrap paired CIs.
- **Required for Trio comparison:** Future independent exports must include originally recorded Trio `Determination.predictions` (`predBGs`) at the same origin timestamps; unrecorded Trio forecasts must never be reconstructed post hoc.

## 7. Remaining Provenance Limitations (Priority 5)

- `verify_remaining_source_provenance` confirmed all `4` frozen bound source files (`broad_full_s6/graph.json`, `recent_60d_s1/graph.json`, `reliability_method_c_v2/reliability_method_c.json`, `manifest.json`) match their SHA-256 digests in the pinned freeze manifest (`94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4`).
- **Explicit limitation:** `conversion_provenance_manifest.json` did not record conversion-time `source_sha256` fields for `broad_lightgbm`, `recent_lightgbm`, or `method_c_uncertainty` (`conversion_time_source_sha_present = false` for those 3), so their source-to-derived link relies on supplementary verification rather than original conversion-time digests.

## 8. Tests & Stage Runtimes

| Check | Outcome | Timing |
|---|---|---|
| `new_export_eval --mode check` | `READY_AWAITING_NEW_OBSERVATIONS` (`0` candidate origins) | `0.878s` |
| `treatment_input_compatibility.py` | `32` origins, `800` cells, `all_frozen_bound_sources_ok = true` | `< 1s` |
| `.venv/bin/ruff check` (Phase 1.55 files) | `All checks passed!` | — |
| Targeted `pytest` (`7` files, incl. Phase 1.55) | `33` passed, `0` failed, `1` LightGBM deprecation warning | `3.50s` |

## 9. Concrete Next Research Milestone

Await accumulation of genuinely independent prospective observations (`>= 14` days / `20` nonoverlapping 6h blocks for retrospective eligibility, `>= 28` days / `50` blocks for prospective Gate 1C) with originally recorded Trio predictions before executing `new_export_eval`.

```text
Portfolio: RETAINED
Candidates: FROZEN
Training: NONE
Recalibration: NONE
Model promotion: NONE
Production modifications: NONE
Personalized mobile deployment: NONE
Gate 1C: PROSPECTIVE_VALIDATION_PENDING
Live observation: NOT_AUTHORIZED
Treatment: PROHIBITED
```
