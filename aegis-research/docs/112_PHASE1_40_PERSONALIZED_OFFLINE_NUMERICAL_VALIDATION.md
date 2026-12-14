# Phase 1.40 — Personalized Offline Numerical Validation & Independent Reference Readiness

**Branch:** `aegis` (baseline `7af7a40e149817678944fa3cd3837c118092cd40`)  
**Environment:** Apple M5 Pro (24 GB unified memory), Xcode 27.2, Swift 6.4.2, Python 3.12.12

---

## 1. Stage A — Preserved Private Artifact Verification

- **Location:** `aegis-research/models_local/` and `aegis-research/data_local/` (excluded by `.gitignore`, `git status -s` clean).
- **Trusted Freeze Receipt (`verify_research_freeze`):**
  - `verified`: `True`
  - `epoch_tree_verified`: `True`
  - `freeze_receipt_sha256`: `94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4`
  - `n_verified_files`: `41` (`302`-file sealed epoch, `phase120a_research_freeze_v2`, `phase120a_eval_protocol_v1`)
- No manifests were regenerated, no weights modified, and no evaluation registry overwritten.

---

## 2. Stage B — Bounded Phase 1.39 Corrections

1. **B1 — Regression reporting accuracy:** Distinguish core research regression (`470` collected across `81` files) from optional historical Chronos/HPO tests (`4` tests in `test_phase16_wave2_training.py` and `2` uncollected modules: `test_phase17_chronos_personalization.py`, `test_phase18_cache_contract.py`).
2. **B2 — Archive publication reporting (`PhysicalHardwareProfile.swift`, `ComputeUnitComparisonTests.swift`):**
   - `CycleReport.sealingFailureGenerations` changed from hardcoded `0` to `Int?`, paired with `sealingFailureCountStatus` (`UNKNOWN_FROM_ARCHIVE_SCAN` vs `OBSERVED_EXPLICIT_COUNT`) and `classifyCyclePublication(...)`.
   - Normal unsealed records, explicit sealing failures, and unknown sealing-failure counts are now cleanly distinguished and unit-tested (`testCyclePublicationClassificationAndUnknownSealingFailures`).
3. **B3 — Privacy protection adoption (`privacy.py`, `test_privacy.py`):**
   - Verified callers in `ml_research/` assign and write to the resolved `Path` returned by `assert_private_output_path`.
   - Hardened `safe_open_private_output` mode contract: accepts only `{"w", "wb", "a", "ab", "x", "xb"}`, using `O_TRUNC` only on `"w"`/`"wb"`, `O_APPEND` on `"a"`/`"ab"` (no truncation), `O_EXCL` on `"x"`/`"xb"`, and `O_NOFOLLOW` to reject symlink destination replacement at open time (without claiming user-space immunity to concurrent host-OS directory replacement races).
   - Omitted device UUIDs, personal home-directory paths, and exact private evaluation timestamps from this public report.
4. **B4 — Simulator FP16 comparison semantics (`ComputeUnitComparisonTests.swift`):**
   - Mandatory FP32 acceptance (`NUMERICAL_PARITY_PASS`, `<= 0.001`) is kept strictly separate from optional FP16 comparison (`0.05` comparison tolerance).
   - Simulator GPU FP16 divergence (`~0.979 mg/dL`) is explicitly preserved as `NUMERICAL_PARITY_FAIL` (`OPTIONAL_FP16_SIMULATOR_COMPARISON_STATUS=NUMERICAL_PARITY_FAIL`), never relaxed or promoted.

---

## 3. Stage C — Independent Numerical Reference Inventory

| Component | Current Evidence | Reference Provenance |
|---|---|---|
| Broad LightGBM | `PASS` (`32` origins, `1,536` cells, `max_abs_diff = 9e-6`) | Original historical saved reference arrays (Phase 1.33 / 1.39) |
| Recent LightGBM | `PASS` (`32` origins, `1,536` cells, `max_abs_diff = 8e-6`) | Original historical saved reference arrays (Phase 1.33 / 1.39) |
| Parent LightGBM | `PASS` (`32` origins, `1,536` cells, `max_abs_diff = 9e-6`) | Original historical saved reference arrays (Phase 1.33 / 1.39) |
| Contextual LSTM | `PASS` (`32` origins, `1,536` cells, `max_abs_diff = 4.4e-5`) | Original historical saved reference arrays (Phase 1.33 / 1.39) |
| Raw extended ensemble | `PASS` (`32` origins, `1,536` cells, `max_abs_diff = 2.5e-5`) | Original historical saved reference arrays (Phase 1.33 / 1.39) |
| Calibrated point/low/high | `PASS` (`32` origins, `1,536` cells, `max_abs_diff <= 3.3e-5`) | Original historical saved reference arrays (Phase 1.33 / 1.39) |
| Dedicated short-horizon (`30m`/`60m`) | `ORDERED_QUANTILES_OK` (`0` mask mismatches) | **Gap:** no historical independent per-origin reference arrays |
| Method C uncertainty | `ORDERED_BOUNDS` (`1,536` valid cells, `frozen_floor_positive = true`) | **Gap:** `NO_HISTORICAL_REFERENCE_ARRAY_AVAILABLE` |

---

## 4. Stages D & E — Personalized Native Verification Review Gate

**Disposition:** `PERSONALIZED_NATIVE_VERIFICATION_AWAITING_REVIEW`

Reviewed [107_PHASE1_35_INDEPENDENT_SAFETY_AND_HARDWARE_REQUIREMENTS.md](file:///Users/ryan/Documents/GitHub/Trio/aegis-research/docs/107_PHASE1_35_INDEPENDENT_SAFETY_AND_HARDWARE_REQUIREMENTS.md), [104_PHASE1_33_OFFLINE_NUMERICAL_PARITY_AND_IDENTITY_AUDIT.md](file:///Users/ryan/Documents/GitHub/Trio/aegis-research/docs/104_PHASE1_33_OFFLINE_NUMERICAL_PARITY_AND_IDENTITY_AUDIT.md), and [111_PHASE1_39_PRIVATE_MODEL_VERIFICATION_READINESS.md](file:///Users/ryan/Documents/GitHub/Trio/aegis-research/docs/111_PHASE1_39_PRIVATE_MODEL_VERIFICATION_READINESS.md).

- **Review Package Scope:** Offline desktop-only numerical parity of the frozen portfolio (`206` boosters + `lstm_typed_step_v1` `[1, 288, 38] -> [1, 48, 3]`, `31,177` parameters) under `cpuOnly` FP32 against independently verified Python references (`<= 0.001 mg/dL`).
- **Isolation & Provenance:** Synthetic-only loaders (`SyntheticIntegratedResearch`, `NativeExtendedResearchGraph`) retain `evidence_classification == "synthetic_fixture"` / `engineering_synthetic_only` guards; no personalized mobile deployment package or Trio integration exists.
- **Unresolved Gate:** No separately reviewed and authorized offline personalized native verification workflow exists yet; personalized native inference was **not** executed in Phase 1.40.

---

## 5. Stage F — Evaluation Independence (`phase120a_eval_protocol_v1`)

- `new_export_readiness`: `READY_AWAITING_NEW_OBSERVATIONS` (`n_origins = 0`, `span_days = 0.0`, `meets_retro_14d_20blocks = false`, `meets_prospective_28d_50blocks = false`).
- Minimum maturity preserved: `14` days / `20` nonoverlapping 6h blocks (retrospective) and `28` days / `50` nonoverlapping 6h blocks (prospective). Existing inspected-data boundary and 4h purge interval preserved untouched.

---

## 6. Stage G & Final Regressions

- **macOS `AegisObservationalTests`:** `172` executed, `5` skipped (`AEGIS_INTEGRATED_FIXTURES` not staged in default run), `0` failed.
- **macOS `AegisTelemetryTests`:** `3` executed, `0` skipped, `0` failed (`0.004s`).
- **`iPhone 17` Simulator (iOS 27.2):** `172` executed, `5` skipped (fixture-env-gated), `0` failed (`3.816s`, `** TEST SUCCEEDED **`).
- **Official `iPhone Duo` Simulator (`iOS-27-2-iPhone19-4`):** `172` executed, `5` skipped (fixture-env-gated), `0` failed (`3.721s`, `** TEST SUCCEEDED **`).
- **Privacy Containment (`test_privacy.py` + `test_phase16_privacy.py`):** `11` passed, `0` failed; `ruff check` clean.
- **Mac Python Regression (`pytest`):**
  - Collected: `470` tests across `81` files (`0` deselected).
  - Excluded: `4` tests in `test_phase16_wave2_training.py` (`chronos-forecasting`), `2` uncollected modules (`test_phase17_chronos_personalization.py` for `transformers`, `test_phase18_cache_contract.py` for `optuna`).
  - Failed (`2`, both historical-cache-gated): `test_phase15_inventory_does_not_claim_unhashed_lightgbm_forecasts` (20 GB historical Chronos cache intentionally omitted) and `test_actual_restoration_when_the_baseline_epoch_is_published` (missing pre-freeze `phase19_wave3` intermediate `model.sidecar.json`).
  - Remaining `468` collected tests passed or skipped cleanly.

---

## 7. Dispositions & Retained Invariants

```text
Private artifact integrity: VERIFIED (94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4; 41 bound files, 302-file sealed epoch)
Frozen Python restoration: VERIFIED (32 origins, 8 extended components, max_abs_diff <= 4.4e-5 mg/dL, 0 mask mismatches)
Independent short-horizon references: REFERENCE_GAP (ordered quantiles verified; no independent per-origin reference arrays)
Independent Method C references: REFERENCE_GAP (bounds verified; NO_HISTORICAL_REFERENCE_ARRAY_AVAILABLE)
Personalized native review gate: PERSONALIZED_NATIVE_VERIFICATION_AWAITING_REVIEW
Personalized native numerical parity: NOT_EXECUTED_AWAITING_REVIEW
Mandatory FP32 acceptance: VERIFIED (cpuOnly FP32 retained; all Swift FP32 suites passing)
Optional FP16 comparison: COMPARISON_ONLY_SIMULATOR_GPU_FAIL (0.979 mg/dL > 0.05 on simulator GPU; tolerance not relaxed)
Duo simulator regression: VERIFIED (172 executed, 5 fixture-env skipped, 0 failed)
Duo display compatibility: VERIFIED_HARNESS_UNIT_TESTS (no standalone Trio UI changes)
Physical iPhone validation: PENDING_PHYSICAL_DEVICE_AND_AUTHORIZATION
Independent safety review: PENDING_OWNER_AND_CLINICAL_REVIEW
Prospective evaluation: READY_AWAITING_NEW_OBSERVATIONS (0 eligible new origins)

Portfolio: RETAINED
Candidates: FROZEN
Training: NONE
Recalibration: NONE
Model promotion: NONE
Production modifications: NONE
Gate 1C: PROSPECTIVE_VALIDATION_PENDING
Live observation: NOT_AUTHORIZED
Treatment: PROHIBITED
```
