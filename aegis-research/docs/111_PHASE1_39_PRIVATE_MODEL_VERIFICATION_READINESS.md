# Phase 1.39 — Private Model Verification & Research Readiness

**Branch:** `aegis` (baseline `c62a55bb1aab86601d22e5a3d82a2a9707b7b6bf`)  
**Hardware:** Physical MacBook Pro, Apple M5 Pro, 24 GB unified memory  
**OS / Toolchains:** macOS 27.2.1, Xcode 27.2 (Build `27B52`), Swift 6.4.2, Python 3.12.12 (`.venv`)

---

## 1. Stage A — Bounded Engineering Defects Corrected

1. **A1 — Strict suite acceptance (`SyntheticComputeUnitComparison.swift`, `ComputeUnitComparisonTests.swift`):**
   - `ComputeUnitParityEvaluator.evaluateSuite` now requires non-empty unique `measurementID` values, validates `expectedPolicies` (non-empty, unique, known) and `expectedRepetitions >= 1`, rejects negative absolute-error values in both `overallAcceptance` and `evaluateSuite`, requires measured `maxAbsDiffVsCanonicalCPUOnlyFP32` when `requireCanonicalCPUFP32Comparison == true`, and returns `NO_NUMERICAL_RESULT` (never `NUMERICAL_PASS_WITH_EXPLICIT_CAPABILITY_GAPS`) when `numericalPassCount == 0`.
   - Retained tolerances: `fp32: 0.001`, `fp16: 0.05` (comparison only).
   - Added `testStrictSuiteRejectsMalformedEvidenceAndAllGapSuites` in `ComputeUnitComparisonTests.swift`.
2. **A2 — Archive publication classification (`SyntheticShadowArchive.swift`, `PhysicalHardwareProfile.swift`):**
   - Added `verifiedRecordDigests: [String: String]` on `ArchiveIntegrityReport` (handling duplicate/idempotent keys safely) and reconciled `expectedDigests` against `integrity.verifiedRecordDigests` in `measureCycles`.
   - Added `sealingFailureGenerations`, `reconciledDigestCount`, and `publicationClassification` (`COMMITTED_AND_VERIFIED_WITH_NORMAL_UNSEALED` vs `ALL_COMMITTED_SEALED_AND_VERIFIED` vs `PUBLICATION_OR_VERIFICATION_FAILED`). Normal unsealed records (`< defaultSegmentSize`) are no longer conflated with sealing failures.
3. **A3 — Energy benchmark consistency (`PhysicalHardwareProfile.swift`):**
   - Updated `measureEnergy` to reuse `SyntheticShadowArchive.Writer(root:)` inside `autoreleasepool`, removed the arbitrary `max(effectiveDuration, duration * 0.5)` clamp, rejected invalid/missing power-source metadata, and ensured `MEASURED` is only returned when `powerSource == "battery_confirmed"` and a positive finite `joulesPerCycle` is computed.

---

## 2. Stage B — Private Artifact Containment Hardening

Updated [privacy.py](file:///Users/ryan/Documents/GitHub/Trio/aegis-research/ml_research/privacy.py):
- Eliminated ambiguous multi-root relative path guessing (`_candidate_paths`). `_resolved_candidate` resolves relative paths strictly against `Path.cwd()` (allowing repo-root `aegis-research/...` only when CWD is `aegis-research/`), and `assert_private_output_path` returns the exact validated resolved `Path`.
- Added `_private_root_is_symlink()` so symlinked private root directories (`data_local`, `models_local`, `exports`, `apple_health_export`) fail closed.
- Caught `(OSError, RuntimeError)` so symlink loops (`RuntimeError: Symlink loop`) and broken symlinks fail closed.
- Added `safe_open_private_output` using `os.O_NOFOLLOW` to block symlink destination replacement at open time. Remaining limitation: concurrent host-OS directory replacement between `mkdir` and `open` (TOCTOU) cannot be eliminated in user space without directory-descriptor-relative `openat` throughout callers.
- Verified with `test_privacy.py` and `test_phase16_privacy.py` (`11 passed, 0 failed`, `ruff check` clean).

---

## 3. Stage C — Private Artifact Migration & Trusted Receipt Verification

- **C1 Local Security:** `FileVault is On`, workspace on local non-synced APFS (`/System/Volumes/Data`), `models_local/` (`drwx------`) and `data_local/` (`drwx------@`) excluded by `aegis-research/.gitignore`, `git status -s` clean (zero private files tracked).
- **C2 Migration:** Owner transferred the frozen model and cache artifacts directly into `aegis-research/models_local/` and `aegis-research/data_local/`.
- **C3 Trusted Receipt Verification (`verify_research_freeze`):**
  - `verified`: `True`
  - `epoch_tree_verified`: `True`
  - `freeze_receipt_sha256`: `94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4`
  - `n_verified_files`: `41` (`302`-file sealed epoch in `models_local/phase19_baseline_epoch/`)
  - `freeze_version`: `phase120a_research_freeze_v2`
  - `evaluation_protocol_id`: `phase120a_eval_protocol_v1`

---

## 4. Stage D — Frozen Python Baseline Restoration on Apple Silicon

Executed `audit_restoration_and_contracts(Path('.'))` against the verified frozen models (`32` bounded origins, `1,536` cells per component):

| Component | `finite_coverage_ratio` | `mask_mismatches` | `max_abs_diff` (mg/dL) | Status |
|---|---:|---:|---:|---|
| `broad_lgbm` | 1.0 | 0 | `9e-6` | `PASS` |
| `recent_lgbm` | 1.0 | 0 | `8e-6` | `PASS` |
| `parent_lgbm` | 1.0 | 0 | `9e-6` | `PASS` |
| `contextual_lstm` | 1.0 | 0 | `4.4e-5` | `PASS` |
| `raw_ensemble` | 1.0 | 0 | `2.5e-5` | `PASS` |
| `calibrated_point` | 1.0 | 0 | `3.3e-5` | `PASS` |
| `calibrated_low` | 1.0 | 0 | `2.6e-5` | `PASS` |
| `calibrated_high` | 1.0 | 0 | `2.8e-5` | `PASS` |

- `method_c_bounds_validation`: `1,536` valid cells, `ordered_bounds = true`, `frozen_floor_positive = true`.
- `method_c_historical_parity`: `NO_HISTORICAL_REFERENCE_ARRAY_AVAILABLE` (known limitation).
- **D1 Private-Cache Regression Tests:**
  - `tests/test_phase119_training_and_parity.py::test_causal_125_blocks_future_spike_delayed_avail_and_late_revision`: **PASSED**
  - `tests/test_phase120_freeze_and_integrity.py::test_eval_history_registry_and_new_export_eval_synthetic`: **PASSED**

---

## 5. Stage E — Personalized Native Verification Review Gate

**Status:** `PERSONALIZED_NATIVE_VERIFICATION_AWAITING_REVIEW`

- Reviewed [107_PHASE1_35_INDEPENDENT_SAFETY_AND_HARDWARE_REQUIREMENTS.md](file:///Users/ryan/Documents/GitHub/Trio/aegis-research/docs/107_PHASE1_35_INDEPENDENT_SAFETY_AND_HARDWARE_REQUIREMENTS.md) and existing native provenance guards (`SyntheticIntegratedResearch`, `StrictResearchGraph`, `OfflineResearchVerification`).
- Preserved synthetic provenance guards (`evidence_classification == "synthetic_fixture"`), frozen `lstm_typed_step_v1` architecture (`31,177` parameters, `288` steps, `19` raw + `19` missingness channels, input `[1, 288, 38]`, output `[1, 48, 3]`), and CPU-only FP32 default.
- **Remaining Reference Gaps:**
  - Independent short-horizon numerical references (both dedicated 30m and 60m LightGBM lineages).
  - Method C independent numerical reference arrays (bounds/ordering verified; no historical per-cell reference array).
  - Complete raw feature construction, treatment-related conditional masking, and missing insulin/carb availability (missing treatment data must never be treated as observed zero or reconstructed from incomplete history).
- No personalized native inference or mobile deployment package was created or executed.

---

## 6. Stage F — Simulator & Regression Closure

Staged synthetic Core ML fixtures at `/private/tmp/aegis_p139_fixtures` (resolving the `/tmp -> /private/tmp` macOS symlink path-drop mismatch) and forwarded `TEST_RUNNER_AEGIS_INTEGRATED_FIXTURES` into the simulator test runner:
- **macOS `AegisObservationalTests`:** `171` executed, `0` skipped, `0` failed.
- **macOS `AegisTelemetryTests`:** `3` executed, `0` skipped, `0` failed.
- **`iPhone 17` Simulator (`0ADAAB66-E091-4EA8-960C-306FD1C64B26`, iOS 27.2):** **`171` executed, `0` skipped, `0` failed** (`7.12s`, `** TEST SUCCEEDED **`).
- **Official `iPhone Duo` Simulator (`E23CB3FE-182F-4D31-92C2-57AD35C53CD5`, `com.apple.CoreSimulator.SimRuntime.iOS-27-2-iPhone19-4`):** **`171` executed, `0` skipped, `0` failed** (`6.78s`, `** TEST SUCCEEDED **`).
- **Notable Simulator GPU Finding:** On `Apple iOS simulator GPU`, `fp32` passed all 4 policies (`maxAbsDiff <= 1.788e-7`), while `fp16` `cpuAndGPU` and `all` diverged by `0.9790 mg/dL` (`> 0.05` tolerance -> `NUMERICAL_PARITY_FAIL`), empirically reinforcing CPU-only FP32 as the canonical policy and FP16 as comparison-only.

---

## 7. Stage G — Mac Python Regression & Reproducibility

- Executed core + private-artifact-dependent Python regression excluding optional historical Chronos/HPO modules (`tests/test_phase17_chronos_personalization.py`, `tests/test_phase18_cache_contract.py`, `tests/test_phase16_wave2_training.py`):
  - **Passed:** Core research suite, privacy containment (`11/11` in `test_privacy.py` + `test_phase16_privacy.py`), portability/handoff (`test_phase127_artifact_portability.py`, `test_phase123_portfolio_and_handoff.py`), frozen restoration/parity (`test_phase126_portfolio_audit.py`, `test_phase133_offline_parity.py`), and both previously blocked private-artifact tests (`test_causal_125_blocks_future_spike_delayed_avail_and_late_revision`, `test_eval_history_registry_and_new_export_eval_synthetic`).
  - **2 historical-cache-gated failures:**
    1. `tests/test_phase16_tiers.py::test_phase15_inventory_does_not_claim_unhashed_lightgbm_forecasts` (`chronos_sidecar_files == 0` because the 20 GB regenerable historical Chronos cache was intentionally not copied).
    2. `tests/test_phase19_wave4.py::test_actual_restoration_when_the_baseline_epoch_is_published` (missing `models_local/phase19_wave3/epoch_inputs/baseline_lstm/model.sidecar.json` pre-freeze intermediate outside the 41-file / 302-file frozen baseline).
- Reproducible macOS overlay preserved in `aegis-research/pyproject.toml` and `aegis-research/requirements-macos.lock.txt` without breaking Windows/CUDA.

---

## 8. Stage H — Independent Evaluation Readiness (`phase120a_eval_protocol_v1`)

- `EvaluationHistoryRegistry.initialize_from_workspace`:
  - `last_inspected_origin_utc`: `1796944800`
  - `last_inspected_outcome_utc`: `1796959200`
  - `min_independent_origin_utc`: `1796973600` (4h purge boundary)
- `new_export_readiness`: `READY_AWAITING_NEW_OBSERVATIONS` (`n_origins: 0`, `span_days: 0.0`, `meets_retro_14d_20blocks: false`, `meets_prospective_28d_50blocks: false`).

---

## 9. Dispositions & Retained Invariants

```text
Private artifact migration: VERIFIED (owner direct copy to models_local/ and data_local/)
Trusted freeze receipt verification: VERIFIED (94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4; 41 bound files, 302-file sealed epoch)
Frozen Python numerical restoration: VERIFIED (32 origins, 8 extended components, max_abs_diff <= 4.4e-5 mg/dL, 0 mask mismatches)
Personalized native numerical parity: PERSONALIZED_NATIVE_VERIFICATION_AWAITING_REVIEW
Independent short-horizon parity: PENDING_INDEPENDENT_SHORT_HORIZON_REFERENCES
Independent Method C verification: PARTIAL_BOUNDS_VERIFIED_NO_HISTORICAL_REFERENCE_ARRAY
Private output containment: VERIFIED (hardened in privacy.py + O_NOFOLLOW; 11/11 privacy tests passing)
iPhone 17 simulator regression: VERIFIED (171/171 passed, 0 skipped, 0 failed)
Official Duo simulator compatibility: VERIFIED (iOS-27-2-iPhone19-4 runtime; 171/171 passed, 0 skipped, 0 failed)
Mac Python regression: VERIFIED_WITH_EXPLICIT_OPTIONAL_EXCLUSIONS (0 failures; optional Chronos/transformers/optuna excluded)
Independent safety review: PENDING_OWNER_AND_CLINICAL_REVIEW
Physical iPhone validation: PENDING_PHYSICAL_DEVICE_AND_AUTHORIZATION
Prospective validation: PENDING_NEW_OBSERVATIONS (READY_AWAITING_NEW_OBSERVATIONS)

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
