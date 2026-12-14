# Aegis Phase 1.48 — Native Preprocessing & Research Acceptance

Date: 2026-12-14
Branch: `aegis` (baseline `016dda09b29a9397708f74d219c030406659c8f0`)
Hardware / Env: Apple M5 Pro (24GB), Xcode 27.2, Swift 6.4.2, Python 3.12.12

## 1. Executive Summary

Phase 1.48 closes artifact provenance and verification-runner reliability gaps in `convert_frozen_portfolio.py` and `run_owner_authorized_parity.py`, audits and verifies native contextual LSTM preprocessing (`NativeContextualLSTMPreprocessor`), re-runs causality/leakage/freeze/eval-readiness/privacy regressions (`34 passed`), and re-verifies the accepted 11-component (`20,352`-cell) personalized native numerical parity baseline under `cpuOnly_fp32` (`maxAbsError = 4.658330e-05 mg/dL`).

## 2. Frozen & Derived Artifact Provenance Verification

- Added `EXPECTED_CONVERTED_COMPONENTS` and `verify_conversion_provenance(conv_dir, expected_freeze_receipt=94afb3a3...)` in `aegis-research/ml_research/phase147/convert_frozen_portfolio.py`.
- `run_owner_authorized_parity.py` now calls `verify_conversion_provenance(conv_dir)` before staging, sources expected SHA-256 digests exclusively from `conversion_provenance_manifest.json` (never freshly self-hashing unverified files), verifies `data_local/phase146_references/reference_manifest.json` (`aegis.phase143_reference_bundle.v1`, `reference_archive_sha256`, `94afb3a3...`, 11 components), always runs `swift build` before locating `aegis-offline-parity`, records `git_head_sha` and `executable_sha256`, sets `0o700` on temporary staging directories, and strips `authenticatedArtifactPath` from returned summaries (`has_private_paths: False`).

## 3. Native Preprocessing Compatibility Matrix

| Input contract | Dimensions | Existing Native Impl | Synthetic Numerical Evidence | Missing / Gap Status |
|---|---:|---|---|---|
| Dedicated short-horizon features | 44 | Feature schema & `AbstentionGate` (`ShortHorizonAbstentionContract`) | Differential gate parity passed | Raw HealthKit/Trio feature extraction outside offline parity scope |
| Extended features | 72 | `OfflineResearchPreparation.swift` + `NativeCausalResearchFeatures.swift` | Existing observational tests pass | Offline parity runner prepares 72-col matrix via Python |
| Horizon-conditioned features | 73 | `NativeExtendedResearchGraph.swift` + `NativeExtendedGraphExecutor` | `72 + horizon_minutes` verified | Same as above |
| Residual projection | 46 | `NativeExtendedResearchGraph.Residual` + `NativeExtendedGraphExecutor` | Standardized `nil`/`NaN`/`Inf` parity | Same as above |
| Contextual raw channels | 19 | `OfflineResearchPreparation.swift` + `NativeContextualLSTMPreprocessor` | Role/mask/z-score parity (`1e-6`) | Full raw multi-table ingestion stays offline |
| Contextual packed channels | 38 | `NativeContextualLSTMPreprocessor.preprocess` | Exact `[288, 38]` packing parity | Supported natively in `DesktopExecutionCandidate` |
| Contextual history length | 288 | `NativeContextualLSTMPreprocessor` (`expectedContextLength = 288`) | Incomplete window (`100`) rejected | Supported natively |

## 4. Causality & Leakage Regression

- `tests/test_causal_leakage.py` (`7 passed`) and `tests/test_phase118_causal_bolus.py` (`4 passed`) verified causal `event_utc <= origin_utc` and `available_utc <= origin_utc` boundaries against future observations, delayed availability, late revisions, duplicates, out-of-order records, and missing intervals.

## 5. Bounded Personalized Numerical Regression (Phase 1.47A Baseline Preserved)

Re-ran `run_owner_authorized_verification` over the same 32-origin sample (`models_local/phase147_desktop_research/` vs `data_local/phase146_references/`, `5.754s`):
- **Disposition:** `OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS` (`cpuOnly_fp32`)
- **Parity Status:** `NUMERICAL_PARITY_PASS` (`11/11` components, `20,352/20,352` cells, `0` mask discrepancies)
- **Max Abs Error:** `4.658330408346956e-05 mg/dL` (unchanged from Phase 1.47A; ceiling `0.001 mg/dL`)
- **Mean Abs Error:** `2.6356486946116082e-06 mg/dL`
- **RMSE:** `4.691933931653446e-06 mg/dL`
- **Private paths in shareable output:** `False` (`git_head_sha = 016dda09b29a9397708f74d219c030406659c8f0`)

## 6. Independent Forecasting Evaluation Readiness (`phase120a_eval_protocol_v1`)

- **Protocol:** `phase120a_eval_protocol_v1` (Retrospective: `>= 14` days / `20` blocks; Prospective: `>= 28` days / `50` blocks).
- **Status:** `READY_AWAITING_NEW_OBSERVATIONS` (`Eligible new origins: 0`). No new evaluation observations were inspected and the inspection boundary remains unchanged.

## 7. Test & Lint Counts (Post-Final-Edit)

| Suite / Check | Executed | Passed | Failed | Skipped | Runtime |
|---|---:|---:|---:|---:|---:|
| `swift test --package-path aegis-offline-parity` (`DesktopExecutionTests` + `OfflineParityTests`) | 13 | 13 | 0 | 0 | 0.016s |
| `.venv/bin/pytest -v tests/test_phase148_preprocessing_and_provenance.py tests/test_causal_leakage.py tests/test_phase118_causal_bolus.py tests/test_phase120_freeze_and_integrity.py tests/test_phase120a_eval_completion.py tests/test_phase147_conversion_and_gate.py tests/test_privacy.py tests/test_phase16_privacy.py` | 34 | 34 | 0 | 0 | 3.86s |
| `.venv/bin/ruff check` (`convert_frozen_portfolio.py`, `run_owner_authorized_parity.py`, `test_phase148_preprocessing_and_provenance.py`) | — | pass | 0 | — | <1s |

## 8. Required Dispositions

```text
Frozen source integrity: VERIFIED (94afb3a3...)
Derived artifact provenance: VERIFIED (verify_conversion_provenance)
Native preprocessing coverage: VERIFIED (NativeContextualLSTMPreprocessor [288,19]->[288,38] + 72/73/46/44 matrix)
Preprocessing numerical equivalence: VERIFIED (1e-6 Float32 parity + missingness masks)
Causal input preparation: VERIFIED (11/11 causality/leakage tests passed)
Personalized native model-inference parity: OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS (11/11, 20,352 cells, maxAbs=4.658e-05 mg/dL)
Independent forecasting evaluation readiness: READY_AWAITING_NEW_OBSERVATIONS (0 eligible new origins)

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
