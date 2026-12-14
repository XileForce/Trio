# Phase 1.49 — End-to-End Native Input Verification

## 1. Scope & Baseline

- **Repository:** `XileForce/Trio`
- **Branch:** `aegis`
- **Starting Baseline:** `5aec28509d400ae5c0666b371b19260616f032bc`
- **Environment:** Apple M5 Pro, 24GB unified memory, Xcode 27.2, Swift 6.4.2, Python 3.12.12
- **Primary Objective:** Establish genuine cross-language preprocessing differential verification between Python and Swift (`NativeContextualLSTMPreprocessor`, `[288, 19] -> [288, 38]`), connect native preprocessing into the isolated desktop verification runner (`run_owner_authorized_parity.py` + `AegisOfflineParityCLI`), audit existing native feature preparation contracts under `aegis-observational/Sources/AegisObservationalCore/`, and close provenance & reproducibility metadata.

## 2. Executive Summary

- **Genuine Cross-Language Preprocessing Differential Verification (P0):** Created `aegis-research/tests/test_phase149_native_preprocessing_differential.py` using the real 19-channel `"contextual"` schema (`channel_names_for("contextual")`, `roles_for(names)`), testing normal observations, observed zeros, `NaN`s, missing observation partners (`hr_observed=0`, `sleep_observed=0`), indicator channels, deterministic repeatability, and negative incomplete (`100` steps) / wrong-width (`18` channels) rejections. Across all `3 * 288 * 38 = 32,832` cells, Swift `NativeContextualLSTMPreprocessor` matched Python with `maxAbs <= 1e-6` and `0` mask mismatches.
- **Native Preprocessing Connected to Personalized Runner (P1):** Extended `AuthenticatedLSTMSidecarArtifact` in `aegis-offline-parity/Sources/DesktopExecutionCandidate/NativeExecutionEngines.swift` with `channelRoles` and `channelStats`, added `--preprocess-lstm` and `lstmRawWindows` support in `--execute-bundle` (`aegis-offline-parity/Sources/AegisOfflineParityCLI/main.swift`), and connected `aegis-research/ml_research/phase147/run_owner_authorized_parity.py` to execute native Swift contextual LSTM preprocessing + Core ML FP32 `cpuOnly` inference end-to-end.
- **Bounded Personalized Verification Result:** `OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS` (`parity_status: NUMERICAL_PARITY_PASS`, `lstm_preprocessing_mode: NATIVE_SWIFT_CONTEXTUAL_PREPROCESSING`), with `preprocessing_max_abs_error: 0.0`, `preprocessing_mask_mismatches: 0`, and full 11-component (`20,352` cells) parity preserved (`max_abs_error: 4.658330408346956e-05 mg/dL`, `mean_abs_error: 2.6356486946116082e-06 mg/dL`, `rmse: 4.691933931653446e-06 mg/dL`, `elapsed_sec: 5.988`).

## 3. Acceptance Levels Distinction

| Level | Description | Phase 1.49 Status | Notes |
|---:|---|---|---|
| **Level 1** | Python-prepared input + native model inference | **VERIFIED** | 11/11 components, 20,352 cells, `cpuOnly_fp32`, tabular inputs (`44`/`72`/`73`/`46`) prepared in Python |
| **Level 2** | Native tensor normalization and packing agreement | **VERIFIED** | Swift `NativeContextualLSTMPreprocessor` `[288, 19] -> [288, 38]` connected to `run_owner_authorized_parity.py`; `preprocessing_max_abs_error = 0.0`, `0` mask mismatches |
| **Level 3** | Native raw-event feature preparation agreement | **PARTIAL / SEPARATE PACKAGE** | `NativeCausalResearchFeatures` (`NativeResearchContracts.swift:55`) and `OfflineResearchPreparation.swift` reside in `aegis-observational/Sources/AegisObservationalCore/`, outside `aegis-offline-parity/` |
| **Level 4** | Complete end-to-end offline numerical agreement | **NOT CLAIMED** | Tabular raw-event feature extraction (`44`/`72`/`73`/`46`) is not yet wired into `aegis-offline-parity/` |

## 4. Native Feature Preparation Contract Inventory (P2)

Audit of `aegis-observational/Sources/AegisObservationalCore/` (`NativeResearchContracts.swift`, `OfflineResearchPreparation.swift`) and `aegis-offline-parity/`:

| Contract | Dimensions | Current Implementation & Verification Status |
|---|---:|---|
| Dedicated short-horizon features | 44 | Defined in `aegis-observational/Sources/AegisObservationalCore/`; prepared in Python for `aegis-offline-parity` desktop runner |
| Extended features | 72 | Defined in `aegis-observational/Sources/AegisObservationalCore/`; prepared in Python for `aegis-offline-parity` desktop runner |
| Conditioned features | 73 | Defined in `aegis-observational/Sources/AegisObservationalCore/`; prepared in Python for `aegis-offline-parity` desktop runner |
| Residual projection | 46 | Defined in `aegis-observational/Sources/AegisObservationalCore/`; prepared in Python for `aegis-offline-parity` desktop runner |
| Contextual raw channels | 19 | `channel_names_for("contextual")` (`hr_observed`, `sleep_observed`, `workout_observed`, `steps_observed`, `active_energy_observed`, `glucose_observed`, etc.) verified in Python & Swift |
| Contextual packed channels | 38 | `NativeContextualLSTMPreprocessor` in `aegis-offline-parity/` verified against Python (`0.0` max abs error, `0` mask mismatches) |
| Context length | 288 | Enforced in `NativeContextualLSTMPreprocessor`; incomplete (`100` steps) and wrong-width (`18` ch) inputs rejected |

## 5. Personalized Offline Verification Results (P5)

Executed `run_owner_authorized_verification` over `models_local/phase147_desktop_research/` against `data_local/phase146_references/` (32 origins, 11/11 components, `cpuOnly_fp32`):

| Metric | Result |
|---|---:|
| Disposition | `OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS` |
| Parity status | `NUMERICAL_PARITY_PASS` |
| LSTM preprocessing mode | `NATIVE_SWIFT_CONTEXTUAL_PREPROCESSING` |
| Preprocessing max abs error | `0.0` |
| Preprocessing mask mismatches | `0` |
| Components verified | `11` |
| Total comparison cells | `20,352` |
| Maximum absolute difference | `4.658330408346956e-05` mg/dL |
| Mean absolute difference | `2.6356486946116082e-06` mg/dL |
| RMSE | `4.691933931653446e-06` mg/dL |
| Elapsed runtime | `5.988` s |

## 6. Provenance & Reproducibility Closure (P3 & P4)

- `run_owner_authorized_parity.py` now stages `channelRoles` and `channelStats` into `contextual_lstm.sidecar.json` verified by SHA-256 before Swift execution.
- Verification reports record `git_head_sha`, `git_dirty`, and `executable_sha256`.
- Shareable documentation and reports exclude private filesystem paths, private origin IDs, and private model weights; `models_local/` and `data_local/` remain untracked/gitignored.

## 7. Verification & Test Counts

| Suite / Check | Outcome | Timing |
|---|---|---|
| `swift test --package-path /Users/ryan/Documents/GitHub/Trio/aegis-offline-parity` | `13` executed, `13` passed, `0` failed, `0` skipped | `0.015s` |
| `.venv/bin/ruff check ml_research/phase147/run_owner_authorized_parity.py tests/test_phase149_native_preprocessing_differential.py` | `All checks passed!` | — |
| `.venv/bin/pytest -v tests/test_phase149_native_preprocessing_differential.py` | `1` passed | `2.80s` |
| Targeted Python regression suite (`9` test files) | `35` passed, `0` failed, `1` LightGBM deprecation warning | `5.59s` |
| `run_owner_authorized_verification` (`cpuOnly_fp32`) | `OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS` (`11` components, `20,352` cells) | `5.988s` |

## 8. Standing Dispositions & Evaluation Protocol

- Portfolio: RETAINED
- Candidates: FROZEN
- Training: NONE
- Recalibration: NONE
- Model promotion: NONE
- Production modifications: NONE
- Mobile deployment: NONE
- Gate 1C: PROSPECTIVE_VALIDATION_PENDING
- Live observation: NOT_AUTHORIZED
- Treatment: PROHIBITED
- Evaluation protocol `phase120a_eval_protocol_v1`: `READY_AWAITING_NEW_OBSERVATIONS` (`0` eligible new origins; no new outcomes inspected).

## 9. Next Step

- Wire native causal feature extraction (`44`/`72`/`73`/`46`) from raw historical event tables into the desktop verification workflow when progressing from Level 2 to Level 3/4 end-to-end verification, while preserving all standing safety and isolation boundaries.
