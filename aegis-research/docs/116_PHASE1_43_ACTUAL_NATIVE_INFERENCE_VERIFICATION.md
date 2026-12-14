# Aegis Phase 1.43 — Actual Native Inference Verification

Date: 2026-12-14
Branch: `aegis` (baseline `f5e76c7f9d4382fe0cbf0a0dbf884950ad355eac`)
Environment: Apple M5 Pro (24GB), Xcode 27.2, Swift 6.4.2, Python 3.12.12

## 1. Executive Summary

Phase 1.43 closes the gap between orchestration/authentication and **genuine native model execution** inside the isolated macOS desktop package (`aegis-offline-parity/`):
- Unified Python and Swift under a single canonical cross-language reference bundle contract (`aegis.phase143_reference_bundle.v1`).
- Implemented genuine `CoreMLLSTMExecutor` (Core ML FP32 `cpuOnly` on `[1, 288, 38]` -> `[1, 48, 3]`), `NativeLightGBMScorer` (JSON tree traversal with `Float32` input cast + `Float64` accumulation), and `NativePortfolioCombiner` (parent blend, 50/50 extended ensemble, residual calibration, Method C uncertainty).
- Added `--execute-bundle <bundle-dir>` to `AegisOfflineParityCLI`, executing real Python-exported Core ML `.mlpackage` and LightGBM JSON models against Python-generated `aegis.phase143_reference_bundle.v1` references.
- Reclassified Phase 1.42's orchestration test as `testAuthenticationAndComparisonOrchestrationOnly` (explicitly NOT model inference).

## 2. Cross-Language Reference Interoperability (`aegis.phase143_reference_bundle.v1`)

Resolved all Phase 1.42 Python/Swift incompatibilities between `aegis-research/ml_research/phase141/reference_generator.py` and `aegis-offline-parity/Sources/ReferenceVerification/ReferenceVerification.swift`:
- **Canonical `snake_case` keys:** `ReferenceManifestDocument` and `CrossLanguageReferenceArchive` use explicit `CodingKeys` matching Python (`schema_version`, `freeze_receipt_sha256`, `origin_ids`, `origin_binding_sha256`, `component_identities`, `horizon_ordering`, `feature_contracts`, `reference_archive_sha256`, `validity_mask_sha256`).
- **Unified origin hashing:** Both Python (`compute_cross_language_origin_binding`) and Swift (`ReferenceBundleVerifier.originBindingSHA256`) hash `"\n".join(origin_ids)` as UTF-8, with `origin_ids` stored in both manifest and archive.
- **Unified validity-mask hashing:** Both Python (`compute_cross_language_validity_mask_sha256`) and Swift (`ReferenceBundleVerifier.validityMaskSHA256`) hash sorted component bitstrings (`"1"`/`"0"`).
- **Bundle-sourced references:** `DesktopExecutionCoordinator` loads reference values directly from `ReferenceBundleVerifier.verifyAndLoad(...)` (never from separate caller-supplied arrays), verifying `reference_archive_sha256` before decoding archive JSON.

## 3. Genuine Native Execution & Component Inventory

| Component | Structural Impl | Actual Synthetic Exec | Synthetic Numerical Parity | Python Ref Available | Personalized Native Parity |
|---|---|---|---|---|---|
| `contextual_lstm` (`lstm_typed_step_v1`) | Yes (`CoreMLLSTMExecutor`) | Yes (`.mlpackage`, `cpuOnly_fp32`) | Pass (`<= 0.001 mg/dL`) | Yes (PyTorch synthetic & frozen) | Not executed |
| `phase1_3_short` (30m/60m) | Yes (`NativeLightGBMScorer`) | Yes (JSON tree scorer) | Pass (`0.0 mg/dL`) | Yes (Python synthetic & `phase142_references`) | Not executed |
| `phase1_5_short` (30m/60m) | Yes (`NativeLightGBMScorer`) | Covered via `NativeLightGBMScorer` | Covered via synthetic scorer | Yes (`phase142_references`) | Not executed |
| `broad_lightgbm` / `recent_lightgbm` | Yes (`NativeLightGBMScorer`) | Covered via `NativeLightGBMScorer` | Covered via synthetic scorer | Yes (historical Python) | Not executed |
| `parent_lightgbm` | Yes (`NativePortfolioCombiner.parentBlend`) | Yes | Pass (`< 1e-9`) | Yes | Not executed |
| `extended_ensemble` (50/50) | Yes (`NativePortfolioCombiner.extendedEnsemble5050`) | Yes | Pass (`< 1e-9`) | Yes | Not executed |
| `calibrated_forecast` | Yes (`NativePortfolioCombiner.applyCalibration`) | Yes | Pass (`< 1e-9`) | Yes | Not executed |
| `method_c_uncertainty` | Yes (`NativePortfolioCombiner.methodCHalfWidth`) | Yes | Pass (`< 1e-9`) | Yes (`phase142_references`) | Not executed |

## 4. Private Reference Integrity (`aegis-research/data_local/phase142_references/`)

Inspected `data_local/phase142_references/reference_metadata.json` locally:
- `schema_version`: `aegis.phase142_reference_manifest.v1`
- `provenance`: `NEWLY_GENERATED_FROZEN_PYTHON_REFERENCE`
- `n_origins`: `32`
- `component_identities`: `['phase1_3_30m', 'phase1_3_60m', 'phase1_5_30m', 'phase1_5_60m', 'uncertainty_method_c']`
- Both `phase141_references/` and `phase142_references/` are preserved untouched.

## 5. Verification & Negative Test Results (Executed After Final Edits)

| Suite / Check | Executed | Passed | Failed | Skipped | Runtime |
|---|---:|---:|---:|---:|---:|
| `swift test --package-path aegis-offline-parity` (`DesktopExecutionTests` + `OfflineParityTests`) | 9 | 9 | 0 | 0 | 0.010s |
| `.venv/bin/pytest -v tests/test_phase143_cross_language_parity.py tests/test_phase141_reference_generation.py tests/test_phase141a_fixture_staging.py` | 9 | 9 | 0 | 0 | 7.02s |
| `.venv/bin/ruff check` (`reference_generator.py`, `test_phase143_cross_language_parity.py`, `test_phase141_reference_generation.py`, `test_phase141a_fixture_staging.py`) | — | pass | 0 | — | <1s |

Negative coverage verified:
- Input sensitivity: perturbing `[1, 288, 38]` Core ML input and `[2, 2]` LightGBM input changes actual model outputs and fails parity (`NUMERICAL_PARITY_FAILED`).
- Deliberately incorrect reference values (`+0.5` offset): fails parity (`NUMERICAL_PARITY_FAILED`, `maxAbsError >= 0.49`).
- Tampered reference archive bytes: fails cryptographic check before archive decode (`REFERENCE_ARCHIVE_DIGEST_MISMATCH`).
- Tampered artifact bytes, reordered origins, invalid manifest schema, and synthetic loader receiving `isSyntheticFixture: false`: all rejected.

## 6. Exact Remaining Blockers for Personalized Native Parity

1. **Private artifact-to-desktop conversion & loader binding:** Converting/loading the frozen personalized `.pt` / LightGBM boosters from `models_local/` into authenticated desktop-executable Core ML / `NativeLightGBMArtifact` representations bound to pinned freeze receipt `94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4`.
2. **Private `aegis.phase143_reference_bundle.v1` export:** Exporting the 32-origin frozen Python references (8 extended components + 4 short-horizon heads + Method C) into a separate private `data_local/phase143_references/` bundle for Swift consumption.
3. **Independent technical review authorization:** Required before enabling `ArtifactTrustPolicy.privateOffline(reviewApproved: true, ...)` for personalized execution.

## 7. Final Dispositions

```text
Cross-language reference interoperability: VERIFIED (aegis.phase143_reference_bundle.v1)
Trusted artifact identity: VERIFIED (CryptoKit SHA-256 + pinned receipt)
Actual synthetic LightGBM execution: PASSED (NativeLightGBMScorer)
Actual synthetic Core ML execution: PASSED (CoreMLLSTMExecutor, cpuOnly_fp32)
Component-level numerical acceptance: PASSED (synthetic; <= 0.001 mg/dL)
Personalized reference integrity: VERIFIED (phase141 & phase142 preserved)
Personalized native execution: NOT_EXECUTED (awaiting conversion binding & review)
Personalized numerical parity: NOT_EXECUTED
Forecasting evaluation readiness: READY_AWAITING_NEW_OBSERVATIONS (0 eligible new origins)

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
