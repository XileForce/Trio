# Aegis Phase 1.47 — Actual Frozen Artifact Conversion

Date: 2026-12-14
Branch: `aegis` (baseline `eceae6e8d761ca17cbfd5850cd510c63bd260892`)
Hardware / Env: Apple M5 Pro (24GB), Xcode 27.2, Swift 6.4.2, Python 3.12.12

## 1. Executive Summary

Phase 1.47 completes the actual local desktop conversion of the frozen Phase 1.20A forecasting portfolio (`94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4`) into `aegis-research/models_local/phase147_desktop_research/` without modifying any frozen source artifact or creating any mobile deployment target.

Every frozen LightGBM booster (`206` boosters, `8,240` trees, `502,640` nodes) and the frozen contextual LSTM (`31,177` parameters -> Core ML FP32 `.mlpackage` + authenticated sidecar) converted cleanly in `1.944s`. Personalized native numerical parity remains `NOT_EXECUTED` pending independent technical review authorization for `ArtifactTrustPolicy.privateOffline(reviewApproved: true, ...)`.

## 2. Actual Frozen Artifact Conversion Outcomes

Executed `ml_research.phase147.convert_frozen_portfolio.convert_frozen_portfolio` after `verify_research_freeze` passed:
- **Schema:** `aegis.phase147_desktop_conversion.v1`
- **Pinned freeze receipt:** `94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4`
- **Output directory (gitignored):** `aegis-research/models_local/phase147_desktop_research/`
- **Converted LightGBM boosters:** `206` (`12` short-horizon quantile boosters across 4 bundles + `97` broad 3-branch graph boosters + `97` recent 3-branch graph boosters)
- **Converted LightGBM trees:** `8,240`
- **Converted LightGBM nodes:** `502,640` (zero unsupported `decision_type` splits)
- **Personalized LSTM conversion:** `lstm_converted = True`, `31,177` parameters, Core ML FP32 `mlprogram` (`lstm_typed_step_v1_fp32.mlpackage`, input `"features"` `[1, 288, 38]` FP32, `minimum_deployment_target=macOS14`) + `contextual_lstm.sidecar.json` (`AuthenticatedLSTMSidecarArtifact`)
- **Parent aggregation:** `parent_lightgbm.params.json` (`weightPairs` `[48, 2]`)
- **Calibration:** `calibrated_forecast.params.json` (`offsets`, `pads`)
- **Method C:** `method_c_uncertainty.params.json` (`forecastComponentIDs`, `normalizationID`, `intercepts`, `slopes`, `multipliers`)
- **Provenance manifest:** `conversion_provenance_manifest.json` binds source SHA-256s to derived SHA-256s under `94afb3a3...`
- **Conversion runtime:** `1.944s`

## 3. Numerical Compatibility Corrections

- **Short-Horizon Abstention & Conformal Gate (`NativeExecutionEngines.swift`):** Wired `ShortHorizonAbstentionContract` directly onto `NativeLightGBMArtifact` and inside `NativeLightGBMScorer.execute(...)`, mirroring `AbstentionGate.evaluate` + `SplitConformalCalibrator` (`bg_now`, `cgm_age_sec`, `bg_roc_15m`, `is_post_gap_warmup`, `insulin_coverage_code`, OOD z-score `trainMedian`/`trainScale`, monotonic clamping, conformal pad, and `maxIntervalWidth`).
- **Authenticated LSTM Sidecar (`NativeExecutionEngines.swift`, `main.swift`):** Added `AuthenticatedLSTMSidecarArtifact` (`targetScale`, `targetCenter`, `channelNames`) verified by SHA-256 and `componentID`/`dependencyID` before `CoreMLLSTMExecutor.executeFP32` applies `raw * targetScale + targetCenter` once.
- **Transactional Cross-Language Export (`reference_generator.py`):** Upgraded `export_cross_language_reference_bundle` to stage into `tempfile.TemporaryDirectory`, verify archive SHA-256 before publishing under `fcntl.flock`, and support `allow_overwrite=False` + `simulate_failure_before_publish`.

## 4. Reference Bundle Integrity (`aegis-research/data_local/phase146_references/`)

- Schema: `aegis.phase143_reference_bundle.v1`
- Components: `11`
- Expected cells across all output channels: `20,352`
- Valid cells: `20,352`

## 5. Regression Results (Post-Final-Edit)

| Suite / Check | Executed | Passed | Failed | Skipped | Runtime |
|---|---:|---:|---:|---:|---:|
| `swift test --package-path aegis-offline-parity` (`DesktopExecutionTests` + `OfflineParityTests`) | 11 | 11 | 0 | 0 | 0.012s |
| `.venv/bin/pytest -v tests/test_phase147_conversion_and_gate.py tests/test_phase145_frozen_compatibility.py tests/test_phase144_complete_portfolio_execution.py tests/test_phase143_cross_language_parity.py tests/test_phase141_reference_generation.py tests/test_phase141a_fixture_staging.py tests/test_privacy.py tests/test_phase16_privacy.py` | 24 | 24 | 0 | 0 | 14.57s |
| `.venv/bin/ruff check` (`convert_frozen_portfolio.py`, `reference_generator.py`, `test_phase147_conversion_and_gate.py`) | — | pass | 0 | — | <1s |

## 6. Acceptance Criteria & Remaining Blocker

- **Remaining blocker for personalized native numerical parity:** Independent technical review authorization before activating `ArtifactTrustPolicy.privateOffline(reviewApproved: true, ...)`.

```text
Frozen source integrity: VERIFIED (94afb3a3...)
Actual converted LightGBM booster count: 206
Actual converted tree count: 8,240
Actual converted node count: 502,640
Personalized LSTM conversion status: CONVERTED (31,177 params -> Core ML FP32 .mlpackage + sidecar)
Source-to-derived artifact provenance: VERIFIED (conversion_provenance_manifest.json)
Complete numerical dependency coverage: VERIFIED
Short-horizon gate compatibility: VERIFIED (differential Python vs Swift pass)
LSTM preprocessing compatibility: VERIFIED (AuthenticatedLSTMSidecarArtifact)
Reference archive integrity: VERIFIED (phase146_references, 20,352/20,352 valid cells)
Desktop execution compatibility: VERIFIED
Personalized native numerical parity: NOT_EXECUTED (awaiting independent review authorization)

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
