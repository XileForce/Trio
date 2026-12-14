# Aegis Phase 1.47A — Owner-Authorized Offline Personalized Native Numerical Verification

Date: 2026-12-14
Branch: `aegis` (baseline `2b0a0ea044ac901bdd596a26ca55dc6652a0809c`)
Hardware / Env: Apple M5 Pro (24GB), Xcode 27.2, Swift 6.4.2, Python 3.12.12

## 1. Executive Summary

Under explicit owner authorization for strictly offline desktop mathematical research, all 11 frozen personalized Aegis portfolio components (`206` LightGBM boosters / `8,240` trees / `502,640` nodes, `31,177`-parameter Core ML FP32 `cpuOnly` contextual LSTM, parent aggregation, 50/50 extended ensemble, 48-step calibration, and Method C uncertainty) were executed natively in Swift on Apple Silicon over the bounded 32-origin historical sample (`20,352` reference cells in `data_local/phase146_references/`) and compared against independently generated frozen Python references.

- **Disposition:** `OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS`
- **Canonical Policy:** `cpuOnly_fp32`
- **Clinical Validity Claimed:** `false`
- **Overall Parity Status:** `NUMERICAL_PARITY_PASS`
- **Overall Max Absolute Error:** `4.658330e-05 mg/dL` (ceiling `0.001 mg/dL`)
- **Overall Mean Absolute Error:** `2.635649e-06 mg/dL`
- **Overall RMSE:** `4.691934e-06 mg/dL`
- **Missingness-Mask Discrepancies:** `0` across all `20,352` cells
- **Execution Runtime:** `4.461s`

## 2. Revised Authorization Policy

- Added `"owner_authorized_private_offline"` (`ParityContract.swift`), `ArtifactTrustPolicy.ownerAuthorizedOfflineResearch(expectedFreezeReceiptSHA256:)` (`ArtifactVerification.swift`), `DesktopExecutionDisposition.ownerAuthorizedNativeExecutionPass` (`DesktopExecutionCandidate.swift`), and explicit CLI flag `--owner-authorized-offline-research` (`main.swift`).
- Preserved all mandatory safeguards:
  - `.syntheticOnly` loader guard continues rejecting non-synthetic artifacts (`SYNTHETIC_LOADER_REJECTED_PRIVATE_ARTIFACT`).
  - `"authorized_private_offline"` without explicit owner-authorized CLI + pinned freeze receipt (`94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4`) remains rejected.
  - Private artifacts are never relabeled as synthetic (`isSyntheticFixture: false`).
  - External clinical approval and independent human technical review are no longer blocking prerequisites for offline mathematical testing (independent code review remains recommended).

## 3. Actual 11-Component Personalized Native Numerical Parity Results

| Component | Native Execution Mode | Cells | Max Abs Error (mg/dL) | Mean Abs Error (mg/dL) | RMSE (mg/dL) | Status |
|---|---|---:|---:|---:|---:|---|
| `phase1_3_30m` (3ch) | `GENUINE_LIGHTGBM_TREE_EXECUTION` | 96 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | `NUMERICAL_PARITY_PASS` |
| `phase1_3_60m` (3ch) | `GENUINE_LIGHTGBM_TREE_EXECUTION` | 96 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | `NUMERICAL_PARITY_PASS` |
| `phase1_5_30m` (3ch) | `GENUINE_LIGHTGBM_TREE_EXECUTION` | 96 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | `NUMERICAL_PARITY_PASS` |
| `phase1_5_60m` (3ch) | `GENUINE_LIGHTGBM_TREE_EXECUTION` | 96 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | `NUMERICAL_PARITY_PASS` |
| `broad_lightgbm` (48h) | `GENUINE_EXTENDED_3BRANCH_GRAPH` | 1,536 | 5.684342e-14 | 7.679043e-15 | 1.457623e-14 | `NUMERICAL_PARITY_PASS` |
| `recent_lightgbm` (48h) | `GENUINE_EXTENDED_3BRANCH_GRAPH` | 1,536 | 5.684342e-14 | 5.884182e-15 | 1.291172e-14 | `NUMERICAL_PARITY_PASS` |
| `parent_lightgbm` (48h) | `GENUINE_NATIVE_PORTFOLIO_GRAPH` | 1,536 | 5.684342e-14 | 6.846375e-15 | 1.442208e-14 | `NUMERICAL_PARITY_PASS` |
| `contextual_lstm` (48h, 3ch) | `GENUINE_COREML_FP32_EXECUTION` | 4,608 | 4.658330e-05 | 5.554873e-06 | 7.939942e-06 | `NUMERICAL_PARITY_PASS` |
| `extended_ensemble` (48h) | `GENUINE_NATIVE_PORTFOLIO_GRAPH` | 1,536 | 1.310155e-05 | 2.298998e-06 | 3.043397e-06 | `NUMERICAL_PARITY_PASS` |
| `calibrated_forecast` (48h, 3ch) | `GENUINE_NATIVE_PORTFOLIO_GRAPH` | 4,608 | 1.310155e-05 | 2.298998e-06 | 3.043397e-06 | `NUMERICAL_PARITY_PASS` |
| `method_c_uncertainty` (48h, 3ch) | `GENUINE_NATIVE_PORTFOLIO_GRAPH` | 4,608 | 2.648889e-05 | 3.020578e-06 | 4.673030e-06 | `NUMERICAL_PARITY_PASS` |

## 4. Regression & Lint Results (Post-Final-Edit)

| Suite / Check | Executed | Passed | Failed | Skipped | Runtime |
|---|---:|---:|---:|---:|---:|
| `swift test --package-path aegis-offline-parity` (`DesktopExecutionTests` + `OfflineParityTests`) | 12 | 12 | 0 | 0 | 0.013s |
| `.venv/bin/pytest -v tests/test_phase147_conversion_and_gate.py ... tests/test_phase16_privacy.py` | 24 | 24 | 0 | 0 | 14.50s |
| `.venv/bin/ruff check ml_research/phase147/run_owner_authorized_parity.py` | — | pass | 0 | — | <1s |

## 5. Preserved Boundaries & Dispositions

```text
Personalized native offline parity: OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS (11/11 components, 20,352/20,352 cells, maxAbs=4.658e-05 mg/dL)
Canonical execution policy: cpuOnly_fp32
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
