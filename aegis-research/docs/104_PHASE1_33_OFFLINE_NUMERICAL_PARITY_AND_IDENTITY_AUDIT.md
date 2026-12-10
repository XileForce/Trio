# Phase 1.33 — Offline Numerical Parity & Artifact Identity Audit

**Phase:** 1.33 & 2AD (`aegis` branch, baseline `cad33013f9fd65e760e2512d22c01a79bd161110`)  
**Pinned Freeze Receipt:** `94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4` (`verified: true`, `epoch_tree_verified: true`, `41` bound files)

## 1. Windows Fixture Integrity & Strengthened Structural Assertions

- **Windows Checkout Integrity (`.gitattributes` LF):** `models.json` (`408e0a3777fabf76...`) and `preprocessing.json` (`9a4142fea59f6aee...`) in [phase130_v2](../native_reference_kit/phase130_v2/structural_spec.json) match their published SHA-256 receipts byte-for-byte on disk.
- **WSL2 Portable Swift Suites:** `aegis-observational` passed `101/101` (`10.239 s`) and `aegis-telemetry` passed `3/3` (`0.022 s`).
- **Enumerated Frozen Inventory:** `206` total boosters (`194` extended graph boosters, `12` short-horizon heads), `44` short-horizon features, `72` extended features, `73` conditioned features, `46` residual-projection features, and `19` contextual channels (`test_phase131_frozen_verification.py`: `4 passed`).

## 2. Offline Numerical Parity (32-Origin Sample, Private Arrays Kept Local)

| Component | Finite Cells | Mask Mismatches | Max Abs Diff | Mean Abs Diff | Status |
|---|---:|---:|---:|---:|---|
| `broad_conditioned` (batched vs loop) | `1,536` | `0` | `0.0` | `0.0` | `PASS` |
| `recent_conditioned` (batched vs loop) | `1,536` | `0` | `0.0` | `0.0` | `PASS` |
| `broad_lgbm` | `1,536` | `0` | `9.426e-06` | `3.645e-06` | `PASS` |
| `recent_lgbm` | `1,536` | `0` | `8.466e-06` | `3.699e-06` | `PASS` |
| `parent_lgbm` | `1,536` | `0` | `9.186e-06` | `3.704e-06` | `PASS` |
| `contextual_lstm` (`ctx=288`, `31,177` params) | `1,536` | `0` | `7.629e-06` | `3.657e-06` | `PASS` |
| `raw_ensemble` | `1,536` | `0` | `8.345e-06` | `3.662e-06` | `PASS` |
| `calibrated_point` | `1,536` | `0` | `1.547e-05` | `5.313e-06` | `PASS` |
| `calibrated_low` | `1,536` | `0` | `1.485e-05` | `4.453e-06` | `PASS` |
| `calibrated_high` | `1,536` | `0` | `2.265e-05` | `6.307e-06` | `PASS` |
| `phase1_3` (30m / 60m) | `32` / `32` | `0` | — | — | `ORDERED_QUANTILES_OK` |
| `phase1_5` (30m / 60m) | `32` / `32` | `0` | — | — | `ORDERED_QUANTILES_OK` (`diff 2.83 / 4.36 mg/dL`) |
| `method_c_bounds_validation` | `1,536` | — | — | — | `ORDERED_BOUNDS` (`NO_HISTORICAL_REFERENCE_ARRAY_AVAILABLE`) |

## 3. Four-Class Evidence & Artifact Graph-Role Identity Binding

- **Evidence Classes:** `python_restoration_parity: VERIFIED` (`32` origins); `portable_desktop_numerical_parity: BLOCKED_BY_SYNTHETIC_PROVENANCE_GUARD_ON_FROZEN_MODELS` (we preserve `provenance == "engineering_synthetic_only"` and do not relabel personalized models) + `VERIFIED_101_OBSERVATIONAL_3_TELEMETRY` on synthetic Swift; `synthetic_apple_native_parity: VERIFIED_IN_PHASE_1_32`; `personalized_apple_native_parity: NOT_PERFORMED`.
- **Graph-Role Identity Audit:** `NativeExtendedResearchGraph.Booster.matches` currently checks only `schemaID` and `names`. Six synthetic negative cases (`ARTIFACT_ID_MISMATCH`, `GRAPH_ROLE_MISMATCH`, `FEATURE_ORDER_MISMATCH`, `RESIDUAL_DEPENDENCY_MISMATCH`, `HORIZON_ASSOCIATION_MISMATCH`, `MANIFEST_RECEIPT_MISMATCH`) are verified in `offline_parity_audit.py`. Subsequent native work should bind `graphRole`, `componentRole`, `horizonMinutes`, and `residualDependencyID` explicitly.
