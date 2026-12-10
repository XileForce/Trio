# Phase 1.26 — Frozen Portfolio Verification & Restoration Audit

**Phase:** 1.26 & 2W (`aegis` branch, baseline `5925ce7c763cdebf22742a27667434b370e4e3d2`)  
**Assigned Agent:** Local Windows / GPU coding agent only (offline research verification).

## 1. Local Workspace & Environment Inventory

- **Revision:** `5925ce7c763cdebf22742a27667434b370e4e3d2` (`aegis` branch)
- **Host:** `Windows-11-10.0.26300-SP0`, Python `3.12.12`, WSL2 `Swift version 6.4.2 (swift-6.4.2-RELEASE)`
- **GPU:** `NVIDIA GeForce RTX 4060` (`cuda_available: true`; restoration audit executed on CPU in `10.626 s`)
- **Packages:** `numpy 2.5.5`, `lightgbm 4.7.0`, `torch 2.11.0+cu128`, `polars 2.2.0`, `pyarrow 26.0.1`, `scikit-learn 1.9.1`
- **Processed Datasets:** `data_local/processed`, `data_local/processed_v2`
- **Prediction Archives:** `data_local/phase114_real_eval`, `data_local/phase119_predictions`
- **Evaluation Registry:** `evaluation_registry_present: true`, `min_independent_origin_utc: <redacted_local_boundary>` *(exact boundary timestamp redacted in Phase 1.27; editing this file does not rewrite prior Git history)*

## 2. Complete Freeze & 11-Component Inventory

`verify_research_freeze(..., verify_epoch_tree=True)` returned `verified: true`, `receipt_matches_pinned: true` (`94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4`), and `n_verified_files: 41`:

1. **Dedicated Short-Horizon Phase 1.3 LightGBM (`models_local/frozen_phase1_3`):** `44` causal CGM/clock features (`30m`: `3e4e83b4...`, `60m`: `6c15a341...`).
2. **Earlier Short-Horizon Phase 1.5 Reference (`data_local/freeze/phase15_epoch`):** `44` causal CGM/clock features (`30m`: `a7bf368a...`, `60m`: `adca7f18...`), preserved distinctly.
3. **Broad-History LightGBM (`phase19_baseline_epoch`):** `72` features, 48 horizons, masked treatments (`4d78b911...`).
4. **Recent-History LightGBM (`phase19_baseline_epoch`):** `72` features, 48 horizons, masked treatments (`cfe2fc27...`).
5. **Parent LightGBM Blend:** Horizon-specific blend of broad & recent (`df43e446...`).
6. **Contextual LSTM (`phase19_baseline_epoch`):** `lstm_typed_step_v1` (`288` context steps, `19` channels, `19` masks, `38` packed width, `31,177` parameters, `48` horizon steps; checkpoint `7da5f40d...`, sidecar `c909e82a...`).
7. **Raw Equal-Weight Ensemble:** `0.5 * parent_lgbm + 0.5 * contextual_lstm`.
8. **Calibrated Equal-Weight Ensemble:** `48` horizon-specific residual offsets + symmetric `floor` intervals in `mg/dL` (`8e4c15bd...`).
9. **Arm B Direct LightGBM (`phase119_arm_b_v1`):** `125` causal features (`30m`/`60m`/`120m`/`240m`; `60m`: `277a1334...`).
10. **Arm C Bolus-Context LightGBM (`phase119_arm_c_v1`):** `132` features (`125` base + `7` Glooko v4 observed-bolus features; `60m`: `2fdbd5f3...`).
11. **Method C Reliability Estimator (`reliability_method_c_v2`):** 48-horizon conformal disagreement model bound to `lgbm_parent` + `contextual_lstm` + `sealed_epoch_sidecar` (`b51f65c1...`).

## 3. 32-Origin Deterministic Restoration Parity & Calibrated Semantics

Verified against `data_local/phase114_real_eval` (`n_origins: 32`):

| Component | Mask Mismatches | Max Abs Diff | Parity (`<= 1e-4`) |
|---|---:|---:|---|
| `broad_lgbm` | 0 | `9e-06` | PASS |
| `recent_lgbm` | 0 | `8e-06` | PASS |
| `parent_lgbm` | 0 | `9e-06` | PASS |
| `contextual_lstm` | 0 | `8e-06` | PASS |
| `raw_ensemble` | 0 | `8e-06` | PASS |
| `calibrated_point` | 0 | `1.5e-05` | PASS |
| `calibrated_low` | 0 | `1.5e-05` | PASS |
| `calibrated_high` | 0 | `2.3e-05` | PASS |

- **Method C Uncertainty:** `1536` / `1536` (`32 x 48`) valid cells, `method_c_ordered_bounds: true`, `frozen_floor_positive: true`.
- **Calibrated Output Semantics:** Native LSTM outputs are inverse-normalized via frozen sidecar `target_center`/`target_scale` into `mg/dL`, blended equally with `parent_lgbm`, shifted by 48 horizon-specific `offsets`, and bracketed symmetrically by `floor` (`low <= point <= high`).

## 4. Six Previously Skipped Private Integration Tests (`5925ce7c7`)

All 6 regressions passed individually (`6 passed in 12.29s`):
1. `test_cached_eval_rejects_missing_origins_bg_and_tampered_intervals` — **PASSED**
2. `test_immutable_freeze_rejects_overwrite_and_tampering` — **PASSED**
3. `test_full_portfolio_new_export_eval_synthetic_e2e` — **PASSED**
4. `test_new_export_eval_cached_and_report_modes_zero_inference` — **PASSED**
5. `test_evaluator_parity_passes_on_workspace_models` — **PASSED**
6. `test_method_c_identity_check_and_cached_recalculation` — **PASSED**
