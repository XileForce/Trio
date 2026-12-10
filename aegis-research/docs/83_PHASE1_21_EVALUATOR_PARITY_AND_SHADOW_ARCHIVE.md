# Phase 1.21 & 2R — Evaluator Parity, Freeze Integrity, and Shadow Archive

**Phase:** 1.21 & 2R (`aegis` branch, baseline `b6d9985452c64ebd8ffc9d6d09e435b66f8fc6dc`)  
**Status:** Offline observational readiness only — Gate 1C pending, treatment influence prohibited.

## 1. Wave 1 Evaluator & Freeze Integrity Fixes

1. **Trusted Phase 1.20A Freeze Receipt Verification (`ml_research/phase120/freeze_and_registry.py`):**
   - Pinned `TRUSTED_PHASE120A_FREEZE_RECEIPT_SHA256 = "94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4"` and `REQUIRED_FREEZE_KEYS`.
   - `verify_research_freeze(..., verify_epoch_tree=True)` rejects incomplete schemas, rejects incomplete `bound_files` (`< 41`), verifies the pinned receipt digest, and delegates full tree-weight verification to `ml_research.phase112.real_pipeline.verify_sealed_epoch()` on `models_local/phase19_baseline_epoch`.
2. **Calibrated Floor & Candidate Status (`ml_research/phase120/new_export_eval.py`):**
   - Replaced `cal_npz["pads"]` with `cal_npz["floor"]` (`apply_symmetric_interval(cal_48, cal_npz["floor"])`) to match the verified personalized inference path.
   - Removed the false `EVALUATED` shortcut for `Arm_C_glooko_v4`; without verified Glooko v4 bolus context, it is explicitly reported as `UNAVAILABLE_REQUIRED_CONTEXT`.
   - Persisted all applicable frozen component arrays (`broad_lgbm`, `recent_lgbm`, `parent_lgbm`, `contextual_lstm`, `raw_ensemble`, `calibrated_ensemble` + `intervals_48.npz`, `Method_C_uncertainty_48.npz`, `dedicated_short_lgbm`, `Arm_B_direct`).
   - Added `--mode evaluate-cached` and `--mode report` with zero model fitting and zero inference calls.
   - Fixed `n_partial_only_trajectories = int(np.sum(partial_traj & (~complete_traj)))`, added `n_outcome_blocks_6h` and paired 6h/12h/24h block CIs, and moved atomic `new_export_eval_report.json` persistence before `EvaluationHistoryRegistry.record_completed_evaluation()`.
   - Updated `EvaluationHistoryRegistry.record_completed_evaluation(..., reproduce_mode=True)` so reproduction runs do not increment `newly_matured_target_cells`, `corrected_historical_outcomes`, or `genuinely_prospective_forecasts`.

## 2. Frozen Evaluator Parity (32-Origin Sample from `phase114_real_eval`)

Verified via `ml_research.phase121.readiness_audit.verify_evaluator_parity` (`status: PASS`, `n_origins: 32`):

| Component | Mask Mismatches | Max Abs Diff | Mean Abs Diff | Parity (`<= 1e-4`) |
|---|---:|---:|---:|---|
| `broad_lgbm` | 0 | `9e-06` | `4e-06` | PASS |
| `recent_lgbm` | 0 | `8e-06` | `4e-06` | PASS |
| `parent_lgbm` | 0 | `9e-06` | `4e-06` | PASS |
| `contextual_lstm` | 0 | `8e-06` | `4e-06` | PASS |
| `raw_ensemble` | 0 | `8e-06` | `4e-06` | PASS |
| `calibrated_point` | 0 | `1.5e-05` | `5e-06` | PASS |
| `calibrated_low` | 0 | `1.5e-05` | `4e-06` | PASS |
| `calibrated_high` | 0 | `2.3e-05` | `6e-06` | PASS |
| `dedicated_short_30m` | 0 | `0.0` | `0.0` | PASS |
| `dedicated_short_60m` | 0 | `0.0` | `0.0` | PASS |

**Short-Horizon Artifact Lineage Note:** `phase114_real_eval` recorded `data_local/freeze/phase15_epoch` (`C1_NEAR_RT_30m_LightGBM.bundle.json` / `60m`) in its `incumbent_frozen_ref.json`, against which `verify_evaluator_parity` achieves `0.0` max abs diff. `new_export_eval` binds `models_local/frozen_phase1_3` in `phase120a_research_freeze_v2`.

## 3. Standalone Shadow Archive & Outcome Reconciliation (Section 28)

Implemented in `ml_research/phase121/shadow_archive.py` (`SHADOW_ARCHIVE_SCHEMA = "aegis_shadow_archive_v1"`):

- **Format & Immutability:** Compressed JSON Lines (`shadow_forecasts.jsonl.gz`) paired with `archive_manifest.json` containing `record_digests`, `archive_gz_sha256`, `healthkit_write_prohibited: true`, and `treatment_authority: false`.
- **Safety Locks:** Rejects any record containing `PROHIBITED_RECORD_KEYS` (`bolus_command`, `temp_basal_command`, `pump_action`, `treatment_recommendation`, `healthkit_write_payload`, `override_target`) and restricts `native_trio_scenarios` to `{"IOB", "COB", "UAM", "ZT"}`.
- **Incremental Merge & Reconciliation:** `incremental_merge_archives()` deduplicates identical `record_id` entries, rejects conflicting duplicates, and preserves prior records untouched. `reconcile_archive_with_outcomes()` matches Apple Health CGM outcomes into a separate `reconciled_outcomes.json` without mutating the archived forecasts.
- **Git Exclusion:** `aegis_shadow_export/` and `aegis-research/aegis_shadow_export/` are gitignored in `.gitignore`.
