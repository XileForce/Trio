# Phase 1.22 — Unified Research Archive (`aegis_shadow_archive_v2`) & Evaluator Fixes

**Phase:** 1.22 & 2S (`aegis` branch)

## 1. Unified Archive Contract (`aegis_shadow_archive_v2`)

Upgraded [shadow_archive.py](file:///C:/Github/Trio/aegis-research/ml_research/phase121/shadow_archive.py) while keeping `aegis_shadow_archive_v1` backward-compatible:

- **Strict Typed Record Schema (`validate_record_v2`):**
  - Requires `input_cutoff_utc <= origin_utc <= generated_utc <= recorded_utc`.
  - Requires `forecast_units == "mg/dL"`, valid `supported_horizons_min` (`5..240` step `5`), finite `ml_forecasts`, non-inverted `uncertainty` (`low <= point <= high`), `native_trio_scenarios` restricted to `{"IOB", "COB", "UAM", "ZT"}`, and `evidence_classification` in `{"synthetic_fixture", "retrospective_replay", "post_freeze_replay"}` (rejects unauthorized `"genuine_prospective"`).
  - Recursively rejects prohibited treatment or HealthKit-write keys (`bolus_command`, `temp_basal_command`, `pump_action`, `pump_command`, `treatment_recommendation`, `insulin_recommendation`, `dosing_action`, `therapy_setting_change`, `healthkit_write`, `healthkit_write_payload`, `override_target`) at any nesting depth.
- **Record-Level Digest & Inventory Integrity (`verify_shadow_archive`):**
  - Supports both compressed `shadow_forecasts.jsonl.gz` and uncompressed cross-platform `shadow_forecasts.jsonl`.
  - Verifies archive file SHA-256, `healthkit_write_prohibited is True`, `treatment_authority is False`, every record's SHA-256 digest against `manifest["record_digests"]`, exact `record_id` set equality, and duplicate rejection.
  - Manifest records `provenance_note: "self_generated_checksum_integrity_only"` (corruption detection only, not independent timestamped provenance).
- **Immutable Generations (`publish_archive_generation`):**
  - Cleans up interrupted `.tmp_gen_*` directories, enforces `max_records` and `max_bytes` ceilings, and atomically publishes sequential `gen_0001/`, `gen_0002/`, ... directories without mutating prior generations.
- **Multi-Horizon Outcome Reconciliation (`reconcile_archive_with_outcomes`):**
  - Aligns all supported horizons (`5m..240m`, 48 steps) at `target_utc = origin_utc + h*60` (`<= 150 s` tolerance) into a separate `reconciled_outcomes.json` with `mature`, `missing`, and `immature` horizon statuses and `complete`/`partial`/`missing`/`immature` trajectory counts, preserving original forecast records untouched.

## 2. Swift-to-Python Synthetic Archive Parity

Executed `AegisSyntheticHarness` in WSL2 (`Tests/Fixtures`) and verified the emitted `aegis_shadow_archive_v2` generation in Python (`ml_research.phase122.audit_and_benchmark.run_swift_harness_and_parity`):

- `parity_status`: **`PASS`**
- `max_abs_forecast_diff_vs_fixture`: **`0.0` mg/dL** across all 48 horizons (`5m..240m`)
- `python_verified_record_count`: `1` (full file SHA-256 + per-record digest + schema verified)
- `reconciled_trajectory_counts`: `{"complete": 1, "partial": 0, "missing": 0, "immature": 0}`

## 3. Offline Evaluator & Lineage Fixes

1. **Short-Horizon Artifact Lineage (`audit_short_horizon_lineage`):**
   - `models_local/frozen_phase1_3` (Phase 1.3, commit `257a9841f`, `training_cutoff: 2025-04-07T19:02:42Z`, bound in `phase120a_research_freeze_v2` and consumed by `new_export_eval.py`) and `data_local/freeze/phase15_epoch` (Phase 1.5, commit `9e2a19fb2`, `training_cutoff: 2025-04-07T19:05:00Z`, used by `phase114_real_eval`) share the exact same 44-feature schema (`identical_feature_schema: true`, `mask_mismatches: 0`) but have distinct weights (`identical_artifacts: false`; 16-origin max abs diff `2.232789 mg/dL` at `30m` and `4.298477 mg/dL` at `60m`).
2. **Method C Dependency Binding ([new_export_eval.py](file:///C:/Github/Trio/aegis-research/ml_research/phase120/new_export_eval.py)):**
   - Passed explicit `forecast_component_ids={"lgbm": "lgbm_parent", "lstm": "contextual_lstm"}` and `normalization_id="sealed_epoch_sidecar"` to `rel_art.predict_uncertainty(...)`, and documented `"method_c_metadata_limitation": "symbolic_component_ids_only_cryptographic_binding_via_freeze_receipt"`.
3. **Check-Mode Maturity, Short-Horizon Details & Truthful `evaluate-cached`:**
   - `--mode check` now assesses maturity using `matured_60m` origins (`np.isfinite(targets_48[:, 11])`) rather than candidate origins alone.
   - `dedicated_short_lgbm` now persists `q05`, `q95`, and `abstain` in `{hname}_details.npz`, and `targets_48.npz` is persisted on evaluation runs.
   - `--mode evaluate-cached` verifies all available cached `.npz` + `.manifest.json` bundles against `freeze_receipt_sha256` and `new_origins_sha256`, and recalculates `recalculated_by_horizon` MAE/RMSE/n metrics with `fits=0`, `recalibrations=0`, `inference_calls=0`.
