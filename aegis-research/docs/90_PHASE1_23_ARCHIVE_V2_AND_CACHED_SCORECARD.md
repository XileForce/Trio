# Phase 1.23 — Archive V2 Validation, Reconciliation & Cached Scorecard

**Phase:** 1.23 & 2T (`aegis` branch)

## 1. Strengthened Archive V2 Contract ([shadow_archive.py](file:///C:/Github/Trio/aegis-research/ml_research/phase121/shadow_archive.py))

- **Strict Cross-Field Consistency (`validate_record_v2`):**
  - Requires `supported_horizons_min` to be strictly sorted and unique.
  - Requires exact key equality across `supported_horizons_min`, `ml_forecasts`, and `forecast_availability`.
  - Enforces boolean `forecast_availability[k]`: unavailable horizons must have `ml_forecasts[k] is None` and no uncertainty entry; available horizons must be finite and match `uncertainty[k]["point"]` (`<= 1e-9`) with `low <= point <= high`.
  - Supports `allowed_model_identities` manifest checks and keeps `"genuine_prospective"` unauthorized.
- **Streaming Bounds & Immutable Merge:**
  - `verify_shadow_archive()` enforces `max_records`, `max_bytes`, and `max_line_bytes` while checking file SHA-256, per-record SHA-256 digests, and exact `record_id` inventory equality.
  - Added `merge_archive_generation()` to verify `base_gen_dir` read-only and atomically publish a new `gen_XXXX/` directory without mutating prior generations.
- **Outcome Reconciliation (`reconcile_archive_with_outcomes`):**
  - Preserves both `matched_obs_utc` and `matched_available_utc`, classifies `mature`, `invalid_observation` (outside `[20, 600]` or non-finite), `immature`, `missing`, and `unsupported_horizon`, and binds `source_id`, `source_cgm_sha256`, and `archive_sha256` without mutating original records.

## 2. Multi-Record Swift-to-Python Synthetic Archive Parity

Verified via `ml_research.phase123.lineage_and_validation.verify_multi_record_swift_archive`:

- **Emitted Records (`3`):**
  1. `swift_synth_001`: Complete 48-step (`5m..240m`) finite trajectory + synthetic Method C verification (`48/48` valid).
  2. `swift_synth_002`: Partial 48-step trajectory (`24` available steps, `24` forced-abstention steps emitted as `null`/`false` with zero substitution avoided).
  3. `swift_synth_003`: Short-horizon `[30, 60]` record (`synthetic_short_horizon_v1`) with unavailable `IOB`/`COB`/`UAM`/`ZT` scenarios.
- **Python Verification & Reconciliation:** All `3` records passed `verify_shadow_archive()` and `reconcile_archive_with_outcomes()` (`horizons_min=[30, 60, 120, 240]`).

## 3. Complete Cached-Evaluation Verification & Scorecard Reuse ([new_export_eval.py](file:///C:/Github/Trio/aegis-research/ml_research/phase120/new_export_eval.py))

- Extracted `_compute_full_scorecard()` using the exact `_evaluate_horizon_models()`, `fast_block_mae_diff_ci()`, and `evaluate_uncertainty_method()` functions from live evaluation.
- Persists `targets_48.npz` (`targets_48`, `origins`, `bg_now`) + `targets_48_manifest.json` (`targets_sha256`, `origins_sha256`, `bg_now_sha256`, `freeze_receipt_sha256`, `evaluation_protocol_id`, `evidence_classification`, `snapshot_id`).
- `--mode evaluate-cached` verifies `targets_48.npz` against `targets_48_manifest.json`, verifies all cached prediction bundles + `intervals_48.npz` + `Method_C_uncertainty_48.npz`, classifies `bundle_completeness` (`COMPLETE` vs `PARTIAL`), and recomputes `by_horizon` and `uncertainty_evaluation` via `_compute_full_scorecard()` with `fits=0`, `recalibrations=0`, `inference_calls=0`.
