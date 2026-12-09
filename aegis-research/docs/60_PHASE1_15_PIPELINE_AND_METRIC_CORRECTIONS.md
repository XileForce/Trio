# Phase 1.15 — Material Pipeline, Metric, and Provenance Corrections

**Branch:** `aegis`  
**Baseline:** `4b4f660bc447dfc52591f83996b1551142c7d334`  
**Scope:** Offline research integrity only (zero production Trio, LoopKit, TrioTests, CI, or treatment changes).

---

## 1. Cross-Export Prediction Reuse (`phase112/real_pipeline.py`)

- Hardened `_predict_with_incremental_reuse()` to verify before reusing any row:
  - Previous `predictions_incumbent.json` reference and `PredictionCache.load(prev_ident)` bundle integrity (checksums, shapes, dtypes, nonfinite/quantile invariants).
  - Exact compatibility of `model_identity`, `architecture`, `ordered_contract`, `preprocessing_id`, `normalization`, `precision`, `dependency_versions`, `horizon`, `quantiles`, `allow_missing`, `median_is_calibrated_point`, `uncertainty_kind`, and `implementation_version`.
  - Ordered origin hash match against `features_sequences.npz`.
  - **Row-level input equivalence** (`np.array_equal(..., equal_nan=True)`) on `features` / `windows`; any origin whose input changed (even without caller-supplied invalidation) is automatically marked invalid in `input_feature_invalidation` and recomputed via frozen weights.

## 2. Complete 7-Component Dependency Recovery & Short-Horizon Binding

- Fixed `_stage_predictions()` so deleting or corrupting any of `broad`, `recent`, `parent`, `lstm`, `ensemble`, `short_30m`, or `short_60m` triggers regeneration of only the missing/corrupt component and its downstream dependents (`parent`, `ensemble`), guaranteeing derived blends match their verified dependencies.
- Bound the complete short-horizon `bundle.json` + `manifest_v2.json` hashes, `feature_names` contract, and exact `step_idx` target offset into each short-horizon `PredictionIdentity`.

## 3. Trusted Sealed-Epoch Manifest Digest (`verify_sealed_epoch`)

- Pinned `TRUSTED_EPOCH_MANIFEST_SHA256 = "938bf13e802ed0c4b0cdea12f30369b4e004240c936ea033b0af81ff1d75fbd1"` from the published Phase 1.9Op receipt (`docs/37_PHASE1_9OP_FUTURE_EVAL_AND_EPOCHS.md`).
- When `allow_synthetic=False`, `verify_sealed_epoch()` requires `weight_class == "actual_personalized"` AND verifies `freeze_manifest.json` SHA-256 against `TRUSTED_EPOCH_MANIFEST_SHA256` before trusting `manifest["files"]`, rejecting rewritten manifests alongside altered weights.

## 4. Corrected Calibration & Trajectory Metrics (`phase114/reliability_and_temporal.py`)

- `calibration_quality_analysis()` now:
  - Excludes crossed intervals (`hi < lo`) and reports `n_crossed_intervals`.
  - Returns `status: "EMPTY_EVALUATION"` cleanly on empty valid populations.
  - Filters `np.isfinite(dis)` before computing `high_disagreement_coverage` quantiles.
  - Separates **`complete_trajectory_coverage`** (`np.all(valid, axis=1)`) from **`observed_cell_trajectory_coverage`**, reporting `n_complete_trajectories` and `n_incomplete_trajectories`.
  - On the `560`-origin recent Trio-era window (`A_frozen_intervals`), `complete_trajectory_coverage = 0.5812` (vs `0.5946` previously reported when incomplete rows were treated as covered).

## 5. Corrected Reversal-Event Evaluation (`event_clustered_turning_points`)

- Replaced last-accepted-event clustering with contiguous positive-observation consolidation (`last_pos_t`) that breaks across observation gaps (`> max_obs_gap_sec = 900s`).
- Separated upward and downward reversals with one-to-one, direction-consistent closest-time matching and retained missed observed events even when `y_pred` is `NaN`.
- **Corrected 560-origin result:** `true_reversal_events = 19` (`8` upward, `11` downward), `predicted_reversal_events = 11` (`4` upward, `7` downward), `matched_events = 9`, `false_positive_events = 2`, `missed_events = 10`, `event_sensitivity = 0.4737`, `event_precision = 0.8182`, `mean_abs_timing_error_sec = 600.0`, `mean_signed_timing_diff_sec = -400.0` (preserving the Phase 1.14 unclustered-direction numbers in `docs/58` for reproducibility).

## 6. Complementarity Contract Hardening (`phase111/trio_complementarity.py`)

- Enforced post-target forecast generation checks (`forecast_generated_utc >= target_utc[-1]` and `native_forecast_generated_utc >= native_target_utc[-1]`) on synthetic as well as personal records.
- Replaced acceptance of self-declared `independent_review_signoff == "verified"` with required `reviewer_id` (distinct from `study_id`), `review_timestamp_utc`, and `independent_review_receipt_sha256` verification.
