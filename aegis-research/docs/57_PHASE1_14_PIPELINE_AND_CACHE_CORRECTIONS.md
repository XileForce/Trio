# Phase 1.14 — Pipeline, Cache, and Integrity Corrections

**Branch:** `aegis`  
**Baseline:** `6590ce7b231f18b4bb30c9671c764a877b170267`  
**Scope:** Offline research pipeline integrity only (zero production Trio, signing, or deployment changes; zero model retraining or promotion).

---

## 1. Short-Horizon CLI & Cached Prediction Stage Integration

- **`phase112/cli.py`**: Added `--short-horizon-dir` to `evaluate-frozen` and forwarded it to `build_personalized_graph()`.
- **`phase112/real_pipeline.py`**:
  - Moved dedicated 30-minute and 60-minute LightGBM (`C1_NEAR_RT_30m_LightGBM`, `C1_NEAR_RT_60m_LightGBM`) inference out of `_stage_evaluation` into `_stage_predictions`.
  - Computed `build_feature_matrix` once and shared the feature matrix across both short-horizon models.
  - Bound `short_horizon_hashes` into `build_personalized_graph()` so any change to short-horizon model artifacts invalidates downstream prediction/evaluation stages.
  - Preserved exact 30m/60m horizons, native `[lo, point, hi]` uncertainty (`uncertainty_kind="native_quantiles"`), and abstention semantics without fabricating or interpolating 48-step forecasts.

## 2. Dependency-Specific Component Cache Recovery & Quarantine

- **`phase110/prediction_cache.py`**: Added `PredictionCache.quarantine(key)` to move corrupted or incomplete bundles out of active lookup paths rather than repeatedly failing on load.
- **`phase112/real_pipeline.py` (`_stage_predictions`)**:
  - Replaced all-or-nothing regeneration with dependency-specific recovery:
    - Missing/corrupt `lstm` bundle quarantines only the `lstm` bundle and regenerates only `lstm` (reusing verified `lgbm_broad`, `lgbm_recent`, `lgbm_parent`, `short_30m`, `short_60m`), then recomputes `ensemble`.
    - Missing/corrupt `lgbm_parent` reuses `lgbm_broad` and `lgbm_recent` if valid.
    - Missing/corrupt `ensemble` reuses `lgbm_parent` and `lstm`.
    - Report-only and metric-only stage changes trigger `0` inference calls across all models, including short-horizon models.

## 3. Uncertainty Artifact Semantics

- **`phase110/prediction_cache.py` (`PredictionIdentity`, `_check_shapes`)**:
  - Added `uncertainty_kind: str = "native_quantiles"` (supporting `"native_quantiles"`, `"point_only"`, `"calibrated_intervals"`, `"unavailable"`).
  - Updated `_check_shapes()` to allow `NaN` quantile bounds when `uncertainty_kind in ("point_only", "unavailable")` while still enforcing quantile ordering and finite/non-`NaN` invariants for `"native_quantiles"` and `"calibrated_intervals"`.
- **`phase112/real_pipeline.py` (`_store_component`)**:
  - Removed fabricated ensemble-floor intervals from individual component caches; individual components are now stored with `uncertainty_kind="point_only"`, preserving native quantiles only where the model actually emits them.

## 4. Hardened Sealed-Epoch Integrity Verification

- **`phase112/real_pipeline.py` (`verify_sealed_epoch`)**:
  - Added `allow_synthetic: bool = False` keyword parameter; fails closed when `weight_class != "actual_personalized"` unless `allow_synthetic=True` is explicitly passed in synthetic test modes.
  - Pinned `CALIBRATION_SHA256` (`calibration/equal_weight_baseline.npz`) alongside `BROAD_GRAPH_SHA256`, `RECENT_GRAPH_SHA256`, `LSTM_FILE_SHA256`, and `BLEND_SHA256`.
  - Required complete manifest digest, file inventory, weight class, feature/context contracts, and ensemble weights before accepting warm cached research results.

## 5. Incremental Origin Reuse Integration

- **`phase112/real_pipeline.py`**:
  - Connected `incremental_reuse_arrays()` into `PersonalizedAegisHooks` and `build_personalized_graph()` via optional `previous_eval_dir` and `invalidation` parameters.
  - Separates feature/sequence/prediction identities from outcome identities so newly matured outcomes do not invalidate unchanged historical forecasts.

## 6. Trio Complementarity Provenance Hardening

- **`phase111/trio_complementarity.py` (`validate_record_provenance`)**:
  - Enforced `ALLOWED_EVIDENCE_CLASSES`, `native_forecast_available_utc`, `independent_review_signoff == "verified"`, and per-target availability/generation cutoffs.
  - Rejected `outcome_available_before_target`, `forecast_generated_after_targets`, `missing_per_target_outcome_availability`, and `missing_or_malformed_uncertainty`.
  - Preserved `REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED` blocker status until genuine on-device observational Trio forecasts are collected in Phase 2.
