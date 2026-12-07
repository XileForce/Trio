# Project Aegis v3.0 — Phase 1.3 Public Methodology & Engineering Summary

**Branch:** `aegis` (`XileForce/Trio`)  
**Phase:** Phase 1.3 (Research Integrity, Model Freeze & Prospective Readiness)  
**Operating Mode:** Offline observational research only (`prohibited_for_treatment: true`)  
**Production Trio / Workflow Changes:** None (`0` files modified in `Trio/`, `LoopKit/`, or `.github/workflows/`)

---

## 1. Phase 1.3 Integrity & Engineering Upgrades

1. **Content-Based Atomic Feature Cache (`ml_research/cache.py`):**
   - Replaces count-only fingerprints with deterministic SHA-256 content + schema fingerprints across all input tables (`cgm`, `cgm_raw`, `insulin`, `meals`, `wearables`, `workouts`, `manual_context`).
   - Keys on full `Phase1Config`, complete `AvailabilityScenario` (including `dropout_seed`), fitted PK/PD parameters, full `cutoffs_utc` digest, feature schema ordering, `preprocessing_version`, and SHA-256 of feature-generation source files.
   - Writes atomically via temp-file `os.replace` and validates `npz_sha256` on every load; caches full superset and slices enabled groups in memory via `select_feature_columns`.
2. **Evidence-Backed Engineering Acceptance Gates (`ml_research/acceptance.py`):**
   - Removes unconditional `PASS`; evaluates 7 required domains (`privacy_enforcement`, `leakage_tests`, `cache_correctness`, `artifact_roundtrip`, `manifest_validation`, `insulin_quality`, `trio_isolation`).
   - Missing verification yields `UNVERIFIED`; any failed check yields `BLOCKED`.
3. **Complete Frozen Champion Serialization (`ml_research/artifacts.py`):**
   - Zero-pickle JSON / LightGBM native text persistence and manifest/hash/config/schema validation for `RidgeAR`, `LightGBM`, and `LightGBM_Over_RidgeAR`.
4. **Corrected Hypoglycemia Evaluation (`ml_research/targets.py`, `ml_research/hypo_research.py`):**
   - Separates `canonical_bg_at_t` (outcome episode clustering & true onset) from `bg_now` (pre-onset eligibility), adds explicit `y_bg_120m` (removing silent `120m -> 60m` fallback), enforces deterministic 1-to-1 chronological episode matching, left/right boundary censoring, pre-onset gap exclusion, observed uncensored exposure FP/day, Wilson/Poisson 95% CIs, and `INSUFFICIENT_DATA_RARE_EVENTS` for `< 10` episodes.
5. **Strengthened 5-State Insulin-History Quality (`ml_research/insulin_quality.py`):**
   - Distinguishes `VERIFIED_COMPLETE`, `HIGH_ESTIMATED_COVERAGE`, `PARTIAL`, `UNKNOWN`, and `CONFIRMED_SUSPENSION` (`confirmed_zero_total_insulin` is `False` whenever `n_bolus > 0` or `bolus_stream_known=False`).
6. **Resolved-Path Privacy Containment (`ml_research/privacy.py`):**
   - Enforces `Path.resolve(strict=False)` containment inside private roots at every private writer, blocking `..` traversal, symlink escapes, `.safetensors`, `.bin`, `.bundle.json`, and `.manifest_v2.json`.
7. **Stable Availability & Exact Performance Optimizations:**
   - Record-identity (`blake2b`) dropout + `SCENARIO_C5_CORRELATED_GAPS` + `build_stable_prediction_grid`.
   - O(N) circular prefix-sum block bootstrap, shallow scenario projection, vectorized exact CGM & monotonic wearable feature paths, `sliding_window_view` sequence tensors, and point-only GBDT mode (`fit_quantiles=False`) + CUDA `DMatrix` prediction.
8. **Executable Prospective Workflow & Phase 2 Spec:**
   - `freeze-models` and `evaluate-future` CLI commands ([prospective.py](file:///C:/Github/Trio/aegis-research/ml_research/prospective.py)), plus [05_PHASE2_HEALTHKIT_FEASIBILITY_SPEC.md](file:///C:/Github/Trio/aegis-research/docs/05_PHASE2_HEALTHKIT_FEASIBILITY_SPEC.md).

---

## 2. Synthetic Verification Summary

- `uv run ruff check ml_research tests scripts` -> `All checks passed!`
- `uv run pytest --cov=ml_research --cov-report=term-missing` -> `51 passed` (`90%` total statement coverage), including exact optimization parity, cache invalidation across all axes, 3-champion frozen round-trip parity (`< 1e-5`), acceptance gate logic, prospective embargo enforcement, 1-to-1 hypo matching, 5-state insulin quality, and privacy path-traversal/symlink guards.
