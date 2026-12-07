# Project Aegis v3.0 — Frozen Future Evaluation Protocol (Gate 1C)

**Branch:** `aegis` (`XileForce/Trio`)  
**Scope:** Offline observational research only (`prohibited_for_treatment: true`)  
**Status:** Protocol specification for prospective/post-cutoff evaluation

---

## 1. Purpose & Motivation

During Phase 1.0–1.2 development, historical holdout splits from the initial Apple Health export were inspected multiple times while diagnosing HealthKit write delays, insulin completeness, and feature causality. Consequently, all historical holdout results are tagged:

`DEV_HOLDOUT_PREVIOUSLY_INSPECTED`

To prevent implicit overfitting to the development holdout and satisfy **Gate 1C (Independent Prospective Evidence)**, final generalization must be evaluated on a **strictly unseen future Apple Health export** collected *after* the frozen Phase 1.2 model cutoff.

---

## 2. Freeze Preconditions

Before collecting or evaluating a future export:

1. **Frozen Code & Config:** Record the exact Git commit SHA (`code_commit`) and `config_hash` on branch `aegis`. No feature engineering, hyperparameter, threshold, or conformal calibration changes are permitted after freeze.
2. **Frozen Model Artifacts (Manifest v2):** Every candidate model (`RidgeAR`, `BayesianRidge`, `LightGBM`, `RecencyWeightedLightGBM`, `ResidualOverStatistical`, `StackingEnsemble`, `CompactGRU`, and pre-onset hypo classifiers) must be saved under `models_local/` with a valid `model_manifest_v2.schema.json` manifest containing:
   - `training_cutoff` (ISO-8601 UTC timestamp of the latest training sample)
   - `feature_schema_hash` and `preprocessing_version`
   - `artifact_hash` (64-char SHA-256 of the serialized non-pickle weights)
   - `intended_research_use: "offline_observational_research_only"`
   - `prohibited_for_treatment: true`
3. **Private Storage Isolation:** The future `export.xml`, derived Parquet tables, and evaluation report must reside exclusively inside gitignored `aegis-research/data_local/`.

---

## 3. Future Export Ingestion & Cutoff Integrity

1. **Hash & Provenance Recording:** Compute SHA-256 of the new `export.xml` locally (logged only in private `data_local/reports/`).
2. **Re-Ingest with Provenance:** Run `uv run python -m ml_research.cli ingest` to produce `cgm_raw.parquet`, `cgm_canonical.parquet`, `insulin.parquet`, `carbs.parquet`, and contextual wearable tables with `source_name`, `start_utc`, `end_utc`, and `creation_utc`.
3. **Strict Temporal Filter:** Evaluate **only** prediction cutoffs `t` strictly after `training_cutoff + embargo_gap` (minimum 24h embargo after the last training target horizon).
4. **Zero Refitting / Zero Retuning:** Models, scalers, imputers, conformal quantiles, and classification thresholds must be loaded read-only from the frozen `models_local/` manifests.

---

## 4. Mandatory Evaluation Matrix

Evaluate the frozen models across the primary realistic scenarios defined in `ml_research/availability.py`:

| Scenario ID | Assumption | Purpose |
| --- | --- | --- |
| `SCENARIO_C1_NEAR_RT` | CGM via direct sensor/companion (`creation_utc` or minimal delay); wearable/insulin subject to realistic HK delay | Primary prospective Phase 2 target |
| `SCENARIO_C2_MODERATE_DELAY` | Moderate HealthKit sync lag across contextual/insulin streams | Sensitivity to background iOS sync jitter |
| `SCENARIO_C3_DEXCOM_3H_EMBARGO` | 3-hour CGM embargo simulation | Stress test for delayed CGM availability |
| `SCENARIO_C4_INTERMITTENT_CTX` | Intermittent wearable/context dropouts | Robustness when watch/context is absent |

For each scenario and horizon (`5m`, `15m`, `30m`, `60m`), report (strictly in private `data_local/reports/`):
- **Point & Paired Skill:** MAE, RMSE, and paired moving-block bootstrap 95% CI vs `Persistence` and `RidgeAR`.
- **Uncertainty & Calibration:** PI90 empirical coverage, mean PI90 width, Winkler-90 interval score, CRPS, and selective risk-coverage curve.
- **Insulin Completeness:** Stratify by `InsulinHistoryState.COMPLETE` vs incomplete states (`ABSTAIN_INCOMPLETE_INSULIN_HISTORY`).
- **Pre-Onset Low-Glucose Detection:** Episode-matched sensitivity, >=15m pre-onset sensitivity, precision, AUROC, AUPRC, Brier, ECE, false-positive episodes/day, and median lead time (excluding cutoffs already `<70 mg/dL`).
- **Domain Shift & Subgroups:** Active exertion, post-workout recovery, overnight, post-meal, and controller regime stratification.

---

## 5. Gate 1C Pass Criteria

A frozen model family passes Gate 1C only if, on the unseen future export under `SCENARIO_C1_NEAR_RT` (with `InsulinHistoryState.COMPLETE` and prefix-invariant causal features):
1. Paired skill lower 95% CI bound vs `Persistence` and `RidgeAR` remains strictly positive at `30m` and `60m`.
2. PI90 empirical coverage remains within tolerance of nominal 90% without degenerate interval explosion.
3. No unmitigated regression occurs under `SCENARIO_C4_INTERMITTENT_CTX`.
4. All artifact integrity hashes (`artifact_hash`) and `prohibited_for_treatment: true` assertions pass verification.
