# Project Aegis v3.0 — Phase 1.2 Public Methodology & Engineering Summary

**Branch:** `aegis` (`XileForce/Trio`)  
**Phase:** Phase 1.2 (Scientific Validity, Data Integrity & Model Optimization)  
**Operating Mode:** Offline observational research only (`prohibited_for_treatment: true`)  
**Production Trio / Workflow Changes:** None (`0` files modified in `Trio/`, `LoopKit/`, or `.github/workflows/`)

---

## 1. Overview & Privacy Separation

Phase 1.2 upgrades Project Aegis from a Phase 1.0/1.1 prototype into a causally hardened, reproducible, privacy-enforced offline research pipeline:

- **Private-by-Default Outputs:** All personal-data-derived reports, caches, manifests, and trained weights reside exclusively inside gitignored `data_local/` and `models_local/` (`ml_research/privacy.py` enforces `assert_private_output_path` at runtime).
- **Pre-Commit Enforcement:** `scripts/pre_commit_privacy_check.py` (wired into `.git/hooks/pre-commit`) scans staged files and diffs for forbidden binary/tabular extensions, `data_local/` or `models_local/` paths, and personal-data-derived markers.
- **Public Documentation Scope:** Files under `docs/` (`02_*`, `03_*`, `04_*`) contain only architecture, methodology, schemas, protocols, and synthetic verification results.

---

## 2. Data Integrity, Causality & Availability Scenarios

### 2.1 Read-Only HealthKit 24-Hour Repeated-Write Verification
Read-only inspection of Trio's Swift source confirmed why Trio-written Apple Health CGM samples exhibit ~24h `creationDate - startDate` offsets:
- `GlucoseStored.id` is `UUID?`, whereas `HealthKitManager.updateGlucoseAsUploaded` casts `glucose.map(\.id) as NSArray` (`[String]`) in `NSPredicate(format: "id IN %@", ids)`, preventing `isUploadedToHealth` from flipping to `true` (`NightscoutManager.swift:990-992` shares the same pattern for `isUploadedToNS`, whereas `PumpEventStored.id` is `String?`).
- Combined with `HKMetadataKeySyncVersion = 1` upserts, HealthKit samples are replaced with a new `creationDate` on every 5-minute retry over the 24-hour query window (`Date.oneDayAgo`).

### 2.2 Dual CGM Tables & Point-in-Time Scenarios
Ingestion (`ml_research/ingest.py`) now preserves standardized provenance (`source_name`, `start_utc`, `end_utc`, `creation_utc`) and writes both `cgm_raw.parquet` and `cgm_canonical.parquet`. Feature construction (`ml_research/features.py` + `ml_research/availability.py`) resolves point-in-time CGM and contextual availability under explicit scenarios:

| Scenario ID | Description | Purpose |
| --- | --- | --- |
| `SCENARIO_A_ORACLE` | Idealized near-zero-delay `start_utc` availability | Retrospective upper bound only (non-deployable) |
| `SCENARIO_B_CONSERVATIVE_HK` | Strict historical Apple Health `creation_utc` availability | Exposes historical HealthKit export sync lag |
| `SCENARIO_C1_NEAR_RT` | Near-real-time CGM + realistic wearable/insulin delays | Primary prospective Phase 2 evaluation target |
| `SCENARIO_C2_MODERATE_DELAY` | Moderate HealthKit sync lag sensitivity check | Sync jitter robustness |
| `SCENARIO_C3_DEXCOM_3H_EMBARGO` | Simulated 3-hour CGM embargo | Delayed-CGM stress test |
| `SCENARIO_C4_INTERMITTENT_CTX` | Intermittent contextual/wearable dropout | Graceful degradation without watch/context |

Prefix invariance (`tests/test_prefix_invariance.py`) asserts bit-for-bit identical feature vectors at cutoff `t` when future records (`> t`) are truncated or mutated.

### 2.3 Insulin-History Completeness
`ml_research/insulin_quality.py` classifies insulin availability at every cutoff `t` into `InsulinHistoryState` (`COMPLETE`, `PARTIAL_RECENT_GAP`, `STALE_SYNC`, `MISSING`) by checking basal/bolus coverage, sync freshness, and gap thresholds over the preceding DIA window. Downstream PK/PD features (`ml_research/pkpd.py`) and selective abstention (`ml_research/calibration.py` via `ABSTAIN_INCOMPLETE_INSULIN_HISTORY`) explicitly gate on `COMPLETE` insulin history.

---

## 3. Modeling, Calibration & Evaluation Architecture

- **Standardized Feature Groups:** `STANDARD_FEATURE_GROUPS` organizes CGM history/dynamics, insulin/carb PK/PD, heart rate/activity, sleep, circadian time, HRV, and availability/quality flags cleanly for modular ablation.
- **Controller Regime Detection:** `ml_research/regimes.py` tags cutoffs across controller regimes (`open_loop_or_manual`, `trio_basal_smb`, `trio_mixed`, etc.) to measure domain shift.
- **Forecasting Model Zoo (`ml_research/models.py`, `ml_research/sequence_models.py`):**
  - Baselines: `Persistence`, `RidgeAR`, `BayesianRidge`
  - Gradient Boosted & Hybrid: `LightGBM`, `RecencyWeightedLightGBM`, `ResidualOverStatistical` (LightGBM residual over statistical base), `StackingEnsemble`
  - Neural Sequence: `CompactGRU` (PyTorch CUDA-accelerated `GRU` over causal 24-step sequences)
- **Uncertainty & Selective Prediction (`ml_research/uncertainty.py`, `ml_research/calibration.py`):** Split conformal prediction intervals (`PI90`), Winkler-90 interval score, CRPS, and selective risk-coverage curves comparing against *matched* baseline errors on the same accepted subset.
- **Pre-Onset Hypoglycemia Research (`ml_research/hypo_research.py`):** Strictly excludes cutoffs already `<70 mg/dL` and evaluates episode-matched metrics (new-onset vs recurrent episodes, `>=15m` pre-onset sensitivity, event precision, false-positive episodes/day, AUROC, AUPRC, Brier, ECE, and median lead time).
- **Zero-Pickle Artifacts (`ml_research/artifacts.py`, `ml_research/cache.py`):** Non-pickle persistence (`LightGBM` `.txt`, `PyTorch` `.safetensors`, JSON linear/conformal parameters) validated against [`model_manifest_v2.schema.json`](file:///C:/Github/Trio/aegis-research/schemas/model_manifest_v2.schema.json), plus deterministic causal feature caching keyed by `(scenario, config_hash, feature_schema_hash)`.

---

## 4. Synthetic Verification Summary

All lint checks and synthetic unit/integration tests pass after final Phase 1.2 code edits:
- `uv run ruff check ml_research tests scripts` -> `All checks passed!`
- `uv run pytest --cov=ml_research --cov-report=term-missing` -> `42 passed` across synthetic ingestion, prefix invariance, causal leakage, insulin quality, PK/PD verification, episode-matched hypo scoring, uncertainty/validation, zero-pickle artifacts/cache, privacy guards, and end-to-end Phase 1.2 synthetic benchmark (`92%` total statement coverage).
