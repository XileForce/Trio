# Specification — Phase 1: Offline Python ML Proof-of-Value

## Overview
Build the offline research ML pipeline in `aegis-research/ml_research/` on Windows + RTX 4060 GPU, validate end-to-end on synthetic data, and benchmark dual-cohort out-of-sample performance on untouched chronological holdouts before Gate 1.

## Functional Requirements
1. **Streaming Ingestion (`ingest.py`):**
   - Stream `export.xml` -> standardized Parquet tables (`cgm.parquet`, `insulin.parquet`, `meals.parquet`, `manual_context.parquet`, `wearables.parquet`, `workouts.parquet`, `ingestion_manifest.json`) under `data_local/processed/`.
   - Deduplicate physical CGM (`Loop > Trio > Dexcom G7 > Dexcom G6 > Other`) within `+-150s` using `event_utc` as default `available_utc` while preserving `hk_creation_utc`. Never zero-fill missing insulin.
2. **PK/PD Baseline & Bi-Temporal Causal Features (`pkpd.py`, `features.py`):**
   - Trio `ultra-rapid` (`Lyumjev`, `peak=55m`, `DIA=360m`) exponential IOB/activity + triangle COB + causal forward `est_BGI` / `est_pkpd_delta` fitted strictly on `train`.
   - Strict `event_utc <= t` and `available_utc <= t` with proportional truncation of active intervals (`workouts`, `basal`). 9 modular ablation groups.
   - Automated causal leakage `pytest` suite (`tests/test_causal_leakage.py`) asserting bit-for-bit identical features at `t`.
3. **Tracks A/B/C, Models, Conformal UQ & Evaluation (`targets.py`, `models.py`, `sequence_models.py`, `calibration.py`, `evaluation.py`, `manifest.py`, `cli.py`):**
   - Track A (`15m, 30m, 60m` direct vs. PK/PD-residual + 60m insulin confounding log), Track B (`5m, 15m` unexplained deviation), Track C (`60m, 120m, 240m` calibrated risk/drift + episode-clustered `<70` and `<54 mg/dL`).
   - Dual-cohort evaluation: Cohort 1 (17-day Closed-Loop Lyumjev) and Cohort 2 (4.1-year CGM + Apple Watch, including RTX 4060 `CausalTCN` challenger and strict `ABSTAIN_MISSING_REQUIRED_INSULIN` verification).
   - `30h` purge gaps, paired skill scores + moving-block bootstrap 95% CIs, split-conformal `90%` intervals, mandatory abstention, SHA-256 model manifests (`prohibited_for_treatment: true`), and `docs/01_BASELINE_AND_ML_BENCHMARK.md`.

## Out of Scope
- Any Swift/SwiftUI code, Core ML `.mlpackage` exports, or GitHub Actions workflows (Phase 2, gated on Gate 1).
