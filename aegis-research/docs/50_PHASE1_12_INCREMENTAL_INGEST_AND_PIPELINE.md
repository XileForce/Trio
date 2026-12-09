# Phase 1.12 — Incremental Ingestion, Reconciliation & Real Pipeline Integration

**Status:** Completed (Offline Observational Research Only)  
**Branch:** `aegis`  
**Baseline Commit:** `3a328d73a4639b5409e24943838fb9046f1bb8c8`  
**Retained Champion:** `phase19_baseline_epoch` (unchanged; `Gate 1C` pending; treatment prohibited)

---

## 1. Immutable Source Snapshots & Incremental Ingestion
- **Module:** [incremental_ingest.py](file:///C:/Github/Trio/aegis-research/ml_research/phase112/incremental_ingest.py)
- Preserves previous exports and processed snapshots (`data_local/processed/`) without overwriting.
- Streams the updated export once (`lxml.etree.iterparse`), canonicalizes timestamps/units/sources via `ml_research.ingest.ingest_export`, and reconciles all 6 tables (`cgm_raw`, `cgm`, `insulin`, `meals`, `wearables`, `workouts`) by composite key + content digest into `new`, `unchanged`, `modified`, `missing_from_new_export` (never assumed confirmed deletion), and `duplicate_keys_in_new`.
- Computes causal affected-window invalidation separately for input feature families (`cgm_history`/`context_288`: 24h, `insulin_history`: 8h, `meals_history`: 6h, `wearables_history`: 48h, `workouts_history`: 7d) and outcome labels (`[min_cgm - 4h, max_cgm]`).
- Atomic staging + rename ensures interrupted runs never corrupt existing processed snapshots.
- **Processed Updated Export:** `C:\Github\Trio\apple_health_export\export.xml` reconciled in `44.01s` into `aegis-research/data_local/processed_v2/`. Detailed personal counts and invalidation bounds remain local in `data_local/reports/phase112_dataset_growth_private.json`.
- **Parity Verified:** [test_phase112_wave1_incremental.py](file:///C:/Github/Trio/aegis-research/tests/test_phase112_wave1_incremental.py) verifies exact Polars/Parquet equality against clean `ingest_export()` across identical re-export, out-of-order append, duplicates, historical corrections, late insulin/meals, timezone shifts, missing records, and simulated crash recovery.

## 2. Actual Personalized Research Pipeline Integration
- **Synthetic Harness Separated:** [real_stages.py](file:///C:/Github/Trio/aegis-research/ml_research/phase110/real_stages.py) now fails closed if given a `source_dir`, labels itself `synthetic_integration_harness`, and replaces `np.roll()` target wrapping with `NaN` for out-of-bounds future steps.
- **Real Personalized Adapter:** [real_pipeline.py](file:///C:/Github/Trio/aegis-research/ml_research/phase112/real_pipeline.py) wires `StageGraph(mode="research")` to real processed Parquet tables (`load_processed_tables`), `trajectory_targets` alignment, 72-feature LightGBM preprocessing, context-288 LSTM windows, sealed `phase19_baseline_epoch` verification (`verify_sealed_epoch` via `hash_tree`), zero-retraining inference (`load_baseline_portfolio`), strict `PredictionCache`, and matched-cell evaluation (`score_forecast_matrix`).
- **Reusable Workflow CLI:** [cli.py](file:///C:/Github/Trio/aegis-research/ml_research/phase112/cli.py) exposes `ingest` (`--xml`, `--out`, `--prev-processed`, `--prev-xml`, `--dry-run`) and `evaluate-frozen` (`--root`, `--processed`, `--epoch`, `--resume`, `--acceptance`).
