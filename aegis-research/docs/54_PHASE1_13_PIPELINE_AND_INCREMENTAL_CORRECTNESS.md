# Phase 1.13 — Pipeline, Epoch, Component Cache & Incremental Correctness

**Status:** Completed (Offline Observational Research Only)

---

## 1. Wave 2 — Closed Pipeline Correctness Gaps
- **Verified Content Identities ([real_pipeline.py](file:///C:/Github/Trio/aegis-research/ml_research/phase112/real_pipeline.py)):**
  - `build_personalized_graph()` binds `config["snapshot"]["table_hashes"]`, `config["incumbent"]["epoch_sha256"]`, `config["predictions"]["preprocessing_id"]`, and `config["predictions"]["dependency_versions"]` (`python`, `numpy`, `polars`, `pyarrow`, `lightgbm`, `scikit-learn`, `torch`) before `StageGraph.plan()`. Any source or weight change at an unchanged path invalidates dependent stages.
  - Run-scoped `_tables_cache` and `_side_cache` eliminate redundant Parquet/model reloads within one run.
- **Fail-Closed Sealed Epoch Verification (`verify_sealed_epoch`):**
  - Fails closed (`EpochContractError`) on missing/malformed `freeze_manifest.json`, missing/empty `files`, mismatched `epoch_id` / `retained_portfolio` / `prohibited_for_treatment`, missing required files, `context_length != 288`, `hash_tree` mismatch, or mismatch against pinned `BROAD_GRAPH_SHA256`, `RECENT_GRAPH_SHA256`, `LSTM_FILE_SHA256`, `BLEND_SHA256` for `actual_personalized` epochs.
- **Component-Level Strict `PredictionCache`:**
  - Every component (`broad`, `recent`, `parent`, `lstm`, `ensemble`) is stored and verified individually in `PredictionCache` and declared in `predictions.incumbent["artifacts"]`. Deleted or corrupted component bundles trigger targeted recovery without stale-cache mixing.
- **Dedicated Short-Horizon LightGBM:**
  - Integrated `C1_NEAR_RT_30m_LightGBM` and `C1_NEAR_RT_60m_LightGBM` (`_evaluate_short_horizon_bundles`), scored strictly on their emitted horizons (`30m` step 5, `60m` step 11).
- **Acceptance Semantics:**
  - `_stage_acceptance` binds `git_commit`, `source_table_hashes`, and `epoch_sha256` and raises `RuntimeError` if `overall_status != "PASS"`.

## 2. Wave 3 — Snapshot Reconciliation & Affected-Origin Reuse
- **All-Field Reconciliation ([incremental_ingest.py](file:///C:/Github/Trio/aegis-research/ml_research/phase112/incremental_ingest.py)):**
  - Compares all non-key columns with explicit `null` and `NaN` equality, detects `conflicting_key_collisions`, and verifies `table_hashes`, `config_sig`, and `manual_sha256` before identical-export fast-path reuse.
- **Conservative Affected-Origin Reuse:**
  - `classify_affected_origins()` and `incremental_reuse_arrays()` separate input-affected origins from outcome-affected origins and fall back conservatively when cumulative features are present. Exact parity verified in [test_phase113_reliability_and_intelligence.py](file:///C:/Github/Trio/aegis-research/tests/test_phase113_reliability_and_intelligence.py).
