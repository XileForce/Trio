# Phase 1.11 — Real Research Pipeline Integration & Workload Benchmark

**Status:** Completed (Offline Research Only)  
**Branch:** `aegis`  
**Baseline Commit:** `cf0569ca3b908640b9329f50cbbf25dba56e493f`  
**Retained Portfolio:** `phase19_baseline_epoch` (unchanged; `Gate 1C` pending; treatment prohibited)

---

## 1. Real Stage Graph Integration
- **Module:** [real_stages.py](file:///C:/Github/Trio/aegis-research/ml_research/phase110/real_stages.py), [stages.py](file:///C:/Github/Trio/aegis-research/ml_research/phase110/stages.py), [cli.py](file:///C:/Github/Trio/aegis-research/ml_research/phase110/cli.py)
- Connected all 11 research stages (`source_snapshot`, `causal_prep`, `features_sequences`, `partitions`, `training.{incumbent,challenger}`, `predictions.{incumbent,challenger}`, `ensemble`, `calibration`, `evaluation.{metrics,report}`, `acceptance`) to real artifact generation, `PredictionCache`, `ScoreWorkspace`, Markdown reporting, and `execute_gate1a()`.
- **Mode Separation:** `StageGraph(..., mode="research")` explicitly rejects metadata-only hooks (`{"stage": ..., "slot": ...}`) and requires declared artifact paths + SHA-256 content hashes or `content_sha256`.
- **Artifact & Dependency Verification:** `StageGraph.plan()` verifies on-disk existence and SHA-256 checksums of all declared slot artifacts before allowing `"reuse"`. Missing or corrupted artifacts invalidate the slot (`artifact_invalid`) and cascade downstream.
- **Dry-Run & Recovery:** `dry_run=True` never mutates `stage_graph.json` or invokes hooks. `resume=True` restarts cleanly from the first invalid stage.

## 2. Strict Prediction Cache Hardening
- **Module:** [prediction_cache.py](file:///C:/Github/Trio/aegis-research/ml_research/phase110/prediction_cache.py)
- Added validation in both `store()` and `_read_published()`:
  - Row count must equal `ordered_origins_count`.
  - Non-finite (`+/-inf`) values rejected; `NaN` rejected unless `allow_missing=True` (in which case median and all quantile slices must share identical missingness masks).
  - Monotonic quantile ordering enforced (`q[..., i] <= q[..., i+1]`).
  - Median consistency with `0.5` quantile enforced unless `median_is_calibrated_point=True` is explicitly declared in `PredictionIdentity`.

## 3. LSTM Execution Optimization
- **Modules:** [normalized.py](file:///C:/Github/Trio/aegis-research/ml_research/phase110/normalized.py), [wave3_train.py](file:///C:/Github/Trio/aegis-research/ml_research/phase19/wave3_train.py)
- Added dense `0..N-1` fast-path indexing in `PackedRows.take()` (bypassing `np.searchsorted` when dense).
- Eliminated per-batch CPU-GPU synchronization (`float(loss.detach())`) inside `_run_loop()` and `_validate()` by accumulating on GPU and syncing once per epoch/validation pass, and configured 4-slot `TransferPool` double-buffering (`slot_base=(step_idx % 2) * 2`) while preserving exact optimizer semantics, batch size, convergence criteria, and precision.

## 4. Measured Synthetic Real-Graph Workload Timings
*(4,096-row, 48-step synthetic research workload; `phase19_baseline_epoch` untouched)*

| Workload | Wall Time (s) | Stages Executed | Train Calls (Inc / Ch) | Predict Calls | Cache Hits |
| --- | ---: | --- | --- | --- | ---: |
| Cold full run | 0.1586 | All 9 non-acceptance | 1 / 1 | 0 (2 misses -> cached) | 2 |
| Report-only edit | 0.0249 | `evaluation` (report) | 0 / 0 | 0 | 0 |
| Metric-only edit | 0.0342 | `evaluation` (metrics, report) | 0 / 0 | 0 | 0 |
| Challenger-only edit | 0.0810 | `training`..`evaluation` | 0 / 1 | 0 | 1 |
| Warm unchanged | 0.0179 | `[]` | 0 / 0 | 0 | 0 |
| Interrupted recovery (deleted `ensemble.npz`) | verified | `ensemble`, `calibration`, `evaluation` | 0 / 0 | 0 | 0 |
