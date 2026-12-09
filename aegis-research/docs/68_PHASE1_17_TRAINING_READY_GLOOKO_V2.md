# Phase 1.17 — Training-Ready Glooko Enrichment (`apple_health_glooko_v2`)

**Branch:** `aegis`  
**Enriched Snapshot:** `data_local/processed_glooko_v2/` (`apple_health_glooko_v2`)  
**Implementation:** [`ml_research/phase117/glooko_training_ready.py`](file:///C:/Github/Trio/aegis-research/ml_research/phase117/glooko_training_ready.py)

---

## 1. Cache Integrity & Segment-Level Timestamp Alignment Audit

- **Cache Integrity (`verify_glooko_cache_integrity`):** Verifies presence and exact row counts of all 5 canonical Glooko Parquet tables (`cgm`, `bolus`, `basal_scheduled`, `basal_suspend`, `daily_totals`) against `glooko_source_manifest.json`; missing canonical tables fail closed.
- **Segment-Level Audit (`audit_glooko_segments`, 30-day blocks, `min_match_frac = 0.50`, `min_segment_rows = 24`):**
  - Total segments: `50`
  - Aligned eligible segments: `47` (`1,376` eligible calendar days)
  - Low-confidence / low-sample refused segments: `3` (excluded from insulin enrichment)

## 2. Historical Availability Semantics & `apple_health_glooko_v2`

- Preserves `data_local/processed/`, `data_local/processed_v2/`, and `data_local/processed_glooko_v1/` untouched.
- Preserves all Apple Health Parquet tables (`cgm`, `insulin`, `meals`, `manual_context`, `wearables`, `workouts`) and Apple `start_utc`/`end_utc` semantics.
- Reconciles Glooko boluses strictly within aligned segments and non-ambiguous DST hours (`availability_class = "retrospective_event_time"`):
  - Apple Health boluses: `1,216`
  - Verified Glooko boluses added: `8,044` (`matched_apple = 0`; `786` raw Glooko boluses excluded due to refused segments/DST ambiguity)
  - Unified boluses: `9,260` across `875` credibly observed bolus days
  - Automated basal completeness: `PARTIAL_UNKNOWN_OMNIPOD5`

## 3. Vectorized Observed-Bolus Features & Explicit Availability Masks

Computed via `compute_observed_bolus_features()` (`0.129s` for `408,210` origins, zero `999.0` sentinels, missing-insulin gap days masked to `NaN` + `avail = 0.0`):
- `obs_bolus_u_30m`, `obs_bolus_u_2h`, `obs_bolus_u_6h`, `mins_since_last_obs_bolus`
- `obs_bolus_avail_30m`, `obs_bolus_avail_2h`, `obs_bolus_avail_6h`
- Supports prespecified availability-delay sensitivity (`delay_sec = 0` vs `300`).
