# Phase 1.16 — Glooko Ingestion, Context Expansion, and Feature Reassessment

**Branch:** `aegis`  
**Baseline:** `df9a54dc34175b2e084ab4be081247880ad0dad4`  
**Scope:** Offline observational research only. Existing Apple Health snapshots (`data_local/processed/`, `data_local/processed_v2/`) and `phase19_baseline_epoch` remain untouched.

---

## 1. Glooko Source Availability & Exclusion Locks

- **Exclusion Verification:** Added `glooko_export/`, `aegis-research/glooko_export/`, `apple_health_export/`, `aegis-research/apple_health_export/`, `aegis-research/data_local/`, and `aegis-research/models_local/` to root [`.gitignore`](file:///C:/Github/Trio/.gitignore) and `glooko_export/` to [`aegis-research/.gitignore`](file:///C:/Github/Trio/aegis-research/.gitignore).
- **Source Archive Status:** `BLOCKED_MISSING_SOURCE_ARCHIVE` — `export_Ryan_Aguiar_MASTER_2022-09-20_to_2026-11-27.zip` is not yet present in `glooko_export/` or `aegis-research/glooko_export/` on disk. Once placed, running `parse_glooko_zip()` and `build_apple_health_glooko_v1()` will ingest it immutably without modifying existing Apple Health snapshots.

## 2. Reusable Glooko Importer, Timestamp Aligner & `apple_health_glooko_v1`

Implemented in [`ml_research/phase116/glooko_ingest.py`](file:///C:/Github/Trio/aegis-research/ml_research/phase116/glooko_ingest.py) and verified on synthetic master archives in [`tests/test_phase116_glooko_ingest.py`](file:///C:/Github/Trio/aegis-research/tests/test_phase116_glooko_ingest.py):

- **Schema & Content-Addressed Caching:** Skips metadata preamble, validates headers, handles empty header-only CSVs, preserves missing/invalid numeric fields as `None` (never `0`), preserves raw rows (including exact duplicates) while reporting removed duplicate multiplicities, and preserves non-duplicate same-timestamp/device events. Caches parsed Parquet tables atomically by `(archive_sha256, PARSER_VERSION, SCHEMA_VERSION)`.
- **Timestamp Alignment (`align_glooko_timestamps`):** Evaluates candidate IANA timezones (`ZoneInfo`) against overlapping Apple Health CGM segments via sorted `np.searchsorted` matching, masks DST fall-back ambiguous records (`fold=0 != fold=1`), and reports alignment confidence and residual timestamp differences.
- **Bolus, Basal & Daily-Total Semantics:** Separates observed `bolus` delivery from `scheduled_basal` (`is_schedule_proxy_only=True` when `Insulin Delivered (U)` is empty), `basal_suspend` events, and `daily_totals` reconciliation (`complete_bolus_days`, `partial_bolus_days`, `conflicting_days`, plus `missing_insulin_gaps` detection without ever imputing missing insulin as `0`).
- **Cross-Source Reconciliation (`build_apple_health_glooko_v1`):** Outputs separately versioned `apple_health_glooko_v1` (`cgm.parquet`, `insulin_unified.parquet`, `reconciliation_manifest.json`), preserving Apple Health CGM priority and one-to-one bolus deduplication (`reconcile_bolus_cross_source`).

## 3. Reassessment of the 27 Masked Hybrid Features

From `aegis-research/data_local/reports/phase111_hybrid_repair_private.json` (`ineligible_features: 27`), classification under Glooko source semantics:

| Feature Group | Count | Features | Phase 1.16 Classification | Rationale |
|---|---:|---|---|---|
| Observed Bolus | 4 | `bolus_u_30m`, `bolus_u_2h`, `bolus_u_6h`, `mins_since_last_bolus` | `NEWLY_SUPPORTED` | 8,830 positive `Normal` boluses in Glooko (subject to archive placement, causal alignment, and 90-day gap masking Mar 8–Jun 5, 2025). |
| Basal Delivery | 3 | `basal_u_30m`, `basal_u_2h`, `basal_u_6h` | `BLOCKED_BY_SOURCE_SEMANTICS` | All Glooko basal `Insulin Delivered (U)` fields are empty; scheduled rates/suspends are not observed automated Omnipod 5 delivery. |
| IOB & BGI / PKPD | 9 | `iob_u`, `insulin_activity_u_min`, `est_bgi_{5,15,30,60}m`, `est_pkpd_delta_{15,30,60}m` | `BLOCKED_BY_SOURCE_SEMANTICS` / `PARTIALLY_SUPPORTED` | Total IOB/BGI requires missing automated basal delivery; only bolus-only IOB component is observable. |
| Carbs & COB | 8 | `cob_g`, `carb_activity_g_min`, `carbs_g_{1,3,6}h`, `mins_since_last_carb` (6); `fat_g_3h`, `protein_g_3h` (2) | `PARTIALLY_SUPPORTED` (6) / `STILL_UNSUPPORTED` (2) | Only 168/8,830 boluses record positive carbs (0 does not mean no meal); `cgm_carbs_data_1.csv` & `food_data_1.csv` have 0 rows. |
| Manual Context | 3 | `manual_high_fat_meal_3h`, `manual_alcohol_6h`, `manual_illness_24h` | `STILL_UNSUPPORTED` | 0 rows in `Manual data/*.csv`. |

## 4. Management-Era Cohort Reconciliation & Future Experiment Proposal

- **Trio-Era Origin Counts (`3,128` vs `3,323`):** The `3,128`-origin count reflects the Phase 1.11/1.12 processed Trio-era evaluation slice prior to the updated export, whereas `3,323` reflects the `origins_utc >= trio_start_utc` (`cgm.source_name` containing `"Trio"`) subset within the `77,838`-origin historical holdout. Both denominators remain separately labeled.
- **Bounded Future Contextual Experiment Proposal (Not Executed in Phase 1.16):** Once `export_Ryan_Aguiar_MASTER_2022-09-20_to_2026-11-27.zip` is ingested and aligned, compare 3 matched arms on identical chronological partitions: (1) frozen `phase19_baseline_epoch` reference, (2) matched-architecture model with prior Apple Health context, (3) matched-architecture model adding only `NEWLY_SUPPORTED` observed bolus features (`bolus_u_30m/2h/6h`, `mins_since_last_bolus`) with explicit missingness/gap masks.
