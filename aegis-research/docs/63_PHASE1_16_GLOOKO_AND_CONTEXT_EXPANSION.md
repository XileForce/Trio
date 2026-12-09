# Phase 1.16 — Glooko Ingestion, Context Expansion, and Feature Reassessment

**Branch:** `aegis`  
**Status:** `PROCESSED` (`glooko_export/` ingested immutably -> `data_local/processed_glooko_v1/`, `apple_health_glooko_v1`)  
**Scope:** Offline observational research only. Existing Apple Health snapshots (`data_local/processed/`, `data_local/processed_v2/`) and `phase19_baseline_epoch` remain untouched.

---

## 1. Glooko Source Inventory & Anomaly Audit (`glooko_export/`)

Exclusions for `glooko_export/`, `apple_health_export/`, `data_local/`, and `models_local/` are verified in root [`.gitignore`](file:///C:/Github/Trio/.gitignore) and [`aegis-research/.gitignore`](file:///C:/Github/Trio/aegis-research/.gitignore).

| File | Raw Rows | Canonical Rows | Exact Duplicates Removed | Same-TS Additional Rows |
|---|---:|---:|---:|---:|
| `cgm_data_1.csv` | 407,767 | 407,756 | 11 | 776 |
| `Insulin data/bolus_data_1.csv` | 8,830 | 8,830 | 0 | 8 |
| `Insulin data/basal_data_1.csv` | 1,619 | 1,619 | 0 | 34 |
| `Insulin data/insulin_data_1.csv` | 913 | 913 | 0 | 0 |
| `alarms_data_1.csv` | 2,072 | 1,724 | 348 | 26 |
| `bg_data_1.csv` | 90 | 90 | 0 | 0 |
| `cgm_carbs_data_1.csv` + 5 `Manual data/*.csv` | 0 | 0 | 0 | 0 |

- **Calendar Coverage & Semantics:** CGM spans `1,466` days; bolus spans `915` days (`8,830` `Normal` positive boluses; `168` positive carb inputs; `8,662` zero/null carb inputs); basal spans `602` days (`1,336` `Scheduled` + `283` `Suspend`, all `Insulin Delivered (U)` fields empty -> marked `is_schedule_proxy_only = True`); daily totals span `913` days (`907` complete bolus days within `0.1 U`, `6` conflicting days).
- **Missing Insulin Gaps:** `548` CGM-only days with zero insulin records (including the 90-day gap Mar 8 – Jun 5, 2025); never imputed as zero.

## 2. Timestamp Alignment & Cross-Source Reconciliation (`apple_health_glooko_v1`)

Implemented in [`ml_research/phase116/glooko_ingest.py`](file:///C:/Github/Trio/aegis-research/ml_research/phase116/glooko_ingest.py):

- **Timezone Alignment (`align_glooko_timestamps`):** `best_tz = America/Los_Angeles` (`status = ALIGNED`), matching **`363,971 / 407,756` (`89.26%`)** of canonical Glooko CGM records against Apple Health CGM with `30.0s` median residual (1-minute Glooko rounding). `109` DST fall-back ambiguous CGM timestamps are masked (`-1`). Alternative TZ candidates (`America/Denver` `13.78%`, `America/Chicago` `9.42%`, `America/New_York` `7.32%`, `UTC` `6.26%`) are decisively rejected.
- **Cross-Source Bolus Enrichment:** Apple Health (`processed_v2`) contains `409,257` CGM and `3,942` insulin (`1,216` bolus + `2,726` basal). Glooko adds **`8,830`** non-overlapping pre-Trio boluses (`0` double-counted), expanding unified insulin records to **`12,772`** (`10,046` observed boluses, an **8.26x** increase).
- **Partition 6-Hour Bolus Context Coverage:**
  - `train` (`n = 243,082` origins): `0.00%` -> **`35.77%`** with a 6h observed Glooko bolus.
  - `cal` (`n = 86,572` origins): `0.00%` -> **`45.09%`** with a 6h observed Glooko bolus.
  - `holdout` (`n = 77,838` origins): **`72.60%`** with a 6h unified bolus (`67.71%` Glooko).

## 3. Reassessment of the 27 Masked Hybrid Features

| Feature Group | Count | Features | Phase 1.16 Classification | Rationale |
|---|---:|---|---|---|
| Observed Bolus | 4 | `bolus_u_30m`, `bolus_u_2h`, `bolus_u_6h`, `mins_since_last_bolus` | `NEWLY_SUPPORTED` | `8,830` Glooko boluses raise `train` 6h coverage from `0%` to `35.77%` (`45.09%` cal), with explicit gap masking. |
| Basal Delivery | 3 | `basal_u_30m`, `basal_u_2h`, `basal_u_6h` | `BLOCKED_BY_SOURCE_SEMANTICS` | All Glooko basal `Insulin Delivered (U)` fields are empty; scheduled rates/suspends are not observed automated Omnipod 5 delivery. |
| IOB & BGI / PKPD | 9 | `iob_u`, `insulin_activity_u_min`, `est_bgi_{5,15,30,60}m`, `est_pkpd_delta_{15,30,60}m` | `BLOCKED_BY_SOURCE_SEMANTICS` / `PARTIALLY_SUPPORTED` | Total IOB/BGI requires missing automated basal delivery; only bolus-only IOB component is observable. |
| Carbs & COB | 8 | `cob_g`, `carb_activity_g_min`, `carbs_g_{1,3,6}h`, `mins_since_last_carb` (6); `fat_g_3h`, `protein_g_3h` (2) | `PARTIALLY_SUPPORTED` (6) / `STILL_UNSUPPORTED` (2) | Only `168 / 8,830` boluses record positive carbs (`0` does not mean no meal); `cgm_carbs_data_1.csv` & `food_data_1.csv` have `0` rows. |
| Manual Context | 3 | `manual_high_fat_meal_3h`, `manual_alcohol_6h`, `manual_illness_24h` | `STILL_UNSUPPORTED` | `0` rows in `Manual data/*.csv`. |

## 4. Management-Era Reconciliation & Future Contextual Experiment Proposal

- **Trio-Era Origin Counts (`3,128` vs `3,323`):** `3,128` reflects the Phase 1.11/1.12 processed Trio-era slice prior to the updated export; `3,323` reflects `origins_utc >= trio_start_utc` inside the `77,838`-origin historical holdout.
- **Bounded Future Contextual Experiment Proposal (Not Executed in Phase 1.16):** Compare 3 matched arms on identical chronological partitions: (1) frozen `phase19_baseline_epoch` reference, (2) matched-architecture model with prior Apple Health context, (3) matched-architecture model adding only the `4` `NEWLY_SUPPORTED` observed bolus features (`bolus_u_30m/2h/6h`, `mins_since_last_bolus`) with explicit missingness/gap masks.
