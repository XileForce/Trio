# Phase 1.58 — Actual Nightscout Data Verification

## 1. Actual Nightscout Export Verification (Amended with Real Export)

Validated all three owner-exported files in gitignored `aegis-research/data_local/` (`devicestatus.json`, `entries.json`, `treatments.json`) using `ml_research.phase147.trio_devicestatus_import` (aggregate counts only; zero raw values or credentials committed; zero forecasting outcomes scored):

- **`devicestatus.json` (`265` records, Trio version `1.0.2`):**
  - `quarantined_top_level_state_records = 265` (top-level `openaps.iob` and `pump` fields quarantined/ignored so backfilled upload-time state never leaks into historical origins).
  - **`suggested`:** `263` unique post-boundary origins (`2` identical duplicates removed), `0` upload-fallback origins, `259` backfilled (`upload_delay > 300s`, min `1s`, median `40,578s`, max `83,126s`), `2026-12-14T03:26:08Z` to `2026-12-15T02:31:19Z` (`0.962` days, `5` occupied & `5` eligible 6h blocks).
  - **`enacted`:** `263` unique post-boundary origins (`2` identical duplicates removed), `0` upload-fallback origins, `260` backfilled (`upload_delay > 300s`, min `2s`, median `40,884s`, max `83,125s`), `2026-12-14T03:26:09Z` to `2026-12-15T02:26:05Z` (`0.958` days, `5` occupied & `5` eligible 6h blocks).
- **`entries.json`:** `278` total records, `278` valid finite SGVs, `278` unique timestamps (`2026-12-14T02:21:00Z` to `2026-12-15T02:31:01Z`).
- **`treatments.json`:** `279` total records (`Temp Basal: 171`, `SMB: 103`, `Bolus: 1`, `Carb Correction: 2`, `Note: 2`), `2026-12-14T02:16:07Z` to `2026-12-15T02:36:04Z`.

## 2. Available Prediction Families & Horizons (Actual `devicestatus.json`)

| Determination Type | Family | Origins | Future Cells | Min Steps | Median Steps | Max Steps |
|---|---|---:|---:|---:|---:|---:|
| `suggested` | `IOB` | `263` | `10,562` | `12` | `44.0` | `47` |
| `suggested` | `ZT` | `263` | `5,162` | `6` | `17.0` | `47` |
| `suggested` | `COB` | `24` | `1,106` | `39` | `47.0` | `47` |
| `suggested` | `UAM` | `188` | `7,820` | `12` | `45.0` | `47` |
| `suggested` | **Total** | `263` | **`24,650`** | — | — | — |
| `enacted` | `IOB` | `263` | `10,593` | `12` | `44.0` | `47` |
| `enacted` | `ZT` | `263` | `5,129` | `6` | `17.0` | `47` |
| `enacted` | `COB` | `22` | `1,021` | `45` | `47.0` | `47` |
| `enacted` | `UAM` | `189` | `7,876` | `12` | `45.0` | `47` |
| `enacted` | **Total** | `263` | **`24,619`** | — | — | — |

## 3. Actual Backfill Coverage & Maturity Timeline

- Trio backfilled ~23 hours of determinations (`2026-12-14T03:26:08Z` / `2026-12-13 19:26:08 PST` onward), matching `NightscoutManager`'s `Date.oneDayAgo` window.
- Current span (`0.962` days, `5` 6h blocks) is below the `14`-day / `20`-block retrospective minimum (`earliest_14d_retro_iso = 2026-12-28T03:26:08Z`) and `28`-day / `50`-block prospective Gate 1C minimum (`earliest_28d_prosp_iso = 2027-01-11T03:26:08Z`).

## 4. Timestamp & Duplicate-Handling Corrections (`trio_devicestatus_import.py`)

- **Upload-fallback exclusion:** `align_trio_forecasts_for_evaluation` defaults to `exclude_upload_fallback=True`, excluding `upload_created_at_fallback` origins from primary paired evaluation (`excluded_upload_fallback_count` reported explicitly).
- **Earliest verifiable availability on deduplication:** Identical `(determination_type, origin_utc)` duplicates retain `min(upload_utc)` regardless of record order.
- **Exact original timestamps:** Non-5-minute-aligned timestamps (e.g., `:37s`) are preserved without silent rounding; `max_lag_sec=0` enforces exact origin matching.
- **Eligible vs occupied 6h blocks:** `summarize_devicestatus_coverage` separates `n_blocks_6h` (all occupied 6h blocks) from `n_eligible_blocks_6h` (blocks with non-fallback timestamps and `>= 1` finite prediction step).
- **Pagination completeness:** Added `check_devicestatus_pagination(records, requested_count=...)` flagging `possibly_truncated = True` when `record_count >= requested_count`.

## 5. Remaining Data Gaps

- Nightscout `devicestatus` does **not** supply the Apple Health wearables (`HeartRate`, `ActiveEnergyBurned`, `StepCount`, `AppleExerciseTime`, `HeartRateVariabilitySDNN`, `RestingHeartRate`, `SleepAnalysis`), workouts, or full historical CGM context required by Aegis's `47` native tabular features and `19` contextual LSTM channels.
- An owner-authorized Apple Health `export.xml` covering the same post-`1796973600` window remains required for Aegis evaluation (`new_export_eval --export-xml <path> --mode check`). Nightscout insulin records are not substituted without semantic equivalence verification.

## 6. Earliest Defensible Evaluation & Prospective Requirements

- **Originally recorded Trio forecasts vs Aegis:**
  - *Originally recorded Trio forecasts:* `devicestatus.json` `predBGs` timestamped at `creation_timestamp` / `deliver_at` before outcome realization.
  - *Retrospective Aegis replay:* Frozen Aegis models evaluated offline on matured post-`1796973600` Apple Health + Nightscout windows (`>= 14` elapsed days and `>= 20` nonoverlapping 6h blocks -> earliest **2026-12-27 to 2026-12-28 UTC**).
  - *Prospective Aegis forecasts:* Requires generating and sealing predictions from authorized snapshots **before** outcomes become available (`>= 28` elapsed days and `>= 50` nonoverlapping 6h blocks -> earliest **2027-01-10 to 2027-01-11 UTC** under `phase120a_eval_protocol_v1`). Nightscout setup alone does not start Aegis's prospective evaluation clock.

## 7. Targeted Test Results & Runtimes

| Check | Outcome | Timing |
|---|---|---|
| `.venv/bin/ruff check` (Phase 1.58 files) | `All checks passed!` | — |
| `trio_devicestatus_import` + `entries`/`treatments` check | `265` devicestatus (`263`/`263` origins), `278` entries, `279` treatments | `< 1s` |
| Targeted `pytest` (`6` files, incl. top-level leakage quarantine) | `21` passed, `0` failed, `1` LightGBM deprecation warning | `4.09s` |

## 8. Dispositions

```text
Portfolio: RETAINED
Candidates: FROZEN
Training: NONE
Recalibration: NONE
Model promotion: NONE
Production modifications: NONE
Personalized mobile deployment: NONE
Gate 1C: PROSPECTIVE_VALIDATION_PENDING
Live observation: NOT_AUTHORIZED
Treatment: PROHIBITED
Evaluation data status: ACCUMULATING_0_96_DAYS_AWAITING_14D_RETRO_MATURITY
```
