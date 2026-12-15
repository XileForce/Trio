# Phase 1.57 — Historical Forecast Acquisition & Import Corrections

## 1. Verified Native Prediction Horizon Convention (Section 2)

Read-only inspection of `Trio/Sources/APS/OpenAPSSwift/Forecasts/ForecastGenerator+Forecasts.swift` (`lines 14, 33, 40, 57`) established:

- `var result = [startingGlucose]` — **array index `0` in `predBGs` (`IOB`, `ZT`, `COB`, `UAM`) is `t + 0 min` (current/starting glucose)**, not the first future prediction.
- Each subsequent element `index k >= 1` represents `t + 5 * k min` (`+5m`, `+10m`, ..., up to `47` future steps if `result.count < 48`), and `ForecastGenerator.trimFlatTails(clampedResult, lookback: 13)` may truncate trailing flat tails.

## 2. Importer Corrections (`trio_devicestatus_import.py`)

- **5-minute horizon mapping (`index0_t0_index1_5m`):** Extracted `predBGs[family][0]` separately as `t0_curve_bg`, and mapped `predBGs[family][1:]` to Aegis's `+5m..+240m` 48-step output grid, leaving truncated/absent horizons as `NaN`.
- **Separate `enacted` and `suggested` retention:** Retained `by_determination_type["enacted"]` and `by_determination_type["suggested"]` independently rather than coalescing them.
- **Explicit timestamp provenance:** Preserved `creation_utc` (`timestamp`), `deliver_at_utc` (`deliverAt`), and `upload_utc` (`created_at`) separately, classifying `timestamp_source` (`creation_timestamp`, `deliver_at`, or explicit `upload_created_at_fallback`).
- **Per-record metadata & deduplication:** Retained `device`, `openaps.version`, and `origin_bg` locally; safely deduplicated identical `(determination_type, origin_utc)` records (`deduplicated_count`); rejected conflicting records, missing-timezone timestamps, empty/non-numeric curves, and nonfinite values.
- **Exact origin matching default:** `align_trio_forecasts_for_evaluation` defaults to `max_lag_sec = 0` and records explicit `lag_sec` and `matched_source_origins_utc` when lagged matching is requested.

## 3. Historical Forecast Retention, Nightscout Backfill & Export Availability (Section 3 + Owner Update)

Read-only inspection of `Trio/Sources/Application/TrioApp.swift` (`lines 501, 504`), `Trio/Sources/APS/Storage/DeterminationStorage.swift`, and `Trio/Sources/Services/Network/Nightscout/NightscoutManager.swift` (`lines 118–126`):

- `OrefDetermination` is deleted after **`90` days** (`batchDeleteOlderThan(..., days: 90)`).
- `Forecast` (and its `ForecastValue` children) is deleted after **`2` days** (`batchDeleteOlderThan(..., days: 2)`).
- `NightscoutManager.determinationUploadController` filters `deliverAt >= Date.oneDayAgo AND isUploadedToNS == false`. Therefore, when Nightscout was configured on **December 14, 2026**, Trio could upload at most the preceding **24 hours** of unuploaded determinations (`~Dec 13–14, 2026`), not multi-week pre-setup history.
- `SettingsExportStateModel` does not export `OrefDetermination`/`Forecast` history. Multi-week historical `predBGs` are therefore retained in **Nightscout** (`/api/v1/devicestatus.json`) going forward from setup.

## 4. Actual Acquired Record Counts, Coverage & Earliest Maturity Dates

- **Nightscout `devicestatus.json` exports locally:** `0` (`NO_LOCAL_DEVICESTATUS_EXPORT` in `aegis-research/data_local/`).
- **Independent glucose exports (`new_export_eval --mode check`, boundary `1796973600` = `2026-12-11T07:20:00Z`):** `status = READY_AWAITING_NEW_OBSERVATIONS`, `n_candidate_origins = 0`, `n_matured_60m_origins = 0`.
- **Projected earliest paired evaluation dates (from Nightscout setup on `2026-12-14`, accounting for up to 24h backfill to `2026-12-13`):**
  - **14-day paired retrospective evaluation (`>= 20` nonoverlapping 6h blocks):** earliest `2026-12-27` to `2026-12-28` UTC.
  - **28-day paired prospective Gate 1C (`>= 50` nonoverlapping 6h blocks):** earliest `2027-01-10` to `2027-01-11` UTC.
- **Read-only Nightscout export instructions (owner local terminal, keep URL/tokens out of Git):**
  1. Export read-only `devicestatus` records for the post-`2026-12-13` window using your Nightscout API (e.g., `curl -sS -H "api-secret: <SHA1_API_SECRET>" "<NIGHTSCOUT_URL>/api/v1/devicestatus.json?find[created_at][\$gte]=2026-12-13T00:00:00Z&count=10000" -o aegis-research/data_local/nightscout_devicestatus.json`).
  2. Verify coverage & available families locally (no raw health values printed):
     `cd aegis-research && PYTHONPATH=. .venv/bin/python -m ml_research.phase147.trio_devicestatus_import --input data_local/nightscout_devicestatus.json`

## 5. Targeted Regression Results

| Check | Outcome | Timing |
|---|---|---|
| `.venv/bin/ruff check` (Phase 1.56 & 1.57 files) | `All checks passed!` | — |
| Targeted `pytest` (`5` files, incl. `summarize_devicestatus_coverage`) | `18` passed, `0` failed, `1` LightGBM deprecation warning | `4.34s` |
| `new_export_eval --mode check` | `READY_AWAITING_NEW_OBSERVATIONS` (`0` origins) | `0.642s` |

## 6. Remaining Owner Actions

1. Accumulate `>= 14` elapsed days (`>= 20` nonoverlapping 6h blocks) of post-`1796973600` glucose/context data (or `>= 28` days / `>= 50` blocks for Gate 1C) and export Apple Health `export.xml` to gitignored local storage.
2. Export Nightscout `devicestatus.json` covering the same window into gitignored local storage if native Trio forecast comparison is desired.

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
```
