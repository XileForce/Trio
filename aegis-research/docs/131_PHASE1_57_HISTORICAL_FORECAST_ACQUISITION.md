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

## 3. Historical Forecast Retention & Export Availability (Section 3)

Read-only inspection of `Trio/Sources/Application/TrioApp.swift` (`lines 501, 504`) and `Trio/Sources/APS/Storage/DeterminationStorage.swift`:

- `OrefDetermination` is deleted after **`90` days** (`batchDeleteOlderThan(..., days: 90)`).
- `Forecast` (and its `ForecastValue` children) is deleted after **`2` days** (`batchDeleteOlderThan(..., days: 2)`).
- `SettingsExportStateModel` does not export `OrefDetermination`/`Forecast` history.
- Therefore, multi-week historical `predBGs` are only available if the owner uses **Nightscout** (`/api/v1/devicestatus.json`).

## 4. Actual Acquired Record Counts & Independent Eligibility (Section 4)

- **Nightscout `devicestatus.json` exports locally:** `0` (`UNAVAILABLE_NO_DEVICESTATUS_EXPORT`).
- **Independent glucose exports (`new_export_eval --mode check`, boundary `1796973600` = `2026-12-11T07:20:00Z`):** `status = READY_AWAITING_NEW_OBSERVATIONS`, `n_candidate_origins = 0`, `n_matured_60m_origins = 0` (`0.642s`).
- No active iPhone container or personal backup was accessed.

## 5. Targeted Regression Results

| Check | Outcome | Timing |
|---|---|---|
| `.venv/bin/ruff check` (Phase 1.56 & 1.57 files) | `All checks passed!` | — |
| Targeted `pytest` (`5` files, incl. `test_phase157_devicestatus_horizons.py`) | `17` passed, `0` failed, `1` LightGBM deprecation warning | `4.27s` |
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
