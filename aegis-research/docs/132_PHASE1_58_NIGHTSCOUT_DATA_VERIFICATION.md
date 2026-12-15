# Phase 1.58 — Actual Nightscout Data Verification

## 1. Actual Nightscout Export Verification

- Inspected `aegis-research/data_local/`: **no local Nightscout `devicestatus.json` export is currently present** (`NO_LOCAL_DEVICESTATUS_EXPORT`).
- No server URLs, API secrets, tokens, or private health records were stored in the repository.
- Once the owner exports a read-only Nightscout `devicestatus` snapshot into gitignored `aegis-research/data_local/nightscout_devicestatus.json` (e.g., via `curl -sS -H "api-secret: <SHA1_API_SECRET>" "<NIGHTSCOUT_URL>/api/v1/devicestatus.json?find[created_at][\$gte]=2026-12-13T00:00:00Z&count=10000" -o aegis-research/data_local/nightscout_devicestatus.json`), aggregate verification runs offline via:
  `cd aegis-research && PYTHONPATH=. .venv/bin/python -m ml_research.phase147.trio_devicestatus_import --input data_local/nightscout_devicestatus.json --requested-count 10000`

## 2. Available Prediction Families & Horizons

- `trio_devicestatus_import.py` parses `IOB`, `ZT`, `COB`, and `UAM` separately into `48`-step (`+5m..+240m`) arrays (`index0_t0_index1_5m`), and `summarize_devicestatus_coverage` reports `per_family_horizon_steps` (`n_origins`, `min_steps`, `median_steps`, `max_steps`) and `upload_delay_sec` (`min`, `median`, `max`) without inspecting outcome accuracy.

## 3. Actual Backfill Coverage

- Trio's `NightscoutManager.determinationUploadController` (`deliverAt >= Date.oneDayAgo AND isUploadedToNS == false`) limits backfill upon initial Nightscout setup (`2026-12-14`) to at most **24 hours** (`~2026-12-13` onward), consistent with Trio's 2-day CoreData `Forecast` retention. Actual exported counts remain `0` pending owner export.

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
| Targeted `pytest` (`6` files, incl. `test_phase158_nightscout_verification.py`) | `20` passed, `0` failed, `1` LightGBM deprecation warning | `4.23s` |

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
Evaluation data status: BLOCKED_AWAITING_OWNER_NIGHTSCOUT_AND_HEALTH_EXPORTS
```
