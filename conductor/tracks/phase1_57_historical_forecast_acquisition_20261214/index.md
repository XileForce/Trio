# Track: Phase 1.57 — Historical Forecast Acquisition & Import Corrections

- **Status:** Complete (Importer Corrected; Awaiting Owner Exports / New Observations)
- **Branch:** `aegis`
- **Baseline:** `1ad56a8ff74ba33ed509f111e1a48ee13622bdb0`
- **Report:** [131_PHASE1_57_HISTORICAL_FORECAST_ACQUISITION.md](../../../aegis-research/docs/131_PHASE1_57_HISTORICAL_FORECAST_ACQUISITION.md)

## Deliverables

- `aegis-research/ml_research/phase147/trio_devicestatus_import.py`: Corrected `index0_t0_index1_5m` horizon mapping, separate `enacted`/`suggested` buckets, explicit timestamp provenance (`creation_timestamp` / `deliver_at` / `upload_created_at_fallback`), safe deduplication, conflict rejection, and exact origin alignment (`max_lag_sec=0`).
- `aegis-research/tests/test_phase156_devicestatus_and_compat.py` & `aegis-research/tests/test_phase157_devicestatus_horizons.py`: Horizon alignment, suggested/enacted split, deduplication, and malformed-record tests.
- `aegis-research/docs/131_PHASE1_57_HISTORICAL_FORECAST_ACQUISITION.md`: Phase 1.57 report (including CoreData `2`-day `Forecast` vs `90`-day `OrefDetermination` retention findings).

## Verification

- `ruff check`: `All checks passed!`.
- Targeted `pytest` (`5` files): `18/18` passed (`4.34s`).
- Amended for Nightscout operational start (`2026-12-14`): verified `NightscoutManager` `Date.oneDayAgo` backfill limit, added `summarize_devicestatus_coverage` + CLI, and documented earliest paired maturity dates (`2026-12-27`/`28` retro, `2027-01-10`/`11` prosp).
- `new_export_eval --mode check`: `READY_AWAITING_NEW_OBSERVATIONS` (`0` candidate origins, `0.642s`).
