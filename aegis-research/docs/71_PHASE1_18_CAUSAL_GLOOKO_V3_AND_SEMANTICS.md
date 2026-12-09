# Phase 1.18 — Causal Glooko v3 Overlay & Temporal Semantics

**Branch:** `aegis`  
**Reviewed baseline:** `c58a7cfb43099200ae99f71a137deb3725dce46a`  
**Status:** Offline observational research only; production Trio unchanged; `Gate 1C` pending.

## 1. Objective

Phase 1.17 introduced historical Glooko bolus context (`apple_health_glooko_v2`), but an audit identified three causal and provenance gaps:
1. Availability masking relied partly on `observed_bolus_calendar_days` (presence of a bolus anywhere in a calendar day), allowing future same-day boluses to influence earlier forecast origins.
2. Window inclusion and elapsed-time calculations both used `max(event_utc, available_utc)`, conflating physiological event timing with record availability timing.
3. Bolus timestamp conversion hardcoded `America/Los_Angeles` instead of binding to the segment-specific accepted timezone, and Glooko cache verification checked only table presence and row counts.

Phase 1.18 introduces a non-destructive versioned overlay (`apple_health_glooko_v3` in `aegis-research/ml_research/phase118/glooko_v3_causal.py`) while preserving `processed/`, `processed_v2/`, `processed_glooko_v1/`, and `processed_glooko_v2/`.

## 2. Causal Feature Semantics

In `compute_causal_bolus_features_v3()`:
- **Event vs. Availability Separation:**
  - Window inclusion requires `(t - win < event_utc <= t)` **and** `(available_utc + delay_sec <= t)`.
  - Elapsed time since the last recorded bolus (`bolus_mins_since_last`) is computed strictly from `event_utc` (`(t - event_utc) / 60.0`), not `available_utc`.
  - Both `delay_sec = 0` and `delay_sec = 300` sensitivity scenarios are preserved.
- **Causal Coverage Intervals:**
  - `_build_segment_coverage_intervals()` derives contiguous source-coverage intervals (`coverage_intervals_utc`) from aligned segment bounds rather than future same-day bolus presence.
  - A future bolus never alters earlier features or availability masks.
  - The known March 8 – June 5, 2025 Glooko insulin gap remains excluded/masked (`unknown` / unavailable).
- **Segment-Specific Timezone & DST Handling:**
  - `convert_naive_ts_with_segment_tz()` binds each bolus record to its aligned segment's `best_tz` (`ZoneInfo`), independent of host timezone.
  - Unaligned segments (`unaligned_segment`), DST fall-back ambiguous timestamps (`fold=0 != fold=1`, `dst_fallback_ambiguous`), and spring-forward nonexistent timestamps (`dst_spring_nonexistent`) are explicitly rejected and counted.
- **Content-Based Cache Integrity:**
  - `verify_glooko_cache_integrity_v3()` verifies required canonical tables, row counts, typed schemas, parser/source/alignment identities, and SHA-256 content hashes (`table_parquet_sha256`), invalidating the cache on same-row-count tampering.

## 3. Glooko v3 Build Summary

Building `data_local/processed_glooko_v3/` completed in `6.23s`:
- **Glooko boluses added:** `8,117` (unified bolus rows: `9,333`)
- **Causal coverage intervals:** `19`
- **Rejected bolus records:** `713` (`unaligned_segment`: `713`, `dst_fallback_ambiguous`: `0`, `dst_spring_nonexistent`: `0`)

## 4. Adversarial Verification

`aegis-research/tests/test_phase118_causal_bolus.py` (`4 passed`) verifies:
1. Future same-day boluses do not alter earlier origin features or availability masks.
2. Delayed historical boluses are excluded until `available_utc + delay_sec <= t`, while elapsed time uses `event_utc`.
3. Cross-midnight windows, DST spring-forward nonexistent timestamps, and DST fall-back ambiguous timestamps are handled deterministically across host timezones.
4. Same-row-count tampering of `bolus.parquet` is detected and rejected by `verify_glooko_cache_integrity_v3()`.
