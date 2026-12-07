# Project Aegis — Empirical HealthKit Feasibility Study Protocol (Track 1.4O)

**Status:** Protocol specification only — **DO NOT INITIATE** without explicit owner authorization  
**Instrument:** Standalone `Aegis Research` read-only telemetry app (`TELEMETRY_ONLY`)

---

## 1. Purpose

Measure real-world on-device HealthKit arrival latency, revision frequency, background wake cadence, missingness, and resource overhead to validate whether Phase 1.4 simulated availability scenarios (`C1_NEAR_RT`, `C2`, `C4`, `C5`) match live iPhone Duo behavior.

## 2. Study Separation Rules

1. **Backfill vs Live Observations:** Initial anchored query results (`priorAnchor == nil`) are tagged `isHistoricalBackfill = true` and excluded from live arrival-latency distributions.
2. **Immutable First-Observation Timestamps:** `firstObservedUTC` is written once on first delivery of a `syncIdentifier`/`UUID` and never overwritten when Trio or Apple Health upserts the same sample (`revisionCount += 1`).
3. **Metrics Collected:**
   - CGM `firstObservedUTC - startTimestampUTC` (`p50`, `p90`, `p95`, `p99`)
   - Basal & bolus insulin `firstObservedUTC - endTimestampUTC` / `startTimestampUTC`
   - Wearable (`heartRate`, `activeEnergy`, `stepCount`, `workouts`, `sleep`) arrival delays
   - Background `HKObserverQuery` wake intervals vs foreground catch-up
   - Missing sample rates, `protectedDataAvailable` lockouts, and battery/CPU overhead

## 3. Decision Criteria

Compare empirical `p50`/`p95` latencies against `C1_NEAR_RT` (`60s` CGM / `300s` wearable) and `C2_MODERATE_DELAY` (`300s` CGM / `900s` wearable) over a multi-week observation window before considering any future isolated shadow-inference phase.
