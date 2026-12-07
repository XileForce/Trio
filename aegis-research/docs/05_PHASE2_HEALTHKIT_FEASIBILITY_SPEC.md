# Project Aegis — Phase 2 Read-Only HealthKit Availability Feasibility Specification

**Status:** Design specification only (Phase 2 iOS implementation is **NOT** authorized or started)  
**Scope:** Independent, standalone read-only telemetry app — **zero** live forecasts, **zero** treatment advice, **zero** Trio modifications

---

## 1. Objective

Offline Phase 1.1–1.3 analysis showed that Trio-written Apple Health CGM samples exhibit ~24h `creationDate - startDate` offsets due to a `UUID` vs `[String]` upload-flag predicate mismatch combined with `HKMetadataKeySyncVersion=1` upserts. Historical XML exports cannot distinguish *true first-arrival latency* from *subsequent overwrite timestamps*.

The sole purpose of a future Phase 2 feasibility study is to measure **real on-device HealthKit arrival latency, revision frequency, missingness, and background wake reliability** via an independent, read-only iOS telemetry app.

---

## 2. Hard Safety & Isolation Invariants

- **Standalone App Identifier & Container:** Must use a separate bundle ID and private App Group container; must never read or write Trio's Core Data store, App Group, or pump/CGM Bluetooth peripherals.
- **Read-Only HealthKit Authorization:** Request `HKHealthStore.requestAuthorization(toShare: [], read: [...])` with an **empty share set**.
- **No Forecasts or Clinical UI:** Must not render glucose predictions, hypoglycemia alerts, IOB/COB estimates, or dosing suggestions.

---

## 3. Telemetry Measurements

1. **CGM Event-to-Observation Delay (`bloodGlucose`):**
   - Subscribe via `HKObserverQuery` + `HKAnchoredObjectQuery` (`enableBackgroundDelivery(..., .immediate)`).
   - Record `(sample.uuid, sample.sourceRevision.source.bundleIdentifier, sample.startDate, sample.endDate, HKMetadataKeySyncIdentifier, HKMetadataKeySyncVersion, firstObservedAtUTC)` on the very first anchor delivery, plus subsequent revision events if the same `syncIdentifier` is re-delivered.
   - Compute `arrival_delay_sec = firstObservedAtUTC - startDate`.
2. **Insulin Record Availability Delay (`insulinDelivery`):**
   - Separate `HKInsulinDeliveryReason.basal` vs `.bolus`.
   - Measure `firstObservedAtUTC - endDate` (basal) and `firstObservedAtUTC - startDate` (bolus), plus whether bolus and basal streams arrive from identical or mismatched `sourceRevision` bundles.
3. **HealthKit Update & Revision Behavior:**
   - Log every `deletedObjects` anchor callback and every `syncIdentifier` replacement (`creationDate` delta vs `firstObservedAtUTC`) to quantify overwrite churn.
4. **Background Scheduling Limitations:**
   - Record `UIApplication.backgroundRefreshStatus`, `ProcessInfo.isLowPowerModeEnabled`, and the gap between `startDate` and background `HKObserverQuery` wakeups (`BGAppRefreshTask` / silent wake cadence) vs foreground app-open catch-up.
5. **Missing Observations & Correlated Dropouts:**
   - Track CGM inter-sample gaps (`> 6 min`) and Apple Watch wearable gaps (`heartRate`, `activeEnergyBurned`, `stepCount`) relative to wall-clock time.
6. **Resource & Battery Usage:**
   - Sample `ProcessInfo.thermalState`, `UIDevice.batteryLevel` deltas, and `MetricKit` (`MXMetricPayload` CPU/disk/memory) summaries over 24h windows.

---

## 4. Phase 2 Exit Gate

Before any on-device inference is ever considered in a later phase, the read-only study must demonstrate over a multi-week prospective window:
- Empirically measured `p50`/`p95` CGM and insulin arrival latencies.
- Quantified background wake reliability and battery impact (`< 1–2%` daily overhead).
- Alignment between measured live latencies and the Phase 1.3 `SCENARIO_C1_NEAR_RT` / `C2` / `C5` assumptions.
