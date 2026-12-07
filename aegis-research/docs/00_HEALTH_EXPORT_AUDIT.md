# Phase 0 — Apple Health `export.xml` Streaming Audit

> **Privacy & Anonymization Notice:** Generated strictly via streaming `lxml.etree.iterparse`. Contains zero raw timestamps (`HH:MM:SS`), zero physiological rows, and scrubbed device owner names (`<Owner>'s ...`).

## 1. Streaming Scan Telemetry
- **Input file:** `export.xml` (1536.74 MB)
- **Elapsed runtime:** 27.69 s
- **Peak RSS memory:** 51.73 MB
- **Total `<Record>` elements:** 3,271,391
- **Total `<Workout>` elements:** 448
- **Distinct record types:** 47

## 2. Blood Glucose (`HKQuantityTypeIdentifierBloodGlucose`)
- **Total samples:** 412,596
- **Proposed Phase 1 Source Priority:** `Loop > Trio > Dexcom G7 > Dexcom G6`

| Source | Count | Units | Date Span | Active Days | Dups (<=30s) | Delay p50 (s) | Delay p95 (s) | % <=60s | % >=9000s |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dexcom G6 | 184,323 | mg/dL:184,323 | 2022-10-10 to 2024-09-11 | 651 | 418 | 10815.0 | 1198865.5 | 0.0% | 100.0% |
| Dexcom G7 | 225,014 | mg/dL:225,014 | 2024-09-11 to 2026-12-07 | 791 | 256 | 10807.0 | 10842.0 | 0.0% | 100.0% |
| Loop | 35 | mg/dL:35 | 2026-11-25 to 2026-11-26 | 2 | 0 | 6.0 | 16.9 | 100.0% | 0.0% |
| Trio | 3,224 | mg/dL:3,224 | 2026-11-25 to 2026-12-07 | 13 | 0 | 86107.0 | 86194.0 | 0.06% | 99.07% |

### 2.1 Cross-Source Overlap & Duplication
| Source A | Source B | Matched (+-60s) | Matched (+-150s) | Value Agree (<=1 mg/dL) | Overlap % (smaller) |
| --- | --- | ---: | ---: | ---: | ---: |
| Dexcom G6 | Dexcom G7 | 0 | 0 | 0 | 0.0% |
| Loop | Dexcom G6 | 0 | 0 | 0 | 0.0% |
| Trio | Dexcom G6 | 0 | 0 | 0 | 0.0% |
| Loop | Dexcom G7 | 35 | 35 | 35 | 100.0% |
| Trio | Dexcom G7 | 3,188 | 3,188 | 3,188 | 98.88% |
| Loop | Trio | 35 | 35 | 35 | 100.0% |

### 2.2 Merged Glucose Timeline Gaps
- `>15m`: 309 | `>30m`: 145 | `>2h`: 73 | `>6h`: 8 | `>24h`: 5 | Max gap: 1248.95 h

## 3. Insulin Delivery (`HKQuantityTypeIdentifierInsulinDelivery`)
- **Total samples:** 3,451
- **Reason breakdown (`HKMetadataKeyInsulinDeliveryReason`):** {'bolus (2)': 1048, 'basal (1)': 2403}
- **Observed metadata keys:** `HKExternalUUID, HKInsulinDeliveryReason, HKMetadataKeySyncIdentifier, HKMetadataKeySyncVersion, HasLoopKitOrigin, Trio Insulin Type, com.loopkit.InsulinKit.MetadataKeyAutomaticallyIssued, com.loopkit.InsulinKit.MetadataKeyInsulinType, com.loopkit.InsulinKit.MetadataKeyIsSuspend, com.loopkit.InsulinKit.MetadataKeyManuallyEntered, com.loopkit.InsulinKit.MetadataKeyProgrammedTempBasalRate, com.loopkit.InsulinKit.MetadataKeyScheduledBasalRate`
- **Insulin gaps:** `>2h`: 2 | `>6h`: 1 | `>24h`: 0 | Max gap: 16.03 h

| Source | Count | Units | Date Span | Active Days | Reasons | Dur p50 (s) | Delay p50 (s) | Delay p95 (s) |
| --- | ---: | --- | --- | ---: | --- | ---: | ---: | ---: |
| Loop | 804 | IU:804 | 2026-11-21 to 2026-11-26 | 6 | {'bolus (2)': 278, 'basal (1)': 526} | 16.0 | 299.0 | 1798.25 |
| Trio | 2,647 | IU:2,647 | 2026-11-26 to 2026-12-07 | 12 | {'basal (1)': 1877, 'bolus (2)': 770} | 300.0 | 589.0 | 1803.0 |

## 4. Carbohydrates & Nutrition
| Record Type | Source | Count | Units | Date Span | Active Days | Delay p50 (s) |
| --- | --- | ---: | --- | --- | ---: | ---: |
| `HKQuantityTypeIdentifierDietaryCarbohydrates` | Loop | 6 | g:6 | 2026-11-22 to 2026-11-25 | 4 | 28.5 |
| `HKQuantityTypeIdentifierDietaryCarbohydrates` | Trio | 19 | g:19 | 2026-11-26 to 2026-12-07 | 10 | 14.0 |

## 5. Wearable Context & Workouts
| Record Type | Source | Count | Units | Date Span | Active Days | Delay p50 (s) | Delay p95 (s) |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| `HKCategoryTypeIdentifierSleepAnalysis` | <Owner>'s Apple Watch | 45,067 | - | 2022-12-30 to 2026-12-07 | 1,425 | 18090.0 | 32857.7 |
| `HKCategoryTypeIdentifierSleepAnalysis` | <Owner>'s iPhone | 2,402 | - | 2022-11-10 to 2024-07-14 | 611 | 28295.0 | 35696.9 |
| `HKCategoryTypeIdentifierSleepAnalysis` | AutoSleep | 2,785 | - | 2023-01-09 to 2026-12-07 | 1,346 | 73217.0 | 80593.6 |
| `HKQuantityTypeIdentifierActiveEnergyBurned` | <Owner>'s Apple Watch | 615,714 | Cal:615,714 | 2017-01-06 to 2026-12-07 | 1,609 | 166.0 | 815.0 |
| `HKQuantityTypeIdentifierActiveEnergyBurned` | <Owner>'s iPhone | 2,374 | Cal:2,374 | 2022-09-27 to 2025-09-19 | 91 | 672.0 | 1745.0 |
| `HKQuantityTypeIdentifierActiveEnergyBurned` | Specialized | 47 | Cal:47 | 2025-06-05 to 2026-09-28 | 35 | 14614.0 | 1217554.0 |
| `HKQuantityTypeIdentifierAppleExerciseTime` | <Owner>'s Apple Watch | 41,987 | min:41,987 | 2017-01-06 to 2026-12-07 | 1,553 | 118.0 | 319.0 |
| `HKQuantityTypeIdentifierAppleExerciseTime` | <Owner>'s iPhone | 902 | min:902 | 2025-06-05 to 2026-09-11 | 29 | 3446.0 | 54909.5 |
| `HKQuantityTypeIdentifierBasalEnergyBurned` | <Owner>'s Apple Watch | 329,533 | Cal:329,533 | 2017-01-06 to 2026-12-07 | 1,629 | 904.0 | 1593.0 |
| `HKQuantityTypeIdentifierBasalEnergyBurned` | <Owner>'s iPhone | 4,833 | Cal:4,833 | 2022-09-27 to 2025-09-19 | 91 | 1359.0 | 28900.4 |
| `HKQuantityTypeIdentifierHeartRate` | <Owner>'s Apple Watch | 631,533 | count/min:631,533 | 2017-01-06 to 2026-12-07 | 1,604 | 157.0 | 488.0 |
| `HKQuantityTypeIdentifierHeartRate` | <Owner>'s iPhone | 7,824 | count/min:7,824 | 2025-09-19 to 2026-12-07 | 445 | 0.0 | 0.0 |
| `HKQuantityTypeIdentifierHeartRate` | Bluetooth Device | 27,372 | count/min:27,372 | 2025-09-19 to 2026-11-09 | 35 | 5.0 | 6.0 |
| `HKQuantityTypeIdentifierHeartRateVariabilitySDNN` | <Owner>'s Apple Watch | 10,657 | ms:10,657 | 2022-12-24 to 2026-12-07 | 1,443 | 61.0 | 62.0 |
| `HKQuantityTypeIdentifierRestingHeartRate` | <Owner>'s Apple Watch | 1,443 | count/min:1,443 | 2022-12-24 to 2026-12-07 | 1,408 | 80364.0 | 149405.3 |
| `HKQuantityTypeIdentifierStepCount` | <Owner>'s Apple Watch | 86,674 | count:86,674 | 2017-01-06 to 2026-12-07 | 1,604 | 675.0 | 1488.0 |
| `HKQuantityTypeIdentifierStepCount` | <Owner>'s iPhone | 50,295 | count:50,295 | 2017-01-06 to 2026-12-07 | 1,814 | 683.0 | 4990.0 |

### 5.1 Workouts (Total: 448)
| Activity Type | Source | Count | Date Span | Median Dur (min) | Total kcal |
| --- | --- | ---: | --- | ---: | ---: |
| `HKWorkoutActivityTypeWalking` | <Owner>'s Apple Watch | 196 | 2023-04-03 to 2026-11-09 | 24.24 | 13,073.9 |
| `HKWorkoutActivityTypeRunning` | <Owner>'s Apple Watch | 141 | 2023-11-23 to 2026-08-11 | 9.97 | 1,285.1 |
| `HKWorkoutActivityTypeCycling` | Specialized | 46 | 2025-06-05 to 2026-09-11 | 13.7 | 3,975.0 |
| `HKWorkoutActivityTypeCycling` | <Owner>'s Apple Watch | 31 | 2023-05-23 to 2026-08-21 | 46.28 | 3,723.5 |
| `HKWorkoutActivityTypeGolf` | 18Birdies | 19 | 2024-09-25 to 2026-12-05 | 293.12 | 20,296.2 |
| `HKWorkoutActivityTypeHiking` | <Owner>'s Apple Watch | 15 | 2023-08-11 to 2026-08-05 | 180.48 | 5,596.5 |
