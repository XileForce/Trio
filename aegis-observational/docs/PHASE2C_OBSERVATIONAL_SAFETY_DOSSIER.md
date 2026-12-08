# Phase 2C Observational Safety Dossier

**Phase:** 2C-A through 2C-G, plus Phase 1.6M Swift lightweight inference
**Repository:** XileForce/Trio
**Reviewed baseline:** `e7b78a05375f59d3336ec051e341a24c2a91ceac` on `aegis`
**Package:** `aegis-observational/`
**Operating mode:** Observational research only
**Installation authorization:** None
**Production Trio, LoopKit, signing, CI, and TestFlight:** Not modified

This dossier records what the independent Swift research module does, what was executed on Linux, and what remains unproven on Apple platforms. It does not authorize embedding the module in Trio, installing it on a phone, or changing insulin delivery.

---

## 1. Disabled state

`ResearchSession` is an actor. Its initializer sets `operatingState` to `.disabled`, `integrity` to `.notInspected`, and `storedRecordCount` to `.unknown`. It does not call storage, load a model, or sample resources.

While research is off:

- Model initialization and weight loads stay at zero.
- Ingest and retrospective evaluation are refused.
- Storage content and record bodies are not read.
- HealthKit authorization, background tasks, periodic polling, scheduled research operations, and network sync stay at zero. Those counters are compile-time constants. The sources do not call `HKHealthStore`, `requestAuthorization`, `BGTaskScheduler`, `Timer.scheduledTimer`, or `URLSession`.
- `operatingState` stays `.disabled` even if a later explicit inspection would find a corrupt archive. Corruption is reported only after the user turns research on.

`DisabledStateTests` covers the untouched session, explicit deletion while disabled, cancellation of in-flight work, and the absence of scheduler or network calls in source.

## 2. Consent and deletion

Contextual wearable collection requires both research enabled and contextual consent. Revoking consent before a commit withholds wearable values. Withheld stays withheld across FieldPresence round-trips.

Two deletion paths exist:

- The existing armed `deleteResearchData()` path still requires research to be enabled and the delete control to be armed. Export remains one-shot and disarms itself.
- `ExplicitResearchDeletion` accepts only the phrase `delete-existing-research-data`. That path deletes stored research data while the session stays disabled and does not enable research, load a model, or ingest.

Disabling increments an `ActivityGate` epoch. A commit holds the gate lock across the storage write and releases it before any actor hop. A stale completion checks the epoch and does not publish a result or turn research back on.

## 3. Provenance

`aegis.archive.v1` carries `source_provenance` with `app_version`, `controller_version`, `device_class`, and `synthetic`. Each record has `origin_timestamp_utc` and `availability_timestamp_utc`. Experimental forecasts carry `model_id`, `artifact_version`, `feature_contract_version`, and resource metrics. Matured outcomes carry `treatment_regime_provenance` as descriptive metadata. The archive rejects treatment command keys (`recommendedBolusUnits`, `deliver_bolus`, `enact`, `temp_basal`, `bolus`, and the related names in `ArchiveContract`) and mmol unit labels.

On disk, identical `DataProvenance` values are stored once under `provenance/<sha256>.json` and referenced by hash. Record files do not embed a second copy.

## 4. Research boundaries

The module is a Swift package with products `AegisObservationalCore` and `AegisObservationalHarness`. Imports are limited to Foundation, SwiftUI, AegisObservationalCore, Darwin, and UIKit. Darwin and UIKit appear only behind `canImport`. Isolation tests ban LoopKit, Trio, HealthKit, CoreData, pump kits, `determineBasal`, `HKHealthStore`, and `requestAuthorization`.

There is no writable therapy-setting interface, no pump driver, no Trio database handle, and no live forecast, alarm, widget, or Live Activity.

## 5. Artifact integrity

`aegis.lightweight_model.v1` artifacts carry `integrity_sha256`. The digest is SHA-256 of the UTF-8 JSON object with that field removed. Keys are sorted. Separators are comma and colon with no spaces. Whole-number floats keep a decimal (Python `json.dumps` spelling, which `String(Double)` matches on this toolchain). A mismatch is rejected before prediction. The evaluator also rejects unknown families, a `decision_type` other than `<=` (an `==` split is rejected as categorical), unknown `missing_type`, non-finite thresholds, tree cycles, unreachable nodes, unfolded shrinkage, a `fixed_offset` whose lower offset is above its upper offset, and any `approval_status` other than `research_only_unapproved`. Parsing an artifact does not approve it for treatment. Load limits, applied before inference, are 16 MiB (rejected before JSON decode), 65,536 nodes per tree, 1,000,000 nodes across every head, depth 64, and 128 features. `CompiledLightweightModel` checks structure, those limits, and the SHA-256 digest once at init, then scores flat node arrays. A replacement artifact is a new compiled value.

`aegis.archive.v1` uses that same compact digest. `shadow_prediction_meaning` is kept on the archive and left out of the hash. Unix-second timestamps in the Python fixture are checked in that original form, then stored as UTC `Z` strings. Integer `resource_metrics` values are stored as their decimal text. A regime label stored as a string stays a label. `maturity_status` `matured` is accepted alongside `mature`. Storage record files and the manifest carry their own checksums. `inspect()` verifies checksums one record at a time. A mismatch is reported as corrupt and is not rewritten into an empty store.

SHA-256 is implemented in `SHA256Digest.swift`. CryptoKit is not imported, so the digest is available on Linux and Apple from the same source.

## 6. Storage isolation and ceilings

The Phase 2B full-rewrite JSON archive is replaced by an append-only segmented store:

- `manifest.json` at schema version 2 is the commit point. It is written to a temporary file and renamed into place.
- `records/<sequence>.json` holds one record body.
- `provenance/<sha256>.json` holds unique provenance.
- A legacy `aegis_observational_store.json` (`aegis.observational.v1`) migrates on the first explicit open and is renamed with a `.migrated` suffix.

SQLite was not used. Linking `sqlite3` would add a C module outside the import allow-list and is unnecessary for the ceilings below. The segmented store builds with the system Swift toolchain and no package fetch.

Hard ceilings apply under every retention configuration. Defaults are 10,000 records and 32 MiB of logical payload plus unique provenance bytes. A single record larger than the byte ceiling is rejected even when retention is on. With retention off, crossing either ceiling refuses the write and leaves the previous manifest in place. With retention on, the oldest records (by `archivedAtUTC`, then sequence) are evicted down to `min(user maxRecords, hard record ceiling)`, the byte ceiling, and `maxAge`. A user `maxRecords` above the hard ceiling cannot raise the hard ceiling. `simulateWriteFailure` throws before the rename, so the previous archive stays.

Queries by archive time use the manifest index. Unmatched record bodies are not read. `loadSnapshot` and `exportJSON` are explicit full reads. There is no automatic network sync and no Trio store access.

On iOS, `ResearchFileProtection` sets `FileProtectionType.completeUntilFirstUserAuthentication` (`policyName` `completeUntilFirstUserAuthentication`). That branch is not compiled on this Linux host. `fileProtectionApplied` is false here.

## 7. Resources

`ResourceMonitor` is an actor. Each sample records resident memory, thermal state, battery level, battery state, Low Power Mode, and task duration. A field the host cannot observe stays `unknown`. Overrides exist so tests can force a value without inventing a device reading.

On Linux, resident memory is `VmRSS` from `/proc/self/status`. Thermal state, battery, Low Power Mode, and task duration stay `unknown`.

On Apple, the unread source uses `ProcessInfo.thermalState`, `ProcessInfo.isLowPowerModeEnabled`, `UIDevice` battery state and level on the main actor, `mach_task_basic_info` for resident memory, and `task_thread_times_info` for task duration. Those imports sit behind `canImport(Darwin)` and `canImport(UIKit)`. This Linux compiler did not typecheck them.

Ingest suspends when resident memory is known and above the configured budget, when thermal state is known and `critical`, or when Low Power Mode is known and true. Unknown does not suspend.

`DiagnosticRing` drops the oldest entry past its capacity. The session default capacity is 32 for both resource samples and diagnostic events.

## 8. Failure, cancellation, and lifecycle

`ConcurrencyOwnership` records the map: `ResearchSession`, `ResearchStorage`, and `ResourceMonitor` are actors; settings reduction is a pure function; retrospective values are `Sendable`; model initialization runs on the session actor and only after research is enabled; SwiftUI views are `@MainActor` and do not touch storage.

Stress coverage in `ConcurrencyStressTests`:

- Rapid enable and disable leaves research off with no model load.
- Concurrent ingest stays inside the retention ceiling.
- Consent revocation before commit withholds wearable context.
- An evaluation interrupted by disable does not publish.
- Concurrent export and delete finish with an empty store. Export may fail if delete wins the one-shot arm, and the store is still empty.
- A simulated storage write failure, a model initialization failure, and synthetic memory pressure are reported without publishing a forecast from the failed path.

## 9. Upstream Trio retention

Read-only inspection of `e7b78a05375f59d3336ec051e341a24c2a91ceac` (this checkout's `HEAD` at review). No Trio file was edited.

Retention is applied by `TrioApp.purgeOldNSManagedObjects()` in `/agent/repos/Trio/Trio/Sources/Application/TrioApp.swift` (function starts at line 481). It calls `CoreDataStack.batchDeleteOlderThan` (`/agent/repos/Trio/Model/CoreDataStack.swift`, line 339 for a single entity and line 398 for a parent/child pair).

| Entity | Date key | Days |
|---|---|---|
| `GlucoseStored` | `date` | 90 |
| `DeletedGlucoseStored` | `date` | 90 |
| `PumpEventStored` | `timestamp` | 90 |
| `BolusStored` (child of `PumpEventStored`) | `timestamp` | 90 |
| `TempBasalStored` (child of `PumpEventStored`) | `timestamp` | 90 |
| `OrefDetermination` | `deliverAt` | 90 |
| `Forecast` | `date` | 2 |
| `ForecastValue` (child of `Forecast`) | `date` | 2 |

The same function also deletes `OpenAPS_Battery` and `CarbEntryStored` at 90 days, and `OverrideStored` / `OverrideRunStored` at 3 days. Those extra policies are Trio's, not Aegis storage limits.

`cleanupOldData()` (line 468) runs from `deferredInitialization()` (line 201) after the Core Data stack loads, and from `performCleanupIfNecessary()` (line 459) when the last cleanup is older than seven days.

The observational package does not call these symbols and does not open the Trio persistent store. Native forecast curves in `aegis.archive.v1` are archived copies with their original timestamps. The contract does not assume a 5-minute step. A missing step stays unknown. Scenarios `IOB`, `COB`, `UAM`, and `ZT` stay distinct. Expired or unavailable curves keep their timestamps and plot no points.

## 10. Native compilation

**Result: `NATIVE_VALIDATION_REQUIRED`.**

| Host | What it can prove | This run |
|---|---|---|
| Linux Swift 6.2.3 (`x86_64-unknown-linux-gnu`) | Package builds, Linux logic, and XCTest | Executed. See section 11. |
| Windows / WSL2 | The same Linux Swift toolchain when Swift is installed inside WSL2 | Not a separate host. This VM is Linux. WSL2 would not typecheck Apple SDK branches. |
| `xtool` | Cross-building Apple targets from Linux, when installed | `xtool` is not on `PATH`. Not run. |
| macOS / Xcode `xcodebuild` | iOS compilation of Darwin, UIKit, file protection, and SwiftUI | `xcodebuild` is not on `PATH`. Not run. |

Apple-only code (Mach resident memory, `ProcessInfo` thermal and Low Power, UIKit battery, `FileProtectionType`, SwiftUI view bodies) is behind `#if` / `canImport` and was not compiled here. A later unsigned check belongs on a Mac, inside `aegis-observational` only: `swift test`, then an unsigned `xcodebuild` of the package for a generic iOS destination. That check must not use the Trio production signing identity, must not edit `.github/workflows`, and must not upload to TestFlight.

## 11. Numerical parity

The Swift evaluator in `LightweightModel.swift` decodes the Python `aegis.lightweight_model.v1` JSON directly and implements the contract in `phase16-mobile-portability.md`.

Families:

- `ridge_ar` imputes medians, then applies `(x - mean) / std` (a std of 0 is treated as 1), then `intercept + dot`. `fixed_offset` sets q05 and q95 to `point - 25` and `point + 25` in the golden artifact.
- `lightgbm_direct` sums the point trees on the raw row. Medians are stored and not applied. Quantile heads are crossed with `min`/`max` against the point, then `additive` offsets are applied. The point is unchanged.
- `lightgbm_hybrid_ridge` adds the ridge point to a residual tree scored on the raw row. Residual heads are crossed against the residual point before the ridge point is added. Calibration on the golden artifact is `none`.

Tree output is `base_score + learning_rate * sum(leaf_value)`. `learning_rate` is 1. `training_learning_rate` is not applied again. Splits use `<=`. Missing values follow LightGBM 4.7: `NaN` uses `default_left`, `None` substitutes 0 and then compares, `Zero` treats `abs(value) <= 1e-35` as `default_left`. Abstention uses the raw row before imputation. A complete `aegis.abstention.v1` block also checks `EvaluationContext`: input schema, data age, observation staleness, eligibility flags, out-of-distribution bounds, and post-calibration interval width. Reasons are `incomplete_research_runtime`, `unsupported_input_schema`, `stale_data_freshness`, `stale_observation`, `ineligible_model_context`, `missing_features`, `cgm_out_of_range`, `ood_feature_value`, and `excessive_forecast_uncertainty`. An artifact that omits the newer conditions is labeled `incomplete_research_runtime` and still scores the checks it declared. A missing CGM value does not range-abstain. Equality of the missing fraction does not abstain.

`GoldenParityTests` and `FixtureContractTests` load the tracked copies of generator `aegis.lightweight_fixtures.generator.v2`. The golden file has the original 30 cases, 2 branch probes, 3 models, 8 context abstention cases, 1 incomplete-runtime case, and a 200-tree by 31-leaf direct model scored on a 48-step trajectory. Comparison to `expected` is exact `Double` equality, including runtime status and omitted conditions. The compiled evaluator matches the interpreter on those rows. Manifest SHA-256 is checked inside `swift test`: golden `a6d59cad2a7f2385cd09b9e517229574821e3f19f0bafef1b3d31ed04f02980d` (10,056,620 bytes) and malformed `9ca80d22347e29232baff1bd7d5e83fe4fc5861560dc7248a686946f7e3cee29` (1,350,483 bytes). All 13 malformed cases are rejected, including the space-padded payload over 16 MiB and the materialized per-tree and total-node forests.

| Family | Max abs error vs `expected` | Max abs error vs `library` |
|---|---|---|
| `ridge_ar` | 0 | 1.4210854715202004e-14 |
| `lightgbm_direct` | 0 | 0 |
| `lightgbm_hybrid_ridge` | 0 | 2.842170943040401e-14 |

The library column is the gap already present between the stored `expected` and `library` numbers. Swift matched `expected` exactly, so those are the Swift-to-library errors. All of them are under `1e-12`. Both branch probes matched the recorded leaves exactly, including the missing-value side.

`ArchiveGoldenTests` loads `Tests/Fixtures/synthetic_archive_v1.json` (48 records, 48 matured outcomes). Integrity matches the Python digest. After unix timestamps are stored as UTC strings, sealing and decoding again compares equal field for field.

Linux test run, America/Los_Angeles:

- Command: `swift test --package-path /agent/repos/Trio/aegis-observational`
- Toolchain: Swift 6.2.3 (`swift-6.2.3-RELEASE`), target `x86_64-unknown-linux-gnu`
- Finished: 11:43 AM Pacific on Dec 8, 2026 (`2026-12-08 19:43:23Z`)
- Result: 56 tests, 0 failures, exit 0
- Compiler diagnostics: no `warning:` or `error:` lines in the log

SwiftUI view bodies are not compiled on Linux. The chart and dashboard view models, and a source scan of the settings view, are.

## 12. Retrospective-only UI

Platform-independent view models live in `RetrospectiveResearch.swift` and are tested on Linux.

The settings surface, default off, exposes: enable, status, historical comparisons, model performance, model provenance, optional wearable context, diagnostics, data and privacy, and retention / export / delete. It does not expose learning rate, `num_leaves`, `max_depth`, or other ML hyperparameters. `ResearchSettingsViewState` keeps `exposesWidgets` and `exposesLiveActivities` false and `configuresMLHyperparameters` false.

`ForecastComparisonChartModel` plots observed CGM, archived native `IOB`, `COB`, `UAM`, and `ZT` curves, the Aegis trajectory with its uncertainty interval, and matured glucose outcomes. Explicit `timestamps_utc` metadata is used verbatim. A curve without that metadata is derived from origin plus index times step and labeled `derivedFromOriginAndStep`. Unavailable scenario slots are labeled unavailable. Expired and unavailable curves keep original timestamps and contribute no points. Ineligible experimental forecasts contribute no points. Error and coverage use exact timestamp matches, not nearest-neighbor shifts.

`HistoricalPerformanceDashboard` reports MAE and RMSE by horizon, calibration, coverage, context findings, and evaluation period. Rows are grouped by `ModelVersionKey` (`modelId`, artifact version or hash, feature-contract version, calibration version, evaluation protocol). Two trained generations of one model id stay on separate rows. Interval coverage uses the explicit `0.05`/`0.95` pair when both are present, and the only pair when a forecast has exactly two quantile levels. Evidence is sufficient only when one version has at least 14 distinct forecast origins, 14 calendar days, a 14-day span, 30 matured outcomes, and a non-abstention rate of at least 0.8. Overlapping points on one day do not make a row sufficient. An empty comparison is insufficient, not a zero error.

SwiftUI charts and the settings view are in the harness behind `canImport(SwiftUI)`.

## 13. Privacy

Storage is local to the directory the caller passes. Nothing in the package opens a network session or a cloud container. Export and deletion are explicit. Provenance text is stored once per distinct value. Tests use synthetic records and synthetic model coefficients. This commit does not add personal glucose rows, device identifiers, or credentials.

File-protection metadata is specified for iOS and unverified until a Mac build (section 10).

## 14. Shared-process risks

Today the module is a separate package. It does not link Trio or open Trio's store, so it cannot read or write therapy state by accident through those APIs.

If a later change embeds it in the Trio process, these risks remain and are not accepted by this dossier:

- A shared address space can still be asked to call `LightweightModel.predict` from the dosing loop. The disabled-state gate lives on `ResearchSession`. Integration has to go through that session.
- File protection, memory pressure, and jetsam are process-wide. The research store must stay in its own directory.
- A new import of Core Data, HealthKit, or LoopKit would break the isolation test. That test is the current guard, not a runtime sandbox.

## 15. Deferred fifth curve

`DeferredFifthCurve.status` is `DEFERRED`. The future fifth curve on Trio's main dashboard is documented and not implemented. This phase adds no live overlay, alarm, widget, Live Activity, or dosing advice.

## 16. Four-category boundary

| Category | Items |
|---|---|
| Allowed now | Isolated package on synthetic and prerecorded fixtures. Linux `swift test` of the logic above. Explicit deletion while disabled. Local bounded storage, export, and checksum inspection. Retrospective view models. Evaluation of a validated `aegis.lightweight_model.v1` artifact inside the session after research is enabled. Python-to-Swift parity on generator v2 `lightweight_golden_fixtures_v1.json`, including abstention context and the 200-by-31-leaf 48-step trajectory, plus rejection of `lightweight_malformed_fixtures_v1.json`. `synthetic_archive_v1.json` still round-trips. `aegis.trajectory_timing.v1` resolution shared by chart, horizon, error, and calibration. |
| Deferred | Embedding in the Trio process. HealthKit supplementary context on a device. The fifth main-dashboard curve. Live overlays, alerts, widgets, and Live Activities. ONNX Runtime and Core ML export (spec 15.2 and 15.3). Any on-device or continuous training. |
| Native validation required | iOS/macOS compilation of Darwin, UIKit, file protection, and SwiftUI. `xcodebuild` and `xtool` were not available on this host. Apple resource readings and file protection are not claimed to work until that build is run. |
| Prohibited | Pump drivers and treatment-control dependencies. Writable therapy settings. Opening Trio's database. Live experimental forecasts used for treatment. Automatic model promotion. Edits under `Trio/`, `LoopKit/`, `aegis-research/`, `aegis-telemetry/`, `.github/`, or `main`. Production signing, CI, TestFlight, or installation on a phone. |

---

## Verification limits

Linux `swift test` is the executed gate for this change. It does not prove the Apple `#if` branches compile or that file protection is applied on iOS. Those stay `NATIVE_VALIDATION_REQUIRED`.

## 17. Cancellation, storage, timing, and chronology

`ActivityGate` keeps its lock on the epoch and permission words only. The lock is not held across filesystem reads or writes. The epoch advances when research is turned off, when contextual consent, historical results, or export authorization is revoked, when research data is deleted, when a lightweight model loads successfully, and when the session is reset. An in-flight ingest, evaluation, export, or resource sample captures the epoch and checks it again after every await and immediately before the manifest rename. A stale token cannot publish, export, or append. Consent that was never granted still stores a withheld wearable context. Revoking consent that was already granted cancels the in-flight write. `HardeningTests.testEightCancellationRaces` covers deletion against ingestion, evaluation, and export; permission revocation during a suspended sample; disable followed immediately by enable; a stale completion callback; concurrent deletions; and cancellation during resource sampling.

Storage distinguishes logical payload bytes (record payloads plus unique provenance) from physical bytes (manifest, records, provenance, legacy migration files, and temporary files). A failed eviction or legacy cleanup throws `eviction_cleanup_failed` or `legacy_cleanup_failed` instead of being ignored. After a verified migration, both the legacy snapshot and any `.migrated` receipt are removed. An existing manifest over the hard record or byte ceiling is rejected on load. Record files larger than the byte ceiling are rejected from their size before `Data` is allocated. Manifest `recordID` and `archivedAtUTC` are checked against the decoded record after the checksum, so an identity edit is `identity_mismatch`. Orphan record, provenance, and temporary files that are absent from the committed manifest are removed on the next load, including after a crash injected at `beforeProvenanceWrite`, `beforeRecordWrite`, `beforeManifestRename`, `afterManifestCommit`, `beforeEvictionCleanup`, or `beforeLegacyRemoval`. `deleteAll` bumps a writer generation first and removes every entry in the research directory. A commit that observes a newer generation before the manifest rename throws `notPermitted` and does not republish deleted rows.

Retrospective evaluation keeps at most 256 result values and folds the rest into `StreamingEvaluationAggregate` (counts, absolute-error sum, squared-error sum, truncation). The same byte ceiling used for artifacts (16 MiB) bounds archive decoding. Chart construction keeps at most 512 points per curve. Archive, chart, dashboard, and export paths share those ceilings.

`aegis.trajectory_timing.v1` is resolved by one function, `TrajectoryTimingResolver.resolve`. `origin_inclusive` places step 0 on the forecast origin. `future_only` places a 48-step 5-minute trajectory on `+5m` through `+240m`. `explicit_timestamps` uses the supplied ordered array for both native and experimental curves. `unknown` synthesizes no timestamps and contributes no horizon-matched error. Archives that omit `trajectory_timing` keep the previous origin-plus-index derivation so existing chart fixtures stay on their original timestamps. The authoritative fixture is `Tests/Fixtures/archive_timing_parity_fixtures_v1.json`, SHA-256 `cf6f2654c0dc2bfe52a7e2a83e7bb488bc12257ff6ea2022519a6447a840f265` (10,382 bytes). Its seven cases are `origin_inclusive`, `future_only`, `irregular_native_timestamps`, `unknown_timing`, `partial_native_trajectories`, `missing_outcomes`, and `explicit_timestamp_arrays`.

`ArchiveChronology` records causal findings without changing `sealed()`. Completed evidence keeps non-retracted outcomes whose `maturity_status` is exactly `matured`, selects one revision by `(revision_number, recorded_at_utc, outcome_id)`, and keeps one observation per timestamp. A prospective live-shadow pair requires `generated_at_utc` strictly before the outcome timestamp. Historical replay can still score a pair whose inputs were available for a replay. SHA-256 proves byte integrity of the archive payload only. It does not prove causal input availability or that a forecast was generated prospectively. That sentence is `ArchiveChronology.byteIntegrityCaveat` and is always attached to the dashboard findings.

### Compiled-model profile

`CompiledLightweightModel` on `synthetic-direct-200x31-h240` (200 trees, 31 leaves, 3 heads, 36,600 nodes). The predicted point, q05, and q95 for the first realistic row stayed `0.26171875`, `-0.26171875`, and `0.26171875`. Semantic drift against that row is 0. Actor isolation does not establish process-level noninterference (`ResearchResourceLimits.actorIsolationEstablishesProcessNoninterference` is false). `VmHWM` is the lifetime peak of the whole process.

Isolated `HardeningTests` process, measured at 11:42 AM Pacific on Dec 8, 2026, before the other fixture tests had populated the address space:

| Measurement | Value |
|---|---|
| Cold initialization | 1,601,889 µs |
| Warm evaluation | 1,344 µs |
| RSS before | 44,012 KiB |
| RSS after | 69,140 KiB |
| Process peak RSS (`VmHWM`) | 69,140 KiB |
| Cancellation latency | 101 µs |
| Four concurrent read-only evaluations | 5,986 µs |

The same test inside the full 56-test process, finished 11:43 AM Pacific, reported cold initialization 1,545,483 µs, warm evaluation 1,365 µs, RSS 85,328 KiB to 99,252 KiB, cancellation 77 µs, and concurrent evaluation 7,681 µs. That process `VmHWM` was 174,084 KiB because the golden-fixture tests had already decoded the large JSON in the same process. The isolated peak is the model measurement.
