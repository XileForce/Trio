# Native Trio Observational Architecture Specification and Safety Review

**Phase:** 2B (specification sections 0, 9.1–9.6, section 10 isolation items, completion items 11, 12, 13, and 15)
**Repository:** XileForce/Trio
**Branch reviewed:** `aegis` at `fc6f91cc7f3252f7986c91a36bc3b0afdc660c2b`
**Operating mode:** Observational research only
**Installation authorization:** None
**Production Trio execution pathways modified:** None

This document is the public architecture and safety record for an independent Swift research module. It does not authorize putting that module inside the Trio process, installing anything on a phone, or changing insulin delivery.

---

## 0. Product direction applied here

Aegis is intended, later, to live inside Trio behind an optional settings toggle. It is not a standalone forecasting application.

The primary observational source for that future integration is native Trio history: archived glucose, confirmed insulin, existing insulin-on-board (IOB) and carbohydrates-on-board (COB) estimates, existing native prediction trajectories, existing algorithm determination metadata, and existing sensitivity calculations, each with software and data provenance.

HealthKit is supplementary. It may add heart rate, exercise, activity, and sleep. It is not the primary glucose path, and it is not a treatment interface.

The Python research engine under `aegis-research/` remains the place for training, evaluation, and experimentation. This phase does not modify those Python files.

The standalone HealthKit telemetry app under `aegis-telemetry/` is discontinued as an end product. Its read-only collector, storage, synthetic provider, and tests stay in the tree as reusable research infrastructure. No new end-user telemetry app is added here.

The owner continues to use the existing Trio installation for insulin delivery. This phase does not modify or replace that installation. Native research runs only in an isolated Swift package, fed by synthetic and prerecorded archives, with the pump detached.

---

## 9.1 Repository discovery

Inspection was read-only against `fc6f91cc7f3252f7986c91a36bc3b0afdc660c2b`. No production file was edited. No live observer was added to the dosing loop.

### Module boundaries

| Area | Role | Relationship to this phase |
|---|---|---|
| `Trio/` | Application: lifecycle, settings UI, APS orchestration, storage facades, Health upload | Not modified. Not linked. |
| `AlgorithmPackage/` | Algorithm sources packaged separately from the app target | Not modified. Not linked. |
| `Model/` plus Core Data model | Persistent glucose, pump events, determinations, forecasts | Not opened by the research module. |
| Pump and CGM driver trees (`LoopKit/`, `RileyLinkKit/`, `MinimedKit/`, `OmnipodKit/`, `DanaKit/`, `CGMBLEKit/`, and the other device kits at the repo root) | Device I/O and therapy enactment | Forbidden dependencies. Absent from the research package. |
| `aegis-research/` | Offline Python research engine | Left untouched. |
| `aegis-telemetry/` | Phase 2A standalone read-only HealthKit study app | Preserved. Discontinued as an end product. |
| `aegis-observational/` | This phase's independent Swift package | The only code added. |

`Trio/Sources/APS/APSManager.swift` still owns `autosense()` and the determine-basal cycle. `Trio/Sources/APS/OpenAPS/OpenAPS.swift` still loads glucose through `GlucoseStorage.getGlucoseForAlgorithm`. Nothing in `aegis-observational/` is referenced from those call sites.

### Observational structures that already exist

These types are historical records or cycle snapshots. They are not inputs this module is allowed to write back.

**CGM history.** `Trio/Sources/Models/BloodGlucose.swift` is the in-memory Nightscout-shaped reading (`sgv` or `mbg`, `date` / `dateString`, direction, noise, transmitter id). Persistence is the Core Data entity `GlucoseStored` (`date`, `glucose`, `direction`, `isManual`, smoothed glucose, upload flags) in `Model/TrioCoreDataPersistentContainer.xcdatamodeld`. `DeletedGlucoseStored` remembers deletions so backfill does not resurrect removed points. `BaseGlucoseStorage` (`Trio/Sources/APS/Storage/GlucoseStorage.swift`) deduplicates backfill inside a 3.5-minute gap and serves the algorithm a window bounded by `fetchHours`, not the entire table. The latest cycle is also written to `monitor/glucose.json` (`Trio/Sources/APS/OpenAPS/Constants.swift`).

**Confirmed insulin history.** `PumpHistoryEvent` (`Trio/Sources/Models/PumpHistoryEvent.swift`) records bolus, super-micro-bolus, temp basal, suspend, resume, rewind, prime, and external insulin, with optional amount, duration, and rate. Persistence is `PumpEventStored` plus `BolusStored` and `TempBasalStored`. The latest window is snapshotted to `monitor/pumphistory-24h-zoned.json`. Upload flags track Nightscout, Health, and Tidepool. Those flags are synchronization state, not a research archive.

**IOB and COB estimates.** `IOBEntry` and `CobEntry` (`Trio/Sources/Models/IOBEntry.swift`) are the shapes written to `monitor/iob.json` and `monitor/cob.json` on each cycle. `OrefDetermination` also stores scalar `iob` and `cob` for that determination. These are estimates the existing algorithm already produced. They are not a new calculation and they are not dosing commands.

**Native prediction trajectories.** `Predictions` on `Determination` carries optional integer series named IOB, ZT, COB, and UAM (`predBGs` in JSON). Core Data stores the same curves as `Forecast` (`type`, `date`) and `ForecastValue` (`index`, `value`), hanging off `OrefDetermination.forecasts`. `DeterminationStorage` reads at most the first 36 values (about three hours at a five-minute step) when rebuilding a Nightscout payload. The research schema does **not** assume a five-minute step. If step size is absent, evaluation abstains.

**Algorithm determination metadata.** `Determination` (`Trio/Sources/Models/Determination.swift`) and `OrefDetermination` hold reason text, timestamps, glucose, IOB, COB, insulin sensitivity, sensitivity ratio, eventual glucose, reservoir, and the archived rate and insulin-requirement figures the existing algorithm emitted. `enacted` distinguishes a stored suggestion from an enacted record. This module copies the distinction as an observation. It has no enact path.

**Sensitivity calculations.** `Autosens` (`Trio/Sources/Models/Autosens.swift`) stores `ratio`, optional `newisf`, deviations, and an error string, and is written to `settings/autosense.json`. The scheduled insulin-sensitivity profile in `settings/insulin_sensitivities.json` is a therapy setting. The research schema records the calculated ratio and ISF when an archive actually contains them. It does not expose a writer for the schedule.

**Wearable context.** Trio's own HealthKit manager uploads glucose and insulin. It is not a consented research reader for heart rate, exercise, activity, or sleep. Those scopes exist only as read types on the Phase 2A telemetry provider. They stay optional.

**Provenance.** Stored rows carry upload flags and dates, not a research schema version, producer, or artifact hash. File snapshots do not record which Trio build wrote them. The research contract therefore requires an explicit provenance object, and it leaves Trio's software version `unknown` unless a future archive supplies it.

### History retention

`Trio/Sources/Application/TrioApp.swift` purges Core Data when the scene becomes active and the last cleanup is older than seven days:

| Entity | Retention |
|---|---|
| `GlucoseStored`, `DeletedGlucoseStored`, `PumpEventStored`, `BolusStored`, `TempBasalStored`, `OrefDetermination`, `CarbEntryStored`, `OpenAPS_Battery` | 90 days |
| `Forecast`, `ForecastValue` | 2 days |
| `OverrideStored`, `OverrideRunStored` | 3 days, presets excluded |

Consequences for retrospective research, none of which this phase tries to repair inside Trio:

- Native prediction curves older than about two days are gone even when the determination row remains for 90 days. A missing trajectory is `unknown`. It must not be rebuilt from the remaining scalars.
- Glucose and insulin older than 90 days are gone from the on-device store.
- `monitor/*.json`, `enact/suggested.json`, and `enact/enacted.json` are latest-cycle files, not a longitudinal archive.
- The algorithm's glucose fetch is a short `fetchHours` window. Reading "what the algorithm saw" is not the same as reading the 90-day table.

### Application lifecycle

`TrioApp` observes `scenePhase`. Background saves the view context. Active runs cleanup, a version check, and a development-branch warning. `AppDelegate` configures crash reporting, checks a foreground telemetry cadence, and handles remote notifications. None of those hooks were given a research callback.

Core Data, file snapshots, and the dosing cycle share one process. That shared process is exactly why this phase keeps research in a separate package.

### Artifacts already available for retrospective research

| Artifact | Available in this checkout | Used by this module |
|---|---|---|
| On-device Core Data (glucose, insulin, determinations, short-lived forecasts) | Not in git. Not mounted here. | No |
| Sandbox `monitor/` and `enact/` JSON | Not in git. Latest cycle only. | No |
| Nightscout, Health, and Tidepool copies | External. Not fetched. | No |
| `aegis-research/data_local/` private exports | Gitignored. The directory is empty in this checkout. | No |
| `aegis-telemetry` synthetic batches and JSON store | Present. Reused as a pattern, not as a CGM source of record. | Pattern only |
| Synthetic provider and `Tests/Fixtures/partial_archive.json` | Added by this phase. | Yes |

There is no committed clinical export, personalized model, or private benchmark result in the files added here.

---

## 9.2 Independent Swift research module

Package: `aegis-observational/Package.swift` (`AegisObservational`, tools version 6.0).

Products:

- `AegisObservationalCore` — records, providers, storage, consent, evaluation, resource sampling, settings state.
- `AegisObservationalHarness` — SwiftUI settings view, compiled only where SwiftUI exists.

The package has an empty dependency list. Targets import `Foundation`, and the harness view additionally imports `SwiftUI` and `AegisObservationalCore` inside `#if canImport(SwiftUI)`.

### The eight components

| # | Component | Type | File |
|---|---|---|---|
| 1 | Immutable observational research records | `ObservationalResearchRecord` and nested value types, all `let` | `Sources/AegisObservationalCore/ObservationalRecords.swift` |
| 2 | Synthetic and prerecorded data providers | `SyntheticObservationalProvider`, `PrerecordedObservationalProvider` | `Sources/AegisObservationalCore/DataProviders.swift` |
| 3 | Independent research storage | `ResearchStorage` writes `aegis_observational_store.json` | `Sources/AegisObservationalCore/ResearchStorage.swift` |
| 4 | Consent and operating-state management | `ResearchSession`, `ResearchSettingsReducer` | `Sources/AegisObservationalCore/ResearchSession.swift` |
| 5 | Research model interface | `ResearchModel`, `ModelProvenance` | `Sources/AegisObservationalCore/RetrospectiveEvaluation.swift` |
| 6 | Retrospective evaluation interface | `ArchivedNativeTrajectoryEvaluator` | same file |
| 7 | Resource monitoring | `ResourceMonitor` | `Sources/AegisObservationalCore/ResourceMonitor.swift` |
| 8 | Research-only settings presentation | `ResearchSettingsPresenter` and `AegisResearchSettingsView` | `ResearchSettingsPresentation.swift`, `Sources/AegisObservationalHarness/AegisResearchSettingsView.swift` |

Records are values. Storage appends a new value. It does not edit fields inside a stored record. Withdrawing contextual consent replaces a **known** wearable section with `withheld` on the record that is about to be stored. Previously stored records stay as they were. `withheld` is not rewritten into an empty wearable object and it is not treated as "the source had no wearable data."

`ModelProvenance` refuses to initialize unless `intendedUse` is `offline_observational_research_only` and `prohibitedForTreatment` is true. `RetrospectiveEvaluation` hard-wires `liveForecastEmitted`, `alarmEmitted`, and `dosingAdviceEmitted` to false. There is no method that returns a dose, a rate, or an alarm.

`DataProvenance.livePumpAttached` and `treatmentControlLinked` are constants false. A payload that claims either is true is rejected with `livePumpAttachmentRefused` or `treatmentControlLinkageRefused`. Decode does not flip the flag to false and continue as if the payload were a harmless archive.

---

## 9.3 Versioned native observational data contract

Schema version: `aegis.observational.v1` (`ResearchSchema.currentVersion`).

A document with a missing version, an unreadable version, or any other version is rejected. Fields are not interpreted under a newer version. Unknown JSON keys, including a fixture key `recommendedBolusUnits`, are ignored and are not re-encoded. That is deliberate: unsupported commands are dropped, not stored under a guessed name.

### Presence

`FieldPresence<Value>` is `known`, `unknown`, `unsupported`, or `withheld`.

| Status | Meaning |
|---|---|
| `known` | The archive supplied a value this schema could decode. |
| `unknown` | The key was absent or null. The value is not invented. |
| `unsupported` | The key was present in a shape this schema cannot represent, or a `known` envelope had a value of the wrong type. The original bytes are not reconstructed into a nearby type. |
| `withheld` | A value existed and consent refused storage. Re-encoding writes the status only, so a withheld number cannot be recovered from the stored envelope. |

A known empty array is not the same as `unknown`. The prerecorded fixture leaves insulin history omitted (`unknown`), sets `iobEstimates` to null (`unknown`), sets `cobEstimates` to `[]` (known empty), and sets native trajectories to a string (`unsupported`). A missing CGM direction stays `unknown` rather than becoming an empty string or `Flat`.

Bare JSON numbers and booleans are accepted as `known` so a prerecorded export does not have to be rewritten into envelopes first. The encoder always writes envelopes, so a round trip is explicit.

### Sections

Each section on `ObservationalResearchRecord` is itself a `FieldPresence`, so a missing section is not an empty history.

| Section | What it may hold when known | What it does not do |
|---|---|---|
| `cgmHistory` | Timestamp, mg/dL, direction, source, manual flag | Does not smooth, gap-fill, or prefer a source |
| `confirmedInsulinHistory` | Archived event-type string, units, duration | Does not deliver insulin. The type string is a label from the archive |
| `iobEstimates` | Timestamp, IOB units, activity, basal and bolus components | Does not recompute IOB |
| `cobEstimates` | Timestamp, grams | Does not recompute COB. Unknown stays unknown rather than zero |
| `nativePredictionTrajectories` | Anchor time, step minutes, named series of mg/dL | Does not assume a five-minute step |
| `algorithmDeterminations` | Archived reason, enacted flag, glucose, IOB, COB, sensitivity, ratio, and archived requirement and rate figures | Does not enact. Requirement and rate have no delivery method |
| `sensitivityCalculations` | Ratio, new ISF, error string | Does not write a sensitivity schedule |
| `wearableContext` | Heart rate, exercise, activity, sleep | Optional. Stored only with contextual consent |
| `provenance` | Origin (`synthetic`, `prerecorded`, `archived_trio_export`), producer, Trio version if known, source artifact name | Does not claim a live pump |

Origins used in this phase are `synthetic` and `prerecorded`. `archived_trio_export` is reserved for a future archive that actually came from Trio. This checkout does not contain one, and the synthetic provider does not label itself as one.

---

## 9.4 Research UI prototype

`AegisResearchSettingsView` is a SwiftUI `Form` for a synthetic, pump-disabled harness. It is wrapped in `#if canImport(SwiftUI)`. On Linux the harness compiles `AegisResearchSettingsViewAvailability.swiftUILinked == false` and does not compile the view. The state machine the view calls is `ResearchSettingsReducer`, which Linux tests exercise directly.

All eight controls default off (`ResearchSettingsState.disabledDefault`):

1. Enable Aegis research.
2. Optional contextual data consent.
3. Historical research results.
4. Model provenance.
5. Research diagnostics.
6. Data retention.
7. Export, which also requires an explicit arm.
8. Delete research data, which also requires an explicit arm.

While research is off, the reducer refuses to turn any other control on. Turning research off clears consent, visibility, retention, and both arms. Granting contextual consent and then turning research off does not leave a latent consent grant. Export and delete are one-shot: a successful call disarms them.

The view copy states that the pump is not attached and that treatment control is not linked. Historical results, when the control is on, are described as retrospective comparisons of archived observations. The view does not render predicted glucose, an alarm, or a dosing suggestion. `ResearchSettingsViewState` forces `exposesLiveForecast`, `exposesAlarm`, `exposesDosingAdvice`, `pumpAttached`, and `treatmentControlLinked` to false.

The working Trio settings UI under `Trio/Sources/Modules/` was not edited.

This Linux checkout cannot compile or render SwiftUI. The view source is real SwiftUI for Apple platforms. Section 10 records that native Apple compilation was not run.

---

## 9.5 Supplementary HealthKit context

### What `aegis-telemetry` already provides

| Piece | Keep | Do not keep as an end product |
|---|---|---|
| `TelemetryCollector` consent gate, disabled by default | Yes, as a pattern | The collector is not mounted in Trio |
| `TelemetryStorage` atomic JSON, bounded retention, export, delete | Yes, as a pattern | Its file is not the observational schema |
| `MockHealthKitProvider` | Yes, for synthetic tests | Not a clinical source |
| `LiveHealthKitProvider` | Yes, as the read-only authorization sketch (`toShare` empty) | Not linked here. Not shipped as an app |
| `AegisResearchApp` SwiftUI shell | Left in place, not extended | Discontinued as the Aegis product surface |
| CGM and insulin HealthKit scopes | Historical latency study only | Not the primary observational architecture |

Phase 2A existed to measure HealthKit arrival latency because Apple Health exports could not separate first arrival from later overwrites. That question is no longer the architectural dependency. Native Trio stores are the intended primary source. HealthKit CGM remains a lagging copy with its own revision behavior, which is why this schema does not treat a HealthKit glucose stream as a reconstruction of Trio's `GlucoseStored` table.

### What this phase does instead

`WearableContext` has four independent subsections: heart rate, exercise, activity, and sleep. Any of them may be `unknown` or `unsupported` while another is `known`. The synthetic provider marks activity `unsupported` on purpose, so a test can see that the module does not fill the gap.

Contextual collection is authorized only when research is enabled **and** contextual consent is on. Otherwise a known wearable section is stored as `withheld`. The module does not import HealthKit, does not construct an `HKHealthStore`, and does not request authorization. A future read path, if one is ever authorized, must keep an empty share set and must stay outside treatment code. That work is not this phase.

---

## 9.6 Safety review

This phase does not run research inside Trio. The risks below are the reasons that step is not taken now, and the conditions a later phase would have to meet. A passing Linux unit test is not that later phase.

### Why a background thread and an off-by-default toggle do not establish noninterference

A background queue is still the Trio process. It shares the address space, the jetsam limit, the file-system budget, the thermal and battery budget, and any lock or Core Data context it touches. Work started on a background queue is not isolated because a completion handler, a `MainActor` hop, a published property, or a singleton can re-enter the code that enacts insulin.

An off-by-default toggle is a preference read. It is not a linker boundary and it is not a process boundary. Interference can happen before the toggle is read, if a future call site forgets the check, if the default changes, or simply because the research code is linked into the binary and participates in launch, dyld, crash reporting, and the compiler's optimization of neighboring code. Static linkage changes the crash domain of the therapy app even when the feature never runs.

Noninterference has to be shown on the integrated binary, under memory pressure, thermal pressure, storage failure, and lifecycle transitions, with the pump disabled, by a review that is not the same change that adds the call site. This package's gate (`operatingState == .observational` before ingest, plus a test-injected memory budget that suspends the session) is a research-module control. It does not prove that the same check would be reached, or would be sufficient, inside Trio.

### Risk domains

**Application crashes.** A decode of a corrupt archive, a force unwrap, or a trap in research code would terminate the host process if research shared Trio's process. In this package, corrupt JSON throws `ResearchStorageError.corrupt` and the session reports `STORAGE_FAILURE` with an **unknown** record count. It does not replace the file with an empty store and call that a complete history. That behavior is necessary and it is not sufficient for in-process use: an uncaught trap would still kill Trio. Integration requires a crash boundary the therapy loop does not share, demonstrated rather than asserted.

**Memory pressure.** `ResourceMonitor` reads `VmRSS` from `/proc/self/status` on Linux and records the byte count. Thermal state, battery level, and low-power mode stay `unknown` on this host. They are not filled with a nominal "fine" value. `ResearchSession` can suspend ingest when a measured resident size exceeds an explicit budget. The default budget is nil, so the package does not pretend to know a safe byte limit for an iPhone. Forecast arrays and glucose history are the likely growth path. Trio already keeps 90 days of glucose and insulin in the same process that doses. Adding another copy, or a model, has to be budgeted against jetsam. This phase's hard ceiling (default 10,000 records) refuses further appends when retention is off, instead of silently deleting history. That ceiling is a package limit, not an iOS memory budget.

**Thermal pressure.** No thermal reading is available on this Linux VM, so the sample stays `unknown`. A background research loop that is "idle" can still pin cores during evaluation and move the device into a thermal state that slows or suspends the therapy process. An off toggle does not measure this. A later phase needs on-device thermal samples taken while Trio is looping, with research forced on and forced off, on a pump-disabled build.

**Battery consumption.** Battery level and low-power mode are `unknown` here. HealthKit background delivery, as built in the discontinued telemetry app, wakes the process. Native observation inside Trio would compete with the existing loop interval. Battery cost has to be measured as a delta against an otherwise identical Trio build, not inferred from a toggle existing. No such measurement was made.

**Timing interference.** The dosing cycle is time-sensitive. A research read of the same Core Data stack, or a synchronous evaluation on a queue the loop waits on, can delay a cycle even if the research result is discarded. This package has no Core Data stack and no path into `APSManager`. The retrospective evaluator only compares timestamps already stored in a research record. It does not schedule itself on a therapy timer. Sharing a context, a lock, or a main-actor hop would void that separation. The 2-day forecast purge and the 90-day glucose purge also mean a research reader that scans those tables during the active-scene cleanup can contend with `batchDeleteOlderThan`.

**Lifecycle conflicts.** Trio saves on background and purges on a later active transition. A research writer in the same container can race that save, observe a half-purged forecast graph, and treat the hole as a real empty prediction. This module uses a different file (`aegis_observational_store.json`) in a directory the caller supplies, never Trio's App Group. Scene phase is not observed. Integrating later has to define what happens on background, on protected-data lock, and on the seven-day cleanup, without holding the view context.

**Storage failures.** Writes are atomic. A simulated write failure leaves the previous snapshot in place and moves the session to `STORAGE_FAILURE`. Delete and export failures do the same. A corrupt file is not rewritten as empty. Retention, when enabled, drops oldest records only after an explicit opt-in and reports the eviction count. When retention is disabled, the hard ceiling refuses the append. None of this is Trio's store. A failure in a shared store could otherwise block the therapy save that `TrioApp` performs on background.

**Upstream integration regressions.** The regression that matters is a change to Trio's dosing, storage, or project file. This phase's check is the source scan in `IsolationTests` (imports limited to Foundation, SwiftUI, and the core module; no driver or treatment-control identifiers; no package dependencies) plus `git diff` against `fc6f91cc7f3252f7986c91a36bc3b0afdc660c2b` limited to production paths. Both are recorded in the phase handoff. They show that **this change** did not edit production files. They do not show that a future merge of this package into the Xcode target would be free of regressions. That merge is not authorized.

### Required before any in-process Trio integration

1. An independent safety review of the integrated binary, performed separately from the change that adds the call site.
2. A separately authorized validation phase on a pump-disabled build, covering crashes, memory, thermal, battery, loop timing, lifecycle, and storage, with research forced off and forced on.
3. Explicit owner authorization. This phase does not grant it.

Until those exist, Aegis research stays in `aegis-observational` and in the offline Python engine.

---

## 10. Tests, compilation, and production isolation

### Regression tests in this package

`swift test` on the package covers:

- Dependency isolation: import allow-list, banned driver and treatment-control identifiers, empty package dependencies, pump-disabled presentation flags.
- Disabled-by-default settings, refusal to arm other controls while research is off, consent grant and revoke, wearable `withheld` versus preserved earlier records, and research disable clearing consent.
- Schema version rejection, live-pump payload rejection, explicit unknown versus known-empty versus unsupported, ignored unsupported command keys, withheld values that do not round-trip their payload.
- Storage append, hard ceiling without silent deletion, opt-in retention eviction, export, disarm after export, delete, corrupt file reported as unknown count rather than zero, write failure leaving the prior archive in place.
- Synthetic and prerecorded providers.
- Retrospective evaluation of a known native trajectory (absolute errors 0 mg/dL at the anchor and 2 mg/dL at 30 minutes on the synthetic series) and abstention when step size is unknown. Five minutes is not assumed.
- Resource sampling that leaves battery and thermal state unknown, and suspension when an injected memory sample exceeds the budget, with no record written.

Linux result, Swift 6.2.3 (`x86_64-unknown-linux-gnu`): 15 tests, 0 failures. The exact log is in the phase handoff, not repeated here as a substitute for an Apple build.

### Compilation status, stated separately

| Host | What ran | Result |
|---|---|---|
| Linux, Swift 6.2.3 | `swift test` for `aegis-observational` | Package compiled and 15 tests passed. SwiftUI was not linked (`swiftUILinked == false`). |
| macOS / Xcode / iOS | Not run. `xcodebuild` is not installed on this machine. | **No native Apple compilation result.** Do not read the Linux test run as an iOS or macOS build. |

### Production isolation

The research package is not a member of `Trio.xcodeproj`. Production targets, treatment algorithms, pump drivers, and the Trio UI were not modified. The isolation command and its empty production diff are in the phase handoff.

Private health data, private benchmark outputs, and personalized model artifacts are not part of this change.
