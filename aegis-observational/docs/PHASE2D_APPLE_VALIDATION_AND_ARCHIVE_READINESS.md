# Phase 2D Apple Validation and Archive Readiness

**Phase:** 2D sections 13 and 15
**Repository:** XileForce/Trio
**Reviewed baseline:** `e54e7147109d945cf075bec84dbd0bc1e1c399db` on `aegis`
**Package:** `aegis-observational/`
**Operating mode:** Observational research only
**Installation authorization:** None
**Production Trio, LoopKit, TrioTests, signing, CI, and TestFlight:** Not modified

This dossier records the Apple-toolchain investigation, the defects fixed in guarded paths, and the multi-epoch synthetic archive gate. It does not authorize embedding the module in Trio, installing it on a phone, or changing insulin delivery.

---

## 1. Native compilation

**Result: `NATIVE_VALIDATION_REQUIRED`.**

This host is Ubuntu 24.04, `x86_64`. The investigation looked for an Apple SDK and did not find one.

| Host | What it can prove | This run |
|---|---|---|
| Linux Swift 6.2.3 (`swift-6.2.3-RELEASE`, `x86_64-unknown-linux-gnu`) | Package build, Linux logic, XCTest | Executed. Toolchain at `/home/ubuntu/swift-toolchain/swift-6.2.3-RELEASE-ubuntu24.04`. See section 4. |
| `xcodebuild` / `xcrun` / Xcode.app | iOS and macOS compilation of Darwin, UIKit, file protection, and SwiftUI | Absent. `xcodebuild`, `xcrun`, and `sw_vers` are not on `PATH`. `/Applications/Xcode.app` is absent. |
| `xtool` | Cross-building Apple targets from Linux, when installed | Absent. Not run. |
| Host `clang` 18.1.3 | Linux C compilation | Present. It is not an Apple SDK and was not used to typecheck Darwin or UIKit. |

No signing identity was read. `.github/` was not edited. No production workflow ran.

Apple-only source remains behind `#if` / `canImport` and was not typechecked:

- `ResourceMonitor` Mach resident memory, `task_thread_times_info`, `ProcessInfo` thermal state and Low Power Mode, and UIKit battery reads
- `ResearchFileProtection` / `URLResourceValues.fileProtection` (`completeUntilFirstUserAuthentication`), compiled only for `os(iOS)`
- SwiftUI bodies in `RetrospectiveResearchViews.swift` and `AegisResearchSettingsView.swift`

A later unsigned check belongs on a Mac, inside `aegis-observational` only: `swift test`, then an unsigned `xcodebuild` of the package for a generic iOS destination. That check must not use the Trio production signing identity, must not edit `.github/workflows`, and must not upload to TestFlight.

## 2. Apple-path audit

The Linux compiler typechecked every path that is not inside an Apple `#if`. `ApplePlatformAuditTests` reads the guarded sources and checks that the Apple APIs stay behind those conditions. On this host it also checks the Linux resource sample and the disabled-session gates.

What the audit confirmed, and what changed:

| Path | Finding | Change |
|---|---|---|
| Experimental forecast identity | `validateStructure` treated `modelID` + origin as unique. Two artifact versions of one model at one origin could not be sealed, while the chart already filters on artifact version. | Uniqueness is `ModelVersionKey` plus origin. `ModelVersionKey` itself is unchanged. A repeated composite key is still `duplicate("experimental_forecast")`. |
| Chart curves | Curve ids used only `modelID`. Error and coverage used the first `aegis_point` curve, so two co-stored versions could be drawn as one series or scored as one of them. | Curve ids include model id, artifact version, feature contract, calibration version, and evaluation protocol. Error and coverage are computed only when exactly one available curve of that kind is on the chart. An unfiltered multi-version chart reports no matched pairs. |
| Dashboard SwiftUI identity | `ForEach` used `modelID`. Two rows that share a model id and differ by artifact, calibration, or protocol are illegal in `ForEach`. Context-finding ids used the string, so a repeated sentence would also collide. | `ForEach` uses `versionKey`. The row label includes calibration version and evaluation protocol. Findings use their offset. These view bodies were not typechecked here. |
| Settings tasks | Each toggle started an unstructured task. A slower older task could call `replaceSettings` after a newer toggle and publish the stale value. | The view keeps `settingsGeneration`. The task and `reload` return when the generation has moved. The view is `@MainActor` and remains inside `canImport(SwiftUI)`. Not typechecked here. |
| File protection | `applyFileProtection` ran on the root directory and on files written by `writeAtomic`. The `records` and `provenance` directories were created and not named in that call. | After those directories exist, protection is applied to the root, `records`, and `provenance`. The policy is still `completeUntilFirstUserAuthentication`, and only the `os(iOS)` body sets it. `fileProtectionApplied` stays false on Linux. |
| Mach `task_info` count | The Darwin count used `MemoryLayout.stride / MemoryLayout<integer_t>.stride`. The Darwin `MACH_TASK_BASIC_INFO_COUNT` form is `size / sizeof(natural_t)`. | Both resident-memory and task-time counts use `.size / MemoryLayout<natural_t>.size`. This branch was not compiled here. |
| Artifact load, cancellation, disabled state | `CompiledLightweightModel` does not import Darwin, UIKit, or SwiftUI. A disabled session refuses `loadLightweightModel` before a parse. `sampleResources` captures the activity-gate epoch and checks it again after the resource hook. | No change to that gate. `ApplePlatformAuditTests` loads `{}` while disabled and expects `researchDisabled`. After research is enabled, a hook that calls `resetSession` makes `sampleResources` throw `cancelled`. Research stays enabled, so the operating state remains `.observational`, and `modelLoadCount` stays 0. |
| Linux resources | Thermal state, battery, Low Power Mode, and task duration are not observable here. Resident memory is `VmRSS`. | Unchanged. The audit sample observed known resident memory and unknown thermal, battery, battery state, Low Power Mode, and task duration. Overrides replace those fields, so the test does not depend on a live device reading. |

`aegis.trajectory_timing.v1`, maturity statuses, revision ranking, and `ModelVersionKey` (`modelID`, artifact version, feature-contract version, calibration version, evaluation protocol) are the same contracts as the Phase 2C review. SHA-256 of an archive still excludes `shadow_prediction_meaning`. The multi-epoch gate checks that phrase itself because the digest does not.

## 3. Multi-epoch offline feedback

`MultiEpochRetrospectiveState.validate` accepts sealed `aegis.archive.v1` epochs in chronological order. The synthetic epochs are built in `MultiEpochArchiveTests` and sealed with the existing canonical digest. No live observer and no experimental forecast service are involved.

| Epoch | Role | Period (UTC) | Model versions | What the matured archive adds |
|---|---|---|---|---|
| `training-2024-01` | `training` | 2024-01-01 through 2024-01-31 | `synthetic-persistence` `train-v1` `cal-train` | Winner revision 2 (glucose 100, 100). Loser revision 1 (50, 50) and retracted revision 3 (1, 1) share the forecast timestamps and are excluded from completed evidence. |
| `training-2024-02` | `training` | 2024-02-01 through 2024-02-29 | Same `train-v1` key as January | One matured outcome. The forecast point is 90 and the outcome is 100. |
| `independent-eval-2024-06` | `independent_evaluation` | 2024-06-01 through 2024-06-30 | `synthetic-persistence` `eval-v2` and `synthetic-ridge` `ridge-v1`, both `cal-eval` | One outcome of 100, 100 scored separately for each version. |

Every experimental forecast uses `aegis.trajectory_timing.v1` with convention `future_only`, a 300-second first step, and a 300-second stride. January and the evaluation epoch have points at `+5m` and `+10m`. February has `+5m`. `evaluation_mode` is the epoch role (`training` or `independent_evaluation`), which is the `ModelVersionKey.evaluationProtocol`.

`shadow_prediction_meaning` on every sealed document is `paired_alternative_forecast_under_trio_policy_not_counterfactual`. Treatment-regime provenance is the label `synthetic_observational` with `counterfactual_treatment_outcome` set to `false`. It is not a delivery command.

The gate requires all of the following. The test also checks the numbers below.

- Forecast records are equal, and their canonical SHA-256 is equal, before and after outcomes are linked. The stored document's `matured_outcomes` array is empty. Linking that array onto the stored document and resealing is `outcomeAttachedToForecastBody`.
- A changed point on the linked document, resealed, is `forecastMutated`.
- The January forecast file was written under a temporary directory. Writing the later epoch files did not change those bytes.
- January completed evidence is outcome `jan-winner` only. `jan-loser` and `jan-retracted` are excluded. Completed observations are 2. Dashboard compared pairs are 2, not 6. Chart MAE is 5 mg/dL and RMSE is `sqrt(50)`. Horizon MAE is 0 at 5 minutes and 10 at 10 minutes. Matured chart points are 100 and 100. The point curve's timestamp source is `trajectoryTiming`, at `2024-01-03T12:05:00Z` and `2024-01-03T12:10:00Z`.
- February uses the same version key and is a separate dashboard row. Its chart MAE is 10 mg/dL and its compared-pair count is 1. A dashboard built from January and February concatenated reports one row and 3 compared pairs. The retrospective state does not publish that pooled row (`poolsEvidenceAcrossEpochs` is false).
- The evaluation dashboard has two rows, `eval-v2` then `ridge-v1`, both `independent_evaluation`. Horizon MAE is 30 and 0. Those keys are disjoint from the training key. The chart for the first version (persistence) has MAE 30. The ridge chart has MAE 0. With no artifact filter, two available point curves remain and matched pairs are 0, so the errors are not blended.
- Training periods end before the independent-evaluation period starts. Record ids and origins are unique across epochs. Setting February's start equal to January's end is `periodOverlap`.
- Replacing the evaluation phrase with `counterfactual_treatment_effect` leaves `validate()` successful, because the phrase is outside the digest, and `MultiEpochRetrospectiveState.validate` then throws `framing`. Adding `recommendedBolusUnits` makes `decodeValidated` throw `treatmentCommand`.
- Every chart and dashboard is `offlineReadOnly`. Live overlay, alerts, widgets, Live Activities, dosing advice, ML hyperparameters, a live observer, and active-device installation are false.

## 4. Linux test run

America/Los_Angeles:

- Command: `swift test --package-path /agent/repos/Trio/aegis-observational`
- Toolchain: Swift 6.2.3 (`swift-6.2.3-RELEASE`), target `x86_64-unknown-linux-gnu`
- Started: 2:55 PM Pacific on Dec 8, 2026 (`2026-12-08 22:55:58Z`)
- Finished: 2:56 PM Pacific on Dec 8, 2026 (`2026-12-08 22:56:08Z`)
- Result: 60 tests, 0 failures, exit 0
- Compiler diagnostics: no `warning:` lines in the log

The 60 tests are the previous 56 plus `ApplePlatformAuditTests` (1) and `MultiEpochArchiveTests` (3). `GoldenParityTests` still passes. This phase does not change `LightweightModel` or `CompiledLightweightModel`.

## 5. Boundary

| Category | Items |
|---|---|
| Shown on this host | Linux `swift test` of the package. Multi-epoch immutability, separate outcome linking, version isolation, non-duplicated revisions, disjoint training and independent-evaluation periods, non-counterfactual framing, and offline retrospective view models on synthetic sealed archives. Disabled artifact load and cancelled resource sampling. |
| Not shown | Compilation or execution of Darwin, UIKit, `FileProtectionType`, or SwiftUI. Numerical behavior of Mach memory and task-time reads. File protection on an iOS device. Any phone installation. |
| Prohibited | Edits under `Trio/`, `LoopKit/`, `TrioTests/`, or `.github/`. Production signing, TestFlight, live experimental forecasts, and treatment commands. |
