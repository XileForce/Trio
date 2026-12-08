# Phase 1.5 and Phase 2B engineering acceptance

Evidence for the `aegis` delivery. Nothing in this file is an unconditional PASS. A domain is PASS only where a command, a test, or a stored artifact says so. A missing transcript stays UNVERIFIED.

Reviewed baseline: `fc6f91cc7f3252f7986c91a36bc3b0afdc660c2b`. `main` at the time of this check: `0b29cd53415e7f0e668677749cad8daf81c68c2f`. Clean holdout metrics: commit `9e2a19fb2f6074576f014109ad1bb3c244a920ed`. Phase 1.5H merged as `86514c74f1813849c23bd77b6495a53773312424` (pull request #2, tip `7330411a6a848f6b9cb262be1fee3dd4ae72989f`). Phase 2B merged as `45b77cf18389a1f52fb205307357ccbbb08d1c84` (pull request #1, tip `3d871869ce7a16122353948d47be81705a32ca64`). `main` was not checked out and was not merged.

## Regression domains

Spec section 10 lists eleven domains. Bit-exact `build_many` is the twelfth row, added after the stale-window fix. "This delivery" means the pytest invocation recorded at the bottom of this file.

| Domain | Evidence | Status on this delivery |
| --- | --- | --- |
| Future covariate cache invalidation | `tests/test_phase15_python.py::test_future_covariate_changes_cache_identity_and_corruption_is_rejected`. Also `tests/test_cache_integrity.py::test_cache_invalidation_across_all_axes_and_corruption`. The clean holdout acceptance artifact records `cache_correctness` PASS at preprocessing hash `22b2ca8034a333da`, commit `9e2a19fb2`. | Passed in this delivery's pytest. The stored artifact already says PASS. |
| Context length and truncation | `test_context_length_truncation_is_explicit` and `tests/test_phase15_dev.py::test_truncated_context_cannot_become_a_finalist`. The holdout report lists consumed steps equal to requested steps for all eight lengths through 8,640, each under 32,768. | Passed in this delivery's pytest. The length table is in `12_PHASE1_5_BENCHMARK_AND_OUTCOME_SUMMARY.md`. |
| Time-zone handling | `test_timezone_dst_and_uncertain_future_travel` and `test_delayed_availability_uses_the_same_calendar_as_a_full_scan`. The 1.5C ablation records future-calendar fraction 0.0 where offsets do not match the passed zone. | Passed in this delivery's pytest. The ablation audit column is true for all seven modes. |
| Stable prediction scheduling | `test_prediction_schedule_is_stable_and_accounts_for_every_cutoff`. Holdout accounting partitions 87,346 cutoffs at each horizon with zero prediction failures. | Passed in this delivery's pytest. Accounting is in the benchmark summary. |
| Ensemble calibration | `test_ensemble_calibration_and_lightgbm_only_control` and `test_intervals_are_not_invented_and_restore_without_refit`. Holdout intervals are in the benchmark summary. Marginal quantile average is stored `joint_distribution=false`. | Passed in this delivery's pytest. |
| LightGBM-only controls | The same ensemble test. The holdout scores `Ensemble_LGB_Direct_Hybrid` and its equal-weight control beside every Chronos ensemble. Skill is defined against the LightGBM-only ensemble. | Passed in this delivery's pytest. |
| Cross-window isolation | `tests/test_chronos3_foundation.py::test_chronos3_offline_inference_and_batch_isolation` and `test_context_groups_dst_isolation_and_interval_totals`. Holdout forwards use `cross_learning=False`. | Passed in this delivery's pytest. |
| Bit-exact `build_many` | `tests/test_context_build_many.py::test_build_many_matches_independent_windows_under_c1_delay` and `test_preprocessing_version_invalidates_the_sliding_cache`. Requires `np.array_equal(..., equal_nan=True)` on 256 consecutive cutoffs, both covariate modes. | Passed in this delivery's pytest. |
| Model restoration | `test_model_restoration_and_frozen_future_evaluation`. Clean epoch `phase15_epoch`: Chronos probe max abs 0.0, tabular round-trip 5.68e-14, status PASS. | Probe result is from the clean holdout run. The unit test passed in this delivery's pytest. |
| Frozen future evaluation | The same restoration test, plus `tests/test_acceptance_and_prospective.py::test_freeze_and_prospective_embargo_enforcement` and `test_phase1_epochs_are_not_overwritten`. Prospective status of the clean epoch: `NO_POST_FREEZE_DATA_AVAILABLE`, 0 post-freeze cutoffs, all seven criteria failed because there is no post-embargo cutoff. | The unit tests passed. The prospective result is from the clean holdout run. It is not a prospective pass. |
| Research module dependency isolation | `aegis-observational/Tests/AegisObservationalTests/IsolationTests.swift`: `testResearchModuleImportsStayInsideFoundationAndSwiftUI`, `testNoTherapyOrPumpDriverReferences`, `testPumpDisabledHarnessConstants`. Linux Swift package test, 15 tests, 0 failures, recorded in pull request #1. | Passed on Linux. Not re-run on this Windows host. |
| Disabled-by-default UI and state | `SettingsStateTests.testEveryControlDefaultsDisabled`, `testConsentTransitionsCannotArmControlsWhileResearchIsOff`, `testSessionRefusesWorkUntilEnabledAndDisablesAgain`. `IsolationTests.testHarnessDoesNotClaimSwiftUIOnLinux`. | Passed on Linux as part of the 15. SwiftUI was not linked. |

`tests/test_acceptance_and_prospective.py::test_acceptance_gate_never_unconditionally_passes` locks the rule that a missing domain stays UNVERIFIED.

## Linux Swift package tests versus native compilation

Pull request #1 ran `swift test --package-path aegis-observational` with Swift 6.2.3 (swift-6.2.3-RELEASE) on `x86_64-unknown-linux-gnu`. The suite reported 15 XCTest cases and 0 failures: 4 isolation, 8 schema/storage/evaluation, 3 settings-state. The Swift Testing runner that followed reported 0 suites because the package uses XCTest.

**Native macOS / Xcode compilation: NOT RUN.** No `xcodebuild` and no macOS host were available for this delivery or for pull request #1. Linux `swift test` did not link SwiftUI. `AegisResearchSettingsView` is not an iOS or macOS build result.

This Windows delivery did not re-run `swift test`.

## Gate 1A

The clean holdout wrote `aegis-research/data_local/reports/05_PHASE15A_ACCEPTANCE_PRIVATE.md`. That artifact's overall status is **`UNVERIFIED`**. It is not a PASS.

| Domain in the artifact | Status | Detail stored with the clean run |
| --- | --- | --- |
| `privacy_enforcement` | PASS | Path-traversal containment and the private-filename scanner. |
| `cache_correctness` | PASS | Future-covariate, batch-isolation, and corruption checks at preprocessing `22b2ca8034a333da`, commit `9e2a19fb2`. |
| `trio_isolation` | PASS | 0 files modified in `Trio/`, `LoopKit/`, `.github/` versus `main`. |
| `leakage_tests` | UNVERIFIED | No verification evidence supplied to `evaluate_engineering_acceptance`. |
| `artifact_roundtrip` | UNVERIFIED | No verification evidence supplied. |
| `manifest_validation` | UNVERIFIED | No verification evidence supplied. |
| `insulin_quality` | UNVERIFIED | No verification evidence supplied. |

Overall is UNVERIFIED because four domains have no attached transcript. `ml_research/acceptance.py` does not default those to PASS. This delivery's pytest exercises the leakage, serialization, insulin, and cache modules. A green pytest is evidence those tests ran. It does not rewrite the stored Gate 1A object, and this report does not relabel that object PASS.

The private acceptance file's title still says "Phase 1.3" because the markdown writer reuses that heading. The body is the Phase 1.5 holdout artifact at commit `9e2a19fb2`.

## Production isolation

Command, from the repository root, after the two merges and before the documentation commit:

```
git diff --name-only origin/main..HEAD -- Trio LoopKit .github RileyLinkKit MinimedKit OmnipodKit DanaKit CGMBLEKit AlgorithmPackage Model Trio.xcodeproj Trio.xcworkspace TrioTests fastlane
```

Output: empty.

```
git diff --name-only fc6f91cc7f3252f7986c91a36bc3b0afdc660c2b..HEAD -- Trio LoopKit .github RileyLinkKit MinimedKit OmnipodKit DanaKit CGMBLEKit
```

Output: empty.

`git diff --name-only origin/main..HEAD` contains only these top-level trees: `.gitignore`, `aegis-observational/`, `aegis-research/`, `aegis-telemetry/`, `conductor/`. No `Trio/`, `LoopKit/`, pump driver, therapy, Xcode project, or `.github/` path.

`git diff --name-only fc6f91cc7f3252f7986c91a36bc3b0afdc660c2b..HEAD` is the Phase 1.5, 1.5H, and 2B delta. Complete list:

- `aegis-observational/.gitignore`
- `aegis-observational/Package.swift`
- `aegis-observational/Sources/AegisObservationalCore/DataProviders.swift`
- `aegis-observational/Sources/AegisObservationalCore/FieldPresence.swift`
- `aegis-observational/Sources/AegisObservationalCore/ObservationalRecords.swift`
- `aegis-observational/Sources/AegisObservationalCore/ResearchSession.swift`
- `aegis-observational/Sources/AegisObservationalCore/ResearchSettingsPresentation.swift`
- `aegis-observational/Sources/AegisObservationalCore/ResearchStorage.swift`
- `aegis-observational/Sources/AegisObservationalCore/ResourceMonitor.swift`
- `aegis-observational/Sources/AegisObservationalCore/RetrospectiveEvaluation.swift`
- `aegis-observational/Sources/AegisObservationalHarness/AegisResearchSettingsView.swift`
- `aegis-observational/Tests/AegisObservationalTests/IsolationTests.swift`
- `aegis-observational/Tests/AegisObservationalTests/SchemaStorageEvaluationTests.swift`
- `aegis-observational/Tests/AegisObservationalTests/SettingsStateTests.swift`
- `aegis-observational/Tests/Fixtures/partial_archive.json`
- `aegis-observational/docs/PHASE2B_NATIVE_OBSERVATIONAL_ARCHITECTURE.md`
- `aegis-research/docs/11_PHASE1_5H_MOBILE_EXPORT_FEASIBILITY.md`
- `aegis-research/ml_research/cli.py`
- `aegis-research/ml_research/foundation/benchmark.py`
- `aegis-research/ml_research/foundation/calibration.py`
- `aegis-research/ml_research/foundation/chronos3.py`
- `aegis-research/ml_research/foundation/chronos_limits.py`
- `aegis-research/ml_research/foundation/context.py`
- `aegis-research/ml_research/foundation/ensembles.py`
- `aegis-research/ml_research/foundation/performance.py`
- `aegis-research/ml_research/foundation/phase15_dev.py`
- `aegis-research/ml_research/foundation/phase15_holdout.py`
- `aegis-research/ml_research/foundation/phase15_run.py`
- `aegis-research/ml_research/foundation/restoration.py`
- `aegis-research/ml_research/foundation/schedule.py`
- `aegis-research/ml_research/mobile_export/__init__.py`
- `aegis-research/ml_research/mobile_export/chronos_fixed.py`
- `aegis-research/ml_research/mobile_export/chronos_pathways.py`
- `aegis-research/ml_research/mobile_export/export_ops.py`
- `aegis-research/ml_research/mobile_export/lightgbm_mobile.py`
- `aegis-research/ml_research/prospective.py`
- `aegis-research/scripts/run_mobile_export_feasibility.py`
- `aegis-research/tests/test_acceptance_and_prospective.py`
- `aegis-research/tests/test_context_build_many.py`
- `aegis-research/tests/test_mobile_export_feasibility.py`
- `aegis-research/tests/test_phase15_dev.py`
- `aegis-research/tests/test_phase15_python.py`

`aegis-observational/Tests/Fixtures/partial_archive.json` is a synthetic fixture (`origin` `prerecorded`, producer `phase2b-fixture`, `livePumpAttached` false). It is not an export.

`aegis-telemetry/` remains in the tree relative to `main` from earlier research. Phase 2B discontinues it as an end product. This delivery does not delete it and does not extend it.

## Private data stays outside Git

`.gitignore` ignores `data_local/`, `models_local/`, `aegis-research/data_local/`, and `aegis-research/models_local/`, including reports and caches. The clean holdout JSON, the matched 1.5E JSON, the freeze directory, and the quarantined epoch are under those ignored trees. `git check-ignore` on the three public docs in this delivery must print nothing (they are tracked). The documentation commit's privacy pre-commit hook runs `aegis-research/scripts/pre_commit_privacy_check.py`.

## Pytest, ruff, and the mobile-export tests

`ruff check ml_research tests`, from `aegis-research` with the project virtualenv, reported "All checks passed!" after the two merges, before this documentation commit.

Pytest, from `aegis-research`, project virtualenv, after both merges:

```
.\.venv\Scripts\python.exe -m pytest -q --tb=line
```

Exit code 1. Elapsed about 221 seconds. 91 passed, 2 failed. The failures are both in `tests/test_mobile_export_feasibility.py`:

- `test_lightgbm_direct_and_hybrid_export`
- `test_chronos_fixed_shape_parity_and_export_attempt`

Both raise `ModuleNotFoundError: No module named 'coremltools'` at `ml_research/mobile_export/lightgbm_mobile.py:240` (`import coremltools`). This virtualenv also has no `onnx` and no `onnxruntime` (`importlib.util.find_spec` is false for all three). The LightGBM test reaches that import only after the booster export helpers return, and then the missing import aborts the test before the assertions. This Windows run therefore does not confirm ONNX parity and does not confirm the Chronos export attempt.

Pull request #2, on the Linux cloud VM with `onnxruntime` and `coremltools` installed, recorded the same file as 2 passed. That result stands for that host. It is not this Windows run. `coremlcompiler` is absent here, and native `MLModel` execution is not claimed.

The other 91 tests passed, including the bit-exact `build_many` test, the Phase 1.5 cache and schedule tests, leakage, serialization, and insulin-quality tests. sklearn imputer warnings and one XGBoost device warning only. Those 91 passes do not change the stored Gate 1A object from `UNVERIFIED`.
