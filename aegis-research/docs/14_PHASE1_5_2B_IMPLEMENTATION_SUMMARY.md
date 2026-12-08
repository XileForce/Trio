# Phase 1.5 and Phase 2B implementation summary

Reviewer index for the `aegis` delivery. Forecasting outcome and deployment status are separate labels.

- Forecasting: **`CHRONOS_COMPLEMENTARY_VALUE_VERIFIED_OFFLINE`**. The 30-minute skill of the fitted full ensemble versus the LightGBM-only ensemble is 0.96% with block-bootstrap interval [0.80, 1.12] on 77,449 holdout rows. The 15, 60, and 120-minute intervals also sit above zero. Tables are in `12_PHASE1_5_BENCHMARK_AND_OUTCOME_SUMMARY.md`.
- On-device Chronos-3 Mini: **`MOBILE_EXPORT_BLOCKED`**. See `11_PHASE1_5H_MOBILE_EXPORT_FEASIBILITY.md`. Do not put Chronos in the app from this result.
- Native direction: new observational work lives in `aegis-observational/`. The specification is `aegis-observational/docs/PHASE2B_NATIVE_OBSERVATIONAL_ARCHITECTURE.md`. `aegis-telemetry/` is discontinued as an end product. It is still in the tree from earlier research and was not extended here.

`main` was not modified. Production Trio, LoopKit, pump drivers, and therapy code were not modified. No application was installed on a phone. No pump was contacted.

## Seventeen deliverables

| # | Deliverable | Where it lives |
| --- | --- | --- |
| 1 | Corrected full-holdout benchmark | `12_PHASE1_5_BENCHMARK_AND_OUTCOME_SUMMARY.md`. Private: `aegis-research/data_local/reports/05_PHASE15A_HOLDOUT_PRIVATE.md` and `phase15_holdout_summary.json`. |
| 2 | Full Trio-era comparison | Same public summary, Trio section. 3,226 cutoffs. Aggregation-min hypo70 and hypo54 are `INSUFFICIENT_DATA_RARE_EVENTS` (1 episode each). |
| 3 | Extended context-length analysis | Public summary, section 1.5B. Eight lengths, 72 through 8,640 steps, all consumed in full. Resource finalist 2,016. Private: `aegis-research/data_local/reports/phase15_dev/05_PHASE15B_CONTEXT_PRIVATE.md`. |
| 4 | Contextual ablation | Public summary, section 1.5C. Private: `aegis-research/data_local/reports/phase15_dev/05_PHASE15C_ABLATION_PRIVATE.md`. |
| 5 | LightGBM-only versus Chronos ensemble | Public summary, nine-candidate tables and fitted weights. Marginal skill is the full ensemble versus `Ensemble_LGB_Direct_Hybrid`. |
| 6 | Independently calibrated ensemble intervals | Public summary, interval section. Primary method conformalized residual. Quantile average is `joint_distribution=false`. |
| 7 | Chronos low-glucose research | Public summary, section 1.5E. Private: `aegis-research/data_local/reports/phase15_dev/05_PHASE15E_INTERVAL_MIN_PRIVATE.md` and `phase15e_matched_summary.json`. |
| 8 | Frozen research artifacts | Gitignored `aegis-research/data_local/freeze/phase15_epoch`. Restoration max abs 0.0. The broken epoch is quarantined at `aegis-research/data_local/cache/quarantine_slide_bug_phase15_epoch/`. |
| 9 | Prospective evaluator | Status `NO_POST_FREEZE_DATA_AVAILABLE`. Private: `aegis-research/data_local/reports/05_PHASE15G_PROSPECTIVE_PRIVATE.md`. |
| 10 | Mobile export feasibility | `11_PHASE1_5H_MOBILE_EXPORT_FEASIBILITY.md`. Code under `aegis-research/ml_research/mobile_export/`. |
| 11 | Native observational architecture | `aegis-observational/docs/PHASE2B_NATIVE_OBSERVATIONAL_ARCHITECTURE.md`. |
| 12 | Swift research module and synthetic harness | `aegis-observational/`. Linux Swift 6.2.3: 15 tests, 0 failures, in pull request #1. |
| 13 | Mock Aegis settings interface | `aegis-observational/Sources/AegisObservationalHarness/AegisResearchSettingsView.swift` and `ResearchSettingsPresentation.swift`. Defaults off. SwiftUI was not linked on Linux and was not compiled with Xcode. |
| 14 | Engineering acceptance | `13_PHASE1_5_2B_ENGINEERING_ACCEPTANCE.md`. Stored Gate 1A overall remains `UNVERIFIED`. |
| 15 | Production isolation | Same acceptance report. Diff against `main` and against `fc6f91cc7f3252f7986c91a36bc3b0afdc660c2b` contains no production Trio, LoopKit, pump, therapy, or `.github` path. |
| 16 | Public-safe implementation summary | This file. |
| 17 | Private benchmark reports | Gitignored under `aegis-research/data_local/reports/`. Paths are listed below. They are not in Git. |

Other private files kept outside Git:

- `aegis-research/data_local/reports/05_PHASE15A_ACCEPTANCE_PRIVATE.md`
- `aegis-research/data_local/reports/phase15_dev/05_PHASE15D_COMPLEMENTARY_PRIVATE.md`
- `aegis-research/data_local/reports/phase15_dev/phase15_dev_summary.json`
- `aegis-research/data_local/reports/phase15_dev/phase15b_finalists.json`
- `aegis-research/data_local/reports/phase15_dev/float16_batch_sweep.json`
- `aegis-research/models_local/` (checkpoint weights)

## What changed in code

On top of baseline `fc6f91cc7f3252f7986c91a36bc3b0afdc660c2b`:

- Chronos benchmark, context builder, ensembles, schedule, cache, restoration, and prospective evaluation under `aegis-research/ml_research/foundation/` and `aegis-research/ml_research/prospective.py`.
- `ReusableCausalSequenceBuilder.build_many` rebuilds every bin a newly visible record can change. Preprocessing identity `phase15_exact_v2`. Regression test `aegis-research/tests/test_context_build_many.py`. Commit `9e2a19fb2`.
- Mobile export feasibility package and `aegis-research/tests/test_mobile_export_feasibility.py`, from pull request #2.
- Isolated Swift package `aegis-observational/`, from pull request #1. Pump disabled, treatment control unlinked, research off by default.

The first finalist numbers that carried `RETAIN_CHRONOS_CHALLENGER` were produced by the stale slider. Those figures are withdrawn. The label in this file is the clean rerun.

On this Windows host, `ruff check ml_research tests` passed. `pytest -q` was 91 passed and 2 failed. Both failures are `tests/test_mobile_export_feasibility.py` raising `ModuleNotFoundError: No module named 'coremltools'`. `onnx` and `onnxruntime` are also absent in this virtualenv. Pull request #2 recorded that file as 2 passed on Linux with those packages installed. Details are in `13_PHASE1_5_2B_ENGINEERING_ACCEPTANCE.md`.

## Blockers before native Trio integration or a phone build

- Gate 1A overall is `UNVERIFIED`. Privacy, cache correctness, and Trio isolation passed inside the holdout artifact. Leakage tests, artifact round-trip, manifest validation, and insulin quality had no transcript attached to that artifact.
- Prospective evidence does not exist yet. The historical holdout was scored. No post-freeze export has been evaluated.
- On-device Chronos-3 Mini is blocked. Unmodified Core ML conversion fails. No `.mlpackage` was saved. No Apple `MLModel` ran. FP16 ML Program and 4-bit palettization were not delivered as an iPhone model.
- LightGBM exports to ONNX and to text on the Linux feasibility run. Core ML conversion of LightGBM was not achieved. That ONNX result is not an iPhone result.
- Native macOS and Xcode compilation of the SwiftUI harness was not run. Linux package tests do not link SwiftUI.
- In-process Trio integration is not authorized. It needs its own safety review and a pump-disabled validation phase. The owner continues on the existing Trio installation. This work does not replace it.
- Hypo54 has 2 development episodes and 1 Trio-era episode. Both are `INSUFFICIENT_DATA_RARE_EVENTS`. The 0.20 threshold was not tuned and must not be tuned on those counts.
- The Trio-era skill interval of the full ensemble includes zero. Complementary value was shown on the full holdout, not on the Trio-era slice alone.
- Do not merge `aegis` into `main` as part of this delivery.
