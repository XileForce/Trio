# Phase 1.6 and Phase 2C final acceptance

Public aggregate acceptance report for branch `aegis`. It covers the Phase 1.6 research program and the Phase 2C observational module after pull requests 3, 4, and 5 were merged. Raw exports, per-window records, personal timestamps, and personalized weights stay outside Git under `aegis-research/data_local/` and `aegis-research/models_local/`.

Reviewed baseline: `e7b78a05375f59d3336ec051e341a24c2a91ceac`. This report does not authorize treatment, pump communication, phone installation, or a merge into `main`.

## Official gates

| Gate | Verdict |
| --- | --- |
| Gate 1A | `PASS` |
| Gate 1B | `RETAIN_LIGHTGBM_INCUMBENT` |
| Gate 1C | `PASS_FREEZE_READY` |
| Mobile portability | `NATIVE_VALIDATION_REQUIRED` for the compact finalists. `MOBILE_EXPORT_BLOCKED` for Chronos-3 Mini |
| Native observational | `PASS_LINUX_SWIFT_NATIVE_VALIDATION_REQUIRED` |

Prospective evidence is `NO_POST_FREEZE_DATA_AVAILABLE`. The historical holdout is not prospective evidence.

## 0. Mission

Aegis remains an optional, disabled-by-default research subsystem. Python on the research workstation is where models are trained and compared. Swift in `aegis-observational/` is an independent observational runtime. No model family is the permanent architecture. LightGBM stays the incumbent because the matched holdout did not show a challenger ahead at both 30 and 60 minutes.

## 1. Current research findings

Phase 1.5 left Chronos-3 Mini complementary on a historical holdout and blocked on the phone. Phase 1.6 screened compact LSTM and PatchTST, Chronos-2 small (zero-shot, full fine-tune, and LoRA), Chronos-3 Tiny, and a bounded Chronos-2 120M zero-shot rescore. On the matched historical holdout (12,785 scored origins) the LightGBM-only ensemble remains ahead at 30 minutes (MAE 13.85 mg/dL) and 60 minutes (MAE 21.76 mg/dL). No finalist and no ensemble beat it at both horizons with a paired block-72 interval above zero.

The closest 30-minute result is a dev-fit MAE blend of PatchTST, Chronos-2 small full, and Chronos-3 Tiny (holdout MAE 13.84). Its 60-minute MAE is 23.00, and every block-length skill interval at 60 minutes is entirely negative. Compact PatchTST is the best model that emits a real 48-step path at 180 and 240 minutes, and it still trails LightGBM at the primary horizons.

## 2. Mandatory safety and repository restrictions

Work landed only on `aegis`. `main` was not checked out, edited, or pushed. `git diff --stat origin/main...HEAD` and `git diff --stat e7b78a05375f59d3336ec051e341a24c2a91ceac...HEAD` are empty for `Trio/`, `LoopKit/`, `TrioTests/`, and `.github/`. There is no live forecast, dosing advice, automatic promotion, or phone install in this delivery.

## 3. Phase 1.6A — Privacy

Owner-authorized public artifacts are aggregate metrics, comparisons, engineering reports, and architecture descriptions. The privacy pre-commit hook scans staged files. Personalized weights, adapters, raw exports, and per-window archives stay gitignored. Public pretrained checkpoints may be downloaded. Personal series are not uploaded.

## 4. Phase 1.6B — Gate 1A and environments

Gate 1A was re-run on 8 December 2026 (Pacific) with Python 3.12.12, torch `2.11.0+cu128`, chronos-forecasting `3.0.0`, numpy 2.5.5, lightgbm 4.7.0, scikit-learn 1.9.1, pytest 9.2.0, and ruff 0.17.6. Config hash `7c141786957ed23e`. Overall `PASS`. Transformers stayed `5.27.0` and was not upgraded.

| Domain | Result | Test ids |
| --- | --- | ---: |
| privacy_enforcement | PASS | 10 |
| leakage_tests | PASS | 15 |
| cache_correctness | PASS | 6 |
| insulin_quality | PASS | 4 |
| manifest_validation | PASS | 1 pytest id, plus 9 manifest hashes |
| artifact_roundtrip | PASS | probe reload, overwrite refusal, 59-file hash |
| trio_isolation | PASS | empty diffs against `origin/main` and the baseline |

Phase 1.3 (19 files), Phase 1.4 (19 files), and `phase15_epoch` (21 files) hashed the same before and after. `assert_epoch_writable` refused the existing epoch. Evidence is gitignored at `aegis-research/data_local/reports/phase16_gate1a/evidence.json`.

Optional dependency groups live in `requirements-core.txt`, `requirements-sequence.txt`, `requirements-foundation.txt`, `requirements-finetune.txt`, `requirements-mobile.txt`, `requirements-swift.txt`, and the separate `requirements-export.txt`. Missing Core ML and ONNX packages skip with `BLOCKED`. They do not count as a pass. The research virtualenv was not rebuilt and was not downgraded to torch 2.7.

## 5. Phase 1.6C — Expanded training group

Feasibility is in `15_PHASE1_6C_MODEL_FEASIBILITY_AND_LITERATURE.md` (pull request 3, `544f5b5eee3723f1606006d4c97fa48ed7851c56`).

| Candidate | Verdict |
| --- | --- |
| `autogluon/chronos-2-small` | Trained: zero-shot, full fine-tune, LoRA |
| `amazon/chronos-3-mini` @ `5cb6b99d5bc3d8c2817dd54045e683835aba4746` | Kept. Not fit. `Chronos3Pipeline.fit` raises `NotImplementedError` |
| Compact LSTM and compact PatchTST | Trained from scratch on causal tensors |
| `amazon/chronos-3-tiny` | Zero-shot screen, carried to the holdout |
| `amazon/chronos-3-small` | Zero-shot screen. No 1 mg/dL gain over Tiny. Not carried forward |
| `amazon/chronos-3-base` and Large | Not loaded |
| `amazon/chronos-2` (120M) | Zero-shot rescore. Lost to Chronos-2 small. LoRA guard passed and the short dev score got worse. Not a holdout finalist |
| `google/timesfm-2.5-200m-pytorch` | Optional 32-window smoke. Pins did not move. Not a selection model |
| CGM-LSM, Nature GluFormer, official GlucoFM, TimesFM 3.0 | `BLOCKED` or `DEFERRED`. No random-init stand-in |

GlucoFM-Bench (arXiv 2606.06881) is why LSTM stayed a first-class screen. Its 17.97 mg/dL RMSE is not an Aegis target. Published Ohio and pooled RMSE figures are not on this leaderboard.

## 6. Phase 1.6D — Personalization

Chronos-2 small on the first 256 development windows, context 288: zero-shot 60-minute MAE 24.71, full fine-tune 24.53, LoRA 24.66. LoRA stayed a `PeftModel` at 411,264 / 28,345,888 trainable parameters (1.45 percent) with no fallback warning. The 120M LoRA guard passed at 1,206,912 / 120,684,576 (1.00 percent), under the 5 percent cap, and was not promoted.

PatchTST history strategies on the full development cut: full history 60-minute MAE 24.67 beat recent 12, 6, and 3 month fits, recency weighting, regime-only, and pretrain-then-adapt. Three months of recent data was not sufficient (60-minute MAE 41.97).

## 7. Phase 1.6E — Shared framework

`ml_research.phase16` registers incumbents and challengers through one spec. Thirteen metadata fields are recorded for every entry. `build` raises unless the slot is `TRAINABLE`. Blocked slots cannot be replaced by a randomly initialized model of the same name. Trajectory kinds that are recursive rollouts or naive interpolations score as `UNVALIDATED`.

## 8. Phase 1.6F — Causal sequence contract

The Chronos-2 lock forces each task to `context_length + prediction_length` with `min_past == context_length`, so the stock slicer cannot pull a delayed point into the context. `cross_learning` stays false. Known future covariates are only the deterministic calendar terms. Missing insulin and meals stay missing. Leakage tests cover delayed points, overlapping windows, future covariates, partition crossings, and a label spike that must not change the locked context.

## 9. Phase 1.6G — Forecast trajectories

Horizons are 30, 60, 120, 180, and 240 minutes at 5-minute steps, at most 48 points. Endpoint MAE stays the primary comparison. Mean-step MAE, integrated error, turning-point error, and trend accuracy are separate. Frozen LightGBM and Ridge heads are `ENDPOINT_ONLY`. A `future_only` 48-step path covers +5 minutes through +240 minutes. `origin_inclusive` covers the origin through +235 minutes. `unknown` synthesizes no timestamps and is excluded from horizon-matched error.

## 10. Phase 1.6H — Champion-challenger holdout

Matched Wave 2 origins, context 288, horizon 48, stride 6. 12,973 candidate origins, 12,785 scored. Phase 1.5 caches were read, not rewritten. Chronos-3 Mini was not re-inferred. Frozen LightGBM and Ridge bundles were inferred, not refit. Cohort counts: full matched 12,785, Trio-era 498, insulin-observed 694, CGM-only 0. Every scored origin had wearable context in the trailing 6 hours, so the CGM-only mask is empty.

Endpoint MAE / RMSE in mg/dL, full matched:

| Model | 30 | 60 | 120 |
| --- | ---: | ---: | ---: |
| LightGBM-only ensemble | 13.85 / 18.90 | 21.76 / 28.96 | endpoint head only |
| LightGBM direct | 13.94 / 18.99 | 21.90 / 29.18 | endpoint head only |
| LightGBM hybrid | 13.86 / 18.95 | 21.90 / 29.09 | endpoint head only |
| Ridge frozen | 14.74 / 20.12 | 23.57 / 31.17 | endpoint head only |
| Chronos-3 Mini contextual | 14.26 / 19.89 | 22.34 / 30.52 | 31.90 / 43.02 |
| Chronos-3 Mini CGM | 14.68 / 20.46 | 22.98 / 31.38 | 33.36 / 45.02 |
| Chronos-2 small full | 14.28 / 20.20 | 23.80 / 33.11 | 37.20 / 50.69 |
| Chronos-3 Tiny | 14.16 / 20.10 | 24.55 / 33.87 | 39.52 / 53.25 |
| PatchTST compact | 15.90 / 21.71 | 24.24 / 32.20 | 33.61 / 44.63 |
| LSTM compact | 17.03 / 23.96 | 25.80 / 34.48 | 37.14 / 49.92 |
| Persistence | 16.85 / 23.09 | 28.22 / 38.00 | 45.43 / 59.99 |

120 / 180 / 240 row counts are 12,690 / 12,673 / 12,666. PatchTST at 180 and 240 minutes is 38.06 / 49.88 and 38.73 / 50.47. LSTM is 43.25 / 57.49 and 45.44 / 59.53. Chronos-2 small full is 45.34 / 60.54 and 48.94 / 64.37. The Phase 1.5 Mini cache ends at 120 minutes.

The ranking does not flip on Trio-era (n=498) or insulin-observed (n=694). LightGBM-only 30/60 MAE is 14.50 / 22.08 on Trio-era and 14.94 / 21.93 on insulin-observed.

Skill against the LightGBM-only ensemble is `1 - MAE_model / MAE_incumbent`. Block-72 intervals:

| Model | 30 min skill | 60 min skill |
| --- | ---: | ---: |
| PatchTST compact | -14.76 [-16.78, -13.09] | -11.44 [-13.06, -9.96] |
| Chronos-2 small full | -3.06 [-4.67, -1.62] | -9.41 [-11.28, -7.73] |
| Chronos-3 Mini contextual | -2.96 [-4.73, -1.04] | -2.69 [-4.33, -1.03] |
| Chronos-3 Tiny | -2.24 [-4.03, -0.69] | -12.85 [-14.97, -10.92] |
| LSTM compact | -22.94 [-25.01, -20.76] | -18.60 [-20.40, -16.80] |
| MAE ensemble | +0.08 [-1.46, +1.42] | -5.70 [-7.28, -4.15] |

The sign does not flip at block lengths 12, 24, 48, or 72.

## 11. Phase 1.6I — Ensembles

Members were compact PatchTST, compact LSTM, Chronos-2 small full, and Chronos-3 Tiny. LightGBM was not a member. Weights were fit on the development selection slice only. 60-minute MAE weights (PatchTST, LSTM, Chronos-2 full, Tiny) were 0.430, 0.000, 0.177, 0.393. Holdout MAE was 13.84 / 23.00 / 33.49 at 30 / 60 / 120 minutes. The blend cancels some error and still loses at 60 minutes.

A residual interval fit on the later development half covers 0.905 of holdout rows at 60 minutes for the MAE ensemble (mean width 103.3) and 0.911 for the MSE ensemble (mean width 106.4). Frozen direct and hybrid nominal 90 percent intervals on the overlap cover about 0.92 at 30 and 60 minutes. Chronos-2 small full covers 0.870 / 0.846 at those horizons, which is short of nominal.

## 12. Phase 1.6J — Rare events

Prespecified, not tuned, on 12,546 rows with a finite 60-minute path. Hypoglycemia (interval minimum under 70 mg/dL): 32 positives. Hyperglycemia (maximum over 180): 5,974. Rapid change (at least 30 mg/dL across 30 minutes): 1,532. Rapid-change recall is poor for every finalist (at most 0.043). Hypoglycemia recall is at most 0.53 (Chronos-2 small zero-shot) on 32 positives. Endpoint-only LightGBM heads are not scored on these path events. Alcohol labels were not invented.

## 13. Phase 1.6K — Archive and offline feedback

`aegis.archive.v1` stores shadow forecasts as paired alternatives under Trio's existing policy, not as counterfactual treatment outcomes. The offline pipeline validates, links matured outcomes without editing forecasts, compares native and experimental paths, and writes a reviewed candidate that is not promoted.

Python now resolves `aegis.trajectory_timing.v1` with the same rules as Swift: `origin_inclusive`, `future_only`, `explicit_timestamps`, and `unknown`. Completed evidence keeps one non-retracted `matured` revision, chosen by `(revision_number, recorded_at_utc, outcome_id)`, and one observation per timestamp. A prospective live-shadow pair requires `generated_at_utc` strictly before the outcome. SHA-256 proves byte integrity of the payload only.

## 14. Phase 1.6L — Freeze

Epoch `phase16_epoch`, freeze version `phase1.6_v1`, `prohibited_for_treatment` true, `code_commit` `e8adea5567fb83fec04b57f151332e28c9122328`. Manifest check passed with 5 hashes and no mismatches. Restoration reloaded compact PatchTST with max absolute difference 0 on the stored probe. The synthetic future check read no holdout. `n_post_freeze_cutoffs` is 0.

Protected file counts, unchanged by this delivery:

| Path | Files |
| --- | ---: |
| `data_local/freeze/phase15_epoch` | 21 |
| `data_local/cache/chronos3` | 20,254 |
| `data_local/cache/phase15_holdout` | 2,560 |
| `data_local/cache/phase15_dev` | 694 |
| `models_local/frozen_phase1_3` | 19 |
| `models_local/chronos-3-mini` | 11 |
| `models_local/epochs/phase1_4_selected_research_candidates` | 19 |

Distillation was not run. The gate requires a licensed teacher to beat both LightGBM and compact PatchTST by at least 1 mg/dL at 30 and 60 minutes with the block-72 interval above zero. Chronos-2 small full missed that margin. Chronos-3 Tiny is not on the Apache allowlist used for that gate.

## 15. Phase 1.6M — Lightweight native inference

`aegis.lightweight_model.v1` is the bounded JSON contract for RidgeAR and LightGBM. `learning_rate` in the artifact is 1 and is not applied twice. Missing values follow LightGBM `NaN`, `None`, and `Zero`. Direct trees are not imputed. Hybrid residual heads are crossed before the ridge point is added. `approval_status` must be `research_only_unapproved`. Parsing does not approve therapy.

Swift `CompiledLightweightModel` validates structure, limits, and SHA-256 once, then scores flat node arrays. On the Linux suite the max absolute error versus `expected` is 0 for ridge, direct, and hybrid. Versus the research library it is 0 for direct, about 1.4e-14 for ridge, and about 2.8e-14 for hybrid. The 200-tree by 31-leaf 48-step trajectory matches exactly. All 13 malformed cases are rejected.

Generator `aegis.lightweight_fixtures.generator.v2` digests:

| Fixture | Bytes | SHA-256 |
| --- | ---: | --- |
| `lightweight_golden_fixtures_v1.json` | 10,056,620 | `a6d59cad2a7f2385cd09b9e517229574821e3f19f0bafef1b3d31ed04f02980d` |
| `lightweight_malformed_fixtures_v1.json` | 1,350,483 | `9ca80d22347e29232baff1bd7d5e83fe4fc5861560dc7248a686946f7e3cee29` |
| `archive_timing_parity_fixtures_v1.json` | 10,382 | `cf6f2654c0dc2bfe52a7e2a83e7bb488bc12257ff6ea2022519a6447a840f265` |
| `synthetic_archive_v1.json` | 144,760 | `2e04260e2d0fcbee16df3220d9f3233d72ef4602fcedb64a581d24c7c68ae8a4` |

Those digests are the git blobs. `.gitattributes` forces LF checkout for the LF fixtures so a Windows `core.autocrlf` setting cannot change the golden, malformed, manifest, or timing bytes. The synthetic archive blob is CRLF in both trees; that byte sequence is the published digest. The manifest blob is `aa1363a6e7e0942a30c2572d5c932b67f9eb75b84a09a112bc7a5c543d60e68a`.

## 16. Phase 1.6N — Mobile conversion

Details are in `16_PHASE1_6MN_MOBILE_PORTABILITY.md` (pull request 5, `976c10da96e1f3373b866f3af5f9a859b38b0830`). The export stack is a separate virtualenv (`coremltools` 9.0, `onnx` 1.23.2, `onnxruntime` 1.32.0). It does not replace the research environment.

Chronos-3 Mini stays `MOBILE_EXPORT_BLOCKED`. The pinned graph still fails conversion on the gather index cast measured in Phase 1.5H. 4-bit palettization stays rejected. Compact PatchTST (`patchtst_explicit_mha_v1`, 101,808 parameters) and compact LSTM (60,048 parameters) convert to ONNX and to an iOS 18 ML Program on a Linux host. Core ML `predict` does not run there. Both are `NATIVE_VALIDATION_REQUIRED`. The stock `nn.TransformerEncoder` smoke net stays `MOBILE_EXPORT_BLOCKED`. The TreeEnsemble spec is not numerically equivalent to LightGBM on `None` and `Zero` missing rules.

On this Windows workstation the four conversion tests skip with `BLOCKED: optional conversion packages are not installed (coremltools, onnx, onnxruntime, onnxmltools, skl2onnx)`. That skip is not a pass. The lightweight JSON tests pass without those packages.

## 17. Phase 1.6O — Performance tiers

Tiers 0 through 5 are configured. Tier 4 is the historical finalist holdout above. Tier 5 returns unverified when no post-freeze export exists, which is the current state. GPU jobs on the RTX 4060 were sequential. Peak allocated memory in the holdout rescore was 467 MB for the 120M pass and about 120 MB for each Chronos-2 small holdout pass. Compact PatchTST trains in about a second at about 30 MB reserved, which is the accuracy-per-compute note for a phone-side model, not a claim that it beat LightGBM.

## 18. Phase 2C-A — Disabled state

`ResearchSession` does not read storage in `init`. Disabled means no model load, no ingest, no automatic storage read, no HealthKit, no background task, no polling, and no scheduled operation. Explicit deletion uses the phrase `delete-existing-research-data` and stays disabled. Disabling bumps `ActivityGate` so a stale callback cannot publish.

## 19. Phase 2C-B — Bounded storage

Append-only `records/<sequence>.json` plus deduplicated `provenance/<sha256>.json`, committed by an atomic `manifest.json` rename (schema 2). Hard ceilings are 10,000 records and 32 MiB under every retention mode. SQLite is not linked. iOS file protection is behind `#if os(iOS)`.

## 20. Phase 2C-C — Concurrency and resources

Session, storage, and the resource monitor are actors. Diagnostic rings hold 32 samples. Linux reports `VmRSS` only. Thermal, battery, Low Power, and task duration stay `unknown` on this host. Actor isolation does not establish process-level noninterference. The activity-gate lock is not held across filesystem I/O. Deletion bumps a storage writer generation, and a commit re-checks that generation immediately before the manifest rename.

## 21. Phase 2C-D — Trio retention and archive contract

Trio retention was verified read-only at `e7b78a05375f59d3336ec051e341a24c2a91ceac`: glucose, insulin, and determinations 90 days, `Forecast` and `ForecastValue` 2 days, via `CoreDataStack.batchDeleteOlderThan`. Trio was not modified. `aegis.archive.v1` round-trips in Swift. Unix timestamps in the synthetic fixture are stored as UTC strings on the Swift side and still match the Python integrity digest. `shadow_prediction_meaning` is kept and excluded from the hash.

## 22. Phase 2C-E — Retrospective UI

Settings, the comparison chart, and the performance dashboard have model tests on Linux. SwiftUI views are behind `canImport(SwiftUI)`. The chart uses one timestamp resolver for display, horizon filtering, error, and calibration. Dashboard rows use `ModelVersionKey(modelId, artifactVersionOrHash, featureContractVersion, calibrationVersion, evaluationProtocol)`. Coverage uses one selected quantile pair. Evidence sufficiency needs duration, calendar days, matured outcomes, and non-abstention, not a count of overlapping 5-minute windows. The fifth main-dashboard curve is `DEFERRED`. There is no live overlay, alert, widget, or Live Activity.

## 23. Phase 2C-F — Native Apple validation

`xcodebuild` and `xtool` were absent on the Linux host that ran Swift, and they were not used on this Windows workstation. Apple-only branches were not typechecked. The native observational gate is `PASS_LINUX_SWIFT_NATIVE_VALIDATION_REQUIRED`.

Linux `swift test` on 8 December 2026 at 11:43 AM Pacific: 56 tests, 0 failures, exit 0, no warning lines. Swift 6.2.3, `x86_64-unknown-linux-gnu`. That result belongs to commit `5f6113c16726204879959c611113de6c766224da`. `aegis-observational/` in this delivery is byte-identical to that commit, so those sources were not edited again.

An isolated-process profile of `synthetic-direct-200x31-h240` (36,600 nodes) kept exact parity. Cold init was about 1.60 s, warm eval about 1.34 ms, RSS 44,012 to 69,140 KiB. A full-suite process reported a higher peak because earlier fixture decoding shared the process.

## 24. Phase 2C-G — Safety dossier

`aegis-observational/docs/PHASE2C_OBSERVATIONAL_SAFETY_DOSSIER.md` records the disabled state, consent, provenance, research boundaries, artifact integrity, storage ceilings, resources, cancellation, Trio retention, the Linux numerical comparison, the retrospective-only UI, privacy, shared-process risk, and the deferred fifth curve. The four-category boundary table keeps treatment, live guidance, and production signing out of this package.

## 25. Regression, reports, and delivery

Pull requests merged with `--no-ff` onto local `aegis`, which already contained the Phase 1.6 framework, Wave 2 training, and the Tier 4 holdout (`e8adea5567fb83fec04b57f151332e28c9122328`):

| Pull request | Tip |
| --- | --- |
| 3, model feasibility | `544f5b5eee3723f1606006d4c97fa48ed7851c56` |
| 4, observational hardening | `5f6113c16726204879959c611113de6c766224da` |
| 5, mobile portability | `976c10da96e1f3373b866f3af5f9a859b38b0830` |

`ruff check ml_research tests scripts` passed. Full `pytest` on `aegis-research/tests/` collected 160 tests: 156 passed, 4 skipped, 0 failed. The skips are the conversion tests, each with a reason that starts with `BLOCKED`. The three tests in `tests/test_phase16_combined_parity.py` passed: seven timing cases, chronology and revision rules, and byte-identical fixture blobs.

Workflows that build or sign Trio trigger on `dev`, `workflow_dispatch`, or a weekly schedule. A push of `aegis` is not one of those events. `main` was not updated.

## Review item 15 — completion

1. **Merged identity.** Pull requests 3, 4, and 5 are on `aegis` at the tips in section 25. `aegis-observational/` matches pull request 4 exactly.
2. **Trajectory timing.** Python and the fixture agree on `origin_inclusive`, `future_only` (+5m through +240m), `explicit_timestamps`, and `unknown`.
3. **Archive chronology.** Availability after the origin is rejected. Only `matured` enters completed evidence. One revision wins. Duplicate observations collapse. Prospective pairs generated after the outcome are not scored. SHA-256 is byte integrity only.
4. **Fixture identity.** The five shared fixtures have identical git blobs in `aegis-research/tests/fixtures/` and `aegis-observational/Tests/Fixtures/`, at the digests in section 15.
5. **Combined regression.** 156 passed, 4 `BLOCKED` skips, ruff clean, pins unchanged.
6. **Gate 1A.** Seven domains `PASS`, including the 59-file freeze hash and empty production diffs.
7. **Production isolation.** Diffs of `Trio/`, `LoopKit/`, `TrioTests/`, and `.github/` against `origin/main` and the baseline are empty. `main` is `0b29cd53415e7f0e668677749cad8daf81c68c2f`.
8. **Privacy and freezes.** No personal weights or per-window archives are in the delivery. Protected Phase 1.3, 1.4, and 1.5 counts match section 14.
9. **Five gate verdicts.** The table at the top of this report is the scorecard. The short form is `20_PHASE1_6_SUMMARY_LEADERBOARD.md`.
10. **Remaining blockers.** `NATIVE_VALIDATION_REQUIRED` until an Apple device and Xcode run the Swift package and the converted graphs. `NO_POST_FREEZE_DATA_AVAILABLE` until a genuine post-freeze export exists. `MOBILE_EXPORT_BLOCKED` for Chronos-3 Mini until a conversion preserves the pinned graph, which this phase does not claim.
