# Phase 1.8 and Phase 2E final acceptance

Public aggregate acceptance report for branch `aegis` after Phase 1.8 Waves 1–4 and the no-ff merge of pull request 8. Raw exports, per-window predictions, personal timestamps, personalized weights, and caches stay outside Git under `aegis-research/data_local/` and `aegis-research/models_local/`.

Reviewed research baseline before this phase: `b02aab0425cf4adc4b01a0e527f7c1afc6e5b8a8`. Wave 4 sealed `phase18_epoch` against implementation commit `888f0f323696ae7690591a2982966922cb10208b`. This report does not authorize treatment, pump communication, phone installation, or a merge into `main`.

The number grid is `32_PHASE1_8_2E_AGGREGATE_LEADERBOARD.md`. Freeze identity is `31_PHASE1_8HI_FREEZE_AND_FUTURE_EVAL.md`. Absolute errors in one protocol are not subtracted from absolute errors in another.

## Executive verdict

Phase 1.8 and Phase 2E are complete as an offline observational research delivery. The short-horizon incumbent remains dedicated short-horizon LightGBM. The frozen extended-horizon research portfolio is the equal-weight Wave 2 ensemble of contextual LightGBM and the contextual typed LSTM. The Phase 1.7 fixed blend scored a lower 48-step holdout path and stays a control. That holdout score does not replace the calibration-slice selection and does not retire LightGBM. Apple execution remains `NATIVE_VALIDATION_REQUIRED`. Prospective evidence remains `PROSPECTIVE_VALIDATION_PENDING` with `n_post_freeze_cutoffs = 0`.

## Section 16 conclusions

Each conclusion names the protocol it was scored under.

### 1. Best short-horizon research model

**Dedicated short-horizon LightGBM**, on the stride-1 chronological holdout.

30-minute MAE is 14.607. The selected ensemble is 14.681 on the same column. Paired improvement of the ensemble at 30 minutes is −0.017. The incumbent emits two steps, and its own-path MAE of 18.449 uses only those steps. It remains the short-horizon model.

### 2. Best extended-horizon research portfolio

**Equal-weight Wave 2 contextual LightGBM + contextual LSTM**, frozen as `phase18_epoch`.

Holdout path MAE 27.410. Endpoints at 120 / 180 / 240 minutes: 30.538 / 34.161 / 35.246. The Phase 1.7 fixed blend's holdout path is 27.229. That blend was a prespecified control with frozen weights 0.491768 / 0.508232. Seeing the lower holdout path does not retune the selected weights and does not install a new champion.

### 3. Best contextual research model

**The same equal-weight ensemble.**

On the calibration path that chose the families, contextual LightGBM is 28.678 against CGM-only LightGBM at 32.577, and contextual LSTM is 28.612 against CGM-only LSTM at 30.534. On the holdout, the ensemble's paired path improvement versus Phase 1.7 contextual LightGBM is 0.757 (48-observation interval 0.301 to 1.206). Context-dropout training did not clear the 1 mg/dL missing-context gain. Missing insulin is not written as zero, and there is no live switch on missing context.

### 4. Best lightweight research candidate

**Contextual LightGBM.**

The executable frozen member is the 48 persisted independent full-history stride-6 boosters. The scored blend's conditioned trees, residual trees, and per-horizon coefficients were not on disk. A 32-row probe puts independent predictions 42.773 mg/dL (full) and 42.012 mg/dL (recent) away from the stored ensemble arrays, so those boosters are not presented as the scored blend. LightGBM remains in the portfolio. The compiled lightweight evaluator from Phase 1.7 is unchanged.

### 5. Best desktop research candidate

**The equal-weight LightGBM + LSTM ensemble.**

A workstation runs the persisted LightGBM boosters and the 31,177-parameter typed LSTM. It does not need a Chronos load. The Phase 1.8J comparison of fixed compute, longer optimization, dataset size, 14-day LoRA, and zero-shot is deferred. Phase 1.7 already measured that ladder, and the evidence there was against further personalization spend. Chronos-3 fine-tuning was not attempted. Existing Chronos artifacts were left untouched.

### 6. Best independently evaluated ensemble

**Equal weights 0.5 / 0.5, fit decision on the calibration slice only.**

Selection-slice path MAE: equal 27.994, regularized 28.001, mean squared error 28.001. Horizon-specific selection path MAE was 27.994, so equal weights were kept. Holdout was scored after that choice: path 27.410, 30 minutes 14.681, 60 minutes 22.181. The Phase 1.7 blend's lower holdout path is reported beside it and was not promoted after the fact.

### 7. Calibration and missing-context intervals

**Per-horizon median residual offset plus `floor_pads`, copied into the epoch and not refit.**

Holdout marginal coverage is 0.906 / 0.903 / 0.898 / 0.894 / 0.894 at 30 / 60 / 120 / 180 / 240 minutes, widths 64.718 / 96.795 / 130.489 / 140.702 / 145.300. Mean marginal coverage is 0.895. Simultaneous coverage of those per-step intervals is 0.601. Trajectory simultaneous coverage is 0.910. With wearables hidden at 60 minutes, the floor widens the pad from 96.795 (coverage 0.894) to 102.267 (coverage 0.907).

### 8. Rare-event evidence

**Scored at the prespecified thresholds. Not an alert claim.**

Eighteen independent low-glucose episodes, episode sensitivity 0.1667, episode precision 1.0, lead-time median 0 minutes. Window recall at 70 mg/dL is 0.0309 on 194 positive windows. Hyperglycemia window recall is 0.8419 on 35950 positives. Rapid change at 30 mg/dL has recall 0.0089 on 9112 positives. Thresholds were not searched. Fewer than a large episode count stays a limited sample. First-hour minimum absolute error is 13.435 and the first-hour maximum is 15.715.

### 9. Native Apple execution readiness

**`NATIVE_VALIDATION_REQUIRED`.**

Pull request 8 (`96350807a166ae18f412fd8cde8dff47442bd36a`) merged with `--no-ff` as `5b4eb3e0a`. The diff of that branch against `b02aab0425cf4adc4b01a0e527f7c1afc6e5b8a8` does not touch `Trio/`, `LoopKit/`, `TrioTests/`, or `.github/`. Linux Swift 6.2.3 reported 64 tests and 0 failures on that branch before the merge. This workstation has no Swift, Xcode, or iPhone, so the merged package was not re-executed here and Core ML `predict` did not run.

Shared fixtures match byte for byte between the Python and Swift trees. After this acceptance commit pins `representative_trajectory_ensemble_v1.json` to LF checkout, both working copies hash to `1a33b89783a11d660d22d7364ec87208ea388a7f0a6da3a38f566698a0770e40` (5,205,243 bytes), which is the git blob and the hash recorded in the fixture manifest. The updated lightweight manifest blob is `1fb9871bb221bf80d65ef3ccdb070ef58760dabdaa0c4b6338e4c48937deda43`. The Phase 1.7 manifest hash `aa1363a6e7e0942a30c2572d5c932b67f9eb75b84a09a112bc7a5c543d60e68a` described the previous manifest. Other shared blobs are unchanged: golden `a6d59cad2a7f2385cd09b9e517229574821e3f19f0bafef1b3d31ed04f02980d`, malformed `9ca80d22347e29232baff1bd7d5e83fe4fc5861560dc7248a686946f7e3cee29`, timing `cf6f2654c0dc2bfe52a7e2a83e7bb488bc12257ff6ea2022519a6447a840f265`, synthetic archive `2e04260e2d0fcbee16df3220d9f3233d72ef4602fcedb64a581d24c7c68ae8a4`, raw trajectory `a8a8b4488cc96fc4c380c3262379ae65e606ddbfae537ee4ed9991e1f7abd46f`.

### 10. Prospective validation readiness

**`PROSPECTIVE_VALIDATION_PENDING`.**

The frozen future-evaluation entry point, with no archive supplied, returns that status, `n_post_freeze_cutoffs = 0`, `scored = false`, and `phone_export = NOT_PERFORMED`. Gate 1C is not a pass. Supplying later observations can run a post-freeze replay or, when a forecast was stored before its outcome, a genuine prospective record. Either path still leaves Gate 1C pending until a separate review. The tool does not export data from a phone.

## Deliverable traceability

| # | Deliverable | Where it lives | Commit |
| --- | --- | --- | --- |
| 1 | Sequence profile, at least 5× on the cold contextual case | `28_PHASE1_8AB_CACHE_AND_SEQUENCE_PERF.md` | `e7efd8cb7` |
| 2 | Optimized causal builder and exact parity | `sequence_builder.py`, `test_phase18_sequence_parity.py` | `e7efd8cb7` |
| 3 | Chunked resumable materialization | `materialize.py` | `e7efd8cb7` |
| 4 | Cache provenance contract | `cache_contract.py` | `e7efd8cb7` |
| 5 | Optuna identity, resume, and incumbent refusal | `cache_contract.py`, `consumers.py` | `e7efd8cb7` |
| 6 | Broader history comparison on one later period | `29_PHASE1_8CD_BROADER_TRAINING_AND_ROBUSTNESS.md` | `dbe98189a` |
| 7 | Stride density and episode diversity | doc 29 | `dbe98189a` |
| 8 | Contextual robustness; missing values stay missing | `masking.py`, doc 29 | `dbe98189a` |
| 9 | Seven-control ensemble on one holdout | `30_PHASE1_8EFG_ENSEMBLE_CALIBRATION_RARE_EVENTS.md` | `8aab0f456` |
| 10 | Horizon-specific weighting, Phase 1.7 weights preserved | `ensemble_select.py`, doc 30 | `8aab0f456` |
| 11 | 48-step calibration, marginal versus simultaneous | `calibration48.py`, doc 30 | `8aab0f456` |
| 12 | Rare events without a threshold search | doc 30 | `8aab0f456` |
| 13 | Immutable `phase18_epoch` and actual-weight restoration | `freeze.py`, `restoration.py`, doc 31 | `888f0f323` |
| 14 | Manifest hardening and prior-epoch content hashes | `freeze.py`, doc 31 | `888f0f323` |
| 15 | Executable future evaluation, four modes | `future_eval.py`, doc 31 | `888f0f323` |
| 16 | Chronos follow-up decision: deferred | `chronos_followup_decision`, doc 31 | `888f0f323` |
| 17 | Phase 2E Swift verification merge | pull request 8, `5b4eb3e0a` | `96350807a` |
| 18 | Retrospective visualization tests | `RetrospectiveVisualizationTests.swift` | `96350807a` |
| 19 | Aggregate leaderboard | doc 32 | this acceptance commit |
| 20 | Final acceptance report | doc 33 | this acceptance commit |

The LF pin for the representative ensemble fixture and the updated manifest blob constant land in this acceptance commit, with deliverables 17 and 18.

## Runtime and memory

| Wave | What was timed | Result |
| --- | --- | --- |
| 1 | Cold contextual sequences, 48 origins, context 288 | Reference 4.799 s, optimized 0.901 s, 5.33×. Warm indexes 4.536 s versus 0.206 s, 22.1× |
| 2 | Training process plus the resume that saved LightGBM | 2785.265 s on an RTX 4060 |
| 3 | Uncached holdout evaluation | 271.681 s on an RTX 4060. Cached rerun 20.772 s. Bootstrap replicates 400. Private cache about 1.09 GB |
| 4 | Prior-epoch content hash, epoch publication, actual restoration | 4.5 s, 5.3 s, and 4.2 s, including interpreter startup |

Peak resident memory was not sampled in Waves 2–4. The parent sequence in Wave 3 stayed memory-mapped. Wave 4 did not rewrite prior epochs or Chronos-3 caches.

## Production isolation

`git diff origin/main..HEAD -- Trio LoopKit TrioTests .github` is empty on this acceptance tree, including after the pull request 8 merge. The merge itself was checked against `b02aab0425cf4adc4b01a0e527f7c1afc6e5b8a8` before it landed, and that range was empty on the same four paths.

## Verification

Commands run from `aegis-research` with `.venv\Scripts\python.exe`.

| Check | Result |
| --- | --- |
| `ruff check` on the Wave 4 modules and tests | Pass |
| Actual restoration, source files versus epoch copies | Maximum absolute difference 0.0 mg/dL, `refit` false, weight class `actual_personalized` |
| Future evaluation with no archive | `PROSPECTIVE_VALIDATION_PENDING` |
| Prior epochs | Content-hash pass, hashes unchanged by publication |
| Privacy pre-commit check | Pass on the staged acceptance files |
| Full `pytest` | 261 passed, 5 skipped, 266 collected |
| Gate 1A | PASS on `3e04adbe6c3550bb93bbdcbb16f652db3d174733`. All seven domains passed: privacy enforcement, leakage tests, cache correctness, insulin quality, manifest validation, artifact roundtrip, and Trio isolation |

Gate 1A evidence is written under `data_local/reports/phase16_gate1a/` and is not committed.
