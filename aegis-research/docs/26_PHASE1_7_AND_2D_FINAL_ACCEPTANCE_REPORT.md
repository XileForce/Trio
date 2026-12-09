# Phase 1.7 and Phase 2D final acceptance

Public aggregate acceptance report for branch `aegis` after Phase 1.7 Waves 1–3 and the no-ff merges of pull requests 6 and 7. Raw exports, per-window predictions, personal timestamps, personalized weights, adapters, and caches stay outside Git under `aegis-research/data_local/` and `aegis-research/models_local/`.

Reviewed research baseline before this phase: `e54e7147109d945cf075bec84dbd0bc1e1c399db`. Wave 3 sealed `phase17_epoch` at `3cb3b6b1efd4c6aedee070a5157c76adabad9918`. This report does not authorize treatment, pump communication, phone installation, or a merge into `main`.

The number grid is `27_PHASE1_7_AGGREGATE_LEADERBOARD.md`. Absolute errors in one protocol are not subtracted from absolute errors in another.

## Executive verdict

Phase 1.7 and Phase 2D are complete as an offline observational research delivery. LightGBM stays in the portfolio. The contextual typed LSTM is added beside it on bounded development evidence. Chronos-2 personalization, wider networks, a dedicated extended head, distillation, and Chronos-3 fine-tuning do not replace that pair. Apple execution of the converted graphs remains `NATIVE_VALIDATION_REQUIRED`. Prospective evidence remains `PROSPECTIVE_VALIDATION_PENDING` with `n_post_freeze_cutoffs = 0`.

## Section 18 conclusions

Each conclusion names the protocol it was scored under.

### 1. Best short-horizon research model

**Dedicated short-delta contextual LSTM**, on `previously_inspected_development` / `bounded_recent_60d_stride_6`.

Development MAE is 9.156 / 14.857 / 23.108 mg/dL at 15 / 30 / 60 minutes. That head emits only those three horizons. It is the best 15- and 30-minute development head in the objective screen. It is not the retained full-trajectory member.

Under `phase16_stride6_historical`, which is a different origin contract, the LightGBM-only ensemble remains the 30-minute leader (MAE 13.85, n=12,785). That figure is not a delta against 9.156 or 14.857.

### 2. Best extended-horizon research model

**Shared-absolute contextual LSTM** is the best neural extended head on the bounded development slice: 32.225 / 36.885 / 39.653 mg/dL at 120 / 180 / 240 minutes. The dedicated extended head is worse at all three (32.701 / 38.252 / 41.735). Prespecified horizon weights did not beat uniform pinball on the full path.

On the bounded holdout, the retained LightGBM + LSTM ensemble leads at 120 and 180 minutes (29.3836 and 32.5342). At 240 minutes the contextual LightGBM independent-horizon model is lower (32.128) than that ensemble (32.8693) and lower than the contextual LightGBM ensemble alone (32.327). No single head wins every extended endpoint. The retained ensemble is the extended-horizon portfolio. The 240-minute endpoint leader on this holdout is contextual LightGBM with one direct model per step.

### 3. Best contextual research model

**Retained regularized ensemble: contextual LightGBM multi-horizon ensemble + contextual typed LSTM.**

Development path MAE 29.3659. Holdout path MAE 26.3126. Weights 0.4918 LightGBM and 0.5082 LSTM, fit on the bounded development mask only.

The typed LSTM is the sequence model that uses context. Its development path is 29.923 contextual versus 35.412 CGM-only. Contextual LightGBM independent horizons move from 39.570 CGM-only to 31.467. Missing-context re-inference of the contextual LSTM raises 60-minute MAE from 21.31 to 28.15 on the same 2,824 origins. PatchTST's context gap at the compact width is 0.771 mg/dL, below the 1.0 mg/dL mark.

### 4. Best lightweight research candidate

**Contextual LightGBM multi-horizon ensemble**, evaluated by `CompiledLightweightModel`.

On the bounded holdout its path MAE is 26.834, with endpoint MAE 9.014 / 14.842 / 22.738 / 30.945 / 32.969 / 32.327 at 15 / 30 / 60 / 120 / 180 / 240 minutes. The three-component artifact is about 8.4 MB. Applying the simplex weights is under 1 ms. The horizon-conditioned model is smaller (about 0.12 MB) and has a worse path (28.942). The synthetic raw-archive fixture matches this evaluator with a Swift trajectory gap of 0. That fixture uses a chronological 60/20/20 split, not the 30-hour purge, and its trees are a 4-tree synthetic stand-in, not the research weights.

LightGBM stays in every retained portfolio.

### 5. Best desktop research candidate

**The same retained ensemble.** A workstation runs the contextual LightGBM ensemble and the 31,177-parameter typed LSTM. It does not need Chronos-2 120M or a Chronos-3 Base/Large load.

Chronos-2 Small LoRA at context 4,032 (14 days), 256 stratified windows, 100 steps, is the best foundation-model checkpoint in this phase (paired validation 60-minute MAE 23.36). On the Phase 1.6 holdout its 60-minute MAE is 22.33, behind LightGBM at 21.76. Added to LightGBM + LSTM on the bounded slice, its development gain is 0.2529 mg/dL against a 1.0 margin, so it is not retained. The 120M LoRA does not beat Small. Chronos-3 fine-tuning is unsupported.

### 6. Best independently evaluated ensemble

**LightGBM + contextual LSTM, regularized weights, development-only fit.**

Holdout was scored after selection. Holdout path MAE 26.3126. Holdout endpoints: 30 min 14.4181 (n=537), 60 min 21.9337 (n=534), 120 min 29.3836, 180 min 32.5342, 240 min 32.8693.

The diverse blend (LightGBM, PatchTST, LSTM, Chronos-2) has a lower development path (28.9399) and was not kept. PatchTST's gain once LSTM is present is 0.2229, below 0.5. Chronos-2's gain is 0.2529, below 1.0. Leave-one-out of that diverse set raises development path error when any member is dropped; that does not override the sequential margin.

The 60-minute split-conformal interval, fit on the later development slice, covers 0.9251 of holdout rows (n=534), mean width 107.2 mg/dL, Winkler 130.9. Weights were not chosen from the interval.

Chronos-3 has no shared bounded lattice. Its prespecified equal-weight blend on the Phase 1.6 holdout gains 0.30 mg/dL at 30 minutes and 0.44 at 60 minutes (n=12,785), below the 1.0 margin.

### 7. Evidence on additional personalization

**Against further personalization spend.** Contextual inputs are a separate, positive result and are not weight personalization.

On the Chronos-2 size ladder (LoRA, 100 steps, context 288), validation 60-minute MAE stays near 25.2 from 256 windows through 16,384. None of the larger pools beat the previous size by 0.25 mg/dL, so the all-eligible fit (33,678 windows) was not run. Three hundred steps gained 0.23, so 1,000 and 3,000 were not run. Recent-90-day LoRA does not beat the stratified 100-step full fine-tune. Personal calibration and the per-step residual move the 256-window development path from 35.12 (zero-shot) to 35.04 and 35.12. LoRA ranks 4, 8, and 16 stay under the 5 percent silent-fallback guard (trained rank 8 is 411,264 / 28,345,888).

The distillation gate still requires a licensed teacher to beat both LightGBM and compact PatchTST by 1.0 mg/dL at 30 and 60 minutes with the block-72 interval above zero. All four eligible teachers miss it. No student was fit. License eligibility now comes from checkpoint card metadata. Chronos-2 small, Chronos-3 tiny, Chronos-3 mini, and the 14-day adapter are Apache-2.0 at the pinned revisions.

### 8. Native Apple execution readiness

**`NATIVE_VALIDATION_REQUIRED`.**

Linux Swift 6.2.3 (`x86_64-unknown-linux-gnu`) passed on each cloud branch before the merge: pull request 6 ran 60 tests, 0 failures; pull request 7 ran 57 tests, 0 failures. The merged tree contains 61 `func test` methods (the previous 56, plus `ApplePlatformAuditTests`, three `MultiEpochArchiveTests`, and `RawTrajectoryParityTests`). This Windows workstation has no `swift` binary, so the merged package was not re-executed here. `xcodebuild`, `xcrun`, and Xcode are not on this host. Core ML `predict` did not run on the Linux export host (`Model prediction is only supported on macOS version 10.13 or later`). A two-byte `weight.bin` is not rejected there because `coremltools.libcoremlpython` is absent. Darwin, UIKit, file protection, and SwiftUI bodies were not typechecked.

What did run, on synthetic data only: ONNX Runtime parity for the typed LSTM graph (max abs `1.192e-7` at batch 1 and batch 2, opset 18, no unsupported operators), Core ML package conversion to an iOS 18 ML Program at FP32 (145,120 bytes) and FP16 (78,486 bytes) without execution, and raw-archive LightGBM parity through the native JSON evaluator (Swift feature gap 0, Swift trajectory gap 0 on the Linux run).

### 9. Prospective validation readiness

**`PROSPECTIVE_VALIDATION_PENDING`.** `n_post_freeze_cutoffs = 0`.

| Question | Status |
| --- | --- |
| Engineering freeze | READY |
| Synthetic end-to-end | READY |
| Historical replay of already collected rows | AVAILABLE |
| Prospective evidence | `PROSPECTIVE_VALIDATION_PENDING` |
| Gate 1C | not PASS |

`phase17_epoch` manifest SHA-256 `b0956793e6bd7e983f576a13a53df7b2868b955a3baabb4a6b3935ad529c6c48`. The manifest hashes 64 internal files and 222 external files, with no mismatches. The epoch directory on disk has 65 files, the manifest included. Restoration from the synthetic archive reloads the neural net, the LightGBM boosters, and the blend at max abs 0. Matured 60-minute MAE on that synthetic holdout is 10.86 (n=24). Phase 1.3, Phase 1.4, `phase15_epoch`, `phase16_epoch`, and the Phase 1.5 Chronos-3 caches were not rewritten.

## Protocol distinction

Absolute errors compare only when protocol id, origin fingerprint, and eligibility fingerprint all match.

| Protocol | What was scored | Coverage | Use |
| --- | --- | --- | --- |
| `phase15_exhaustive_historical` | Phase 1.5, stride 1, full history | Exhaustive historical replay | Unchanged. Not re-ranked here |
| `phase16_stride6_historical` | Phase 1.6 holdout, stride 6, context 288, horizon 48 | 12,785 / 408,210 eligible stride-1 origins (0.0313) | Historical reference. Not a Phase 1.7 delta |
| `previously_inspected_development`, `bounded_recent_60d_stride_6` | Waves 1, 2B, and 3. Last 60 days, stride 6, 2,824 origins | 2,824 / 408,210 (0.0069). Exact overlap with the Phase 1.6 holdout origin vector is 0. Median nearest gap 668 seconds | Development selection and a later holdout mask. Sampled on purpose |
| `previously_inspected_development`, `phase17_wave2a_stride6_ctx288` | Chronos-2 screen. Stratified samples, not the earliest slice | Fit pool 33,678. Selection used 256 validation windows | Not a Wave 1 number and not a future observation |
| `genuine_future_observations` | Nothing after the freeze | `n_post_freeze_cutoffs = 0` | `PROSPECTIVE_VALIDATION_PENDING` |

Stride-1 evaluation of every eligible origin was not run. Contextual sequence construction measured 0.219 s/origin, about 24.8 hours for 408,210 origins. A 200-origin LightGBM feature probe scales to about 1,520 seconds of features for that full set. Neural and Chronos finalists on the bounded slice are marked sampled.

## Deliverable index

| # | Deliverable | Where it lives | Commit |
| --- | --- | --- | --- |
| 1 | Protocol identity. Incomparable errors raise `ProtocolMismatch` | `21_PHASE1_7_WAVE1_FOUNDATION.md`, `ml_research/phase17/protocol.py`, `tests/test_phase17_protocol.py` | `2cf3091229f9bf0408bfef04e81d9e22b4b78e40` |
| 2 | Content-addressed cache provenance, atomic writes, invalidation, incumbent refusal | `21_PHASE1_7_WAVE1_FOUNDATION.md`, `provenance_cache.py`, `cache_audit.py`, `tests/test_phase17_provenance_cache.py` | `2cf3091229f9bf0408bfef04e81d9e22b4b78e40` |
| 3 | Causal sequence contract. Missing treatment is not zero | `21_PHASE1_7_WAVE1_FOUNDATION.md`, `sequence_contract.py`, `tests/test_phase17_sequence_contract.py` | `2cf3091229f9bf0408bfef04e81d9e22b4b78e40` |
| 4 | Direct 48-step LightGBM trajectories. No interpolation | `21_PHASE1_7_WAVE1_FOUNDATION.md`, `lightgbm_trajectories.py`, `tests/test_phase17_lightgbm_trajectories.py` | `2cf3091229f9bf0408bfef04e81d9e22b4b78e40` |
| 5 | Chronos-2 size, step, mode, and context screen, plus the profiled 120M LoRA | `22_PHASE1_7_CHRONOS_PERSONALIZATION.md`, `chronos_personalization.py`, `tests/test_phase17_chronos_personalization.py` | `c8596fd2843197378e460d777cce76b2693b9f4b` |
| 6 | Chronos-3 training recheck. `UNSUPPORTED_NO_TRAINING`. Base and Large not loaded | `22_PHASE1_7_CHRONOS_PERSONALIZATION.md` | `c8596fd2843197378e460d777cce76b2693b9f4b` |
| 7 | Typed LSTM and PatchTST. CGM-only versus contextual. Capacity gate closed | `23_PHASE1_7_MULTIVARIATE_NEURAL_AND_OBJECTIVES.md`, `typed_channels.py`, `wave2b.py`, `tests/test_phase17_wave2b.py` | `4c58907b3afa566b8ebbb3a3b057cb734b5b1b4f` |
| 8 | Forecast objectives: short, extended, shared, weighted, delta versus absolute | `23_PHASE1_7_MULTIVARIATE_NEURAL_AND_OBJECTIVES.md`, `neural_objectives.py` | `4c58907b3afa566b8ebbb3a3b057cb734b5b1b4f` |
| 9 | Incumbent-inclusive ensembles, leave-one-out, development-only weights, split-conformal interval | `24_PHASE1_7_ENSEMBLES_EVAL_AND_FREEZE.md`, `wave3.py`, `tests/test_phase17_wave3.py` | `3cb3b6b1efd4c6aedee070a5157c76adabad9918` |
| 10 | Rare-event reconciliation. 32 windows, 14 independent episodes | `24_PHASE1_7_ENSEMBLES_EVAL_AND_FREEZE.md` | `3cb3b6b1efd4c6aedee070a5157c76adabad9918` |
| 11 | Matched historical cohorts and an explicit sampled-coverage record | `24_PHASE1_7_ENSEMBLES_EVAL_AND_FREEZE.md` | `3cb3b6b1efd4c6aedee070a5157c76adabad9918` |
| 12 | Distillation decision. Teachers eligible, gate closed, no student | `24_PHASE1_7_ENSEMBLES_EVAL_AND_FREEZE.md` | `3cb3b6b1efd4c6aedee070a5157c76adabad9918` |
| 13 | Immutable `phase17_epoch` and synthetic end-to-end restoration with frozen models | `24_PHASE1_7_ENSEMBLES_EVAL_AND_FREEZE.md` | `3cb3b6b1efd4c6aedee070a5157c76adabad9918` |
| 14 | Apple-path audit. `NATIVE_VALIDATION_REQUIRED` | `aegis-observational/docs/PHASE2D_APPLE_VALIDATION_AND_ARCHIVE_READINESS.md`, `ApplePlatformAuditTests.swift` | `d6f239a235d35b16bcacaa13fd79c2dde27e9dc6`, merge `a7c6a5ac1b2dc1d5202e15eeb6d7e40af88363dc` |
| 15 | Multi-epoch synthetic archive gate. Immutable forecasts, separate outcomes, version isolation, non-counterfactual framing | `PHASE2D_APPLE_VALIDATION_AND_ARCHIVE_READINESS.md`, `MultiEpochArchive.swift`, `MultiEpochArchiveTests.swift` | same as 14 |
| 16 | Selected contextual LSTM export. ONNX measured. Core ML converted and not executed | `25_PHASE1_7_NATIVE_MODEL_EXPORT_AND_PARITY.md`, `selected_lstm_export.py`, `tests/test_phase17_native_export.py` | `a09a9f3712ae0379f7f9027f27b452c8282de290`, merge `eeb8b8613babc549efe35279aae0a200e57bee69` |
| 17 | Raw-input-to-output LightGBM parity. Shared fixture SHA-256 `a8a8b4488cc96fc4c380c3262379ae65e606ddbfae537ee4ed9991e1f7abd46f` | `25_PHASE1_7_NATIVE_MODEL_EXPORT_AND_PARITY.md`, `raw_trajectory.py`, `NativeContextualFeatures.swift`, `RawTrajectoryParityTests.swift`, `.gitattributes` `eol=lf` | same tip as 16, plus the line-ending pin in this acceptance commit |
| 18 | Chronos mobile conversion recheck. `MOBILE_EXPORT_BLOCKED`. Blocker unchanged | `25_PHASE1_7_NATIVE_MODEL_EXPORT_AND_PARITY.md`, `chronos_recheck.py` | `a09a9f3712ae0379f7f9027f27b452c8282de290` |
| 19 | This engineering acceptance report, including the nine conclusions | `26_PHASE1_7_AND_2D_FINAL_ACCEPTANCE_REPORT.md` | this commit |
| 20 | Protocol-separated aggregate leaderboard | `27_PHASE1_7_AGGREGATE_LEADERBOARD.md` | this commit |

Performance (sequential GPU jobs, early stopping, persistent Optuna studies, content-addressed caches, and the stage timings below) is recorded with deliverables 2, 5, 7, and 19. No package pin was upgraded. The research virtualenv stayed torch `2.11.0+cu128`, chronos-forecasting `3.0.0`, transformers `5.27.0`.

## Verification

Measured on the research workstation with `aegis-research/.venv` (Python 3.12.12, numpy 2.5.5, scikit-learn 1.9.1, lightgbm 4.7.0, torch `2.11.0+cu128`, pytest 9.2.0, ruff 0.17.6). Pins were not reinstalled.

| Check | Result |
| --- | --- |
| `pytest` in `aegis-research` | 218 collected, 213 passed, 5 skipped, 0 failed. About 108 seconds. The five skips are conversion-package tests whose reason starts with `BLOCKED`. A skip is not a pass |
| `ruff check .` in `aegis-research` | All checks passed |
| Gate 1A | `PASS`. Seven domains, every exit code 0, clean working tree, config hash `7c141786957ed23e`. The gitignored evidence bundle records this commit |
| Privacy pre-commit | Staged files for this commit scanned by `scripts/pre_commit_privacy_check.py` |
| Shared fixture SHA-256 | Six shared fixtures, working tree equal to the git blob on both sides. Table below |
| `git diff origin/main...HEAD` for `Trio/`, `LoopKit/`, `TrioTests/`, `.github/` | Empty |
| `origin/main` | `0b29cd53415e7f0e668677749cad8daf81c68c2f`, unchanged |
| Prior freezes and Chronos-3 caches | File counts match the Phase 1.6 publication and the Wave 1 census. Table below |

Gate 1A overall status is `PASS`. Pytest domains were already green inside the full suite. `artifact_roundtrip` and `trio_isolation` are executed by the gate runner, not by pytest. The runner was executed on the clean commit that contains this report.

| Domain | Node ids |
| --- | ---: |
| privacy_enforcement | 10 |
| leakage_tests | 56 |
| cache_correctness | 12 |
| insulin_quality | 4 |
| manifest_validation | 1 pytest id, plus 9 Phase 1.5 manifest hashes |
| artifact_roundtrip | 3 (`validate_restored_probe`, `assert_epoch_writable`, `hash_tree`), 59-file hash unchanged, overwrite refused |
| trio_isolation | 2 (`git diff` against `origin/main` and the Phase 1.5 baseline for `Trio/`, `LoopKit/`, and `.github/`) |

`TrioTests/` is included in the empty diff above. The gate's isolation command lists `Trio/`, `LoopKit/`, and `.github/`.

### Shared fixtures

SHA-256 of the bytes in Git and, after checkout, of the working tree. Both copies of each shared name are the same blob.

| Fixture | Bytes | SHA-256 |
| --- | ---: | --- |
| `lightweight_golden_fixtures_v1.json` | 10,056,620 | `a6d59cad2a7f2385cd09b9e517229574821e3f19f0bafef1b3d31ed04f02980d` |
| `lightweight_malformed_fixtures_v1.json` | 1,350,483 | `9ca80d22347e29232baff1bd7d5e83fe4fc5861560dc7248a686946f7e3cee29` |
| `lightweight_fixtures_manifest_v1.json` | 470 | `aa1363a6e7e0942a30c2572d5c932b67f9eb75b84a09a112bc7a5c543d60e68a` |
| `archive_timing_parity_fixtures_v1.json` | 10,382 | `cf6f2654c0dc2bfe52a7e2a83e7bb488bc12257ff6ea2022519a6447a840f265` |
| `synthetic_archive_v1.json` | 144,760 | `2e04260e2d0fcbee16df3220d9f3233d72ef4602fcedb64a581d24c7c68ae8a4` |
| `phase17_raw_trajectory_parity_v1.json` | 2,381,880 | `a8a8b4488cc96fc4c380c3262379ae65e606ddbfae537ee4ed9991e1f7abd46f` |

`.gitattributes` marks the new raw-trajectory fixture `text eol=lf`, the same rule the Phase 1.6 LF fixtures already use. Without that rule a Windows `core.autocrlf` checkout appends one carriage return and the on-disk digest no longer matches the published blob. `synthetic_archive_v1.json` stays CRLF in both trees on purpose. That byte sequence is its published digest.

### Protected trees

Counted read-only after the merges. These counts match the figures already published for Phase 1.5 and Phase 1.6. This delivery did not rewrite them.

| Tree | Files |
| --- | ---: |
| `data_local/freeze/phase15_epoch` | 21 |
| `data_local/freeze/phase16_epoch` | 4 |
| `data_local/freeze/phase17_epoch` | 65 |
| `data_local/cache/chronos3` | 20,254 |
| `data_local/cache/phase15_dev` | 694 |
| `data_local/cache/phase15_holdout` | 2,560 |
| `models_local/frozen_phase1_3` | 19 |
| `models_local/epochs/phase1_4_selected_research_candidates` | 19 |
| `models_local/chronos-3-mini` | 11 |

### Runtime

No training job was repeated for this acceptance pass. The full pytest wall on this host was about 108 seconds. Ruff was under one second. The research bottlenecks, measured in the earlier waves and not re-timed here:

| Stage | Seconds | What limited it |
| --- | ---: | --- |
| Wave 1 contextual LightGBM fit | 9.2 | Tree fitting, not prediction |
| Wave 2A main process | 1,016 | Full-split Chronos predict after the screens. Named timers peak at window build (47 s) and omit that predict |
| Wave 2A 14-day cache, second process | 432 | Building 4,032-step windows, then 115 s and 103 s of predict |
| Wave 2B wall | 718 | Causal sequence construction, 379 s. GPU fits were a few seconds. Peak allocated memory stayed under 600 MB |
| Wave 3 sealed run | neural inference 10.0 of the named stages | The separate 14-day Chronos pass on 2,824 origins took 56.6 s and was cached before the seal |
| Stride-1 sequence, not run | 0.219 per origin | About 24.8 hours for every eligible origin. This is why finalist scores stay sampled |

The 2M–5M neural tier was not trained. The capacity gate closed. Chronos-2 step budgets stopped at 300. All-eligible LoRA was not run. Those are recorded stops, not unfinished screens.

## What remains blocked

- `NATIVE_VALIDATION_REQUIRED` until a Mac with Xcode typechecks the Apple branches and executes the converted Core ML programs, including a bad `weight.bin`.
- `MOBILE_EXPORT_BLOCKED` for Chronos-2 Small and Chronos-3 Mini. `dynamic_rank2_pad` still fails. The full Chronos checkpoint was not converted.
- `PROSPECTIVE_VALIDATION_PENDING` until a genuine post-freeze export exists. Gate 1C is not PASS.
- The bounded-holdout low-glucose table for the selected ensemble has no positive windows, so those event counts stay `INSUFFICIENT_EVIDENCE`.
- Phase 1.6 LightGBM is finite only at 30 and 60 minutes, so its 12-step event table stays `INSUFFICIENT_EVIDENCE`.

Stop. Phase 1.7 and Phase 2D end here.
