# Phase 1.9 and Phase 2F final acceptance

Public acceptance report for branch `aegis` after Phase 1.9 Waves 1–4 and the no-ff merge of pull request 9. Raw records, personalized weights, and per-origin forecasts stay outside Git. This report does not authorize treatment, pump communication, phone installation, or a merge into `main`.

Reviewed research baseline before this phase: `43a9a551ec63d763d0b395924d00800f00e5fd91`. The Phase 2F commit is `5f8df0a3732909677ff0e591cd8e068cf9ad2e17`. The no-ff merge is `485c31b48f6bcbc9a6b581e984a38e70913040f6`. The number grid is `38_PHASE1_9_2F_AGGREGATE_LEADERBOARD.md`. Epoch identity is `37_PHASE1_9OP_FUTURE_EVAL_AND_EPOCHS.md`.

## Section 27 conclusions

1. **Incumbent.** Dedicated short-horizon LightGBM remains the short-horizon model. Its own-path MAE on the stride-1 holdout is 18.4492, using the 30- and 60-minute steps it emits.
2. **Extended portfolio.** The frozen extended-horizon research portfolio remains the exact restored Phase 1.8 equal-weight ensemble, sealed as `phase19_baseline_epoch`. Holdout path MAE 27.4101. Weights stay 0.5 / 0.5. No new champion was forced.
3. **Feature decision.** `REJECT` / `RETAIN_EXISTING_FEATURE_SET`. Families B, C, D, and circadian are not adopted. The mobile-candidate list is empty. No rejected family was ported.
4. **Rare events.** The 18-episode table stays the Wave 3 description. The adoption gate is `INSUFFICIENT_EVIDENCE`. Thresholds were not searched, and the conformal rule is not a usable alarm.
5. **Native.** `NATIVE_VALIDATION_REQUIRED`. Linux Swift tests passed on the Phase 2F host. This workstation did not execute Core ML or an iPhone.
6. **Prospective.** `PROSPECTIVE_VALIDATION_PENDING`. No eligible future observations are on disk. The evaluator does not collect a phone export. Gate 1C is not a pass.

## Section 25 gates

| Gate | Verdict |
| --- | --- |
| Gate 1A | PASS on `485c31b48f6bcbc9a6b581e984a38e70913040f6`. Privacy enforcement, leakage tests, cache correctness, insulin quality, manifest validation, artifact round-trip, and Trio isolation all passed |
| Exact restoration | PASS. Maximum absolute difference 0.0 mg/dL on synthetic inputs through the stored personalized weights. `refit` false. No replacement weights |
| Feature intelligence | `REJECT` / `RETAIN_EXISTING_FEATURE_SET`. Development-candidate holdout path MAE 29.4309 versus 27.4101. Paired improvement -2.0182. The 6-hour interval -2.9151 to -1.3608 lies entirely below zero |
| Historical independence | Labeled. Phase 1.8 holdout is historical holdout. Overlap with Phase 1.7 is previously inspected. Genuine prospective count in this protocol is zero |
| Rare events | `INSUFFICIENT_EVIDENCE` for adoption. The episode counts remain scored as a description, not as an alert |
| Future-eval readiness | Ready. Record class, duplicate exclusion, and original-forecast scoring are tested. An empty archive returns pending |
| Prospective evidence | `PROSPECTIVE_VALIDATION_PENDING`. `n_eligible_future_observations = 0`. `gate_1c_pass` false. `phone_export` `NOT_PERFORMED` |
| Native execution | `NATIVE_VALIDATION_REQUIRED` |

## Section 23 outline

1. Safety. Work stayed on `aegis`. `Trio/`, `LoopKit/`, `TrioTests/`, and `.github/` are unchanged versus `origin/main`.
2. Phase 1.9A. The complete contextual LightGBM graph was recovered and reload-checked. A stored prediction array is not the model.
3. Phase 1.9B. Parent ensembles match the stored arrays within 0.0001 mg/dL. LSTM CPU replay on 32 rows stays inside 0.5 mg/dL.
4. Phase 1.9C. Training rows and holdout outcomes do not overlap. Evidence modes are labeled.
5. Phase 1.9D. Six stride-1 controls were re-scored. The equal-weight path MAE is 27.4101.
6. Phase 1.9E. The LightGBM contract is 72 columns. The LSTM contract is 19 channels. Sleep coverage was zero because categories were not converted to minutes.
7. Phase 1.9F. Glucose families A–G were screened on the development slice.
8. Phase 1.9G. Circadian context was screened. Wearable sleep was rejected. Native IOB and COB were not reconstructed.
9. Phase 1.9H. The causal feature registry is versioned. Coefficients stay private.
10. Phase 1.9I. The combined 125-column fit is post-selection development evidence, not confirmation.
11. Phase 1.9J. Architecture B contextual holdout path MAE is 27.6334. Architecture C is 31.8298 with p99 207.6144. Neither replaces the 31,177-parameter control.
12. Phase 1.9K. Architecture choice did not use the holdout.
13. Phase 1.9L. Seven ensemble pairings were scored. The development choice was enhanced LightGBM plus the hybrid.
14. Phase 1.9M. Onset matching stays 1-to-1. Post-onset recognition is not advance prediction.
15. Phase 1.9N. The baseline calibrator was fit on the later calibration half and copied into the epoch. It was not shared with the rejected finalists.
16. Phase 1.9O. Future evaluation classifies records and scores stored forecasts. Mixed classes get separate reports.
17. Phase 1.9P. `phase19_baseline_epoch` was published atomically. Prior epoch hashes are unchanged. Rejected artifacts are labeled and are not the portfolio.
18. Phase 2F native. Context 288 is the export contract. Context 144 is rejected. Apple execution was not available here.
19. Phase 2F portability. The mobile-candidate list is empty. Existing context-288 fixtures remain the baseline.
20. Phase 2F study protocol. The synthetic archive demonstration distinguishes native IOB, COB, UAM, and ZT from the observational forecast. `personal_use_authorized` is false.
21. Performance. Wave costs are in the runtime table. Pins were not upgraded.
22. Regression tests. Record classification, duplicate inflation, and original-forecast scoring are in `tests/test_phase19_wave4.py`.
23. Feature leaderboard. Screening retains and gate rejects are both shown. MAE is not the only column.
24. Model leaderboard. The retained row is the Phase 1.8 ensemble. A lower holdout MAE on a non-winner is reported and not promoted.
25. Gate 1A. Pass, seven domains.
26. Restoration gate. Pass, 0.0 mg/dL.
27. Feature gate. Reject the new set. Retain the existing set.
28. Historical labels. Historical holdout versus previously inspected versus prospective are separate.
29. Rare-event gate. Insufficient evidence for an alarm.
30. Future-eval gate. The tool is ready and the evidence is pending.
31. Prospective gate. Pending. No phone collection.
32. Native gate. Validation required.
33. Production isolation. The four production paths are empty in `git diff origin/main..HEAD`.
34. Stop. Phase 1.9 and Phase 2F end here. No further champion search and no live forecast.

## Section 27 delivery list

| # | Deliverable | Where it lives |
| --- | --- | --- |
| 1 | Record-level matured-outcome evaluator | `ml_research/phase19/future_eval.py` |
| 2 | Classification, duplicate, and stored-forecast tests | `tests/test_phase19_wave4.py` |
| 3 | Immutable baseline epoch | `models_local/phase19_baseline_epoch` |
| 4 | Rejected challengers, not the portfolio | `models_local/phase19_rejected_challengers` |
| 5 | Prior-epoch content hashes, unchanged | doc 37 |
| 6 | Actual-weight restoration, max abs 0.0 mg/dL | `ml_research/phase19/restoration.py` |
| 7 | Public synthetic fixtures, separate from personalized weights | `seal_synthetic_epoch`, `synthetic_fixture_restoration` |
| 8 | Empty mobile-candidate list | `ml_research/phase19/portability.py` |
| 9 | Context-288 fixtures kept as the portability baseline | pull request 9 |
| 10 | No-ff merge of pull request 9 | `485c31b48f6bcbc9a6b581e984a38e70913040f6` |
| 11 | Future-eval and epoch note | doc 37 |
| 12 | Aggregate leaderboard | doc 38 |
| 13 | This acceptance report | doc 39 |

## Runtime

| Wave | What was timed | Result |
| --- | --- | --- |
| 1 | Baseline restoration, parity, and the independence audit | Wall clock was not recorded in the wave handoff |
| 2 | Causal registry and development screening | 466.68 s. Peak RSS 2666.9 MB |
| 3 | Sealed training, holdout score, parent-blend refit, exercise rescore | 1,607 s |
| 4 | Epoch publication | 8.1 s. Prior hashes unchanged |
| 4 | Actual restoration, one synthetic origin | 4.4 s. Max abs 0.0 mg/dL |
| 4 | `ruff check` | Pass |
| 4 | Full pytest | 305 passed, 5 skipped, 310 collected, exit 0 |
| 4 | Gate 1A | 62.3 s. PASS at 8:47 AM Pacific on December 9, 2026 |

## Verification

Commands ran from `aegis-research` with `.venv\Scripts\python.exe`.

| Check | Result |
| --- | --- |
| `ruff check` | Pass |
| Full pytest | 305 passed, 5 skipped, 310 collected, 0 failed |
| Actual restoration | 0.0 mg/dL, `actual_personalized`, `refit` false |
| Future evaluation, no archive | `PROSPECTIVE_VALIDATION_PENDING` |
| Prior epochs | Content hashes match the Phase 1.8 record and `phase18_epoch`, unchanged by publication |
| Shared context-288 fixture | Both copies SHA-256 `4004608cfcf0e3e0a19ae1c1d64887c4686cf70aa14a82d3143e9f8ce1940562` |
| Representative ensemble fixture | Unchanged, `1a33b89783a11d660d22d7364ec87208ea388a7f0a6da3a38f566698a0770e40` |
| Privacy scan of files since `43a9a551` | 62 files, 0 violations. The implementation commit's pre-commit check passed on 5 files |
| `git diff origin/main..HEAD -- Trio LoopKit TrioTests .github` | Empty |
| Gate 1A | PASS. Evidence stays under `data_local/reports/phase16_gate1a/` and is not committed |

Pull request 9 versus its base `43a9a551ec63d763d0b395924d00800f00e5fd91` does not touch `Trio/`, `LoopKit/`, `TrioTests/`, or `.github/`.
