# Phase 1.10 and Phase 2G final acceptance

Public acceptance report for branch `aegis` after Phase 1.10 Waves 1–5 and the no-ff merge of pull request 10. Raw records, personalized weights, and per-origin forecasts stay outside Git. This report does not authorize treatment, pump communication, phone installation, or a merge into `main`.

Reviewed research baseline before this phase: `34bbe6c2825a607f3eecc4b311adbd92c0b8a372`. Wave 3 is `77f8b76ad1d02a0bab77f1f70ddce57c82b8dcfc`. Pull request 10 head is `8938c47f6ea10564a2b22dbfbd7e0bff5deeed59`. The no-ff merge is `a390187953554fb4d5adf6208d4ef9345ee5c834`. The number grid is `44_PHASE1_10_2G_AGGREGATE_LEADERBOARD.md`. Open limits are `46_PHASE1_10_2G_BLOCKER_REGISTER.md`.

The champion is `RETAINED`. The feature decision stays `REJECT` / `RETAIN_EXISTING_FEATURE_SET`. Rare events stay `INSUFFICIENT_EVIDENCE`. Gate 1C stays `PROSPECTIVE_VALIDATION_PENDING`. Phone export stays `NOT_PERFORMED`. Treatment stays `PROHIBITED`. `phase19_baseline_epoch` was not mutated. No model was retrained. No challenger was promoted. Pins were not upgraded.

## Decisions preserved from Wave 3

Hybrid Trio-era failure is `engineering_defect` / `collapsed_sentinel_scale`. Invalidated artifacts are the hybrid point and quantile caches, `enhanced_lgbm_plus_hybrid`, `baseline_lgbm_plus_hybrid`, and calibrators fit on a hybrid member. The frozen ensemble, contextual LSTM, extended LightGBM, short-horizon LightGBM, feature LSTM, enhanced LightGBM trees, and `phase19_baseline_epoch` stay valid. No corrected scale was trained.

The workout flag is true on 77,838 of 77,838 holdout origins, and elapsed is missing on every one of those steps. The flag means minutes-since is finite. Incumbent inputs were not changed. Frozen scores stay.

The published 8.9155 short-horizon line remains the unequal-path subtraction. Matched skill is the Wave 2 correction in doc 42.

## Seventeen acceptance checks

Commands ran from `aegis-research` with the pinned research environment. Tolerances were not widened.

| # | Check | Result |
| --- | --- | --- |
| 1 | Ruff | Pass. `ruff check`, exit 0 |
| 2 | Full pytest | 373 passed, 5 skipped, 378 collected, 0 failed, 208.33 s |
| 3 | Swift | Toolchain absent on this Windows host. Not run. This is not a pass |
| 4 | Gate 1A | Pass. Evidence refreshed on the acceptance commit that contains this report. The gitignored evidence `commit` field is that commit. Seven domains pass: privacy enforcement, leakage tests, cache correctness, insulin quality, manifest validation, artifact roundtrip, Trio isolation |
| 5 | Causality | Pass, inside the full suite and the Gate 1A leakage domain: `test_causal_leakage.py`, `test_prefix_invariance.py`, `test_phase16_sequences.py`, `test_phase17_sequence_contract.py`, `test_phase17_chronos_personalization.py`, `test_phase17_wave2b.py`, `test_phase17_wave3.py`, `test_phase18_sequence_parity.py` |
| 6 | Cache invalidation | Pass. `test_phase110_prediction_cache.py` covers a missing key, different weights with the same shape, origin order, feature order, preprocessing, normalization, same row count with different data, missing checksum, corrupt checksum, and median/quantile mismatch |
| 7 | Cold/warm parity | Pass. `test_cold_warm_parity_and_missing_key` |
| 8 | Interrupted resume | Pass. `test_interrupted_write_is_not_a_hit` and `test_resume_dry_run_cold_and_acceptance_gate`. An interrupted write is not a hit. Resume starts at the first invalid stage |
| 9 | Epoch integrity | Pass. `test_prior_epochs_match_when_the_local_tree_is_present`. The expanded restoration hashed `phase19_baseline_epoch` before and after scoring and the digest matched. The epoch was not written |
| 10 | Expanded restoration | Pass. Maximum absolute difference 0.0 mg/dL. `refit` false. `replacement_weights` false. Twelve synthetic cases, one origin each: morning, afternoon, overnight, sensor gap, timezone shift, insulin gap, workouts absent, wearables absent, meals absent, insulin absent, manual context absent, and a one-hour glucose context |
| 11 | Corrected paired tests | Pass. `test_unequal_paths_are_not_subtracted` and `test_cell_and_origin_weights_stay_separate`. The 8.9155 line stays the unequal-path figure. Matched skill is doc 42 |
| 12 | Archive classification | Pass. The shared `aegis.evidence.v1` cases and `test_phase110_evidence.py` classify historical replay, post-freeze replay, synthetic prospective mechanics, pending, unverifiable, identical duplicates, and quarantined conflicts |
| 13 | Maturity | Pass. `test_generation_before_maturity_is_not_prospective` and `test_finite_glucose_is_not_maturity`. Finite glucose is not maturity. Generation before the outcome is available is not prospective |
| 14 | Abstention and intervals | Pass. `test_abstention_is_outside_the_score_and_reversed_bounds_fail` and `test_abstained_cells_drop_out_of_interval_coverage`. Reversed bounds fail. Abstained cells stay out of the point and interval scores |
| 15 | Cross-language fixtures | Pass on the Python side. Both fixture copies match `fixture_bytes()` after the LF pin. Seventeen shared cases accept or reject with `gate_1c_pass` false. Swift was not executed on this host |
| 16 | Privacy | Pass. `test_privacy.py` and `test_phase16_privacy.py` are in the suite and in the Gate 1A privacy domain. The pre-commit scan of the staged acceptance files passed |
| 17 | Production isolation | Pass. `git diff origin/main..HEAD -- Trio LoopKit TrioTests .github` is empty. Pull request 10 versus `34bbe6c2825a607f3eecc4b311adbd92c0b8a372` is empty on those paths |

### Skips

Five tests skipped. Each skip is an explicit block, and a skip is not a pass. No other test skipped. Local-history, personalized-epoch, and prior-epoch checks ran, because those trees are present in this checkout.

| Count | Location | Reason |
| --- | --- | --- |
| 4 | `tests/test_mobile_export_feasibility.py:71` | `BLOCKED`: optional conversion packages are not installed (`coremltools`, `onnx`, `onnxruntime`, `onnxmltools`, `skl2onnx`). The skip text says this is not a pass |
| 1 | `tests/test_phase17_native_export.py:94` | `BLOCKED`: ONNX conversion packages are not installed. The skip text says this is not a pass |

Swift is a separate absence. `swift` is not on this host's command path, so `swift test` was not started.

### Fixture line endings

`evidence_contract_cases_v1.json` is byte-compared with the Python builder, which emits LF. `core.autocrlf` had checked the new files out as CRLF, so the working tree disagreed with the index and with the builder. Both copies are now pinned in `.gitattributes` with `text eol=lf`, the same rule the older cross-language fixtures already use. The index was already LF. After a clean checkout the working tree is LF, and `test_fixture_matches_the_builder` passes.

## Conclusions

1. **Champion.** `RETAINED`. Short-horizon LightGBM remains the short-horizon model. The extended portfolio remains the 0.5 / 0.5 ensemble in `phase19_baseline_epoch`.
2. **Feature decision.** `REJECT` / `RETAIN_EXISTING_FEATURE_SET`. The mobile-candidate list stays empty.
3. **Rare events.** `INSUFFICIENT_EVIDENCE`.
4. **Gate 1C.** `PROSPECTIVE_VALIDATION_PENDING`. Synthetic rows are not personal evidence. `gate_1c_pass` is false.
5. **Phone.** `NOT_PERFORMED`.
6. **Treatment.** `PROHIBITED`.
7. **Production isolation.** The four production paths are empty versus `origin/main`.
8. **Native.** Statuses stay separate. Overall `NATIVE_VALIDATION_REQUIRED`. This host did not execute Swift, Core ML, the simulator, or a phone.

## Where the work lives

| # | Deliverable | Where it lives |
| --- | --- | --- |
| 1 | Performance stage graph, strict prediction cache, and benchmarks | doc 40, `ml_research/phase110/` |
| 2 | Evidence classification, maturity, archive contract, matched pairs | docs 41 and 42, `ml_research/phase110/archive_contract.py` |
| 3 | Failure atlas, hybrid defect, workout-flag audit | doc 43, `ml_research/phase110/failures.py` |
| 4 | Shared Python and Swift evidence contract | pull request 10, `aegis.evidence.v1` |
| 5 | Prospective readiness note | `aegis-observational/docs/PHASE2G_PROSPECTIVE_READINESS.md` |
| 6 | No-ff merge of pull request 10 | `a390187953554fb4d5adf6208d4ef9345ee5c834` |
| 7 | Expanded actual-weight restoration | `ml_research/phase19/restoration.py` |
| 8 | LF pin for the new evidence fixtures | `.gitattributes` |
| 9 | This acceptance report | doc 45 |
| 10 | Aggregate leaderboard | doc 44 |
| 11 | Blocker register | doc 46 |

Phase 1.10 and Phase 2G stop here. The champion stays retained.
