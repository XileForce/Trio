# Phase 1.10 and Phase 2G aggregate leaderboard

Scorecard after Waves 1–5 and the no-ff merge of pull request 10. The champion stays the retained portfolio. A lower MAE is not a promotion. Personalized weights, raw records, and per-origin forecasts stay outside Git. This board does not authorize treatment, a phone install, or a merge into `main`.

Verdicts and the 17 acceptance checks are in `45_PHASE1_10_2G_FINAL_ACCEPTANCE_REPORT.md`. Open limits are in `46_PHASE1_10_2G_BLOCKER_REGISTER.md`. Wave notes are docs 40–43. The Phase 1.9 acceptance report, doc 39, stays as accepted. Doc 42 is the labeled correction of the short-horizon paired line.

## Status

| Item | Verdict |
| --- | --- |
| Champion | `RETAINED` |
| Short-horizon incumbent | Dedicated short-horizon LightGBM. Own-path MAE 18.4492 on the steps it emits |
| Extended portfolio | Phase 1.8 equal-weight ensemble, weights 0.5 / 0.5, sealed as `phase19_baseline_epoch`. Path MAE 27.4101 |
| Feature decision | `REJECT` / `RETAIN_EXISTING_FEATURE_SET`, unchanged |
| Rare events | `INSUFFICIENT_EVIDENCE` |
| Gate 1C | `PROSPECTIVE_VALIDATION_PENDING` |
| Phone | `NOT_PERFORMED` |
| Treatment | `PROHIBITED` |
| Production isolation | `Trio/`, `LoopKit/`, `TrioTests/`, and `.github/` are empty versus `origin/main` |
| Actual-weight restoration | Maximum absolute difference 0.0 mg/dL across 12 synthetic contexts. `refit` false |

Native surfaces stay separate. Linux Swift on the Phase 2G host is not a macOS, Core ML, simulator, or phone result. This acceptance host has no Swift toolchain, so Swift was not re-run here.

| Surface | Status |
| --- | --- |
| Linux Swift | `PASSED` on the Phase 2G Linux host (85 tests). Not re-executed on this Windows acceptance host |
| ONNX | `NOT_MEASURED` |
| macOS | `UNAVAILABLE` |
| Core ML | `NATIVE_VALIDATION_REQUIRED` |
| iOS simulator | `UNAVAILABLE` |
| Physical device | `NOT_PERFORMED` |
| Overall | `NATIVE_VALIDATION_REQUIRED` |

## Matched short-horizon skill

The published 8.9155 line in doc 36 remains the unequal-path subtraction: a 2-step path minus a 48-step path. Matched skill is the Wave 2 correction in doc 42. Shared steps are 5 and 11. 77,379 origins. 153,966 cells. Elapsed-time blocks, 400 draws, seed 42. Positive means the short-horizon model has the lower absolute error.

| Weighting | Short MAE | Ensemble MAE | Improvement | 6h low | 6h high |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cell | 18.4492 | 18.3737 | -0.0755 | | |
| Origin | 18.4785 | 18.4019 | -0.0765 | -0.1904 | 0.0480 |

| Horizon | n | Short MAE | Ensemble MAE | Improvement | 6h low | 6h high |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 min | 77,050 | 14.6075 | 14.6243 | 0.0168 | -0.0753 | 0.1174 |
| 60 min | 76,916 | 22.2976 | 22.1296 | -0.1680 | -0.3081 | -0.0281 |

The short-horizon incumbent stays the short-horizon model because that is the adoption rule for the steps it emits.

## Hybrid Trio-era failure

Verdict from doc 43, preserved: `engineering_defect` / `collapsed_sentinel_scale`. 3,128 Trio-era origins.

| Forecast | Path MAE |
| --- | ---: |
| Equal-weight ensemble | 25.8941 |
| Feature LSTM | 25.9378 |
| Enhanced LightGBM + hybrid | 68.6858 |
| Hybrid LSTM | 106.9901 |

Invalidated: hybrid point and quantile caches, `enhanced_lgbm_plus_hybrid`, `baseline_lgbm_plus_hybrid`, and calibrators fit on a hybrid member. Still valid: the frozen ensemble, contextual LSTM, extended LightGBM, short-horizon LightGBM, feature LSTM, enhanced LightGBM trees, and `phase19_baseline_epoch`. No corrected scale was trained.

## Same-origin references

Same holdout origins. The short-horizon path is its own two steps. Native scenarios are separate and were not pooled.

| Reference | 48-step MAE | 6h low | 6h high | 30 and 60 min MAE |
| --- | ---: | ---: | ---: | ---: |
| Persistence | 43.1357 | 42.0772 | 44.3495 | 23.5155 |
| Prespecified linear | 43.7899 | 42.8694 | 44.9584 | 23.7830 |
| Extended LightGBM | 28.6078 | 27.9535 | 29.3415 | 19.0865 |
| Contextual LSTM | 27.7808 | 27.1144 | 28.5914 | 18.6993 |
| Frozen ensemble | 27.4101 | 26.7441 | 28.1991 | 18.4280 |
| Short-horizon LightGBM | 18.4492 | 18.0553 | 18.8648 | 18.4492 |

## Workout flag

The flag is true on 77,838 of 77,838 holdout origins. Elapsed minutes are missing on every one of those steps. The flag means minutes-since is finite. It does not mean in-workout. Incumbent inputs were not changed. Frozen scores stay.
