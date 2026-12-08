# Phase 1.5 benchmark and outcome

Public aggregate summary of the Chronos-3 Mini research program on branch `aegis`. Numbers are from the clean finalist run at commit `9e2a19fb2` (preprocessing identity `phase15_exact_v2`), except where a section names the earlier development screen. Private exports, per-window records, model weights, and freeze timestamps stay outside Git under `aegis-research/data_local/` and `aegis-research/models_local/`.

Official forecasting outcome: **`CHRONOS_COMPLEMENTARY_VALUE_VERIFIED_OFFLINE`**.

On-device deployment status, recorded separately from Phase 1.5H: **`MOBILE_EXPORT_BLOCKED`**. See `11_PHASE1_5H_MOBILE_EXPORT_FEASIBILITY.md`. A desktop holdout result does not put Chronos-3 Mini in the app.

## How the holdout was scored

`mode=finalist` on scenario C1 (simulated CGM availability delay of 60 seconds, wearable delay of 300 seconds). The prediction schedule is every 300 seconds. It is not the set of CGM arrival times. Scheduled cutoffs: 437,446. Scored holdout cutoffs: 87,346. Development weight rows 21,813, interval-calibration rows 43,649, and the holdout are disjoint. Weights and interval parameters were fit on development only (`holdout_used_for_fitting` false, `holdout_scored` true). The convex objective is prespecified mean squared error, fit on 21,559 finite selection rows.

Both Chronos modes use the Phase 1.5B resource finalist: context 2,016 steps (7 days), native float16, batch 64, `cross_learning=False`, chunk size 128, zone America/Los_Angeles. Checkpoint context limit is 32,768. 8,640 steps (30 days) is inside that limit and was reportable on the screen. The holdout did not use the 30-day length.

Nine point-forecast candidates:

| Code name | Role |
| --- | --- |
| `RidgeAR` | Autoregressive ridge |
| `LightGBM_Direct` | Direct LightGBM |
| `LightGBM_Hybrid` | LightGBM residual on the ridge |
| `Ensemble_LGB_Direct_Hybrid` | LightGBM-only convex ensemble |
| `Chronos3_CGM_Only` | Chronos-3 Mini, glucose only |
| `Chronos3_Contextual` | Chronos-3 Mini with wearable context |
| `Ensemble_Direct_Chronos` | Direct LightGBM + contextual Chronos |
| `Ensemble_Hybrid_Chronos` | Hybrid LightGBM + contextual Chronos |
| `Ensemble_LGB_Chronos` | Direct + hybrid + contextual Chronos |

Skill is `1 - MAE_model / MAE_LightGBM_only_ensemble`, in percent. Intervals are paired circular block bootstrap, block length 72 steps (6 hours), 1,000 replicates, seed 42. Overlapping horizons are not treated as independent. The LightGBM-only ensemble is the baseline, so it has no skill against itself.

The prespecified rule reads only the 30-minute skill interval of `Ensemble_LGB_Chronos` versus `Ensemble_LGB_Direct_Hybrid`. A lower bound above zero selects `CHRONOS_COMPLEMENTARY_VALUE_VERIFIED_OFFLINE`.

## Opportunity accounting

Every scheduled holdout cutoff is counted once. The six categories add up to 87,346 at each horizon.

| Horizon | Missing input | Unmatured | Missing outcome | Failure | Abstention | Evaluated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 15 min | 7,873 | 3 | 1,560 | 0 | 390 | 77,520 |
| 30 min | 7,873 | 6 | 1,566 | 0 | 452 | 77,449 |
| 60 min | 7,873 | 12 | 1,578 | 0 | 553 | 77,330 |
| 120 min | 7,873 | 24 | 1,602 | 0 | 615 | 77,232 |

Point-forecast tables below use the evaluated column. Interval tables later in this file add the abstention rows back (finite forecasts that the point table withheld), so their row counts are 77,910 / 77,901 / 77,883 / 77,847.

## Holdout point forecasts

MAE and RMSE are mg/dL. Skill percent is versus the LightGBM-only ensemble, with the 95% block-bootstrap interval.

### 15 minutes (n = 77,520)

| Model | MAE | RMSE | Skill % | 95% CI |
| --- | ---: | ---: | ---: | --- |
| RidgeAR | 10.035 | 14.085 | -5.94 | [-6.58, -5.28] |
| LightGBM_Direct | 9.541 | 13.407 | -0.72 | [-0.85, -0.58] |
| LightGBM_Hybrid | 9.506 | 13.365 | -0.35 | [-0.56, -0.16] |
| Ensemble_LGB_Direct_Hybrid | 9.473 | 13.323 | — | — |
| Chronos3_CGM_Only | 10.581 | 15.056 | -11.70 | [-13.68, -9.81] |
| Chronos3_Contextual | 10.206 | 14.516 | -7.75 | [-9.31, -6.27] |
| Ensemble_Direct_Chronos | 9.453 | 13.311 | 0.21 | [0.03, 0.39] |
| Ensemble_Hybrid_Chronos | 9.432 | 13.287 | 0.43 | [0.15, 0.70] |
| Ensemble_LGB_Chronos | 9.418 | 13.264 | 0.58 | [0.45, 0.70] |

### 30 minutes (n = 77,449)

| Model | MAE | RMSE | Skill % | 95% CI |
| --- | ---: | ---: | ---: | --- |
| RidgeAR | 15.554 | 21.256 | -6.68 | [-7.54, -5.81] |
| LightGBM_Direct | 14.655 | 20.090 | -0.52 | [-0.62, -0.42] |
| LightGBM_Hybrid | 14.613 | 20.027 | -0.23 | [-0.55, 0.09] |
| Ensemble_LGB_Direct_Hybrid | 14.580 | 19.994 | — | — |
| Chronos3_CGM_Only | 15.559 | 21.666 | -6.72 | [-8.09, -5.42] |
| Chronos3_Contextual | 15.125 | 21.074 | -3.74 | [-4.98, -2.61] |
| Ensemble_Direct_Chronos | 14.464 | 19.884 | 0.79 | [0.60, 0.98] |
| Ensemble_Hybrid_Chronos | 14.408 | 19.829 | 1.18 | [0.78, 1.58] |
| Ensemble_LGB_Chronos | 14.440 | 19.849 | 0.96 | [0.80, 1.12] |

### 60 minutes (n = 77,330)

| Model | MAE | RMSE | Skill % | 95% CI |
| --- | ---: | ---: | ---: | --- |
| RidgeAR | 24.140 | 32.055 | -8.58 | [-9.60, -7.57] |
| LightGBM_Direct | 22.354 | 29.946 | -0.55 | [-0.76, -0.31] |
| LightGBM_Hybrid | 22.404 | 29.923 | -0.77 | [-1.07, -0.49] |
| Ensemble_LGB_Direct_Hybrid | 22.232 | 29.758 | — | — |
| Chronos3_CGM_Only | 23.702 | 32.420 | -6.61 | [-7.99, -5.18] |
| Chronos3_Contextual | 23.022 | 31.496 | -3.55 | [-4.88, -2.20] |
| Ensemble_Direct_Chronos | 21.996 | 29.578 | 1.06 | [0.76, 1.38] |
| Ensemble_Hybrid_Chronos | 22.078 | 29.612 | 0.70 | [0.32, 1.08] |
| Ensemble_LGB_Chronos | 22.011 | 29.537 | 1.00 | [0.81, 1.19] |

### 120 minutes (n = 77,232)

| Model | MAE | RMSE | Skill % | 95% CI |
| --- | ---: | ---: | ---: | --- |
| RidgeAR | 34.208 | 44.603 | -11.35 | [-12.77, -9.92] |
| LightGBM_Direct | 30.830 | 40.768 | -0.35 | [-0.69, -0.01] |
| LightGBM_Hybrid | 31.037 | 40.993 | -1.02 | [-1.34, -0.72] |
| Ensemble_LGB_Direct_Hybrid | 30.722 | 40.621 | — | — |
| Chronos3_CGM_Only | 33.778 | 45.713 | -9.95 | [-11.87, -7.92] |
| Chronos3_Contextual | 32.261 | 43.611 | -5.01 | [-6.76, -3.14] |
| Ensemble_Direct_Chronos | 30.335 | 40.249 | 1.26 | [0.85, 1.74] |
| Ensemble_Hybrid_Chronos | 30.581 | 40.527 | 0.46 | [0.08, 0.85] |
| Ensemble_LGB_Chronos | 30.410 | 40.298 | 1.02 | [0.80, 1.25] |

Chronos alone is worse than the LightGBM-only ensemble at every horizon. The full ensemble's marginal skill is the Chronos contribution. All four of its intervals sit above zero. The deciding 30-minute interval is 0.96% [0.80, 1.12].

Two extra research rows, not part of the nine-candidate decision. Personal calibration of the contextual point forecast leaves 15/30/60-minute MAE unchanged at 10.206 / 15.125 / 23.022 (120-minute RMSE moves from 43.611 to 43.478). A Chronos residual LightGBM is worse than the full ensemble at every horizon (15-minute MAE 10.130).

## Fitted weights and equal-weight controls

Weights are non-negative and sum to 1. Component order is the order stored with the fit. Chronos weight in the three-model ensemble is 0.099903 / 0.131345 / 0.126181 / 0.118032 at 15/30/60/120 minutes.

| Horizon | Ensemble | Weights |
| --- | --- | --- |
| 15 | LightGBM-only | Direct 0.594974, Hybrid 0.405026 |
| 15 | Direct + Chronos | Direct 0.865975, Chronos 0.134025 |
| 15 | Hybrid + Chronos | Hybrid 0.854180, Chronos 0.145820 |
| 15 | Full | Direct 0.549157, Hybrid 0.350941, Chronos 0.099903 |
| 30 | LightGBM-only | Direct 0.759588, Hybrid 0.240412 |
| 30 | Direct + Chronos | Direct 0.845599, Chronos 0.154401 |
| 30 | Hybrid + Chronos | Hybrid 0.790707, Chronos 0.209293 |
| 30 | Full | Direct 0.702167, Hybrid 0.166488, Chronos 0.131345 |
| 60 | LightGBM-only | Direct 0.562546, Hybrid 0.437454 |
| 60 | Direct + Chronos | Direct 0.812399, Chronos 0.187601 |
| 60 | Hybrid + Chronos | Hybrid 0.817217, Chronos 0.182783 |
| 60 | Full | Direct 0.515393, Hybrid 0.358425, Chronos 0.126181 |
| 120 | LightGBM-only | Direct 0.459175, Hybrid 0.540825 |
| 120 | Direct + Chronos | Direct 0.817140, Chronos 0.182860 |
| 120 | Hybrid + Chronos | Hybrid 0.836829, Chronos 0.163171 |
| 120 | Full | Direct 0.407132, Hybrid 0.474835, Chronos 0.118032 |

Equal-weight controls use 1/k on the same components. They are not fit to outcomes. Their intervals, where reported, are fit on their own residuals. MAE and skill versus the fitted LightGBM-only ensemble:

| Horizon | Equal-weight ensemble | MAE | RMSE | Skill % | 95% CI |
| --- | --- | ---: | ---: | ---: | --- |
| 15 | LightGBM-only | 9.467 | 13.316 | 0.06 | [0.02, 0.09] |
| 15 | Direct + Chronos | 9.514 | 13.445 | -0.44 | [-1.10, 0.23] |
| 15 | Hybrid + Chronos | 9.520 | 13.456 | -0.51 | [-1.23, 0.20] |
| 15 | Full | 9.407 | 13.282 | 0.69 | [0.25, 1.12] |
| 30 | LightGBM-only | 14.545 | 19.948 | 0.23 | [0.13, 0.34] |
| 30 | Direct + Chronos | 14.387 | 19.903 | 1.32 | [0.73, 1.91] |
| 30 | Hybrid + Chronos | 14.399 | 19.926 | 1.24 | [0.56, 1.89] |
| 30 | Full | 14.324 | 19.764 | 1.75 | [1.32, 2.18] |
| 60 | LightGBM-only | 22.233 | 29.754 | -0.00 | [-0.04, 0.03] |
| 60 | Direct + Chronos | 21.876 | 29.650 | 1.60 | [0.89, 2.34] |
| 60 | Hybrid + Chronos | 21.969 | 29.719 | 1.18 | [0.46, 1.95] |
| 60 | Full | 21.842 | 29.451 | 1.75 | [1.27, 2.27] |
| 120 | LightGBM-only | 30.712 | 40.609 | 0.03 | [0.00, 0.06] |
| 120 | Direct + Chronos | 30.293 | 40.476 | 1.40 | [0.53, 2.40] |
| 120 | Hybrid + Chronos | 30.459 | 40.687 | 0.86 | [-0.08, 1.86] |
| 120 | Full | 30.179 | 40.176 | 1.77 | [1.19, 2.43] |

The equal-weight full ensemble has a lower holdout MAE than the MSE-fitted full ensemble at every horizon. The decision rule still uses the fitted ensemble. That 30-minute interval also clears zero, so the control agrees with the direction of the decision. It is not a second official outcome.

## Independently calibrated ensemble intervals

The reported ensemble interval is conformalized residual, fit on the development calibration partition and scored on holdout. Empirical residual, a Gaussian linear pool, and a marginal quantile average are comparison methods. Quantile averaging is stored with `joint_distribution=false` and the note that averaging marginal quantiles is not a joint distribution. The Gaussian pool is stored with `joint_distribution=true`. LightGBM prediction intervals are not copied onto the ensemble.

`Ensemble_LGB_Chronos` on the holdout. Coverage is the nominal 90% interval. Width and interval score are mg/dL. Pinball is the quantile loss at 0.05, 0.50, and 0.95.

| Horizon | Method | n | Coverage % | Width | Interval score | Pinball 0.05 / 0.50 / 0.95 | Joint |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 15 | Empirical residual | 77910 | 91.56 | 45.089 | 63.065 | 1.484 / 4.765 / 1.669 | false |
| 15 | Conformalized residual | 77910 | 91.58 | 45.372 | 63.127 | 1.478 / 4.765 / 1.678 | false |
| 15 | Gaussian linear pool | 77910 | 90.95 | 40.627 | 55.393 | 1.306 / 4.765 / 1.464 | true |
| 15 | Marginal quantile average | 77910 | 89.47 | 39.439 | 55.457 | 1.298 / 4.765 / 1.475 | false |
| 30 | Empirical residual | 77901 | 90.46 | 65.007 | 91.038 | 2.048 / 7.285 / 2.504 | false |
| 30 | Conformalized residual | 77901 | 90.41 | 65.673 | 91.253 | 2.049 / 7.285 / 2.514 | false |
| 30 | Gaussian linear pool | 77901 | 90.28 | 60.297 | 82.142 | 1.854 / 7.285 / 2.253 | true |
| 30 | Marginal quantile average | 77901 | 88.33 | 58.576 | 82.091 | 1.829 / 7.285 / 2.276 | false |
| 60 | Empirical residual | 77883 | 90.06 | 96.423 | 130.408 | 2.831 / 11.074 / 3.689 | false |
| 60 | Conformalized residual | 77883 | 90.06 | 97.438 | 130.689 | 2.836 / 11.074 / 3.699 | false |
| 60 | Gaussian linear pool | 77883 | 89.77 | 89.027 | 121.459 | 2.648 / 11.074 / 3.425 | true |
| 60 | Marginal quantile average | 77883 | 87.30 | 86.361 | 120.725 | 2.592 / 11.074 / 3.445 | false |
| 120 | Empirical residual | 77847 | 89.04 | 128.691 | 171.267 | 3.575 / 15.260 / 4.988 | false |
| 120 | Conformalized residual | 77847 | 89.12 | 132.645 | 172.209 | 3.613 / 15.260 / 4.998 | false |
| 120 | Gaussian linear pool | 77847 | 88.70 | 118.653 | 166.361 | 3.450 / 15.260 / 4.868 | true |
| 120 | Marginal quantile average | 77847 | 86.03 | 114.706 | 165.319 | 3.334 / 15.260 / 4.931 | false |

Native component quantiles, scored on their own forecasts, are a different object from the ensemble intervals. At 30 minutes, LightGBM direct covers 86.79% with mean width 57.406 (n = 77,914). Contextual Chronos covers 91.12% with mean width 66.705 (n = 77,901). The full ensemble's conformal interval covers 90.41% with mean width 65.673. The LightGBM-only ensemble's own conformal interval at 30 minutes covers 90.31% with mean width 66.124. Those widths do not match the native LightGBM widths, which is the check that the ensemble interval was not inherited.

| Horizon | Component | n | Coverage % | Width | Interval score | Calibration error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 15 | LightGBM direct | 77917 | 88.34 | 39.199 | 57.310 | -0.0166 |
| 15 | LightGBM hybrid | 77917 | 88.80 | 38.710 | 56.005 | -0.0120 |
| 15 | Chronos contextual | 77910 | 89.61 | 43.392 | 60.157 | -0.0039 |
| 30 | LightGBM direct | 77914 | 86.79 | 57.406 | 84.712 | -0.0321 |
| 30 | LightGBM hybrid | 77914 | 87.25 | 57.156 | 83.481 | -0.0275 |
| 30 | Chronos contextual | 77901 | 91.12 | 66.705 | 87.463 | 0.0112 |
| 60 | LightGBM direct | 77908 | 85.11 | 84.236 | 125.768 | -0.0489 |
| 60 | LightGBM hybrid | 77908 | 86.09 | 84.561 | 123.708 | -0.0391 |
| 60 | Chronos contextual | 77883 | 91.19 | 100.215 | 128.098 | 0.0119 |
| 120 | LightGBM direct | 77896 | 83.58 | 110.652 | 172.911 | -0.0642 |
| 120 | LightGBM hybrid | 77896 | 84.63 | 112.528 | 170.926 | -0.0537 |
| 120 | Chronos contextual | 77847 | 90.86 | 137.489 | 173.573 | 0.0086 |

## Trio-era comparison

3,226 Trio-era holdout cutoffs. Development Trio-era count on the screen was 0, because those insulin dates fall inside the reserved holdout. Endpoint MAE and skill versus the LightGBM-only ensemble:

| Horizon | Model | n | MAE | Skill % | 95% CI |
| --- | --- | ---: | ---: | ---: | --- |
| 15 | RidgeAR | 3134 | 11.299 | -10.45 | [-13.74, -7.62] |
| 15 | LightGBM_Direct | 3134 | 10.247 | -0.17 | [-0.64, 0.28] |
| 15 | LightGBM_Hybrid | 3134 | 10.311 | -0.80 | [-1.45, -0.19] |
| 15 | Ensemble_LGB_Direct_Hybrid | 3134 | 10.229 | — | — |
| 15 | Chronos3_CGM_Only | 3134 | 13.592 | -32.87 | [-45.90, -21.37] |
| 15 | Chronos3_Contextual | 3134 | 12.894 | -26.05 | [-37.07, -16.19] |
| 15 | Ensemble_Direct_Chronos | 3134 | 10.290 | -0.60 | [-1.57, 0.36] |
| 15 | Ensemble_Hybrid_Chronos | 3134 | 10.367 | -1.35 | [-2.63, -0.24] |
| 15 | Ensemble_LGB_Chronos | 3134 | 10.264 | -0.34 | [-1.06, 0.32] |
| 30 | RidgeAR | 3129 | 16.846 | -10.73 | [-14.16, -7.65] |
| 30 | LightGBM_Direct | 3129 | 15.216 | -0.02 | [-0.34, 0.31] |
| 30 | LightGBM_Hybrid | 3129 | 15.441 | -1.50 | [-2.44, -0.55] |
| 30 | Ensemble_LGB_Direct_Hybrid | 3129 | 15.213 | — | — |
| 30 | Chronos3_CGM_Only | 3129 | 17.691 | -16.29 | [-25.28, -8.40] |
| 30 | Chronos3_Contextual | 3129 | 17.107 | -12.45 | [-19.97, -5.67] |
| 30 | Ensemble_Direct_Chronos | 3129 | 15.211 | 0.01 | [-0.87, 0.86] |
| 30 | Ensemble_Hybrid_Chronos | 3129 | 15.433 | -1.45 | [-3.10, 0.12] |
| 30 | Ensemble_LGB_Chronos | 3129 | 15.207 | 0.04 | [-0.72, 0.75] |
| 60 | RidgeAR | 3118 | 25.297 | -10.70 | [-14.42, -7.45] |
| 60 | LightGBM_Direct | 3118 | 22.803 | 0.22 | [-0.66, 1.07] |
| 60 | LightGBM_Hybrid | 3118 | 23.144 | -1.28 | [-2.40, -0.21] |
| 60 | Ensemble_LGB_Direct_Hybrid | 3118 | 22.852 | — | — |
| 60 | Chronos3_CGM_Only | 3118 | 24.721 | -8.18 | [-15.42, -1.84] |
| 60 | Chronos3_Contextual | 3118 | 23.922 | -4.68 | [-12.11, 1.85] |
| 60 | Ensemble_Direct_Chronos | 3118 | 22.636 | 0.94 | [-0.28, 2.34] |
| 60 | Ensemble_Hybrid_Chronos | 3118 | 22.921 | -0.30 | [-1.70, 1.06] |
| 60 | Ensemble_LGB_Chronos | 3118 | 22.717 | 0.59 | [-0.14, 1.29] |
| 120 | RidgeAR | 3105 | 33.957 | -13.61 | [-19.20, -8.03] |
| 120 | LightGBM_Direct | 3105 | 30.188 | -1.00 | [-2.43, 0.32] |
| 120 | LightGBM_Hybrid | 3105 | 30.081 | -0.64 | [-1.96, 0.63] |
| 120 | Ensemble_LGB_Direct_Hybrid | 3105 | 29.890 | — | — |
| 120 | Chronos3_CGM_Only | 3105 | 33.292 | -11.38 | [-18.77, -3.17] |
| 120 | Chronos3_Contextual | 3105 | 31.612 | -5.76 | [-13.46, 1.68] |
| 120 | Ensemble_Direct_Chronos | 3105 | 29.967 | -0.26 | [-2.05, 1.65] |
| 120 | Ensemble_Hybrid_Chronos | 3105 | 29.879 | 0.04 | [-1.49, 1.59] |
| 120 | Ensemble_LGB_Chronos | 3105 | 29.789 | 0.34 | [-0.52, 1.23] |

The full-holdout skill interval clears zero. The Trio-era skill interval of the full ensemble includes zero at all four horizons. Chronos alone is worse than LightGBM on this slice. The official label is a full-holdout result, not a Trio-era win.

Aggregation `min` versus the interval minimum, on the same 3,226 cutoffs, at the untuned probability threshold 0.20. The threshold was not retuned.

| Mode | 30 min MAE (n) | 60 min MAE (n) | 120 min MAE (n) |
| --- | --- | --- | --- |
| CGM-only | 11.598 (3186) | 14.435 (3163) | 17.756 (3179) |
| Wearables | 11.248 (3186) | 14.271 (3163) | 17.835 (3179) |

Hypo70 and hypo54 each have 1 independent episode at 60 and 120 minutes, for both modes. Status: `INSUFFICIENT_DATA_RARE_EVENTS`. Sensitivity on that single episode is 0. Those counts are not a finding and were not used to choose a threshold.

## Context-length screen (1.5B)

Development only. 398 context-screen cutoffs, scenario C1, float32, stride that keeps the screen at about 400 windows. The screen steps by 55 cutoffs, so it never used the consecutive-window builder that was later fixed. These rows were not recomputed after that fix.

The checkpoint consumes every requested length. Consumed steps equal requested steps for 72, 144, 288, 576, 864, 2,016, 4,032, and 8,640. All eight are under 32,768, so none is `TRUNCATED_NOT_REPORTED`.

Primary metric is 30-minute MAE. Spearman of MAE versus length is −1.0 for both modes. The resource finalist is the cheapest length inside max(0.5, 5%) of the best MAE. Longer context benefits CGM-only and wearables within the prespecified 1.0 mg/dL band (gain from the shortest to the longest length 2.745 versus 2.443, gap 0.302).

| Mode | Performance length | MAE 30 | Resource length | MAE 30 | Resource VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| CGM-only | 8,640 (30d) | 15.053 | 2,016 (7d) | 15.463 | 293.7 MB |
| Wearables | 8,640 (30d) | 14.741 | 2,016 (7d) | 15.113 | 328.2 MB |

The holdout uses the resource finalist, 2,016 steps. The 30-day wearables gain over 7 days on this screen is 0.372 mg/dL.

Screen MAE (mg/dL), allocated VRAM, single-window latency, batched throughput, and construction time. The sparse-slice MAE column on this screen was empty.

| Label | Mode | Steps | MAE 15 | MAE 30 | MAE 60 | MAE 120 | VRAM MB | Single s | Windows/s | Build s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6h | CGM-only | 72 | 11.495 | 17.798 | 29.066 | 51.309 | 231.6 | 0.247 | 1227.90 | 0.338 |
| 6h | Wearables | 72 | 11.199 | 17.184 | 26.674 | 46.463 | 236.6 | 0.043 | 83.80 | 1.501 |
| 12h | CGM-only | 144 | 11.237 | 17.403 | 27.601 | 47.246 | 262.9 | 0.025 | 978.76 | 0.373 |
| 12h | Wearables | 144 | 11.063 | 16.967 | 26.258 | 44.301 | 270.2 | 0.072 | 62.60 | 1.832 |
| 24h | CGM-only | 288 | 10.806 | 16.715 | 25.932 | 42.567 | 320.6 | 0.025 | 647.18 | 0.472 |
| 24h | Wearables | 288 | 10.801 | 16.401 | 24.750 | 39.486 | 334.1 | 0.127 | 39.94 | 2.453 |
| 48h | CGM-only | 576 | 10.457 | 16.088 | 24.523 | 38.170 | 439.0 | 0.026 | 348.44 | 0.680 |
| 48h | Wearables | 576 | 10.510 | 15.798 | 23.811 | 36.506 | 463.2 | 0.204 | 19.62 | 4.117 |
| 3d | CGM-only | 864 | 10.333 | 15.720 | 23.977 | 36.942 | 370.3 | 0.025 | 239.47 | 0.899 |
| 3d | Wearables | 864 | 10.351 | 15.350 | 23.394 | 35.086 | 429.3 | 0.326 | 13.81 | 5.065 |
| 7d | CGM-only | 2016 | 10.689 | 15.463 | 22.775 | 34.089 | 293.7 | 0.027 | 358.77 | 1.726 |
| 7d | Wearables | 2016 | 10.318 | 15.113 | 22.083 | 32.352 | 328.2 | 0.303 | 25.78 | 11.631 |
| 14d | CGM-only | 4032 | 10.490 | 15.196 | 22.313 | 32.078 | 396.4 | 0.047 | 192.98 | 3.229 |
| 14d | Wearables | 4032 | 10.164 | 14.960 | 21.909 | 30.830 | 463.7 | 0.380 | 11.74 | 19.696 |
| 30d | CGM-only | 8640 | 10.442 | 15.053 | 22.043 | 30.446 | 631.2 | 0.157 | 91.57 | 6.609 |
| 30d | Wearables | 8640 | 10.136 | 14.741 | 21.742 | 29.785 | 774.5 | 0.353 | 5.52 | 41.289 |

Screen RSS sits between about 4,376 and 4,624 MB. A separate float16 batch sweep at context 2,016, 256 windows, versus batch 1: batches 64, 128, and 256 were 46.57, 46.27, and 46.86 windows/s, reserved VRAM 344, 608, and 1,140 MB. Every batch stayed within 1 mg/dL of the single-window forecast. The smaller batch won the tie under a 4 GB cap. The dense passes used batch 64.

## Contextual ablation (1.5C)

Seven covariate sets at the performance length, 8,640 steps, float32, on the same development screen. Each row is only the declared group. Audit passed on every row. Future calendar fraction is 0.0 for circadian and combined wearables: historical offsets in this export are a fixed −480 minutes, which does not match America/Los_Angeles across a daylight-saving boundary, so future calendar values stay missing. Past circadian covariates still use the recorded offset. Interval totals are prorated into one bin each. CGM rows with source fields use the existing point-in-time dedup.

| Mode | MAE 15 | MAE 30 | MAE 60 | MAE 120 | Build s | Future calendar |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CGM-only | 10.442 | 15.053 | 22.043 | 30.446 | 6.609 | — |
| Circadian | 10.255 | 15.015 | 22.098 | 30.468 | 16.478 | 0.0 |
| Heart rate | 10.263 | 14.932 | 21.917 | 29.881 | 26.202 | — |
| Activity and steps | 10.207 | 14.776 | 21.692 | 29.787 | 29.474 | — |
| Sleep | 10.477 | 15.060 | 22.139 | 30.501 | 19.259 | — |
| Workout | 10.285 | 15.005 | 22.078 | 30.309 | 18.029 | — |
| Combined wearables | 10.136 | 14.741 | 21.742 | 29.785 | 41.289 | 0.0 |

Activity and steps is the largest single group versus CGM-only at 30 minutes. Sleep and workout sit on CGM-only. CGM-only and combined wearables match the 30-day screen rows because those two passes were reused.

## Complementary intelligence (1.5D)

This section is the 8,640-step float32 screen, not the 2,016-step float16 holdout. Weights are fit on the weight screen (397 cutoffs, 395 finite 30-minute rows) and scored on the later interval screen. The active regime is prespecified: absolute 15-minute rate at least 2 mg/dL per minute, an ongoing workout, or recovery within 180 minutes. Trio-era rows on this screen: 0.

30-minute MAE on the interval screen (n = 392 unless noted): Ridge 17.584, LightGBM direct 15.756, LightGBM hybrid 16.403, Chronos contextual 16.038, Chronos CGM-only 16.270, fixed ensemble 15.752, equal-weight control 15.820, context-dependent ensemble 15.994.

Fixed convex weights at 30 minutes, 395 fit rows: LightGBM direct 0.374646, hybrid 0.178514, Chronos contextual 0.446840. That Chronos weight belongs to this screen. The holdout operating point, above, assigns Chronos about 0.13 at 30 minutes. The two figures are different experiments.

The fixed ensemble is 0.286 mg/dL better than Chronos alone at 30 minutes, inside a 0.5 mg/dL band of LightGBM direct. The context-dependent split (67 regime rows, 330 complement rows) does not improve on the fixed ensemble. At 120 minutes (n = 395) the fixed ensemble MAE is 29.936, Chronos contextual 30.603, LightGBM direct 31.030, equal weight 30.016, context-dependent 30.029.

Residual correlation at 30 minutes, n = 392: Chronos contextual with CGM-only 0.992, with LightGBM direct 0.9339, with LightGBM hybrid 0.9386.

Reportable circadian slices at 30 minutes, contextual Chronos, n = 98 each, status OK: night 15.806, morning 15.500, afternoon 19.653, evening 13.194. Rapidly rising (10), rapidly falling (7), exercise (0), post-exercise (8), missing recent heart rate (5), and Trio-era (0) are `INSUFFICIENT_DATA`. Those counts are not findings.

Personalized residual, scored on the interval screen. At 30 minutes the small calibration residual MAE is 17.877 (395 rows), the broader out-of-sample residual MAE is 16.672 (1,389 rows), and uncorrected Chronos is 16.038. At 60 minutes: 25.881 (391), 24.102 (1,388), and 23.856. The broader fit beats the small fit by more than 0.5 mg/dL. Neither residual beats uncorrected Chronos. That does not support a claim that Chronos needs personalization.

## Interval minimum and low glucose (1.5E)

Recomputed after the builder fix, both modes at the holdout operating point: 2,016 steps, float16, batch 64, `cross_learning=False`. 43,649 calibration cutoffs. Endpoint forecasts were the calibration slice of the clean holdout file (`endpoints_reused_from_holdout` true). Wearables 30-minute endpoint MAE is 15.295 on 43,224 rows, the same figure as that slice. The three aggregation-`min` heads were forwarded again. Alarm threshold stays 0.20 and was not tuned. Hypo70 has 20 independent episodes. Hypo54 has 2 (`INSUFFICIENT_DATA_RARE_EVENTS`) at 60 and 120 minutes, for every estimand. Exposure is about 149 days.

Aggregation-minimum MAE versus the true interval minimum, mg/dL. Scored rows: 43,433 / 43,345 / 43,502.

| Head | 30 min | 60 min | 120 min |
| --- | ---: | ---: | ---: |
| CGM-only aggregation min | 9.384 | 13.070 | 17.680 |
| Wearables aggregation min | 9.258 | 12.899 | 17.294 |
| CGM-only path min of medians | 10.031 | 14.397 | 20.339 |
| Wearables path min of medians | 9.806 | 13.973 | 19.518 |
| Persistence of current glucose | 10.891 | 18.464 | 30.687 |

Wearables 90% coverage of the aggregation minimum: 92.32% / 91.67% / 91.75%. Endpoint versus endpoint MAE, 43,224 rows: CGM-only 15.636 / 24.070 / 34.143; wearables 15.295 / 23.362 / 32.478. At 60 and 120 minutes the aggregation head is the better interval-minimum estimand. At this matched operating point wearables is slightly ahead of CGM-only on the interval minimum.

Hypo70 interval-minimum alarms, threshold 0.20:

| Mode | Horizon | Sensitivity | Precision | AUROC | False alarms/day |
| --- | ---: | ---: | ---: | ---: | ---: |
| CGM-only | 60 | 0.70 | 0.132 | 0.933 | 0.62 |
| CGM-only | 120 | 0.75 | 0.106 | 0.856 | 0.85 |
| Wearables | 60 | 0.60 | 0.136 | 0.926 | 0.51 |
| Wearables | 120 | 0.65 | 0.118 | 0.859 | 0.65 |

Tabular endpoint MAE on the same 43,649 cutoffs was not refit. Those models never used the window builder. At 30 minutes: Ridge 15.945, LightGBM direct 15.095, LightGBM hybrid 15.152. Treating an endpoint forecast as an interval minimum is a different estimand. At the same untuned threshold, the LightGBM direct endpoint proxy fired on no hypo70 episode.

An earlier 8,640-step float32 CGM interval pass and an 8,960-window wearables partial were built by the broken slider. Both were deleted. They are not results.

## Freeze and prospective check (1.5F, 1.5G)

Epoch id `phase15_epoch`. Restoration of the Chronos probe passed, max absolute difference 0.0. Tabular round-trip max absolute difference 5.68e-14. Chunk files and the Chronos cache key include `phase15_exact_v2`. New freezes still refuse an existing `freeze_manifest.json`, an existing `phase15_research_manifest.json`, and a non-empty Phase 1.3 or Phase 1.4 epoch directory. The earlier epoch written from the broken windows was moved out of `data_local/freeze/` into `data_local/cache/quarantine_slide_bug_phase15_epoch/` before this freeze was written. That quarantine is gitignored.

Prospective evaluation of the new freeze: `NO_POST_FREEZE_DATA_AVAILABLE`, 0 post-freeze cutoffs. All seven prespecified criteria fail for the same reason: there is no post-embargo cutoff. The criteria are observation duration, matured outcomes, data coverage, matched comparison coverage, forecasting uncertainty, performance at 30 and 60 minutes, and contextual robustness. The historical holdout is an unseen-at-fit-time score of data that already existed when the freeze was written. It is not a prospective score of outcomes that matured after the freeze.

## The stale-window bug and the clean rerun

The first finalist pass slid a one-bin tail onto the previous window whenever the next cutoff was exactly 300 seconds later. Under a 60-second CGM delay the bin at the cutoff is often empty, and a reading that becomes visible on the next cutoff can also change a bin that was already finite. A sleep or workout interval that becomes available can fill bins far behind the right edge. The slide did none of that backfill, so each later window in a 128-cutoff chunk was one more 5-minute step stale. Screening strides of 55 cutoffs never slid, which is why 1.5B, 1.5C, and 1.5D were left in place.

`ReusableCausalSequenceBuilder.build_many` now copies a prefix only when no newly visible record can touch it, rebuilds every touched right-edge bin with the same function as a one-cutoff build, and rebuilds the whole window otherwise. `tests/test_context_build_many.py` requires exact array equality, including NaNs, against independent builds for 256 consecutive cutoffs under a 60-second delay, for both CGM-only and wearables, including a sleep interval and a workout that become visible mid-sequence. Real 128-window blocks at context 2,016 matched the same way before the rerun. The preprocessing version moved to `phase15_exact_v2`, which is part of the cache key, so a stale artifact cannot be reloaded under the new name.

The clean finalist finished in 5,294.78 seconds of in-process time. A fresh right-edge sample after that run matches an independent rebuild: Trio-era lag in a sample of 80 windows is 0 or 1 bin, maximum 3.

## Peak memory, latency, and throughput

Allocated VRAM is `torch.cuda.max_memory_allocated` inside the timed forward. Peak RSS is sampled during the run. The outer process tracker reported 207 MB of VRAM on the holdout because inner forwards reset the CUDA peak counter. That 207 MB figure is not the run peak.

| Pass | Construction | Forward or throughput | Single-window latency | Allocated VRAM | RSS |
| --- | ---: | --- | ---: | ---: | ---: |
| Holdout CGM-only endpoint, 152,808 windows | 271 s | 171 s, 872 windows/s | 0.316 s | 394.5 MB | 4,849 MB |
| Holdout wearables endpoint, 152,808 windows | 1,505 s | 2,885 s, 53.0 windows/s | 0.145 s | 273.3 MB | 5,043 MB |
| Holdout process | — | in-process 5,295 s | — | use the rows above | 5,642 MB |
| 1.5E CGM-only min heads, 43,649 windows | 77 s | 1,517 forwards/s | 0.311 s | 251.6 MB | 4,725 MB |
| 1.5E wearables min heads, 43,649 windows | 431 s | 93.2 forwards/s | 0.067 s | 273.8 MB | 4,879 MB |

3,968 CGM cache hits on the clean holdout are 31 repeated 128-window batches inside that run. Wearables cache hits were 0. The deleted files from the broken builder used the previous preprocessing identity and were not reloaded.
