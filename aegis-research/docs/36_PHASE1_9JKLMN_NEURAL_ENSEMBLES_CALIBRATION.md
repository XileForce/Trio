# Phase 1.9J–1.9N neural ensembles and 48-step calibration

Observational offline research. Treatment settings, live alerts,
and live forecasts stay unchanged. Architecture choice, ensemble
weights, and interval parameters were fit on the calibration
partition. The stride-1 historical holdout was scored only after
those artifacts were reloaded.

## Architectures

Architecture A, the published contextual LSTM, stays the control.
Architecture B appends the retained glucose and circadian channels
at each sequence step. A step reads the feature that was knowable
at that step. The origin vector is not copied backward. Architecture
C keeps the 19-channel encoder, packed width 38 and context 288,
and reads the origin feature vector through a small projection.
The tabular input is values followed by an explicit missingness
mask. Both new graphs stay under the modest parameter cap.

| Graph | Parameters |
| --- | ---: |
| Control LSTM | 31177 |
| Architecture B | 44904 |
| Architecture C | 43817 |

Primary feature LSTM chosen on the selection half: b_contextual.
Development-selected candidate: enhanced_lgbm_plus_hybrid.

## Holdout leaderboard

Path MAE pools every finite step. Horizon columns are MAE.
The Phase 1.7 fixed blend is not an independent control.
The short-horizon row emits 30 and 60 minutes only.

| Model | Path MAE | RMSE | Bias | P99 | 15 | 30 | 60 | 120 | 180 | 240 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| equal_weight_baseline | 27.4101 | 37.8179 | -5.3516 | 119.6208 | 9.7257 | 14.6815 | 22.1810 | 30.5380 | 34.1610 | 35.2463 |
| baseline_lightgbm | 28.6078 | 39.0832 | -4.1691 | 122.7213 | 9.8960 | 15.1876 | 22.9920 | 31.8674 | 36.0342 | 36.4966 |
| baseline_lstm | 27.7808 | 38.4916 | -6.5340 | 121.9206 | 10.2649 | 14.8860 | 22.5191 | 31.1376 | 34.3073 | 35.5672 |
| independent_plus_lstm | 27.6675 | 38.1304 | -6.0806 | 120.7303 | 10.4829 | 15.2695 | 22.7009 | 30.7593 | 33.9883 | 35.3133 |
| short_horizon_lightgbm | 18.4492 | 25.3943 | -2.1229 | 81.2301 |  | 14.6075 | 22.2976 |  |  |  |
| phase17_fixed_blend | 27.2292 | 37.0516 | 1.2892 | 112.2455 | 9.7461 | 14.5773 | 22.1170 | 30.2486 | 33.6098 | 35.2755 |
| enhanced_lightgbm | 28.0748 | 38.5987 | -4.7231 | 121.9943 | 9.7302 | 14.9886 | 22.9414 | 31.4275 | 34.8448 | 35.9451 |
| feature_lstm | 27.6334 | 38.3323 | -6.3806 | 121.8779 | 9.9663 | 14.7140 | 22.3011 | 30.7445 | 34.1619 | 35.4984 |
| b_contextual | 27.6334 | 38.3323 | -6.3806 | 121.8779 | 9.9663 | 14.7140 | 22.3011 | 30.7445 | 34.1619 | 35.4984 |
| b_cgm | 28.2585 | 38.8800 | -5.1512 | 120.2022 | 10.0158 | 14.8132 | 22.6032 | 31.4907 | 35.1453 | 36.2768 |
| hybrid_lstm | 31.8298 | 53.5370 | -6.3584 | 207.6144 | 16.4068 | 21.1931 | 27.1146 | 39.4897 | 36.3845 | 41.8488 |
| baseline_lgbm_plus_feature_lstm | 27.4344 | 37.9011 | -5.4348 | 120.2817 | 9.5696 | 14.6083 | 22.1709 | 30.5529 | 34.1117 | 35.3211 |
| baseline_lgbm_plus_hybrid | 29.6404 | 43.9924 | -5.4074 | 147.4409 | 12.9124 | 18.8167 | 25.1662 | 34.9506 | 35.0521 | 38.4996 |
| enhanced_lgbm_plus_baseline_lstm | 27.1704 | 37.5803 | -5.6286 | 119.1450 | 9.6368 | 14.5806 | 22.1807 | 30.3654 | 33.5849 | 34.9627 |
| enhanced_lgbm_plus_feature_lstm | 27.2517 | 37.7158 | -5.6095 | 119.9037 | 9.4803 | 14.5160 | 22.1774 | 30.4384 | 33.7193 | 35.0564 |
| enhanced_lgbm_plus_hybrid | 29.4309 | 43.6264 | -5.5393 | 146.4810 | 13.3005 | 19.1559 | 25.0449 | 34.6693 | 34.5153 | 38.0551 |

## Ensemble schemes on the holdout

Weights were frozen on the earlier calibration half. The table is the holdout path MAE of each prespecified scheme.

| Ensemble | Equal | Regularized | Horizon |
| --- | ---: | ---: | ---: |
| baseline_lgbm_plus_feature_lstm | 27.5152 | 27.4503 | 27.4344 |
| baseline_lgbm_plus_hybrid | 29.2255 | 29.6735 | 29.6404 |
| enhanced_lgbm_plus_baseline_lstm | 27.1704 | 27.1952 | 27.1877 |
| enhanced_lgbm_plus_feature_lstm | 27.2745 | 27.2596 | 27.2517 |
| enhanced_lgbm_plus_hybrid | 29.0063 | 29.3503 | 29.4309 |

## Paired skill versus the Phase 1.8 ensemble

Improvement is baseline path MAE minus candidate path MAE. The interval is the 6-hour elapsed-time bootstrap.

| Model | Improvement | 6h low | 6h high |
| --- | ---: | ---: | ---: |
| b_contextual | -0.2303 | -0.4683 | -0.0041 |
| b_cgm | -0.8617 | -1.1422 | -0.5529 |
| hybrid_lstm | -4.4173 | -6.0691 | -3.2454 |
| enhanced_lightgbm | -0.6642 | -0.8802 | -0.4594 |
| baseline_lightgbm | -1.1897 | -1.3750 | -0.9999 |
| baseline_lstm | -0.3764 | -0.5705 | -0.1880 |
| feature_lstm | -0.2303 | -0.4683 | -0.0041 |
| independent_plus_lstm | -0.2577 | -0.3295 | -0.1971 |
| baseline_lgbm_plus_feature_lstm | -0.0254 | -0.1881 | 0.1149 |
| baseline_lgbm_plus_hybrid | -2.2263 | -3.1322 | -1.5559 |
| enhanced_lgbm_plus_baseline_lstm | 0.2376 | 0.1877 | 0.2957 |
| enhanced_lgbm_plus_feature_lstm | 0.1546 | 0.0095 | 0.3212 |
| enhanced_lgbm_plus_hybrid | -2.0182 | -2.9151 | -1.3608 |
| phase17_fixed_blend | 0.1950 | -0.2689 | 0.6548 |
| short_horizon_lightgbm | 8.9155 | 8.4325 | 9.3789 |

## Complementarity

Residual correlation at 60 minutes: 0.9328. Path-error correlation: 0.8729. Worst-decile Jaccard: 0.5784.
Candidate range ratio: 1.0514. Suppresses range: False.

## Rapid change and rare events

Thresholds stay at the published constants. They were not searched on previously inspected episodes. A forecast after onset is recognition, not advance prediction. Each episode takes one prediction. Exercise-associated rows are those with positive exercise minutes in the prior 30 minutes. The sequence workout flag is not that definition: it is true for every holdout origin.

Episode status: SCORED.
point: episodes 18, pre-onset 1, at-onset 0, during 4, missed 13.
quantile_min: episodes 18, pre-onset 6, at-onset 1, during 2, missed 9.
conformal_min: episodes 18, pre-onset 17, at-onset 0, during 0, missed 1.

### Subgroup path MAE

| Subgroup | enhanced_lgbm_plus_hybrid | enhanced_lightgbm | equal_weight_baseline | feature_lstm | hybrid_lstm |
| --- | ---: | ---: | ---: | ---: | ---: |
| rapidly_rising | 45.0610 | 45.7746 | 42.9311 | 41.7134 | 46.3256 |
| rapidly_falling | 30.6847 | 29.5927 | 27.5865 | 28.0087 | 33.6740 |
| trend_deceleration | 31.6783 | 30.9917 | 29.8081 | 29.9490 | 33.8199 |
| turning_points | 34.7651 | 33.0849 | 32.8733 | 33.2227 | 37.5031 |
| sustained_elevations | 32.6386 | 30.9363 | 31.0581 | 31.7361 | 35.5334 |
| low_glucose_intervals | 28.1890 | 28.5592 | 28.4268 | 28.9190 | 28.4643 |
| exercise_associated | 35.5027 | 33.7868 | 33.1096 | 33.9325 | 38.5314 |

## Trio-era holdout slice

Origins: 3128.
equal_weight_baseline path MAE 25.8941.
enhanced_lgbm_plus_hybrid path MAE 68.6858.
feature_lstm path MAE 25.9378.
hybrid_lstm path MAE 106.9901.

## Missing context

Wearable inputs were hidden after the weights were frozen. Weights were not refit.

enhanced_lightgbm path MAE 29.8515.
hybrid path MAE 32.5218.
b_contextual path MAE 27.8986.
baseline_lightgbm path MAE 30.8409.
enhanced_lgbm_plus_hybrid path MAE 30.3609.
The cached baseline LSTM wearables-hidden file stores quantiles.
Its median path MAE is 28.8520. The equal-weight blend of that median
with the hidden LightGBM path has MAE 28.5803.

## 48-step calibration

Offsets, marginal pads, the simultaneous pad, and the missing-context floor were fit on the later calibration half for each finalist separately. The table is the holdout.

| Finalist | Raw MAE | Calibrated MAE | 60m coverage | 60m width | Simultaneous |
| --- | ---: | ---: | ---: | ---: | ---: |
| enhanced_lightgbm | 28.0748 | 28.1971 | 0.9115 | 102.3648 | 0.9088 |
| feature_lstm | 27.6334 | 27.6673 | 0.9131 | 102.1712 | 0.9087 |
| hybrid_lstm | 31.8298 | 31.7790 | 0.8891 | 102.2893 | 0.8686 |
| equal_weight_baseline | 27.4101 | 27.5344 | 0.9030 | 96.7950 | 0.9049 |
| enhanced_lgbm_plus_hybrid | 29.4309 | 29.4619 | 0.8907 | 100.5169 | 0.8687 |

## Feature intelligence gate

Verdict: REJECT.
Adopted: False.
- Holdout path MAE did not improve on the Phase 1.8 ensemble.
Mobile-candidate features retained for a later portability fixture: 0.
The screened families stay out of the portable contract until a later wave adopts them.

## Cost

The resumed evaluation that wrote this table took 26.5 seconds.
The sealed training pass, including its first holdout score, took
1464 seconds. Correcting the parent-blend weight rows took 41 seconds.
Building the contemporaneous feature series took 75 seconds before
that. Cumulative wall clock is 1607 seconds.
Peak RSS in the resumed evaluation process: 13810 MiB.
Peak VRAM in that same process is 44.5 MiB, which is the 32-origin
latency probe. The training pass itself was not remeasured after the
control blend was corrected.
Latency milliseconds per origin: 14.0190.

Restored baseline LightGBM path MAE 28.6078 (published 28.6078). Restored equal-weight ensemble path MAE 27.4101 (published 27.4101).
