# Phase 1.8E–1.8G ensemble evaluation, calibration, and rare events

Wave 3 scores seven frozen controls on the same stride-1 holdout. Ensemble weights were fit on the earlier calibration slice. Interval parameters were fit on the later calibration slice, with a 48-row embargo between those slices. The holdout was not used to choose weights, a calibrator, or a threshold. Previously inspected periods are historical development evidence, not an independent prospective test.

Personal windows, checkpoints, and per-origin predictions stay outside the repository. This note has counts and aggregate errors only. No live alert is issued, and missing insulin or carbohydrate values are not replaced with zero.

## Holdout coverage

Holdout origins: 77838. Calibration origins: 86572. Independent days: 277. Span days: 303.05. Episodes separated by a 6-hour gap: 4.

| Regime | Origins |
| --- | ---: |
| LOOP_ERA | 1123 |
| MIXED_CONTROLLER_INSULIN | 67 |
| TRIO_ERA | 3128 |
| UNKNOWN_CONTROLLER_DEXCOM_G7 | 73520 |

The short-horizon incumbent emits 30 and 60 minutes only. Its 120, 180, and 240 minute steps stay missing, so it is left out of the 48-step matched set. The 30-to-240 minute matched set is the six full-trajectory controls. The 30-and-60 minute matched set includes the incumbent. Those counts are not pooled.

Matched 48-step rows: 70829. Matched 30-to-240 minute rows: 75188. Matched 30-and-60 minute rows: 76587.

## Trajectory and endpoint error

Path MAE is the mean absolute error over finite 5-minute steps, in mg/dL. A paired improvement is the baseline error minus the model error on shared finite rows. A positive value means the model is closer. The 48-observation block is 4 hours. The elapsed-time block is 6 hours. Both intervals are 95 percent block bootstrap intervals.

| Control | Own path | Matched path | 30 | 60 | 120 | 180 | 240 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| phase17_contextual_lightgbm | 28.183 | 27.892 | 15.183 | 22.946 | 31.653 | 34.962 | 35.906 |
| phase17_contextual_lstm | 28.495 | 28.172 | 15.304 | 22.786 | 31.670 | 35.074 | 36.896 |
| phase17_fixed_lightgbm_lstm | 27.229 | 26.925 | 14.577 | 22.117 | 30.249 | 33.610 | 35.276 |
| short_horizon_lightgbm | 18.449 |  | 14.607 | 22.298 |  |  |  |
| wave2_contextual_lightgbm | 28.608 | 28.340 | 15.188 | 22.992 | 31.867 | 36.034 | 36.497 |
| wave2_contextual_lstm | 27.781 | 27.497 | 14.886 | 22.519 | 31.138 | 34.307 | 35.567 |
| wave2_selected_ensemble | 27.410 | 27.129 | 14.681 | 22.181 | 30.538 | 34.161 | 35.246 |

The short-horizon own-path figure uses only its two emitted steps. It is not a 48-step path error. Compare that model on the 30 and 60 minute columns, and on the paired endpoint rows.

Cell error for the selected ensemble and the two reference controls. Bias is prediction minus outcome. Tail columns are absolute-error percentiles.

| Control | Slice | RMSE | Bias | Median | P90 | P95 | P99 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| short_horizon_lightgbm | path | 25.394 | -2.123 | 13.424 | 41.059 | 53.175 | 81.230 |
| short_horizon_lightgbm | 60 min | 29.850 | -2.784 | 16.904 | 48.771 | 61.474 | 91.423 |
| phase17_fixed_lightgbm_lstm | path | 37.052 | 1.289 | 19.802 | 62.119 | 78.418 | 112.246 |
| phase17_fixed_lightgbm_lstm | 60 min | 29.389 | -0.173 | 17.110 | 47.485 | 59.986 | 89.599 |
| wave2_selected_ensemble | path | 37.818 | -5.352 | 19.821 | 61.800 | 81.096 | 119.621 |
| wave2_selected_ensemble | 60 min | 29.669 | -3.545 | 16.923 | 48.172 | 60.939 | 91.109 |

## Paired improvement

| Control | Versus | Path | 48-row CI | 6-hour CI | 30 | 60 |
| --- | --- | ---: | --- | --- | ---: | ---: |
| phase17_contextual_lightgbm | short-horizon | -9.684 | -10.127 to -9.269 | -10.143 to -9.220 | -0.515 | -0.603 |
| phase17_contextual_lstm | short-horizon | -9.987 | -10.547 to -9.410 | -10.540 to -9.383 | -0.629 | -0.431 |
| phase17_contextual_lstm | phase17 lightgbm | -0.315 | -0.733 to 0.110 | -0.734 to 0.126 | -0.121 | 0.160 |
| phase17_fixed_lightgbm_lstm | short-horizon | -8.731 | -9.194 to -8.277 | -9.204 to -8.235 | 0.092 | 0.229 |
| phase17_fixed_lightgbm_lstm | phase17 lightgbm | 0.952 | 0.740 to 1.177 | 0.714 to 1.186 | 0.606 | 0.829 |
| wave2_contextual_lightgbm | short-horizon | -10.113 | -10.620 to -9.695 | -10.599 to -9.611 | -0.522 | -0.647 |
| wave2_contextual_lightgbm | phase17 lightgbm | -0.432 | -0.874 to -0.039 | -0.900 to 0.097 | -0.004 | -0.046 |
| wave2_contextual_lstm | short-horizon | -9.281 | -9.842 to -8.801 | -9.844 to -8.774 | -0.210 | -0.163 |
| wave2_contextual_lstm | phase17 lightgbm | 0.381 | -0.142 to 0.880 | -0.155 to 0.991 | 0.297 | 0.427 |
| wave2_selected_ensemble | short-horizon | -8.915 | -9.365 to -8.478 | -9.379 to -8.432 | -0.017 | 0.168 |
| wave2_selected_ensemble | phase17 lightgbm | 0.757 | 0.301 to 1.206 | 0.292 to 1.289 | 0.502 | 0.765 |

Against the short-horizon incumbent, path pairing uses only the steps that incumbent emits. Endpoint pairing at 120, 180, and 240 minutes is not provided for that baseline. Pairing against the Phase 1.7 contextual LightGBM uses the shared 48-step rows.

## Ensemble weights

Selected weighting: fixed. Fixed scheme: equal. Horizon-specific weights were kept only when their selection-slice path MAE was strictly lower. The reported candidate was not refit on the holdout. The Phase 1.7 LightGBM plus LSTM weights stay at the frozen regularized values and were not re-estimated.

Fixed weights: wave2_contextual_lightgbm 0.5000, wave2_contextual_lstm 0.5000.

Selection-slice path MAE, fixed schemes: equal 27.994, regularized 28.001, mse 28.001.
Horizon-specific selection path MAE: 27.994.

## 48-step calibration

The primary interval is prespecified: a per-horizon median residual offset, then a symmetric split-conformal absolute-residual pad at nominal 90 percent coverage. The 60-minute pad is not copied onto other horizons. Quantile pads recenter the contextual LSTM band on the ensemble point. The trajectory pad is one number on the maximum standardized residual, so its coverage is simultaneous. Marginal coverage of a per-step interval is a different claim.

| Horizon min | Coverage | Width | Interval score |
| ---: | ---: | ---: | ---: |
| 30 | 0.906 | 64.718 | 90.189 |
| 60 | 0.903 | 96.795 | 131.951 |
| 120 | 0.898 | 130.489 | 176.745 |
| 180 | 0.894 | 140.702 | 194.587 |
| 240 | 0.894 | 145.300 | 200.244 |

Mean marginal coverage of the per-horizon intervals: 0.895. Simultaneous coverage of those same intervals: 0.601. Simultaneous coverage of the trajectory interval: 0.910.

Uncalibrated 60-minute quantile width on the calibration suffix, full context: 88.393. Wearables hidden: 92.652. Holdout full context: 86.621. Holdout wearables hidden: 91.609. Wave 2 saw uncalibrated 60-minute bands narrow when wearables were hidden. This frozen checkpoint does not repeat that narrowing. The missing-context floor still takes the wider conformal pad, so a narrower raw band cannot shrink the reported interval.

Holdout, wearables hidden, 60 minutes. Naive pad coverage 0.894, width 96.795. Floor coverage 0.907, width 102.267.

| Regime | 60-minute coverage | 60-minute width |
| --- | ---: | ---: |
| LOOP_ERA | 0.910 | 96.795 |
| MIXED_CONTROLLER_INSULIN | 1.000 | 96.795 |
| TRIO_ERA | 0.902 | 96.795 |
| UNKNOWN_CONTROLLER_DEXCOM_G7 | 0.903 | 96.795 |

## Rare events

Low glucose remains under 70 mg/dL and rapid change remains a 30 mg/dL move. Thresholds were not searched on this holdout. Fewer than 10 independent episodes stays insufficient evidence. Window counts are not episode counts.

Episode status: SCORED. Independent episodes: 18. Positive windows: 194. Episode sensitivity: 0.167. Episode precision: 1.000.

| Window event | Positives | Precision | Recall |
| --- | ---: | ---: | ---: |
| hypoglycemia_60m | 194 | 1.000 | 0.031 |
| hyperglycemia_60m | 35950 | 0.955 | 0.842 |
| rapid_change_30m | 9112 | 0.319 | 0.009 |

First-hour minimum absolute error: 13.435. First-hour maximum absolute error: 15.715. Rapid-change recall stays near zero at the fixed 30 mg/dL rule. That threshold was not searched.

Window positives repeat inside one episode. Inference uses the episode count. Previously inspected rows are development evidence.

## What this does not show

These scores are paired alternatives on a historical holdout. They are not treatment effects, and they do not clear a prospective gate. Gate 1C stays pending. The wide 60-minute interval is the honest residual spread at that horizon; the floor keeps it from narrowing when wearables are hidden.

Bootstrap replicates: 400. This process: 20.8 seconds. The uncached evaluation, including the feature rebuilds and the contextual LSTM passes, took 271.7 seconds on the RTX 4060.
