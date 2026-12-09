# Phase 1.9A–1.9E baseline, parity, and feature audit

Historical holdout only. The executable baseline is the graph
that was saved and loaded back. A stored prediction array is not
that graph. Treatment settings, live alerts, and live switching
stay off. Missing insulin is not stored as zero.

## Executable identity

Identity: `phase18_contextual_lightgbm_blend_restored`.
Matches the stored Phase 1.8 blend array: True.
Full-history ensemble versus stored `union_pred` max abs: 0.0000 mg/dL.
Recent-60-day ensemble versus stored `union_pred` max abs: 0.0001 mg/dL.
Executable blend versus stored blend holdout max abs: 0.0001 mg/dL.
Reload parity max abs: 0.0000 mg/dL (tolerance 0.0001 mg/dL).
Material difference tolerance: 0.05 mg/dL.
LSTM CPU replay versus cached holdout, 32 rows, max abs: 0.3141 mg/dL (tolerance 0.5 mg/dL, equivalent True).
Recovered blend coefficients regenerate the stored blend from the stored parent arrays: True.

Independent boosters were read from the persisted model text.
The horizon-conditioned booster, residual boosters, Ridge
coefficients, median imputation, scales, column mask, and
per-horizon weights were fit on the original training rows
with the original bounded configuration. Holdout rows were
excluded. The evaluated predictions come from the reloaded files.

## Stride-1 controls

Own-path MAE, RMSE, and bias, then MAE at 15/30/60/120/180/240
minutes. Empty cells are steps that model does not emit.
The short-horizon control emits 30 and 60 minutes only, so its
path MAE is those steps rather than a 48-step path.

| Control | Path MAE | RMSE | Bias | 15 | 30 | 60 | 120 | 180 | 240 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| short_horizon_lightgbm | 18.4492 | 25.3943 | -2.1229 |  | 14.6075 | 22.2976 |  |  |  |
| phase17_fixed_lightgbm_lstm | 27.2292 | 37.0516 | 1.2892 | 9.7461 | 14.5773 | 22.1170 | 30.2486 | 33.6098 | 35.2755 |
| phase18_contextual_lstm | 27.7808 | 38.4916 | -6.5340 | 10.2649 | 14.8860 | 22.5191 | 31.1376 | 34.3073 | 35.5672 |
| phase18_contextual_lightgbm | 28.6078 | 39.0832 | -4.1691 | 9.8960 | 15.1876 | 22.9920 | 31.8674 | 36.0342 | 36.4966 |
| phase18_equal_ensemble | 27.4101 | 37.8179 | -5.3516 | 9.7257 | 14.6815 | 22.1810 | 30.5380 | 34.1610 | 35.2463 |
| independent_lightgbm_plus_lstm | 27.6675 | 38.1304 | -6.0806 | 10.4829 | 15.2695 | 22.7009 | 30.7593 | 33.9883 | 35.3133 |

Executable baseline path MAE: 27.4101 mg/dL.
Raw versus calibrated common-cell path MAE: 27.4101 versus 27.5344.
Baseline path bias: -5.3516 mg/dL. Upper tail absolute error p90/p95/p99: 61.8005 / 81.0957 / 119.6208 mg/dL.
Matched 30-minute coverage: 0.9057. Matched 60-minute coverage: 0.9030. Simultaneous path coverage: 0.6007.
Calibration holdout was not used to fit pads: True.
Trio-era path MAE: 25.8941.
Missing-context path MAE: 28.1610.
Paired path difference versus the short-horizon incumbent
(incumbent MAE minus baseline MAE; positive means the
baseline is lower). 48-observation interval: -8.9155 [-9.3647, -8.478].
Six-hour elapsed-time interval: -8.9155 [-9.3789, -8.4325].

## Independence

Phase 1.8 training rows do not intersect the holdout (0 shared origins; outcome reach 0). Phase 1.8 holdout origins inside the Phase 1.7 training span: 9738. Exact shared timestamps: 1. Phase 1.8 holdout origins inside the Phase 1.7 own-holdout span: 3252. Five-minute-grid matches inside the Phase 1.8 holdout: Phase 1.7 train 1626 of 1626, dev 535 of 535, own holdout 543 of 543. On that common grid the executable baseline path MAE is 25.4003 and the Phase 1.7 blend path MAE is 26.5463. Those rows are previously inspected for Phase 1.7 and historical holdout for Phase 1.8. No genuine prospective rows are in this historical protocol.

## Sleep channel

Root cause: `category_not_converted_to_minutes`.
Clean fix available for the next wave: True.
When a sleep row's category contains 'Asleep', set the prorated value to the overlap in minutes between the visible interval and each 5-minute bin. Do not prorate the stored NaN quantity. Keep available_utc filtering and require_complete. Leave Awake and InBed out of the asleep-minutes channel. That change is local to the sequence value, and it does not require a new data source.

## Feature inventory

LightGBM contract is 72 columns. On a stride-20 sample of the feature cache, 63 are actively used, 6 are constant (fat_g_3h, protein_g_3h, workout_active_flag, workout_elapsed_min, workout_kcal_so_far, is_tz_shift_recent_24h), and 3 are missing (manual_high_fat_meal_3h, manual_alcohol_6h, manual_illness_24h). LSTM contract is 19 channels. Sleep observation at the origin is 0.0. Heart-rate origin coverage is 0.279655. Steps origin coverage is 0.048448. Active-energy origin coverage is 0.282551. Workout-flag origin coverage is 0.879726, which turns on when minutes since the last workout are known.
A constant zero on the active-workout columns means no
cutoff in the sampled rows fell inside a workout. Workout
records can still be present as minutes since the last
completed workout. Manual columns with no finite values
follow an empty manual stream, which is a different gap
from the sleep channel.
