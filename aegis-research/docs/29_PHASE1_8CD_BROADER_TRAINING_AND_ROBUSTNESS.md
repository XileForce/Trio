# Phase 1.8C–1.8D broader training and contextual robustness

Wave 2 trains the retained contextual models on longer histories and scores them on one later calibration period and one stride-1 holdout. The holdout index does not change when the training history, the stride, or the missingness pattern changes. Calibration path MAE is the only selector. Holdout numbers are reported for Wave 3 and were not used to choose a candidate.

Personal windows, checkpoints, and per-origin predictions stay under data_local and models_local. This note has counts and aggregate errors only. No live fallback switches models when context is missing, and missing insulin or carbohydrate values are not replaced with zero.

## Fixed evaluation

Stride-1 eligible origins: 408210. Train rows: 243082. Calibration rows: 86572. Holdout rows: 77838.

A training history is the portion of the train split within a prespecified age before the first calibration origin: 60 days, 91 days, 182 days, 365 days, or the full train split. Those cut points match the Phase 1.6 history screen, plus the 60-day control this phase adds. The trailing regime files materialized in Wave 1 run to the end of the series and overlap the holdout, so they are not training masks.

| Trailing index | Rows also in the holdout |
| --- | ---: |
| d60 | 16977 |
| m12 | 77838 |
| m3 | 26094 |
| m6 | 49169 |

## Data availability

Fractions are observed steps, not imputed zeros. Origin is the last step of the 288-step window.

| History | Windows | Glucose origin | Heart rate | Steps | Sleep | Workout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| calibration | 86572 | 0.996 | 0.315 | 0.051 | 0.000 | 1.000 |
| full_train | 243082 | 0.998 | 0.262 | 0.049 | 0.000 | 0.798 |
| holdout | 77838 | 0.996 | 0.295 | 0.045 | 0.000 | 1.000 |
| recent_12m | 103879 | 0.998 | 0.292 | 0.063 | 0.000 | 1.000 |
| recent_3m | 25625 | 0.996 | 0.309 | 0.061 | 0.000 | 1.000 |
| recent_60d | 16853 | 0.998 | 0.275 | 0.060 | 0.000 | 1.000 |
| recent_6m | 51736 | 0.997 | 0.295 | 0.060 | 0.000 | 1.000 |

## Controller regimes

Counts are provenance labels on the training history or the fixed holdout. They are not a reason to switch models in a live loop.

| Slice | UNKNOWN_CONTROLLER_DEXCOM_G7 | UNKNOWN_CONTROLLER_DEXCOM_G6 | LOOP_ERA | MIXED_CONTROLLER_INSULIN | TRIO_ERA |
| --- | ---: | ---: | ---: | ---: | ---: |
| calibration | 86572 | 0 | 0 | 0 | 0 |
| full_train | 59553 | 183529 | 0 | 0 | 0 |
| holdout | 73520 | 0 | 1123 | 67 | 3128 |
| recent_12m | 59553 | 44326 | 0 | 0 | 0 |
| recent_3m | 25625 | 0 | 0 | 0 | 0 |
| recent_60d | 16853 | 0 | 0 | 0 | 0 |
| recent_6m | 51736 | 0 | 0 | 0 | 0 |

## Training density

Stride 6 and stride 3 keep every sixth or third train-split origin of that history. The calibration period and the holdout stay on the stride-1 grid. Independent days and 6-hour episodes count distinct coverage, not repeated windows.

| History | Stride | Windows | Independent days | Episodes (6 h gap) | Span days |
| --- | ---: | ---: | ---: | ---: | ---: |
| full_s1 | 1 | 243082 | 858 | 6 | 909.15 |
| full_s3 | 3 | 81028 | 858 | 6 | 909.15 |
| full_s6 | 6 | 40514 | 858 | 6 | 909.14 |
| pretrain_older_60d_s1 | 1 | 226229 | 799 | 6 | 850.39 |
| pretrain_older_60d_s3 | 3 | 75410 | 799 | 6 | 850.39 |
| pretrain_older_60d_s6 | 6 | 37705 | 799 | 6 | 850.38 |
| recent_12m_s1 | 1 | 103879 | 365 | 1 | 363.75 |
| recent_12m_s3 | 3 | 34627 | 365 | 1 | 363.75 |
| recent_12m_s6 | 6 | 17314 | 365 | 1 | 363.75 |
| recent_3m_s1 | 1 | 25625 | 91 | 1 | 89.75 |
| recent_3m_s3 | 3 | 8542 | 91 | 1 | 89.75 |
| recent_3m_s6 | 6 | 4271 | 91 | 1 | 89.74 |
| recent_60d_s1 | 1 | 16853 | 60 | 1 | 58.75 |
| recent_60d_s3 | 3 | 5618 | 60 | 1 | 58.75 |
| recent_60d_s6 | 6 | 2809 | 60 | 1 | 58.74 |
| recent_6m_s1 | 1 | 51736 | 182 | 1 | 180.75 |
| recent_6m_s3 | 3 | 17246 | 182 | 1 | 180.75 |
| recent_6m_s6 | 6 | 8623 | 182 | 1 | 180.74 |

## Fits

Path MAE is the mean absolute error over finite 5-minute steps, in mg/dL. The 60-minute column is that single step. A short-delta head leaves later steps unemitted.

| Family | Role | History | Stride | Context | Params | Cal path | Cal 60 min | Holdout path | Holdout 60 min |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightgbm_cgm_only | density | recent_60d | 3 | 0 | None | 33.753 | 26.397 | 34.505 | 26.172 |
| lightgbm_cgm_only | density | recent_60d | 6 | 0 | None | 33.727 | 26.248 | 34.493 | 25.943 |
| lightgbm_cgm_only | history | full | 6 | 0 | None | 32.577 | 25.325 | 32.961 | 24.676 |
| lightgbm_cgm_only | history | recent_12m | 6 | 0 | None | 32.722 | 25.551 | 33.280 | 25.084 |
| lightgbm_cgm_only | history | recent_3m | 6 | 0 | None | 33.146 | 25.784 | 34.064 | 25.497 |
| lightgbm_cgm_only | history | recent_60d | 1 | 0 | None | 33.848 | 26.576 | 34.656 | 26.473 |
| lightgbm_cgm_only | history | recent_6m | 6 | 0 | None | 32.746 | 25.692 | 33.577 | 25.469 |
| lightgbm_contextual | density | recent_60d | 3 | 0 | None | 29.741 | 24.562 | 30.405 | 24.653 |
| lightgbm_contextual | density | recent_60d | 6 | 0 | None | 29.684 | 24.542 | 30.264 | 24.435 |
| lightgbm_contextual | history | full | 6 | 0 | None | 28.698 | 23.734 | 28.377 | 22.945 |
| lightgbm_contextual | history | full_then_recent_60d | 6 | 0 | None | 28.678 | 23.731 | 28.608 | 22.992 |
| lightgbm_contextual | history | recent_12m | 6 | 0 | None | 28.941 | 23.875 | 28.429 | 23.077 |
| lightgbm_contextual | history | recent_3m | 6 | 0 | None | 29.316 | 24.320 | 29.437 | 24.010 |
| lightgbm_contextual | history | recent_60d | 1 | 0 | None | 29.763 | 24.627 | 30.407 | 24.728 |
| lightgbm_contextual | history | recent_6m | 6 | 0 | None | 28.976 | 24.018 | 28.959 | 23.666 |
| lstm_cgm | history | full | 1 | 288 | 27292 | 30.534 | 24.633 | 29.513 | 22.836 |
| lstm_cgm | history | recent_60d | 1 | 288 | 27292 | 33.311 | 25.771 | 33.776 | 24.849 |
| lstm_cgm | history | recent_6m | 1 | 288 | 27292 | 32.459 | 24.928 | 32.848 | 24.136 |
| lstm_contextual | context_length | recent_60d | 1 | 144 | 31177 | 30.984 | 26.123 | 30.350 | 24.589 |
| lstm_contextual | context_length | recent_60d | 1 | 96 | 31177 | 30.892 | 26.147 | 30.328 | 24.681 |
| lstm_contextual | density | recent_6m | 3 | 288 | 31177 | 29.081 | 23.953 | 28.225 | 22.571 |
| lstm_contextual | density | recent_6m | 6 | 288 | 31177 | 28.872 | 23.905 | 27.933 | 22.479 |
| lstm_contextual | history | full | 1 | 288 | 31177 | 28.863 | 23.515 | 28.001 | 22.028 |
| lstm_contextual | history | full_then_recent_60d | 1 | 288 | 31177 | 28.612 | 23.763 | 27.781 | 22.519 |
| lstm_contextual | history | recent_12m | 1 | 288 | 31177 | 29.656 | 24.122 | 28.240 | 22.673 |
| lstm_contextual | history | recent_3m | 1 | 288 | 31177 | 29.963 | 24.947 | 29.255 | 23.776 |
| lstm_contextual | history | recent_60d | 1 | 288 | 31177 | 31.028 | 25.639 | 30.648 | 24.821 |
| lstm_contextual | context_length | recent_60d | 1 | 288 | 31177 | 31.081 | 25.619 | 30.622 | 24.742 |
| lstm_contextual | history | recent_6m | 1 | 288 | 31177 | 29.142 | 24.120 | 28.339 | 22.784 |
| lstm_contextual | optimization | full | 6 | 288 | 31177 | 28.409 | 23.544 | 27.639 | 22.263 |
| lstm_contextual | optimization | full | 6 | 288 | 31177 | 28.972 | 23.856 | 28.027 | 22.417 |
| lstm_contextual | optimization | recent_60d | 1 | 288 | 31177 | 31.325 | 27.253 | 30.980 | 25.934 |
| lstm_contextual | optimization | recent_60d | 1 | 288 | 31177 | 31.322 | 26.290 | 30.830 | 25.136 |
| lstm_contextual | optimization | recent_60d | 1 | 288 | 31177 | 30.932 | 25.689 | 30.617 | 24.918 |
| lstm_contextual | optimization | recent_60d | 1 | 288 | 31177 | 30.277 | 25.488 | 30.032 | 24.608 |
| lstm_contextual | optimization | recent_60d | 1 | 288 | 31177 | 31.146 | 25.744 | 30.308 | 24.373 |
| lstm_contextual | optimization | recent_60d | 1 | 288 | 31177 | 30.180 | 25.207 | 29.975 | 24.204 |
| lstm_contextual | optimization | recent_60d | 1 | 288 | 31177 | 30.425 | 25.569 | 30.398 | 25.314 |
| lstm_contextual_dropout | robustness_train | recent_60d | 1 | 288 | 31177 | 30.272 | 24.951 | 29.592 | 23.964 |
| lstm_contextual_dropout | robustness_train | recent_6m | 1 | 288 | 31177 | 28.572 | 23.855 | 27.708 | 22.433 |
| lstm_short_delta | history | full | 1 | 288 | 22402 | 16.516 | 23.727 | 15.019 | 22.127 |
| lstm_short_delta | history | recent_60d | 1 | 288 | 22402 | 17.292 | 24.674 | 16.252 | 23.586 |
| lstm_short_delta | history | recent_6m | 1 | 288 | 22402 | 16.634 | 23.837 | 15.701 | 22.889 |
| patchtst_contextual | history | full | 6 | 96 | 323024 | 28.776 | 24.172 | 27.645 | 22.487 |
| patchtst_contextual | history | recent_60d | 1 | 96 | 323024 | 31.821 | 27.015 | 31.769 | 26.604 |
| patchtst_contextual | history | recent_6m | 3 | 96 | 323024 | 29.466 | 24.590 | 28.251 | 23.273 |

## Optimization checks

Learning rate, weight decay, seed, fixed-epoch duration, and recency weights were scored on a named history. They do not replace the history candidate unless the same history and stride improve calibration path MAE by at least 1 mg/dL. The one-layer LSTM does not apply dropout between recurrent layers, so regularization here is weight decay plus wearable context dropout.

- `lstm_contextual-optimization-full-s6-c288-seed42-lr0p001-wd0p0001-recency-nodrop-absolute-fit`: calibration path 28.409, gap 2.842, early_stopped_without_large_generalization_gap.
- `lstm_contextual-optimization-full-s6-c288-seed42-lr0p001-wd0p0001-uniform-nodrop-absolute-fit`: calibration path 28.972, gap 4.652, early_stopped_without_large_generalization_gap.
- `lstm_contextual-optimization-recent_60d-s1-c288-seed42-lr0p0003-wd0p0001-uniform-nodrop-absolute-fit`: calibration path 31.325, gap 6.065, overfitting.
- `lstm_contextual-optimization-recent_60d-s1-c288-seed42-lr0p001-wd0p0-uniform-nodrop-absolute-fit`: calibration path 31.322, gap 7.785, overfitting.
- `lstm_contextual-optimization-recent_60d-s1-c288-seed42-lr0p001-wd0p0001-uniform-nodrop-absolute-fit-epochs8`: calibration path 30.932, gap 4.702, underfitting_stopped_by_epoch_cap.
- `lstm_contextual-optimization-recent_60d-s1-c288-seed42-lr0p001-wd0p001-uniform-nodrop-absolute-fit`: calibration path 30.277, gap 6.967, overfitting.
- `lstm_contextual-optimization-recent_60d-s1-c288-seed42-lr0p003-wd0p0001-uniform-nodrop-absolute-fit`: calibration path 31.146, gap 6.821, overfitting.
- `lstm_contextual-optimization-recent_60d-s1-c288-seed7-lr0p001-wd0p0001-uniform-nodrop-absolute-fit`: calibration path 30.180, gap 5.287, overfitting.
- `lstm_contextual-optimization-recent_60d-s1-c288-seed99-lr0p001-wd0p0001-uniform-nodrop-absolute-fit`: calibration path 30.425, gap 4.211, early_stopped_without_large_generalization_gap.

## Contextual robustness

Scenarios clear observation flags. They do not write a numeric zero into a value channel. The CGM-only column is an independently trained 4-channel LSTM, not a masked copy of the contextual network and not a runtime switch.

Calibration path MAE. The same holdout block is stored with the run and is not a selector.

| Scenario | Full-context train | Context-dropout train | CGM-only train |
| --- | ---: | ---: | ---: |
| full | 29.142 | 28.572 | 32.459 |
| cgm_only_input | 33.772 | 36.888 | 32.459 |
| missing_heart_rate | 30.109 | 28.764 | 32.459 |
| missing_active_energy | 29.505 | 28.656 | 32.459 |
| missing_steps | 29.228 | 28.594 | 32.459 |
| missing_sleep | 29.142 | 28.572 | 32.459 |
| missing_workout | 28.945 | 28.567 | 32.459 |
| missing_all_wearables | 30.496 | 28.944 | 32.459 |
| delayed_wearables_30min | 29.404 | 28.653 | 32.459 |
| delayed_wearables_2h | 30.030 | 28.826 | 32.459 |
| intermittent_50 | 29.416 | 28.695 | 32.459 |
| extended_gap_6h | 30.506 | 28.944 | 32.459 |
| extended_gap_12h | 30.497 | 28.944 | 32.459 |
| mixed_rows | 29.819 | 28.758 | 32.459 |
| mixed_time | 30.497 | 28.944 | 32.459 |

Holdout path MAE on the same scenarios:

| Scenario | Full-context train | Context-dropout train | CGM-only train |
| --- | ---: | ---: | ---: |
| full | 28.339 | 27.708 | 32.848 |
| cgm_only_input | 34.927 | 38.584 | 32.848 |
| missing_heart_rate | 28.819 | 27.890 | 32.848 |
| missing_active_energy | 28.828 | 27.805 | 32.848 |
| missing_steps | 28.615 | 27.755 | 32.848 |
| missing_sleep | 28.339 | 27.708 | 32.848 |
| missing_workout | 28.350 | 27.711 | 32.848 |
| missing_all_wearables | 29.577 | 28.097 | 32.848 |
| delayed_wearables_30min | 28.702 | 27.807 | 32.848 |
| delayed_wearables_2h | 29.287 | 28.004 | 32.848 |
| intermittent_50 | 28.618 | 27.836 | 32.848 |
| extended_gap_6h | 29.569 | 28.092 | 32.848 |
| extended_gap_12h | 29.577 | 28.097 | 32.848 |
| mixed_rows | 28.955 | 27.901 | 32.848 |
| mixed_time | 29.577 | 28.097 | 32.848 |

Mean 60-minute quantile width on the calibration rows:

- cgm_only: 96.649
- context_dropout:cgm_only_input: 95.504
- context_dropout:delayed_wearables_2h: 88.253
- context_dropout:delayed_wearables_30min: 88.480
- context_dropout:extended_gap_12h: 88.187
- context_dropout:extended_gap_6h: 88.179
- context_dropout:full: 88.631
- context_dropout:intermittent_50: 88.450
- context_dropout:missing_active_energy: 88.404
- context_dropout:missing_all_wearables: 88.188
- context_dropout:missing_heart_rate: 88.112
- context_dropout:missing_sleep: 88.631
- context_dropout:missing_steps: 88.489
- context_dropout:missing_workout: 89.211
- context_dropout:mixed_rows: 88.408
- context_dropout:mixed_time: 88.187
- full_context:cgm_only_input: 78.466
- full_context:delayed_wearables_2h: 78.882
- full_context:delayed_wearables_30min: 81.809
- full_context:extended_gap_12h: 78.493
- full_context:extended_gap_6h: 78.466
- full_context:full: 87.128
- full_context:intermittent_50: 83.289
- full_context:missing_active_energy: 85.765
- full_context:missing_all_wearables: 78.493
- full_context:missing_heart_rate: 83.396
- full_context:missing_sleep: 87.128
- full_context:missing_steps: 86.410
- full_context:missing_workout: 85.401
- full_context:mixed_rows: 82.807
- full_context:mixed_time: 78.493

Correlation of wearable missing fraction with 60-minute interval width, on the mixed-row calibration check: -0.258.

Context-dropout training did not clear the prespecified 1 mg/dL missing-context gain while staying within 1 mg/dL on full context.

## Treatment missingness

Unlogged meals and incomplete insulin streams are stored as missing in the LightGBM matrix. A real zero delivery stays only when the coverage code says the insulin stream is complete.

- incomplete_insulin_nan_fraction: 0.984
- unlogged_meal_nan_fraction: 0.993

## Dev candidates

Each family keeps the eligible run with the lowest calibration path MAE. Holdout MAE is not an input.

- lightgbm_cgm_only: lightgbm_cgm_only full stride 6 context 0, calibration path 32.577.
- lightgbm_contextual: lightgbm_contextual full_then_recent_60d stride 6 context 0, calibration path 28.678.
- lstm_cgm: lstm_cgm full stride 1 context 288, calibration path 30.534.
- lstm_contextual: lstm_contextual full_then_recent_60d stride 1 context 288, calibration path 28.612.
- lstm_short_delta: lstm_short_delta full stride 1 context 288, calibration path 16.516.
- patchtst_contextual: patchtst_contextual full stride 6 context 96, calibration path 28.776.

## Notes

- The contextual LSTM control is hidden 64 and one layer, 31,177 parameters. Context 288 adds no parameters. Contexts 96 and 144 were rebuilt and were not sliced from the 288-step tensor.
- PatchTST is the published 323,024-parameter challenger at context 96, patch 8, width 64, and 3 layers.
- The 2M-5M tier was not trained.
- LightGBM histories longer than 60 days use stride 6. The 60-day control is fit at strides 1, 3, and 6.
- One-layer LSTM dropout between recurrent layers is inactive. Regularization checks are weight decay and wearable context dropout.
- LightGBM ensemble weights and the broad-to-recent blend use the purged inner validation slice.
- Trailing d60, m3, m6, and m12 indexes overlap the holdout and were not training masks.
- No live fallback chooses a model from missing context.
- Wall clock sums the training process and the resume that saved the LightGBM artifacts.
- GPU: NVIDIA GeForce RTX 4060.
- Wall clock for this wave: 2785.265 seconds.
- Prior freeze epochs and the Phase 1.5 Chronos-3 caches were not modified.
