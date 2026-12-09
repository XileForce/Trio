# Phase 1.9F–1.9I feature registry and development screening

Observational offline research. Treatment settings, live alerts,
and live forecasts stay unchanged. The historical holdout was
materialized for a later wave and was not used to fit baselines,
weights, or the feature decision.

## Screening partition

Fit rows are the phase 1.8 full-history stride-6 train rows after
the inner purge. Blend and parent weights use that inner
validation only. Every selection metric uses the chronological
calibration slice. Incremental skill is the retrained contextual
LightGBM path MAE minus the candidate path MAE on that slice.
The restored two-parent blend is a reference row, not the
denominator of incremental skill. A family is retained only when
skill is positive, the Benjamini-Hochberg adjusted p-value is at
most 0.10, the sign is stable on at least three of four
chronological folds, missingness is at most 0.95, and the family
is not redundant with the baseline. Family F is rejected when it
does not beat the simpler rate, z-score, and range-position
columns. The combined set is fit after that decision and is not
part of the family-wise test.

Personal time-of-day, heart-rate, and activity baselines are fit
on the train rows only. Their coefficients are not in this report.
Missing meals, manual records, and sleep stay missing. They are
not filled with zero. Native insulin-on-board and
carbs-on-board series are not reconstructed.

## Causal sleep

Sleep rows in the export have a category and an empty numeric
value. The sequence channel now counts overlap minutes of
completed Asleep intervals that were already available. Awake and
InBed stay out. An interval that has not ended is not used.
Uncovered bins stay missing.

| Quantity | Finite fraction on the calibration slice |
| --- | ---: |
| Origin-bin asleep minutes | 0.0002 |
| Asleep minutes over 24 hours | 0.9485 |
| Stored numeric sleep value | 0.0000 |

The 24-hour total is the coverage of the category fix.
A 5-minute origin bin is finite only when a completed
Asleep interval overlaps that bin and was already
available, so that fraction stays small.

## Feature-family leaderboard

Tail error is the 90th percentile of row-wise mean absolute
error on the calibration slice. Runtime is wall-clock seconds
to fit and score that control. Redundancy is the largest
absolute correlation between an added column and the
contextual baseline.

| Control | Added | Dev MAE | Skill | Tail p90 | Runtime s | Missing | Redundancy | Stable | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| restored_baseline_lightgbm | 0 | 28.6784 | 0.0000 | 51.5503 | 0.0000 | 0.0000 |  | yes | reference |
| baseline_cgm_only | 0 | 32.5770 | -3.8790 | 58.3159 | 13.0000 | 0.0013 |  | no | control |
| baseline_contextual | 0 | 28.6980 | 0.0000 | 52.0274 | 24.0190 | 0.3793 |  | no | control |
| baseline_plus_A | 23 | 28.6648 | 0.0331 | 51.8523 | 30.5490 | 0.0143 | 1.0000 | yes | reject |
| baseline_plus_B | 28 | 28.6264 | 0.0716 | 51.9463 | 31.5240 | 0.0017 | 1.0000 | yes | retain |
| baseline_plus_C | 5 | 28.6174 | 0.0805 | 51.8911 | 25.4500 | 0.0020 | 0.8085 | yes | retain |
| baseline_plus_D | 14 | 28.6110 | 0.0869 | 51.8029 | 27.9130 | 0.0021 | 1.0000 | yes | retain |
| baseline_plus_E | 15 | 28.7365 | -0.0386 | 52.1181 | 27.7220 | 0.1972 | 1.0000 | no | reject |
| baseline_plus_F | 4 | 28.6851 | 0.0129 | 51.9988 | 24.6160 | 0.0010 | 1.0000 | no | reject |
| baseline_plus_G | 6 | 28.6901 | 0.0079 | 51.7785 | 25.4000 | 0.0000 | 0.7249 | yes | inconclusive |
| baseline_plus_circadian | 6 | 28.5884 | 0.1095 | 51.6452 | 25.5180 | 0.0022 | 0.8933 | yes | retain |
| baseline_plus_wearable_sleep | 24 | 28.8666 | -0.1686 | 52.4589 | 31.2150 | 0.0830 | 1.0000 | no | reject |
| selected_combined | 53 | 28.4994 | 0.1986 | 51.5678 | 39.1480 | 0.0019 | 1.0000 | yes | selected |

Retained families: B, C, D, circadian.
Rejected families: A, E, F, wearable_sleep.
Inconclusive families: G.

Retrained contextual development MAE: 28.6980 mg/dL.
Restored blend development MAE: 28.6784 mg/dL.
Selected-set skill versus the retrained contextual model is
the selected_combined row. That row is fit after selection,
so it is not an independent confirmation.

## Family G profile

Histogram entropy and trailing Haar energy are the materialized
irregularity columns. Sample entropy was timed and not written
into the matrix.
Sample-entropy probe seconds: 0.0054.
Histogram and Haar probe seconds: 0.0015.
Optimized-versus-reference max abs on the probe windows: 0.0000 mg/dL.

## Importance on the selected graph

Gain: bg_now (204615621.7068), hours_since_sleep_end (78714813.6297), b_minus_ewa_60m (41490768.5366), b_minus_sma_180m (16519119.2344), local_hour_sin (15604935.4905), local_hour_cos (15595407.5595), circ_harmonic2_sin (13163090.2851), steps_3h (9691849.4479).
Split: bg_now (145.6667), hours_since_sleep_end (87.1042), local_hour_cos (82.5833), local_hour_sin (66.2292), b_minus_ewa_60m (58.2917), bg_mean_24h (54.6042), steps_3h (53.8125), circ_harmonic2_sin (43.2708).
TreeSHAP mean absolute contribution at 60 minutes: bg_now (23.8207), b_minus_ewa_60m (4.5447), hours_since_sleep_end (2.5409), bg_delta_15m (1.7465), local_hour_cos (1.6091), steps_1h (1.4776), local_hour_sin (1.0569), b_minus_sma_180m (0.9314).
Grouped ablation MAE increase: B 2.0984, C 0.3852, D 0.5078, circadian 2.1826.
Block permutation MAE increase: B 3.1074, C 0.5205, D 0.7477, circadian 3.8362.

## Runtime

Wall-clock seconds: 466.6800.
Peak process RSS: 2666.9000 MB.
Holdout used for selection: no.
