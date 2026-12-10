# Phase 1.30 source-backed feature coverage

All counts refer to the [ordered 72-slot schema](../../aegis-research/native_reference_kit/phase130_v2/structural_spec.json).
On macOS and iOS Simulator, **47/72** slots have verified raw construction with at least one populated Python expectation across seven origins. **23/72** different slots have verified conditional masking on prepared synthetic values only. The other **2/72** are prepared masking controls: their values are read and preserved, not constructed from raw records. Accordingly, **25/72** raw transformations remain unsupported. The exact field lists are in the [machine-readable result](phase130-native-evidence/simulator-verification.json) under `offline_verification.coverage`.

| Group | Raw slots | Source behavior and limitations |
|---|---:|---|
| Glucose and CGM quality | 19 | `features.py`: last causally visible glucose and age, nearest-window deltas/rates, 15-minute acceleration, rolling statistics, 1h/6h record counts, post-gap warmup, anomalous jump. Duplicate/revised glucose records follow the visibility/priority rules of the Python reference. |
| Clock | 6 | `features.py` calendar/offset helpers: hour and weekday sin/cos, overnight flag for hours 0 through 5, recent timezone-shift flag; not simply UTC timestamps or device-local clock time. |
| HR / HRV / resting HR | 5 | `features.py`: latest HR and 30m/2h means within the visible 2h stream; HRV and resting HR use latest available samples with bounded record-count lookbacks, not fixed elapsed-hour windows. |
| Standalone activity totals | 5 | Active energy 30m/2h, steps 1h/3h, exercise minutes 30m: prorate interval overlap, clip at cutoff, gate by availability, and distinguish no qualifying wide-window observations from an observed zero. Steps alone do not set watch-worn. |
| Workout | 4 | Active flag, elapsed minutes, prorated kcal, and minutes since last workout end, with visible starts before cutoff and a bounded seven-day search. No visible workout gives inactive/zero elapsed/zero kcal and a 9999-minute end-age sentinel. |
| Sleep / observation flags | 4 | `features.py`: 24h overlap and age for visible category names containing `Asleep`; not all sleep-analysis records. `sleep_available_flag` requires qualifying overlap. Tabular `watch_worn_flag` is driven by qualifying HR, energy, or exercise observations, not a general device-state flag. |
| Retrospective manual context | 4 | `features.py`: latest causally visible high-fat-meal, alcohol, and illness tag values over 3h, 6h, and 24h respectively. `manual_unknown_flag` is based on whether a visible manual record occurred within 24h; absent individual tags are not equivalent to no manual records. |

## Prepared values, not physiological reconstruction

`phase18.masking.mask_unobserved_treatments()` masks the seven meal columns (carb totals 1/3/6h, fat/protein 3h, COB, carb activity) when `mins_since_last_carb` is missing/nonfinite or ≥998. The sixteen insulin-controlled columns (basal/bolus totals, bolus age, IOB/activity, four BGI horizons, three PK/PD deltas) are masked when `insulin_coverage_code` is missing/nonfinite or <2. Observed zeros survive when the relevant control passes. The six reference rows include both boundaries and missing controls; no absent source is filled with an estimate. Native nonfinite input rejection is a separate integrity guard; the fixture encodes Python missing values as JSON null.

## Context-288

`phase18.sequence_builder.build_optimized_sequences()` is the reference for all **38,304** channel cells and **38,304** matching mask cells across seven windows; packed comparisons cover **76,608** cells. The raw interface uses glucose/trend/age, HR, prorated energy/step intervals, sleep state, workout elapsed time, and circadian channels. It does not use tabular aggregation rules in place of sequence-specific binning. Seven observation flags are identity-normalized; the other twelve channels follow the synthetic reference statistics. Context 144 is rejected. Late/unavailable glucose and wearable values are perturbed and shown not to alter earlier outputs; this is bounded synthetic coverage, not historical invariance.
