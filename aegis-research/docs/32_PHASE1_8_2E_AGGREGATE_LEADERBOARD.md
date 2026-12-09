# Phase 1.8 and Phase 2E aggregate leaderboard

Scorecard for branch `aegis` after Phase 1.8 Waves 1–4 and the no-ff merge of pull request 8. Each table names its protocol. A MAE in one table is not a delta against a MAE in another table. Personalized weights, per-window predictions, and caches stay outside Git. Verdicts are in `33_PHASE1_8_2E_FINAL_ACCEPTANCE_REPORT.md`. The freeze identities are in `31_PHASE1_8HI_FREEZE_AND_FUTURE_EVAL.md`.

Endpoint and path errors are mg/dL. Path MAE is the mean absolute error over the finite 5-minute steps of a trajectory.

## Status

| Item | Verdict |
| --- | --- |
| Short-horizon incumbent | Dedicated short-horizon LightGBM |
| Frozen research portfolio | Equal-weight Wave 2 contextual LightGBM + contextual LSTM, 0.5 / 0.5 |
| Executable LightGBM member | Persisted independent full-history stride-6 boosters |
| Scored Wave 2 blend | Identified by `complete.json` and `union_pred.npy`. Trees for that blend were not persisted |
| Lightweight candidate | Contextual LightGBM |
| Desktop candidate | The equal-weight ensemble. Chronos is not required |
| Additional Chronos spend | Deferred. Chronos-3 fine-tuning was not attempted |
| Native Apple execution | `NATIVE_VALIDATION_REQUIRED` |
| Prospective evidence | `PROSPECTIVE_VALIDATION_PENDING`, `n_post_freeze_cutoffs = 0` |
| Actual-weight restoration | Maximum absolute difference 0.0 mg/dL, no refit |

## Development families (`calibration path`, holdout unused)

Each family keeps the eligible run with the lowest calibration path MAE. These cells chose the Wave 2 controls. They are not the holdout score.

| Family | Retained run | Calibration path |
| --- | --- | ---: |
| LightGBM CGM-only | full history, stride 6 | 32.577 |
| LightGBM contextual | full then recent 60 days, stride 6 | 28.678 |
| LSTM CGM-only | full history, stride 1, context 288 | 30.534 |
| LSTM contextual | full then recent 60 days, stride 1, context 288 | 28.612 |
| LSTM short delta | full history, stride 1, context 288 | 16.516 |
| PatchTST contextual | full history, stride 6, context 96 | 28.776 |

The short-delta head emits a short horizon only. Its 16.516 path is not a 48-step path. The contextual LSTM has 31,177 parameters. PatchTST has 323,024 parameters. The 2M–5M tier was not trained. Context-dropout training did not clear the 1 mg/dL missing-context gain.

## Holdout (`stride-1 chronological`, 77838 origins)

Independent days: 277. Span: 303.05 days. Episodes separated by a 6-hour gap: 4. Matched 48-step rows: 70829. The short-horizon incumbent emits 30 and 60 minutes only, so its own-path figure uses those two steps and it is absent from the matched 48-step path.

| Control | Own path | Matched path | 30 | 60 | 120 | 180 | 240 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 1.7 contextual LightGBM | 28.183 | 27.892 | 15.183 | 22.946 | 31.653 | 34.962 | 35.906 |
| Phase 1.7 contextual LSTM | 28.495 | 28.172 | 15.304 | 22.786 | 31.670 | 35.074 | 36.896 |
| Phase 1.7 fixed LightGBM + LSTM | 27.229 | 26.925 | 14.577 | 22.117 | 30.249 | 33.610 | 35.276 |
| Short-horizon LightGBM | 18.449 |  | 14.607 | 22.298 |  |  |  |
| Wave 2 contextual LightGBM | 28.608 | 28.340 | 15.188 | 22.992 | 31.867 | 36.034 | 36.497 |
| Wave 2 contextual LSTM | 27.781 | 27.497 | 14.886 | 22.519 | 31.138 | 34.307 | 35.567 |
| Wave 2 selected ensemble | 27.410 | 27.129 | 14.681 | 22.181 | 30.538 | 34.161 | 35.246 |

The Phase 1.7 fixed blend has the lowest 48-step holdout path among the seven controls (own path 27.229, matched 26.925). Its weights stay at the frozen regularized values 0.491768 / 0.508232. That holdout rank was not used to replace the selected portfolio. The selected ensemble was chosen on the calibration slice, where equal weights had path MAE 27.994, regularized 28.001, and mean squared error 28.001. Horizon-specific selection path MAE was 27.994, so equal weights were kept.

Selected ensemble versus the short-horizon incumbent, paired improvement (positive means the ensemble is closer): 30 minutes −0.017, 60 minutes +0.168. Selected ensemble versus Phase 1.7 contextual LightGBM, paired path improvement 0.757 (48-observation interval 0.301 to 1.206).

Selected ensemble path error: RMSE 37.818, bias −5.352, median absolute error 19.821, P90 61.800, P95 81.096, P99 119.621. At 60 minutes: RMSE 29.669, bias −3.545, median 16.923.

## Calibration on the same holdout

Primary interval: per-horizon residual offset, then `floor_pads`. Nominal coverage 0.90.

| Horizon min | Coverage | Width | Interval score |
| ---: | ---: | ---: | ---: |
| 30 | 0.906 | 64.718 | 90.189 |
| 60 | 0.903 | 96.795 | 131.951 |
| 120 | 0.898 | 130.489 | 176.745 |
| 180 | 0.894 | 140.702 | 194.587 |
| 240 | 0.894 | 145.300 | 200.244 |

Mean marginal coverage 0.895. Simultaneous coverage of the per-step intervals 0.601. Trajectory simultaneous coverage 0.910. Wearables-hidden 60-minute holdout: naive pad coverage 0.894 at width 96.795; floor coverage 0.907 at width 102.267.

## Rare events on the same holdout

Thresholds were not searched. Low glucose is under 70 mg/dL. Rapid change is a 30 mg/dL move. These are not alert claims.

| Event | Count | Precision | Recall or sensitivity |
| --- | ---: | ---: | ---: |
| Independent low-glucose episodes | 18 | 1.000 | 0.1667 |
| Hypoglycemia windows | 194 | 1.000 | 0.0309 |
| Hyperglycemia windows | 35950 | 0.955 | 0.8419 |
| Rapid change, 30 mg/dL | 9112 | 0.3189 | 0.0089 |

Lead time on the detected episodes: median 0 minutes, 90th percentile 42.4 minutes. First-hour minimum absolute error 13.435. First-hour maximum absolute error 15.715. Doc 30 prints the same aggregates rounded to three decimals. Hyperglycemia precision is that rounded cell.

## Protocols that stay separate

Phase 1.6 `phase16_stride6_historical` and the Phase 1.7 bounded 60-day slice are printed in `27_PHASE1_7_AGGREGATE_LEADERBOARD.md`. Their origin contracts differ from this stride-1 holdout. The short-horizon 30-minute incumbent on that older lattice is not subtracted from 14.681.
