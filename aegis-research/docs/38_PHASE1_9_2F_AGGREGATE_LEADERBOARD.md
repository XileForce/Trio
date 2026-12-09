# Phase 1.9 and Phase 2F aggregate leaderboard

Scorecard after Waves 1–4 and the no-ff merge of pull request 9. A lower MAE is not a promotion. Selection used the development slice. The holdout was scored after that choice. Absolute errors in one protocol are not subtracted from absolute errors in another. Personalized weights stay outside Git.

Verdicts are in `39_PHASE1_9_2F_FINAL_ACCEPTANCE_REPORT.md`. Epoch identity is in `37_PHASE1_9OP_FUTURE_EVAL_AND_EPOCHS.md`.

## Status

| Item | Verdict |
| --- | --- |
| Short-horizon incumbent | Dedicated short-horizon LightGBM |
| Extended-horizon portfolio | Restored Phase 1.8 equal-weight ensemble, 0.5 / 0.5, `phase19_baseline_epoch` |
| Feature decision | `REJECT` / `RETAIN_EXISTING_FEATURE_SET` |
| Mobile-candidate features | Empty. No new features ported |
| Development candidate | Enhanced LightGBM + hybrid. Not adopted |
| Holdout-only lower MAE | Enhanced LightGBM + baseline LSTM at equal weights. Not promoted |
| Rare-event adoption | `INSUFFICIENT_EVIDENCE` |
| Native Apple execution | `NATIVE_VALIDATION_REQUIRED` |
| Prospective evidence | `PROSPECTIVE_VALIDATION_PENDING`, `n_eligible_future_observations = 0` |
| Actual-weight restoration | Maximum absolute difference 0.0 mg/dL, no refit |

## Feature families

Development slice only. Skill is the retrained contextual LightGBM path MAE minus the candidate path MAE. The holdout was not used for this table. A screening retain is not adoption. The later feature-intelligence gate rejected the screened set.

| Control | Added | Dev MAE | Skill | Tail p90 | Decision | Final |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| restored baseline blend | 0 | 28.6784 | 0.0000 | 51.5503 | reference | retained portfolio |
| baseline contextual | 0 | 28.6980 | 0.0000 | 52.0274 | control | existing contract |
| baseline CGM-only | 0 | 32.5770 | -3.8790 | 58.3159 | control | not the portfolio |
| A trend | 23 | 28.6648 | 0.0331 | 51.8523 | reject | not ported |
| B smoothing | 28 | 28.6264 | 0.0716 | 51.9463 | screen retain | gate reject |
| C MACD-style | 5 | 28.6174 | 0.0805 | 51.8911 | screen retain | gate reject |
| D volatility | 14 | 28.6110 | 0.0869 | 51.8029 | screen retain | gate reject |
| E curvature | 15 | 28.7365 | -0.0386 | 52.1181 | reject | not ported |
| F oscillators | 4 | 28.6851 | 0.0129 | 51.9988 | reject | not ported |
| G temporal structure | 6 | 28.6901 | 0.0079 | 51.7785 | inconclusive | not ported |
| circadian | 6 | 28.5884 | 0.1095 | 51.6452 | screen retain | gate reject |
| wearable sleep | 24 | 28.8666 | -0.1686 | 52.4589 | reject | not ported |
| selected combined | 53 | 28.4994 | 0.1986 | 51.5678 | post-selection | gate reject |

Grouped ablation MAE increase on the selected graph, calibration only: B 2.0984, C 0.3852, D 0.5078, circadian 2.1826. Block permutation MAE increase: B 3.1074, C 0.5205, D 0.7477, circadian 3.8362. Those gains did not survive the holdout gate.

## Models

Stride-1 historical holdout, 77,838 origins. Path MAE is not the rank. The decision column is the adoption rule.

| Model | Role | Path MAE | RMSE | Bias | P99 | Decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Short-horizon LightGBM | incumbent, 30 and 60 min | 18.4492 | 25.3943 | -2.1229 | 81.2301 | retained for the short horizon |
| Equal-weight Phase 1.8 ensemble | extended portfolio | 27.4101 | 37.8179 | -5.3516 | 119.6208 | retained |
| Phase 1.8 contextual LSTM | member, 31,177 params | 27.7808 | 38.4916 | -6.5340 | 121.9206 | retained member |
| Phase 1.8 contextual LightGBM | member, complete graph | 28.6078 | 39.0832 | -4.1691 | 122.7213 | retained member |
| Independent LightGBM + LSTM | separately identified | 27.6675 | 38.1304 | -6.0806 | 120.7303 | not the portfolio |
| Phase 1.7 fixed blend | previously inspected control | 27.2292 | 37.0516 | 1.2892 | 112.2455 | not an independent control |
| Architecture B contextual | challenger, 44,904 params | 27.6334 | 38.3323 | -6.3806 | 121.8779 | rejected |
| Architecture B CGM-only | challenger | 28.2585 | 38.8800 | -5.1512 | 120.2022 | rejected |
| Architecture C hybrid | challenger, 43,817 params | 31.8298 | 53.5370 | -6.3584 | 207.6144 | rejected |
| Enhanced LightGBM | challenger, 125 columns | 28.0748 | 38.5987 | -4.7231 | 121.9943 | rejected |
| Enhanced LightGBM + hybrid | development candidate | 29.4309 | 43.6264 | -5.5393 | 146.4810 | rejected |
| Enhanced LightGBM + baseline LSTM | prespecified, not the winner | 27.1704 | 37.5803 | -5.6286 | 119.1450 | not promoted |

The development candidate's paired improvement versus the retained ensemble is -2.0182 mg/dL. The 6-hour interval is -2.9151 to -1.3608, entirely below zero. Architecture B is 27.6334 and loses to the ensemble by about 0.22. The hybrid path MAE is 31.8298 and its p99 is 207.6144.

Enhanced LightGBM + baseline LSTM at equal weights has holdout path MAE 27.1704 and a 6-hour interval from 0.1877 to 0.2957. Its selection MAE was 27.9371, behind the hybrid ensemble. Promoting it would be holdout shopping. It stays unadopted.

The Phase 1.7 fixed blend's holdout path is 27.2292. That number does not retune the retained 0.5 / 0.5 weights.

## Ensembles

Weights were fit on the selection half only. The cells are holdout path MAE. The development choice for enhanced LightGBM + hybrid was the horizon-regularized scheme, which is the worst of its three cells.

| Ensemble | Equal | Regularized | Horizon | Dev choice |
| --- | ---: | ---: | ---: | --- |
| Baseline LightGBM + feature LSTM | 27.5152 | 27.4503 | 27.4344 | horizon |
| Baseline LightGBM + hybrid | 29.2255 | 29.6735 | 29.6404 | horizon |
| Enhanced LightGBM + baseline LSTM | 27.1704 | 27.1952 | 27.1877 | equal |
| Enhanced LightGBM + feature LSTM | 27.2745 | 27.2596 | 27.2517 | horizon |
| Enhanced LightGBM + hybrid | 29.0063 | 29.3503 | 29.4309 | horizon |

Enhanced LightGBM versus the feature LSTM: residual correlation 0.9328 at 60 minutes and 0.8729 on the path. Worst-decile Jaccard 0.5784. The errors move together.

## Calibration and rare events

Each finalist has its own calibrator. The retained row is the equal-weight baseline.

| Finalist | Raw MAE | Calibrated MAE | 60m coverage | 60m width | Adopted |
| --- | ---: | ---: | ---: | ---: | --- |
| Equal-weight baseline | 27.4101 | 27.5344 | 0.9030 | 96.7950 | yes |
| Feature LSTM | 27.6334 | 27.6673 | 0.9131 | 102.1712 | no |
| Enhanced LightGBM | 28.0748 | 28.1971 | 0.9115 | 102.3648 | no |
| Hybrid | 31.8298 | 31.7790 | 0.8891 | 102.2893 | no |
| Candidate ensemble | 29.4309 | 29.4619 | 0.8907 | 100.5169 | no |

Eighteen low-glucose episodes were described at the prespecified thresholds. That description is not an alarm claim. Point minimum under 70: 1 pre-onset hit, 13 missed, 1,491 false alarms. Quantile minimum: 6 pre-onset, 9 missed, 565 false alarms. Conformal minimum: 17 pre-onset, 1 missed, 10,514 false alarms. The adoption gate is `INSUFFICIENT_EVIDENCE`.

## Historical labels

Phase 1.8 training rows do not intersect the holdout. Phase 1.8 holdout scores are historical holdout. Phase 1.7 rows inside that holdout are previously inspected. No genuine prospective rows are in this protocol.
