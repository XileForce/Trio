# Phase 1 — Offline Baseline & ML Benchmark

> **Safety & Privacy Notice:** Offline chronological holdout evaluation only (`purge_gap = 30.0h`). Zero raw timestamps (`HH:MM:SS`) or raw PHI rows. Models carry `prohibited_for_treatment: true`.

## Cohort 1 — Full Closed-Loop Lyumjev
- **Span:** 2026-11-21 to 2026-12-07 (`4,485` 5-min cutoffs)
- **Train-Fitted PK/PD:** `baseline_basal=0.8 U/hr`, `ISF=24.64 mg/dL/U`, `CSF=4.5 mg/dL/g`
- **60m Post-Cutoff Closed-Loop Intervention:** mean bolus `0.737 U`, mean basal `0.377 U` (n=763)

### Track A — Short-Horizon Forecasting (mg/dL)
#### Horizon: 15 min
| Model | n_eval | Abstain % | MAE | RMSE | MedAE | Bias | P95 AE | PI90 Cov % | PI90 Width | Skill vs Persist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Persistence | 167 | 78.0% | 8.347 | 10.668 | 6.0 | 0.132 | 22.0 | 99.4% | 58.0 | - |
| LinearTrend | 167 | 78.0% | 4.944 | 6.207 | 4.4 | 0.169 | 11.97 | 100.0% | 64.42 | 40.77% [5.69%, 52.83%] |
| PKPD | 167 | 78.0% | 6.496 | 8.357 | 5.666 | 0.026 | 17.458 | 100.0% | 58.07 | - |
| RidgeAR | 167 | 78.0% | 6.44 | 8.17 | 5.295 | -5.168 | 16.536 | 100.0% | 55.91 | - |
| BayesianRidge | 167 | 78.0% | 6.467 | 8.189 | 5.272 | -5.203 | 16.258 | 100.0% | 55.2 | 22.53% [-2.05%, 30.34%] |
| LightGBM_Direct | 167 | 78.0% | 6.971 | 9.269 | 5.553 | -3.683 | 20.4 | 95.21% | 45.59 | 16.48% [-7.7%, 28.15%] |
| XGBoost_Direct | 167 | 78.0% | 7.462 | 9.729 | 5.992 | -4.246 | 20.514 | 85.63% | 73.36 | 10.6% [-16.16%, 21.0%] |
| LightGBM_Residual | 167 | 78.0% | 5.888 | 7.373 | 4.605 | -3.327 | 13.545 | 99.4% | 43.94 | 29.47% [4.64%, 37.51%] |
| XGBoost_Residual | 167 | 78.0% | 6.031 | 7.99 | 4.482 | -3.99 | 16.293 | 100.0% | 50.38 | 27.75% [-1.58%, 39.91%] |
#### Horizon: 30 min
| Model | n_eval | Abstain % | MAE | RMSE | MedAE | Bias | P95 AE | PI90 Cov % | PI90 Width | Skill vs Persist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Persistence | 167 | 77.91% | 15.659 | 20.157 | 12.0 | 0.389 | 40.4 | 98.2% | 92.19 | - |
| LinearTrend | 167 | 77.91% | 9.861 | 12.714 | 8.2 | 0.448 | 22.14 | 100.0% | 106.92 | 37.02% [-10.63%, 49.42%] |
| PKPD | 167 | 77.91% | 11.974 | 15.33 | 10.296 | 0.06 | 32.082 | 98.8% | 90.34 | - |
| RidgeAR | 167 | 77.91% | 14.64 | 18.367 | 12.343 | -12.829 | 34.527 | 100.0% | 97.65 | - |
| BayesianRidge | 167 | 77.91% | 14.639 | 18.366 | 12.34 | -12.829 | 34.526 | 100.0% | 98.25 | 6.51% [-25.73%, 23.84%] |
| LightGBM_Direct | 167 | 77.91% | 14.245 | 18.952 | 9.901 | -8.904 | 41.675 | 93.41% | 83.28 | 9.03% [-20.24%, 38.28%] |
| XGBoost_Direct | 167 | 77.91% | 15.152 | 20.423 | 9.325 | -12.97 | 45.488 | 81.44% | 102.1 | 3.24% [-38.34%, 36.78%] |
| LightGBM_Residual | 167 | 77.91% | 12.934 | 16.953 | 9.574 | -8.695 | 33.746 | 98.2% | 78.61 | 17.4% [-11.48%, 33.05%] |
| XGBoost_Residual | 167 | 77.91% | 12.382 | 16.226 | 8.701 | -8.789 | 32.278 | 100.0% | 91.54 | 20.93% [-7.06%, 34.46%] |
#### Horizon: 60 min
| Model | n_eval | Abstain % | MAE | RMSE | MedAE | Bias | P95 AE | PI90 Cov % | PI90 Width | Skill vs Persist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Persistence | 167 | 77.76% | 27.976 | 36.887 | 20.0 | 1.461 | 76.0 | 91.02% | 140.0 | - |
| LinearTrend | 167 | 77.76% | 20.053 | 26.667 | 16.4 | 1.578 | 52.48 | 100.0% | 185.44 | 28.32% [-25.65%, 44.73%] |
| PKPD | 167 | 77.76% | 20.868 | 27.237 | 16.603 | 0.292 | 57.939 | 95.81% | 137.17 | - |
| RidgeAR | 167 | 77.76% | 28.059 | 35.321 | 22.555 | -24.168 | 68.07 | 100.0% | 164.92 | - |
| BayesianRidge | 167 | 77.76% | 28.134 | 35.427 | 22.504 | -24.456 | 68.121 | 100.0% | 163.5 | -0.57% [-28.69%, 24.29%] |
| LightGBM_Direct | 167 | 77.76% | 23.329 | 32.568 | 14.924 | -14.323 | 72.241 | 88.02% | 125.73 | 16.61% [-3.34%, 57.64%] |
| XGBoost_Direct | 167 | 77.76% | 25.987 | 37.259 | 13.552 | -19.233 | 85.83 | 83.83% | 141.83 | 7.11% [-15.22%, 56.72%] |
| LightGBM_Residual | 167 | 77.76% | 19.55 | 27.402 | 11.741 | -10.879 | 59.091 | 97.01% | 122.27 | 30.12% [12.8%, 62.66%] |
| XGBoost_Residual | 167 | 77.76% | 21.282 | 30.661 | 10.588 | -12.788 | 67.984 | 98.8% | 131.47 | 23.93% [1.44%, 63.03%] |

### Track B — Unexplained Deviation (`actual - est_BGI`)
#### Horizon: 5 min
| Model | n_eval | MAE | RMSE | PI90 Cov % | Skill vs Zero |
| --- | ---: | ---: | ---: | ---: | --- |
| Persistence_Zero | 174 | 3.557 | 4.723 | 99.43% | - |
| RidgeAR | 174 | 1.845 | 2.383 | 100.0% | - |
| BayesianRidge | 174 | 1.798 | 2.325 | 100.0% | 49.45% [15.11%, 48.58%] |
| LightGBM_Direct | 174 | 1.793 | 2.365 | 100.0% | 49.61% [11.22%, 50.66%] |
| XGBoost_Direct | 174 | 1.834 | 2.53 | 100.0% | 48.44% [18.25%, 49.51%] |
#### Horizon: 15 min
| Model | n_eval | MAE | RMSE | PI90 Cov % | Skill vs Zero |
| --- | ---: | ---: | ---: | ---: | --- |
| Persistence_Zero | 174 | 10.124 | 13.372 | 95.98% | - |
| RidgeAR | 174 | 5.878 | 7.504 | 100.0% | - |
| BayesianRidge | 174 | 5.627 | 7.286 | 100.0% | 44.42% [-3.41%, 43.1%] |
| LightGBM_Direct | 174 | 6.373 | 8.232 | 100.0% | 37.04% [-8.09%, 36.94%] |
| XGBoost_Direct | 174 | 7.185 | 9.102 | 100.0% | 29.03% [-9.3%, 30.94%] |

### Track C — Episode-Clustered Risk & Regimes
| Target | Status | Episodes | Sens | Prec | AUROC | AUPRC | FP/day | Lead (min) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hypo_lt70_60m` | INSUFFICIENT_DATA | 0 | nan | nan | nan | nan | 0.0 | nan |
| `hypo_lt54_60m` | INSUFFICIENT_DATA | 0 | nan | nan | nan | nan | 0.0 | nan |
| `hypo_lt70_120m` | INSUFFICIENT_DATA | 0 | nan | 0.0 | nan | nan | 0.39 | nan |
| `delayed_hyper_120m` | OK | 5 | 0.8 | 0.8 | 0.8388 | 0.5868 | 0.39 | 0.0 |
| `downward_drift_240m` | OK | 9 | 1.0 | 0.9 | 0.8739 | 0.7812 | 0.4 | 45.0 |

### Feature Group Ablations (30m MAE when dropped)
- `drop_cgm_history`: `28.367` mg/dL
- `drop_pkpd_iob_cob`: `14.277` mg/dL
- `drop_insulin_raw`: `14.139` mg/dL
- `drop_meals`: `14.743` mg/dL
- `drop_activity_hr`: `14.173` mg/dL
- `drop_sleep`: `14.593` mg/dL
- `drop_circadian_time`: `14.069` mg/dL
- `drop_quality_missingness`: `14.492` mg/dL
- `drop_manual_context`: `14.268` mg/dL

## Cohort 2 — Multi-Year CGM + Apple Watch
- **Span:** 2022-10-10 to 2026-12-07 (`408,697` 5-min cutoffs)
- **Pre-Insulin Abstention Gate Check:** `94.0%` abstained with `ABSTAIN_MISSING_REQUIRED_INSULIN` on pre-insulin history.

### Track A — Short-Horizon Forecasting (mg/dL)
#### Horizon: 15 min
| Model | n_eval | Abstain % | MAE | RMSE | MedAE | Bias | P95 AE | PI90 Cov % | PI90 Width | Skill vs Persist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Persistence | 75,347 | 2.74% | 9.716 | 13.492 | 7.0 | 0.048 | 28.0 | 91.7% | 46.0 | - |
| LinearTrend | 75,347 | 2.74% | 9.468 | 13.797 | 6.4 | 0.007 | 29.1 | 93.55% | 52.6 | 2.56% [1.02%, 4.14%] |
| RidgeAR | 75,347 | 2.74% | 8.217 | 11.528 | 5.907 | -0.378 | 24.037 | 93.24% | 42.81 | - |
| BayesianRidge | 75,347 | 2.74% | 8.216 | 11.528 | 5.907 | -0.378 | 24.053 | 93.55% | 44.22 | 15.44% [14.63%, 16.41%] |
| LightGBM_Direct | 75,347 | 2.74% | 7.84 | 11.064 | 5.541 | -0.55 | 23.125 | 92.62% | 37.04 | 19.31% [18.34%, 20.3%] |
| XGBoost_Direct | 75,340 | 2.75% | 7.858 | 11.082 | 5.578 | -0.539 | 23.157 | 90.18% | 60.1 | 19.11% [18.0%, 20.19%] |
#### Horizon: 30 min
| Model | n_eval | Abstain % | MAE | RMSE | MedAE | Bias | P95 AE | PI90 Cov % | PI90 Width | Skill vs Persist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Persistence | 75,261 | 2.72% | 16.605 | 22.745 | 12.0 | 0.057 | 48.0 | 90.94% | 76.0 | - |
| LinearTrend | 75,261 | 2.72% | 16.046 | 22.902 | 11.0 | -0.017 | 48.4 | 92.5% | 82.8 | 3.36% [1.83%, 5.12%] |
| RidgeAR | 75,261 | 2.72% | 13.894 | 18.962 | 10.5 | -0.855 | 39.183 | 91.5% | 64.42 | - |
| BayesianRidge | 75,261 | 2.72% | 13.894 | 18.963 | 10.496 | -0.855 | 39.17 | 91.74% | 65.4 | 16.33% [15.33%, 17.46%] |
| LightGBM_Direct | 75,261 | 2.72% | 13.112 | 17.99 | 9.69 | -1.129 | 37.223 | 90.86% | 57.38 | 21.04% [19.79%, 22.16%] |
| XGBoost_Direct | 75,261 | 2.72% | 13.165 | 18.059 | 9.712 | -1.176 | 37.288 | 89.31% | 74.02 | 20.72% [19.45%, 21.85%] |
| CausalTCN_GPU | 75,240 | 2.75% | 14.079 | 19.44 | 10.381 | -2.148 | 40.478 | 90.54% | 69.64 | 15.19% [14.2%, 16.41%] |
#### Horizon: 60 min
| Model | n_eval | Abstain % | MAE | RMSE | MedAE | Bias | P95 AE | PI90 Cov % | PI90 Width | Skill vs Persist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Persistence | 75,138 | 2.73% | 28.031 | 37.767 | 21.0 | 0.021 | 81.0 | 90.33% | 126.0 | - |
| LinearTrend | 75,138 | 2.73% | 31.154 | 42.954 | 22.4 | -0.019 | 90.83 | 92.23% | 156.0 | -11.14% [-13.36%, -8.89%] |
| RidgeAR | 75,138 | 2.73% | 22.758 | 30.208 | 17.859 | -1.98 | 61.707 | 91.09% | 100.95 | - |
| BayesianRidge | 75,138 | 2.73% | 22.758 | 30.207 | 17.862 | -1.98 | 61.713 | 91.19% | 101.49 | 18.81% [17.47%, 20.12%] |
| LightGBM_Direct | 75,138 | 2.73% | 21.276 | 28.497 | 16.132 | -2.456 | 58.921 | 90.76% | 91.1 | 24.1% [22.68%, 25.7%] |
| XGBoost_Direct | 75,138 | 2.73% | 21.287 | 28.511 | 16.15 | -2.633 | 58.681 | 89.24% | 100.99 | 24.06% [22.65%, 25.68%] |

### Track C — Episode-Clustered Risk & Regimes
| Target | Status | Episodes | Sens | Prec | AUROC | AUPRC | FP/day | Lead (min) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hypo_lt70_60m` | OK | 14 | 0.643 | 0.2 | 0.9506 | 0.1876 | 0.12 | 0.0 |
| `hypo_lt54_60m` | INSUFFICIENT_DATA | 2 | 0.0 | nan | 0.5545 | 0.0002 | 0.0 | nan |
| `hypo_lt70_120m` | OK | 13 | 0.462 | 0.171 | 0.883 | 0.2034 | 0.1 | 0.0 |
| `delayed_hyper_120m` | OK | 713 | 0.846 | 0.869 | 0.8766 | 0.673 | 0.3 | 45.1 |
| `downward_drift_240m` | OK | 806 | 0.933 | 0.957 | 0.9253 | 0.8611 | 0.11 | 82.5 |

### Context-Stratified 30m (LightGBM vs Persistence)
| Context Stratum | n | Status | LightGBM MAE | Persist MAE | Skill % |
| --- | ---: | --- | ---: | ---: | ---: |
| `ordinary` | 54,077 | OK | 13.952 | 17.74 | 21.35% |
| `active_workout` | 0 | INSUFFICIENT_DATA | nan | nan | nan% |
| `post_workout_recovery_3h` | 2,148 | OK | 16.499 | 23.172 | 28.8% |
| `overnight_00_06` | 19,184 | OK | 10.355 | 12.67 | 18.27% |
| `rapid_roc_ge_2mgdl_min` | 3,179 | OK | 21.809 | 31.737 | 31.28% |
| `meal_logged_3h` | 0 | INSUFFICIENT_DATA | nan | nan | nan% |
| `alcohol_logged` | 0 | INSUFFICIENT_DATA | nan | nan | nan% |
| `near_cgm_gap_warmup` | 0 | INSUFFICIENT_DATA | nan | nan | nan% |
