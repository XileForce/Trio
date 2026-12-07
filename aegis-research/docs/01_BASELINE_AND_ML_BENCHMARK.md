# Phase 1.1 — Offline Baseline, Diagnostics & ML Benchmark

> **Safety & Privacy Notice:** Offline chronological holdout evaluation only (`purge_gap = 30.0h`). Zero raw timestamps (`HH:MM:SS`) or raw PHI rows. Models carry `prohibited_for_treatment: true`.

## Diagnostic 1 — Trio HealthKit 86,107s (~24h) Glucose Delay
- **Root Cause Found (Read-Only Trio Source Audit):** In `Model/Helper/GlucoseStored+helper.swift:90-93`, `glucoseNotYetUploadedToHealth` queries Core Data for the trailing `oneDayAgo` (`24h`) where `isUploadedToHealth == false`. After `healthKitStore.save(glucoseSamples)` succeeds in `Trio/Sources/Services/HealthKit/HealthKitManager.swift:238-260`, `updateGlucoseAsUploaded` builds `let ids = glucose.map(\.id) as NSArray` (`[String]`) and evaluates `NSPredicate(format: "id IN %@", ids)` against `GlucoseStored.id: UUID?`. Because `UUID != String` in Core Data, zero rows match (`PumpEventStored.id` is `String?`, so insulin marks `isUploadedToHealth = true` properly). Every 5-min CGM cycle re-uploads the trailing 24h window with identical `HKMetadataKeySyncIdentifier` (`syncVersion = 1`), causing Apple Health to replace/update `creationDate` to ~24h after `startDate` (empirical `min = 4.0s` live writes, `p50 = 86,107s`).
- **Phase 2 Implication:** Trio **does** write live glucose to HealthKit immediately (`min = 4.0s`), but `creationDate` reflects the 24h re-save bug; Phase 2 `Aegis Shadow` must key freshness on `sample.startDate` (not `creationDate` / `HKObjectQuery` anchor alone) and deduplicate `Dexcom G7` vs `Trio`.

## Cohort 1 — Full Closed-Loop Lyumjev
- **Span:** 2026-11-21 to 2026-12-07 (`4,485` 5-min cutoffs)
- **Train-Fitted PK/PD:** `baseline_basal=0.8 U/hr`, `ISF=24.64 mg/dL/U`, `CSF=4.5 mg/dL/g`
- **60m Post-Cutoff Closed-Loop Intervention:** mean bolus `0.737 U`, mean basal `0.377 U` (n=763)

### Track A — Short-Horizon Forecasting (mg/dL)
#### Horizon: 15 min
| Model | n_eval | Abstain % | MAE | RMSE | MedAE | Bias | P95 AE | PI90 Cov % | PI90 Width | Skill vs Persist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Persistence | 759 | 0.0% | 8.245 | 11.281 | 6.0 | -0.032 | 23.0 | 98.29% | 62.2 | - |
| LinearTrend | 759 | 0.0% | 7.436 | 10.224 | 5.3 | 0.0 | 22.68 | 99.34% | 72.28 | 9.81% [-8.71%, 27.33%] |
| PKPD | 759 | 0.0% | 7.583 | 10.313 | 5.977 | -0.542 | 21.578 | 98.55% | 60.65 | - |
| RidgeAR | 759 | 0.0% | 8.302 | 11.253 | 6.084 | -2.6 | 21.289 | 98.55% | 58.7 | - |
| BayesianRidge | 199 | 73.78% | 7.288 | 9.292 | 5.733 | -3.191 | 18.448 | 100.0% | 57.21 | 20.7% [-1.15%, 35.6%] |
| LightGBM_Direct | 759 | 0.0% | 7.929 | 10.618 | 6.098 | -2.876 | 21.939 | 95.92% | 47.03 | 3.83% [-8.44%, 16.35%] |
| XGBoost_Direct | 759 | 0.0% | 8.217 | 10.97 | 6.293 | -1.99 | 21.91 | 94.99% | 73.87 | 0.34% [-12.43%, 13.67%] |
| LightGBM_Residual | 759 | 0.0% | 7.434 | 10.259 | 5.288 | -1.371 | 20.835 | 98.29% | 50.53 | 9.84% [-0.62%, 20.6%] |
| XGBoost_Residual | 759 | 0.0% | 7.119 | 9.709 | 5.441 | -1.369 | 19.502 | 98.68% | 55.65 | 13.65% [3.66%, 23.82%] |
#### Horizon: 30 min
| Model | n_eval | Abstain % | MAE | RMSE | MedAE | Bias | P95 AE | PI90 Cov % | PI90 Width | Skill vs Persist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Persistence | 756 | 0.0% | 14.074 | 19.659 | 10.0 | 0.14 | 40.25 | 97.49% | 106.0 | - |
| LinearTrend | 756 | 0.0% | 13.243 | 18.095 | 9.6 | 0.142 | 40.65 | 99.21% | 116.52 | 5.91% [-15.94%, 24.55%] |
| PKPD | 756 | 0.0% | 12.82 | 17.428 | 9.947 | -0.874 | 34.669 | 98.02% | 95.47 | - |
| RidgeAR | 756 | 0.0% | 16.665 | 22.242 | 13.11 | -4.943 | 42.707 | 97.49% | 104.42 | - |
| BayesianRidge | 199 | 73.68% | 16.77 | 20.93 | 13.987 | -7.627 | 40.032 | 100.0% | 101.67 | 3.24% [-25.89%, 24.61%] |
| LightGBM_Direct | 756 | 0.0% | 14.442 | 18.705 | 11.043 | -5.926 | 38.701 | 95.63% | 87.54 | -2.61% [-15.77%, 9.85%] |
| XGBoost_Direct | 756 | 0.0% | 14.886 | 19.515 | 10.99 | -7.531 | 40.308 | 91.01% | 104.1 | -5.77% [-22.21%, 9.43%] |
| LightGBM_Residual | 756 | 0.0% | 13.418 | 18.475 | 9.673 | -1.906 | 37.313 | 97.88% | 86.9 | 4.66% [-10.66%, 19.75%] |
| XGBoost_Residual | 756 | 0.0% | 13.239 | 17.82 | 9.451 | -2.842 | 36.177 | 98.54% | 94.29 | 5.94% [-7.04%, 18.93%] |
#### Horizon: 60 min
| Model | n_eval | Abstain % | MAE | RMSE | MedAE | Bias | P95 AE | PI90 Cov % | PI90 Width | Skill vs Persist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Persistence | 751 | 0.0% | 23.499 | 32.741 | 16.0 | 0.834 | 71.0 | 96.27% | 160.0 | - |
| LinearTrend | 751 | 0.0% | 24.966 | 34.299 | 18.0 | 0.905 | 74.5 | 98.14% | 197.32 | -6.24% [-34.49%, 16.81%] |
| PKPD | 751 | 0.0% | 20.678 | 27.825 | 15.646 | -1.254 | 51.205 | 97.87% | 148.87 | - |
| RidgeAR | 751 | 0.0% | 28.983 | 37.881 | 21.094 | -13.118 | 73.668 | 97.47% | 163.86 | - |
| BayesianRidge | 199 | 73.5% | 29.487 | 36.316 | 25.723 | -16.108 | 67.019 | 100.0% | 162.07 | 4.82% [-30.58%, 26.42%] |
| LightGBM_Direct | 751 | 0.0% | 24.997 | 32.346 | 19.435 | -11.48 | 64.92 | 93.34% | 126.98 | -6.37% [-26.91%, 11.85%] |
| XGBoost_Direct | 751 | 0.0% | 25.541 | 33.109 | 19.724 | -12.428 | 65.95 | 92.01% | 138.35 | -8.69% [-29.01%, 10.14%] |
| LightGBM_Residual | 751 | 0.0% | 20.372 | 27.131 | 15.214 | -4.903 | 56.035 | 98.27% | 142.74 | 13.31% [-3.29%, 29.13%] |
| XGBoost_Residual | 751 | 0.0% | 21.076 | 28.176 | 14.64 | -4.057 | 60.581 | 98.54% | 140.08 | 10.31% [-6.0%, 26.6%] |

#### Abstention Breakdown (30m, n_total=756)
- `OK`: 756 (100.0%)

### Track B — Unexplained Deviation (`actual - est_BGI`)
#### Horizon: 5 min
| Model | n_eval | MAE | RMSE | PI90 Cov % | Skill vs Zero (95% CBB CI) |
| --- | ---: | ---: | ---: | ---: | --- |
| Persistence_Zero | 761 | 3.226 | 4.432 | 98.69% | - |
| RidgeAR | 761 | 2.529 | 3.522 | 99.21% | - |
| BayesianRidge | 199 | 2.065 | 2.691 | 100.0% | 42.29% [23.47%, 55.64%] |
| LightGBM_Direct | 761 | 2.674 | 3.751 | 99.61% | 17.1% [3.56%, 30.37%] |
| XGBoost_Direct | 761 | 2.588 | 3.689 | 99.34% | 19.78% [6.98%, 31.71%] |
#### Horizon: 15 min
| Model | n_eval | MAE | RMSE | PI90 Cov % | Skill vs Zero (95% CBB CI) |
| --- | ---: | ---: | ---: | ---: | --- |
| Persistence_Zero | 759 | 8.605 | 11.689 | 97.76% | - |
| RidgeAR | 759 | 8.165 | 11.118 | 98.29% | - |
| BayesianRidge | 199 | 6.662 | 8.715 | 100.0% | 34.4% [8.02%, 52.21%] |
| LightGBM_Direct | 759 | 7.2 | 9.963 | 98.55% | 16.33% [2.67%, 28.2%] |
| XGBoost_Direct | 759 | 7.195 | 9.657 | 98.81% | 16.38% [5.63%, 24.65%] |

### Track C — Label Definitions, Episode Risk & Baselines
- `hypo_lt70_60m`: `1` iff `min(BG in (t, t+60m]) < 70 mg/dL` (>=75% CGM coverage).
- `delayed_hyper_120m`: `1` iff `max(BG in [t+60m, t+120m]) >= 180 mg/dL` AND `max - bg_now >= 40 mg/dL`.
- `downward_drift_240m`: `1` iff `(BG(t+240m) - bg_now <= -35 mg/dL)` OR `min(BG in (t, t+240m]) < 70 mg/dL`.
- **Phase 1.0 `0.0m` Lead Fix:** Phase 1.0 clustered episodes on future lookahead `y == 1` (so the first `y == 1` point was up to 60m before `BG < 70`, making `ep_st - alarm = 0`). Below, `Pre-Onset` clusters on actual `bg_now < 70` and restricts alarms strictly to `bg_now >= 70`.

| Target | Model | Status | Episodes | Sens | Prec | AUROC | AUPRC | FP/day | Lead (min) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hypo_lt70_60m` | LightGBM | INSUFFICIENT_DATA | 0 | nan | nan | nan | nan | 0.0 | nan |
| `hypo_lt54_60m` | LightGBM | INSUFFICIENT_DATA | 0 | nan | nan | nan | nan | 0.0 | nan |
| `hypo_lt70_120m` | LightGBM | INSUFFICIENT_DATA | 0 | nan | 0.0 | nan | nan | 0.39 | nan |
| `delayed_hyper_120m` | LightGBM | OK | 5 | 0.8 | 0.8 | 0.8457 | 0.5812 | 0.39 | 0.0 |
| `delayed_hyper_120m` | SimpleLogistic (BG+Slope) | OK | 5 | 0.6 | 0.6 | 0.7559 | 0.4891 | 0.77 | 0.0 |
| `downward_drift_240m` | LightGBM | OK | 9 | 1.0 | 1.0 | 0.8704 | 0.7832 | 0.0 | 50.0 |
| `downward_drift_240m` | SimpleLogistic (BG+Slope) | OK | 9 | 0.889 | 1.0 | 0.8855 | 0.8245 | 0.0 | 232.5 |

#### Pre-Onset Hypo Evaluation (`bg_now >= 70` only)
| Target | Model (Cal Cap) | Thr | Episodes | Sens | >=15m Sens | AUROC | AUPRC | FP/day | Lead (min) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hypo_lt70_60m` | LightGBM (<=0.5 FP/d) | 0.05 | 0 | nan | nan | nan | nan | 0.38 | nan |
| `hypo_lt70_60m` | LightGBM (<=1.0 FP/d) | 0.05 | 0 | nan | nan | nan | nan | 0.38 | nan |
| `hypo_lt70_60m` | SimpleLogistic (<=1.0 FP/d) | 0.05 | 0 | nan | nan | nan | nan | 0.0 | nan |
| `hypo_lt70_120m` | LightGBM (<=0.5 FP/d) | 0.05 | 0 | nan | nan | nan | nan | 0.39 | nan |
| `hypo_lt70_120m` | LightGBM (<=1.0 FP/d) | 0.05 | 0 | nan | nan | nan | nan | 0.39 | nan |
| `hypo_lt70_120m` | SimpleLogistic (<=1.0 FP/d) | 0.05 | 0 | nan | nan | nan | nan | 0.0 | nan |

### Feature Group Ablations (30m MAE when dropped)
- `drop_cgm_history`: `28.349` mg/dL
- `drop_pkpd_iob_cob`: `14.525` mg/dL
- `drop_insulin_raw`: `13.998` mg/dL
- `drop_meals`: `14.714` mg/dL
- `drop_activity_hr`: `14.173` mg/dL
- `drop_sleep`: `14.428` mg/dL
- `drop_circadian_time`: `14.411` mg/dL
- `drop_quality_missingness`: `14.334` mg/dL
- `drop_manual_context`: `14.35` mg/dL

## Cohort 2 — Multi-Year CGM + Apple Watch
- **Span:** 2022-10-10 to 2026-12-07 (`408,697` 5-min cutoffs)
- **Bi-Temporal CGM Availability:** `startDate (event_utc) for CGM; creationDate for Watch`
- **Pre-Insulin Abstention Gate Check:** `94.0%` abstained with `ABSTAIN_MISSING_REQUIRED_INSULIN` on pre-insulin history.

### Track A — Short-Horizon Forecasting (mg/dL)
#### Horizon: 15 min
| Model | n_eval | Abstain % | MAE | RMSE | MedAE | Bias | P95 AE | PI90 Cov % | PI90 Width | Skill vs Persist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Persistence | 77,405 | 0.09% | 9.91 | 13.841 | 7.0 | 0.025 | 29.0 | 92.08% | 48.0 | - |
| LinearTrend | 77,405 | 0.09% | 9.762 | 14.374 | 6.5 | 0.021 | 30.2 | 93.6% | 54.6 | 1.49% [-0.13%, 3.07%] |
| RidgeAR | 77,405 | 0.09% | 8.42 | 11.92 | 5.996 | -0.409 | 24.799 | 93.13% | 43.95 | - |
| BayesianRidge | 77,405 | 0.09% | 8.42 | 11.92 | 5.998 | -0.409 | 24.803 | 93.43% | 45.32 | 15.03% [14.11%, 15.91%] |
| LightGBM_Direct | 77,405 | 0.09% | 8.018 | 11.398 | 5.627 | -0.572 | 23.821 | 92.62% | 37.7 | 19.09% [18.12%, 20.04%] |
| XGBoost_Direct | 77,398 | 0.1% | 8.043 | 11.432 | 5.671 | -0.581 | 23.827 | 90.21% | 60.55 | 18.82% [17.8%, 19.8%] |
#### Horizon: 30 min
| Model | n_eval | Abstain % | MAE | RMSE | MedAE | Bias | P95 AE | PI90 Cov % | PI90 Width | Skill vs Persist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Persistence | 77,297 | 0.09% | 16.855 | 23.154 | 12.0 | 0.044 | 49.0 | 91.14% | 78.0 | - |
| LinearTrend | 77,297 | 0.09% | 16.502 | 23.75 | 11.4 | 0.016 | 50.0 | 92.45% | 85.2 | 2.09% [0.43%, 3.73%] |
| RidgeAR | 77,297 | 0.09% | 14.175 | 19.457 | 10.624 | -0.874 | 40.319 | 91.5% | 65.91 | - |
| BayesianRidge | 77,297 | 0.09% | 14.175 | 19.457 | 10.624 | -0.874 | 40.33 | 91.73% | 66.89 | 15.9% [14.88%, 16.88%] |
| LightGBM_Direct | 77,297 | 0.09% | 13.383 | 18.435 | 9.83 | -1.179 | 38.163 | 90.88% | 58.23 | 20.6% [19.41%, 21.68%] |
| XGBoost_Direct | 77,297 | 0.09% | 13.414 | 18.484 | 9.872 | -1.184 | 38.293 | 89.33% | 74.67 | 20.42% [19.25%, 21.48%] |
| CausalTCN_GPU | 77,270 | 0.12% | 14.424 | 20.088 | 10.524 | -2.387 | 41.716 | 90.55% | 70.5 | 14.39% [13.3%, 15.49%] |
#### Horizon: 60 min
| Model | n_eval | Abstain % | MAE | RMSE | MedAE | Bias | P95 AE | PI90 Cov % | PI90 Width | Skill vs Persist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Persistence | 77,175 | 0.09% | 28.294 | 38.13 | 21.0 | 0.097 | 82.0 | 90.45% | 128.0 | - |
| LinearTrend | 77,175 | 0.09% | 31.902 | 44.229 | 22.8 | 0.166 | 94.0 | 92.24% | 160.8 | -12.75% [-14.71%, -10.61%] |
| RidgeAR | 77,175 | 0.09% | 23.063 | 30.664 | 18.033 | -1.986 | 62.91 | 90.99% | 102.32 | - |
| BayesianRidge | 77,175 | 0.09% | 23.063 | 30.664 | 18.033 | -1.986 | 62.901 | 91.13% | 102.91 | 18.49% [17.17%, 19.75%] |
| LightGBM_Direct | 77,175 | 0.09% | 21.566 | 28.897 | 16.292 | -2.559 | 59.722 | 90.69% | 91.94 | 23.78% [22.36%, 25.17%] |
| XGBoost_Direct | 77,175 | 0.09% | 21.57 | 28.919 | 16.337 | -2.655 | 59.823 | 89.26% | 101.9 | 23.76% [22.4%, 25.18%] |

#### Abstention Breakdown (30m, n_total=77,364)
- `OK`: 77,297 (99.91%)
- `ABSTAIN_OOD_INPUT`: 31 (0.04%)
- `ABSTAIN_POST_GAP_WARMUP`: 36 (0.05%)

### Track C — Label Definitions, Episode Risk & Baselines
- `hypo_lt70_60m`: `1` iff `min(BG in (t, t+60m]) < 70 mg/dL` (>=75% CGM coverage).
- `delayed_hyper_120m`: `1` iff `max(BG in [t+60m, t+120m]) >= 180 mg/dL` AND `max - bg_now >= 40 mg/dL`.
- `downward_drift_240m`: `1` iff `(BG(t+240m) - bg_now <= -35 mg/dL)` OR `min(BG in (t, t+240m]) < 70 mg/dL`.
- **Phase 1.0 `0.0m` Lead Fix:** Phase 1.0 clustered episodes on future lookahead `y == 1` (so the first `y == 1` point was up to 60m before `BG < 70`, making `ep_st - alarm = 0`). Below, `Pre-Onset` clusters on actual `bg_now < 70` and restricts alarms strictly to `bg_now >= 70`.

| Target | Model | Status | Episodes | Sens | Prec | AUROC | AUPRC | FP/day | Lead (min) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hypo_lt70_60m` | LightGBM | OK | 14 | 0.643 | 0.2 | 0.9588 | 0.1905 | 0.12 | 0.0 |
| `hypo_lt70_60m` | SimpleLogistic (BG+Slope) | OK | 14 | 0.714 | 0.417 | 0.9678 | 0.3835 | 0.05 | 0.0 |
| `hypo_lt54_60m` | LightGBM | INSUFFICIENT_DATA | 2 | 0.0 | nan | 0.5773 | 0.0003 | 0.0 | nan |
| `hypo_lt54_60m` | SimpleLogistic (BG+Slope) | INSUFFICIENT_DATA | 2 | 0.0 | nan | 0.9771 | 0.2147 | 0.0 | nan |
| `hypo_lt70_120m` | LightGBM | OK | 13 | 0.462 | 0.171 | 0.883 | 0.2034 | 0.1 | 0.0 |
| `hypo_lt70_120m` | SimpleLogistic (BG+Slope) | OK | 13 | 0.308 | 0.118 | 0.9101 | 0.1522 | 0.1 | 0.0 |
| `delayed_hyper_120m` | LightGBM | OK | 713 | 0.846 | 0.88 | 0.876 | 0.6733 | 0.27 | 50.0 |
| `delayed_hyper_120m` | SimpleLogistic (BG+Slope) | OK | 713 | 0.92 | 0.449 | 0.6852 | 0.3626 | 2.65 | 75.0 |
| `downward_drift_240m` | LightGBM | OK | 806 | 0.932 | 0.957 | 0.9251 | 0.8608 | 0.11 | 85.0 |
| `downward_drift_240m` | SimpleLogistic (BG+Slope) | OK | 806 | 0.89 | 0.98 | 0.8972 | 0.833 | 0.05 | 105.0 |

#### Pre-Onset Hypo Evaluation (`bg_now >= 70` only)
| Target | Model (Cal Cap) | Thr | Episodes | Sens | >=15m Sens | AUROC | AUPRC | FP/day | Lead (min) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hypo_lt70_60m` | LightGBM (<=0.5 FP/d) | 0.2 | 16 | 0.5 | 0.5 | 0.9409 | 0.1202 | 0.11 | 55.0 |
| `hypo_lt70_60m` | LightGBM (<=1.0 FP/d) | 0.0036 | 16 | 0.688 | 0.688 | 0.9409 | 0.1202 | 0.6 | 55.0 |
| `hypo_lt70_60m` | SimpleLogistic (<=1.0 FP/d) | 0.0103 | 16 | 0.812 | 0.75 | 0.9559 | 0.1409 | 0.63 | 55.0 |
| `hypo_lt70_120m` | LightGBM (<=0.5 FP/d) | 0.05 | 16 | 0.562 | 0.5 | 0.8712 | 0.1173 | 0.19 | 80.0 |
| `hypo_lt70_120m` | LightGBM (<=1.0 FP/d) | 0.0087 | 16 | 0.75 | 0.75 | 0.8712 | 0.1173 | 0.82 | 92.5 |
| `hypo_lt70_120m` | SimpleLogistic (<=1.0 FP/d) | 0.05 | 16 | 0.438 | 0.375 | 0.8935 | 0.0684 | 0.22 | 20.0 |

### Cohort 2 Modular Feature-Group Ablations
#### Horizon: 30 min (matched n=77,297)
| Feature Set | #Feats | MAE | Delta vs CGM | Skill vs CGM % |
| --- | ---: | ---: | ---: | ---: |
| `cgm_history_only` | 15 | 13.938 | +0.0 | 0.0% |
| `cgm + circadian_time` | 21 | 13.509 | -0.429 | 3.08% |
| `cgm + activity_no_hrv` | 27 | 13.521 | -0.417 | 2.99% |
| `cgm + hrv_rhr` | 17 | 13.935 | -0.003 | 0.02% |
| `cgm + sleep` | 17 | 13.587 | -0.351 | 2.52% |
| `cgm + quality_missingness` | 22 | 13.965 | +0.026 | -0.19% |
| `Full_Cohort2` | 44 | 13.403 | -0.535 | 3.84% |
| `drop_activity_no_hrv` | 32 | 13.5 | -0.438 | 3.14% |
| `drop_hrv_rhr` | 42 | 13.391 | -0.547 | 3.92% |
| `drop_sleep` | 42 | 13.395 | -0.543 | 3.9% |
| `drop_circadian` | 38 | 13.452 | -0.486 | 3.49% |
| `drop_quality` | 37 | 13.401 | -0.537 | 3.86% |
#### Horizon: 60 min (matched n=77,175)
| Feature Set | #Feats | MAE | Delta vs CGM | Skill vs CGM % |
| --- | ---: | ---: | ---: | ---: |
| `cgm_history_only` | 15 | 23.513 | +0.0 | 0.0% |
| `cgm + circadian_time` | 21 | 21.905 | -1.608 | 6.84% |
| `cgm + activity_no_hrv` | 27 | 22.035 | -1.479 | 6.29% |
| `cgm + hrv_rhr` | 17 | 23.455 | -0.058 | 0.25% |
| `cgm + sleep` | 17 | 22.131 | -1.382 | 5.88% |
| `cgm + quality_missingness` | 22 | 23.582 | +0.068 | -0.29% |
| `Full_Cohort2` | 44 | 21.578 | -1.936 | 8.23% |
| `drop_activity_no_hrv` | 32 | 21.882 | -1.631 | 6.94% |
| `drop_hrv_rhr` | 42 | 21.532 | -1.981 | 8.43% |
| `drop_sleep` | 42 | 21.567 | -1.946 | 8.28% |
| `drop_circadian` | 38 | 21.814 | -1.7 | 7.23% |
| `drop_quality` | 37 | 21.572 | -1.941 | 8.26% |

### Context-Stratified 30m (LightGBM vs Persistence)
| Context Stratum | n | Status | LightGBM MAE | Persist MAE | Skill % |
| --- | ---: | --- | ---: | ---: | ---: |
| `ordinary` | 54,315 | OK | 14.047 | 17.802 | 21.1% |
| `active_exertion` | 1,614 | OK | 23.073 | 26.851 | 14.07% |
| `active_workout` | 0 | INSUFFICIENT_DATA | nan | nan | nan% |
| `post_workout_recovery_3h` | 2,142 | OK | 15.695 | 22.506 | 30.26% |
| `overnight_00_06` | 19,410 | OK | 10.465 | 12.769 | 18.04% |
| `rapid_roc_ge_2mgdl_min` | 3,675 | OK | 22.458 | 31.738 | 29.24% |
| `meal_logged_3h` | 0 | INSUFFICIENT_DATA | nan | nan | nan% |
| `alcohol_logged` | 0 | INSUFFICIENT_DATA | nan | nan | nan% |
| `near_cgm_gap_warmup` | 0 | INSUFFICIENT_DATA | nan | nan | nan% |
