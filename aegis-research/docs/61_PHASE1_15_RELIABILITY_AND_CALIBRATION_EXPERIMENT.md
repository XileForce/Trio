# Phase 1.15 — Reliability Estimator & Adaptive Calibration Experiment

**Branch:** `aegis`  
**Retained Champion:** `phase19_baseline_epoch` (zero glucose-model retraining, zero promotion, frozen calibration unchanged)  
**Implementation:** `ml_research/phase115/reliability_estimator.py`

---

## 1. Chronological Partitions & Compact Causal Feature Registry

1. **Estimator Fitting Partition (`fit_data`):** `43,238` origins (first chronological half of archived `86,572`-origin calibration split, using archived out-of-sample `broad_lgbm_cal`, `recent_lgbm_cal`, `lstm_calibration_wearables_hidden`).
2. **Estimator Calibration Partition (`cal_data`):** `43,286` origins (second chronological half of `86,572`-origin calibration split, separated by a 48-step / 4-hour purge gap).
3. **Previously Inspected Historical Holdout:** `77,838` origins (`phase17_lightgbm_holdout`, `phase17_lstm_holdout`), stratified into:
   - `historical_pre_trio` (`n = 74,515`)
   - `historical_earlier_trio` (`n = 3,323`)
   - `historical_high_context` (`n = 39,623`) vs `historical_low_context` (`n = 38,215`)
4. **Previously Inspected Recent Trio-Era Window:** `560` origins (`data_local/phase114_real_eval/`).
5. **Future Independent Evidence:** `Gate 1C` (`PROSPECTIVE_VALIDATION_PENDING`).

**Compact Causal Feature Registry (`9` features):** `disagreement_abs`, `horizon_min`, `volatility_60m`, `slope_15m`, `abs_slope_15m`, `origin_cgm`, `context_avail_frac`, `local_hour_sin`, `local_hour_cos`.

---

## 2. Prespecified Comparative Uncertainty-Calibration Leaderboard (`alpha = 0.10`)

Methods compared (point forecasts unchanged for B–D; A uses frozen `offsets`):
- **A (`A_frozen_intervals`):** Frozen `equal_weight_baseline.npz` symmetric intervals.
- **B (`B_horizon_empirical`):** Horizon-only split-conformal empirical residual quantiles (`cal_data`).
- **C (`C_disagreement_conformal`):** Lightweight OLS on `|lgbm - lstm|` per horizon (`fit_data`) + split-conformal scaling (`cal_data`).
- **D (`D_multivariable_conformal`):** Compact 9-feature Ridge on `log1p(|err|)` (`fit_data`) + split-conformal scaling (`cal_data`).

| Dataset (`n` origins) | Method | Marg. Cov | Width (mg/dL) | Interval Score | Comp. Traj. Cov | Hi-Dis Cov | Large-Move Cov | Overconf. | Spearman |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `historical_holdout_all` (`77,838`) | A_frozen_intervals | 0.8976 | 116.2725 | 155.8730 | 0.5809 | 0.8434 | 0.8944 | 0.1024 | — |
| `historical_holdout_all` (`77,838`) | B_horizon_empirical | 0.9003 | 116.8379 | 156.2355 | 0.5913 | 0.8484 | 0.8963 | 0.0997 | — |
| `historical_holdout_all` (`77,838`) | **C_disagreement_conformal** | **0.9021** | **116.2059** | **154.7813** | 0.5801 | **0.9083** | **0.8983** | **0.0979** | **0.3608** |
| `historical_holdout_all` (`77,838`) | D_multivariable_conformal | 0.9062 | 115.7643 | 151.1757 | 0.5858 | 0.9150 | 0.9027 | 0.0938 | 0.3939 |
| `recent_trio_560` (`560`) | A_frozen_intervals | 0.8718 | 116.3213 | 167.8285 | 0.5812 | 0.7315 | 0.7852 | 0.1282 | — |
| `recent_trio_560` (`560`) | B_horizon_empirical | 0.8694 | 116.8866 | 174.8532 | 0.6107 | 0.7222 | 0.7778 | 0.1306 | — |
| `recent_trio_560` (`560`) | **C_disagreement_conformal** | **0.8758** | **111.7207** | **164.7866** | **0.5996** | **0.7604** | 0.7838 | **0.1242** | **0.4389** |
| `recent_trio_560` (`560`) | D_multivariable_conformal | 0.8217 | 92.9108 | 196.7611 | 0.5092 | 0.6608 | 0.7482 | 0.1783 | 0.3169 |

---

## 3. Distribution-Shift Robustness Across Regimes & Context

| Subgroup (`n`) | Method A Score / Cov | Method C Score / Cov | Method D Score / Cov |
|---|---:|---:|---:|
| `historical_pre_trio` (`74,515`) | 156.1398 / 0.8973 | 154.9969 / 0.9018 | 151.4669 / 0.9061 |
| `historical_earlier_trio` (`3,323`) | 149.8656 / 0.9044 | 149.9276 / 0.9087 | 144.6176 / 0.9094 |
| `historical_high_context` (`39,623`) | 156.6393 / 0.8955 | 155.7879 / 0.9018 | 152.1125 / 0.9005 |
| `historical_low_context` (`38,215`) | 155.0769 / 0.8999 | 153.7357 / 0.9023 | 150.2025 / 0.9121 |
| `recent_trio_560` (`560`) | 167.8285 / 0.8718 | **164.7866 / 0.8758** | **196.7611 / 0.8217** |

**Key Shift Finding:** While Method D (`D_multivariable_conformal`) achieves the lowest interval score on historical splits, it **fails under recent Trio-era covariate shift** (`recent_trio_560`: coverage drops to `0.8217`, interval score worsens to `196.7611`). Method C (`C_disagreement_conformal`) improves both interval score (`164.7866` vs `167.8285`) and high-disagreement coverage (`0.7604` vs `0.7315`) while narrowing mean width (`111.7207` vs `116.3213`).

---

## 4. Dependence-Aware Uncertainty (`120m` Primary Endpoint)

Elapsed-time block bootstrap (`300` replicates) on `|lgbm - lstm|` vs `|ens_err|` at `120m`:

- **Historical Holdout (`n = 77,082`):** `disagreement_corr = 0.1717`, `partial_corr = 0.1733`
  - `6h` (`1,096` blocks): `corr_ci95 = [0.1420, 0.2007]`, `partial_corr_ci95 = [0.1424, 0.2014]`
  - `12h` (`550` blocks): `corr_ci95 = [0.1467, 0.1966]`, `partial_corr_ci95 = [0.1481, 0.1993]`
  - `24h` (`277` blocks): `corr_ci95 = [0.1425, 0.2026]`, `partial_corr_ci95 = [0.1446, 0.2055]`
- **Recent Trio-Era (`n = 560`):** `disagreement_corr = 0.4577`, `partial_corr = 0.4431` (`9` 6h blocks, `5` 12h blocks, `3` 24h blocks -> `INSUFFICIENT_BLOCKS` at 24h). Classified as **`INSUFFICIENT_STATISTICAL_EVIDENCE`** for standalone confirmation.

---

## 5. Research Disposition

- **Disposition:** **`PROMISING_FOR_INDEPENDENT_EVALUATION`** for **Method C (`C_disagreement_conformal`)** as an offline uncertainty research candidate (`RESEARCH_ONLY`).
- Method D is **not** recommended without covariate-shift adaptation.
- Existing frozen champion (`phase19_baseline_epoch`) and frozen calibration remain unchanged.
