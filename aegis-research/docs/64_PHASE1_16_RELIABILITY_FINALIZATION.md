# Phase 1.16 — Reliability Estimator Finalization & Distribution-Shift Analysis

**Branch:** `aegis`  
**Disposition:** **`FROZEN_RESEARCH_CANDIDATE`** (`C_disagreement_conformal`, offline `RESEARCH_ONLY`, `prohibited_for_treatment = True`)  
**Reproducible Runner:** `uv run --project aegis-research python -m ml_research.phase116.run_reliability_final`

---

## 1. Archive Provenance & Partition Integrity Audit

- **Partitions Verified (`validate_chronological_partitions`):**
  - `fit_data`: `43,238` origins (`cal_rows[sel]`, strictly increasing, zero overlap).
  - `cal_data`: `43,286` origins (`cal_rows[cal]`, separated by `>= 48 * 300s = 14,400s` purge gap).
  - `historical_holdout_all`: `77,838` origins (`phase17_lightgbm_holdout`, `phase17_lstm_holdout`).
  - `recent_trio_560`: `560` origins (`data_local/phase114_real_eval/`).
- **Archive Parity Note:** `lstm_calibration_wearables_hidden.npy` (`phase18_wave3`, `86,572 x 48 x 3`) reproduces `phase19_baseline_epoch/calibration/equal_weight_baseline.npz` `q90` pads within `0.8361 mg/dL` (`6.0312 mg/dL` median offset diff vs `offsets`).
- **Statistical Fixes:** Replaced `argsort` Spearman with tied-rank average Spearman (`_average_ranks`), enforced fail-closed `_conformal_quantile` (`INSUFFICIENT_CALIBRATION_EVIDENCE` when `< 20` finite samples), and enforced strict partition purge/overlap checks.

## 2. End-to-End vs. Matched-Point Uncertainty Comparison (`alpha = 0.10`)

In the **matched-point** comparison, all 4 methods (A–D) share the identical frozen bias-corrected point forecast (`y_pred + frozen_offsets`) on common eligible cells:

| Mode | Dataset (`n`) | Method | Marg. Cov | Width (mg/dL) | Interval Score | Comp. Traj. | Hi-Dis Cov | `Method - A` Score Diff (95% Block CI) |
|---|---|---|---:|---:|---:|---:|---:|---|
| End-to-End | `historical_holdout_all` (`77,838`) | A_frozen_intervals | 0.8976 | 116.2725 | 155.8730 | 0.5809 | 0.8434 | — |
| End-to-End | `historical_holdout_all` (`77,838`) | C_disagreement_conformal | 0.9021 | 116.2059 | 154.7813 | 0.5801 | 0.9083 | `-1.0916` `[-2.0184, -0.1344]` (`1,097` 6h blocks) |
| **Matched-Point** | `historical_holdout_all` (`77,838`) | A_frozen_intervals | 0.8976 | 116.2725 | 155.8730 | 0.5809 | 0.8434 | — |
| **Matched-Point** | `historical_holdout_all` (`77,838`) | B_horizon_empirical | 0.8971 | 115.9784 | 155.9359 | 0.5819 | 0.8419 | — |
| **Matched-Point** | `historical_holdout_all` (`77,838`) | **C_disagreement_conformal** | **0.8991** | **115.4179** | **154.3506** | 0.5683 | **0.9040** | **`-1.5224` `[-2.4454, -0.6683]` (`1,097` 6h blocks)** |
| **Matched-Point** | `historical_holdout_all` (`77,838`) | D_multivariable_conformal | 0.9041 | 115.1291 | 150.5943 | 0.5756 | 0.9118 | `-5.2787` `[-6.6532, -4.1427]` (`1,097` 6h blocks) |
| **Matched-Point** | `recent_trio_560` (`560`) | A_frozen_intervals | 0.8718 | 116.3213 | 167.8285 | 0.5812 | 0.7315 | — |
| **Matched-Point** | `recent_trio_560` (`560`) | B_horizon_empirical | 0.8715 | 116.0265 | 167.9867 | 0.5775 | 0.7296 | — |
| **Matched-Point** | `recent_trio_560` (`560`) | **C_disagreement_conformal** | **0.8807** | **111.0401** | **158.6066** | **0.5941** | **0.7764** | **`-9.2219` `[-13.2108, -5.0911]` (`9` 6h blocks)** |
| **Matched-Point** | `recent_trio_560` (`560`) | D_multivariable_conformal | 0.8302 | 93.7366 | 185.0209 | 0.5055 | 0.6706 | `+17.1924` `[-21.9107, 65.8472]` (`9` 6h blocks) |

**Finding:** Under identical frozen point forecasts, **Method C (`C_disagreement_conformal`)** achieves statistically significant interval-score improvement on `historical_holdout_all` (`-1.5224`, 95% CI `[-2.4454, -0.6683]`) and generalizes to `recent_trio_560` (`-9.2219`, width reduced by `5.28 mg/dL`, coverage improved `0.8718 -> 0.8807`).

## 3. Method D Distribution-Shift Diagnosis (`recent_trio_560` vs `fit_data`)

| Covariate | `fit_data` Mean (Std) | `recent_trio_560` Mean (Std) | Standardized Mean Diff |
|---|---:|---:|---:|
| `context_avail_frac` | 0.8351 (0.0088) | 0.8931 (0.0520) | **+6.5898** |
| `volatility_60m` | 70.3972 (24.0969) | 10.1159 (7.9028) | **-2.5016** |
| `origin_cgm` | 41.0357 (75.8031) | 183.8500 (54.7763) | **+1.8840** |
| `disagreement_120m` | 19.5311 (14.6713) | 15.1935 (11.8380) | -0.2957 |
| `local_hours` | 11.5380 (6.9110) | 11.3857 (6.9863) | -0.0220 |
| `slope_15m` | -0.0003 (8.1052) | 0.0009 (0.8900) | +0.0001 |

Method D's regression on `context_avail_frac`, `volatility_60m`, and `origin_cgm` extrapolates aggressively under recent Trio-era covariate shift, collapsing coverage (`0.8302`). Method C uses only `|lgbm - lstm|` (`SMD = -0.2957`) and remains shift-robust.

## 4. Reusable Method C Artifact & Cross-Process Parity

- Saved locally to `data_local/models/reliability_method_c_v1/` (`DisagreementReliabilityArtifact`: per-horizon intercepts, slopes, conformal multipliers, component/point/normalization/population identities, `research_only=True`, `prohibited_for_treatment=True`).
- Cross-process restoration max difference: **`0.0`**.
