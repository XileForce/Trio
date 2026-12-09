# Phase 1.14 — Forecast Reliability and Temporal Intelligence

**Branch:** `aegis`  
**Retained Epoch:** `phase19_baseline_epoch` (zero retraining, zero promotion; `Gate 1C` pending)  
**Evaluation Policy:** Offline, observational only. Published aggregate metrics approved for research documentation; raw health records, personal timestamps, and weights remain strictly local and gitignored.

---

## 1. Horizon-Conditioned Reliability Analysis

Evaluated using `ml_research/phase114/reliability_and_temporal.py` (`horizon_reliability_analysis`) separately at `15m`, `30m`, `60m`, `120m`, `180m`, and `240m` to remove horizon confounding, comparing model disagreement (`|lgbm - lstm|`) against 60m glucose volatility and `|15m slope|` via partial correlation.

### 1.1 New Evaluation Window (`560` Origins)

| Horizon | `n` | Baseline MAE (mg/dL) | Disagreement Corr | Volatility Corr | Trend Corr | Partial Corr (`\|lgbm-lstm\|` vs `\|err\|`) |
|---:|---:|---:|---:|---:|---:|---:|
| 15m | 560 | 10.4646 | 0.1261 | 0.1392 | 0.2150 | 0.0605 |
| 30m | 560 | 16.1971 | 0.1488 | 0.1685 | 0.2162 | 0.0590 |
| 60m | 560 | 23.2421 | 0.2631 | 0.1339 | 0.2022 | 0.2098 |
| 120m | 560 | 30.7126 | 0.4613 | 0.0979 | 0.0679 | 0.4543 |
| 180m | 559 | 35.0090 | 0.4960 | 0.0960 | 0.0371 | 0.4977 |
| 240m | 559 | 35.2525 | 0.4627 | 0.0919 | 0.0738 | 0.4745 |

### 1.2 Cached Historical Holdout (`77,838` Origins)

Partial correlation of `|lgbm - lstm|` vs `|ens_err|` controlling for 60m volatility and `|15m slope|` persists across all horizons on the multi-year historical holdout:

| Horizon | Partial Corr (`\|lgbm-lstm\|` vs `\|err\|`) |
|---:|---:|
| 15m | 0.1511 |
| 30m | 0.1397 |
| 60m | 0.1443 |
| 120m | 0.1644 |
| 180m | 0.1239 |
| 240m | 0.0971 |

**Finding:** Cross-model disagreement (`|lgbm - lstm|`) carries incremental predictive information about forecast error beyond horizon, recent glucose volatility, and recent 15-minute trend, particularly at 60m–240m in the recent Trio-era window (`partial_corr` 0.2098–0.4977) and consistently across all horizons (`0.0971–0.1644`) in the 77,838-origin historical holdout.

---

## 2. Calibration Quality (`560`-Origin New Window)

Evaluated using `calibration_quality_analysis()` without refitting:

- **Marginal interval coverage:** `0.8718`
- **Marginal mean interval width:** `116.3213 mg/dL`
- **Marginal interval score:** `167.8285`
- **Simultaneous full-trajectory coverage:** `0.5946`
- **High-disagreement period coverage:** `0.7315`
- **Large observed movement (`>= 50 mg/dL`) coverage:** `0.7852`

**Finding:** Marginal coverage (`87.18%`) masks materially lower simultaneous trajectory coverage (`59.46%`) and degraded conditional coverage during high-disagreement (`73.15%`) and large-movement (`78.52%`) episodes.

---

## 3. Circadian Robustness (Short Window vs. Historical Holdout)

- **New 560-origin window (`evening`, `n = 96`):** Showed substantial underprediction bias (`-27.8786 mg/dL` at 120m, `-42.8370 mg/dL` at 180m, `-50.1214 mg/dL` at 240m).
- **Historical holdout (`77,838` origins, `evening`, `n = 12,982`):** `mae_240m = 38.0065 mg/dL`, `bias_240m = +6.3949 mg/dL` (compared with `morning`: `41.4794`, `afternoon`: `41.1487`, `overnight`: `24.9210`).

**Finding:** The evening underprediction observed in the 560-origin window is specific to that short recent window rather than a persistent multi-year circadian bias. No model retraining or circadian recalibration is warranted.

---

## 4. Event-Clustered Turning Points & Directional Reference Comparison (`560` Origins)

- **Event-clustered turning points (`60m`, `cluster_gap_sec = 3600`):**
  - True reversal events: `18`
  - Predicted reversal events: `11`
  - Matched events: `10`
  - False positive events: `1`
  - Missed events: `8`
  - Event sensitivity: `0.5556`
  - Event precision: `0.9091`
- **Directional reference comparisons (`moved >= 5 mg/dL`):**
  - **60m (`n_moved = 501 / 560`):** `calibrated_ensemble` accuracy `0.7904` (balanced `0.7842`) vs `trend_continuation` and `damped_linear` `0.6188` (balanced `0.6140`).
  - **30m (`n_moved = 470 / 560`):** `calibrated_ensemble` accuracy `0.7277` (balanced `0.7160`) vs `trend_continuation` and `damped_linear` `0.6596` (balanced `0.6530`).

---

## 5. Prespecified Future Reliability Hypothesis

- **Hypothesis:** Within fixed forecast horizons (specifically 60m–240m), cross-model disagreement (`|lgbm - lstm|`) provides statistically significant incremental predictive information about subsequent absolute forecast error beyond forecast horizon, 60-minute glucose volatility, and recent 15-minute glucose trend.
- **Reference comparison:** Partial correlation and rank-ordered risk-vs-coverage curves controlling for 60m volatility and `|15m slope|` at fixed horizons (`60m`, `120m`, `180m`, `240m`) on genuinely prospective post-freeze data.
- **Minimum evidence requirement:** At least 28 days of prospective observational data with `>= 50` non-overlapping 6-hour blocks and positive partial correlation across `60m`–`240m` after block-bootstrap / HAC dependence correction.
- **Failure criteria:** Partial correlation `<= 0` or 95% block-bootstrap CI straddling zero across all `60m`–`240m` horizons.
- **Boundary:** Strictly observational; no live confidence gates or deployment thresholds are fitted or enabled.

---

## 6. Trio Complementarity Status

- **Status:** `REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED`
- Provenance validation in `ml_research/phase111/trio_complementarity.py` is hardened against premature outcome availability, post-target forecast generation, missing per-target availability timestamps, and unverified evidence classes, awaiting Phase 2 observational Trio telemetry.
