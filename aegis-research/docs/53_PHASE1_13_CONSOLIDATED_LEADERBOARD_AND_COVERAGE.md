# Phase 1.13 — Consolidated Research Leaderboard & Dataset Coverage

**Status:** Offline Observational Research Only (`Gate 1C` pending; treatment prohibited)  
**Retained Champion:** `phase19_baseline_epoch` (zero retraining; zero promotion)

---

## 1. Consolidated Model Leaderboard (Aggregate Metrics Only)

### A. Previously Inspected Historical Holdout (`n = 77,838` origins / `3,701,417` cells)
*(Recovered from `data_local/reports/phase19_wave3/summary.json` and `data_local/reports/phase111_hybrid_repair_private.json`)*

| Model | Scope | Path MAE | RMSE | Bias | p95 Abs | 30m MAE | 60m MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `short_horizon_lightgbm` | 30m/60m only (`n=153,966` cells) | 18.4492 | 25.3943 | -2.1229 | 53.1750 | 14.6075 | 22.2976 |
| `baseline_lightgbm` (Parent) | 48-step (`240m`) | 28.6078 | 39.0832 | -4.1691 | 82.9915 | 15.1876 | 22.9920 |
| `enhanced_lightgbm` | 48-step (`240m`) | 28.0748 | 38.5987 | -4.7231 | 82.4344 | 14.9886 | 22.9414 |
| `baseline_lstm` | 48-step (`240m`) | 27.7808 | 38.4916 | -6.5340 | 82.4224 | 14.8860 | 22.5191 |
| `b_contextual` (`feature_lstm`) | 48-step (`240m`) | 27.6334 | 38.3323 | -6.3806 | 82.7135 | 14.7140 | 22.3011 |
| `equal_weight_baseline` (`0.5/0.5`) | 48-step (`240m`) | 27.4101 | 37.8179 | -5.3516 | 81.0957 | 14.6815 | 22.1810 |
| `enhanced_lgbm_plus_baseline_lstm` | 48-step (`240m`) | 27.1704 | 37.5803 | -5.6286 | 80.6269 | 14.5806 | 22.1807 |
| `hybrid_lstm` (invalidated Phase 1.10) | 48-step (`240m`) | 31.8298 | 53.5370 | -6.3584 | 94.2394 | 21.1931 | 27.1146 |
| `phase111_hybrid_repair_v1` (research only) | 48-step (`240m`) | 27.2365 | 38.0089 | -6.6593 | 82.2076 | — | — |

### B. Trio-Era Subset (`n = 3,128` origins / `148,036` cells; prior baseline)
- `equal_weight_baseline`: `25.8941` MAE (`rmse = 35.1144`, `bias = -2.4214`, `p95 = 73.3767`)
- `feature_lstm`: `25.9378` MAE (`rmse = 35.4811`, `bias = -2.9127`, `p95 = 76.1530`)
- Invalidated `hybrid_lstm`: `106.9901` MAE (`p95 = 340.3340`)

### C. Newly Available Unseen Historical Window (`n = 560` origins / `26,862` cells; `1.941` days; no retraining)
*(Note: `< 14` days of overlapping 5-minute origins -> `short_duration_insufficient_for_tight_ci = true`)*

| Model | MAE | RMSE | Bias | p95 Abs | 30m MAE | 60m MAE | 120m MAE | 240m MAE | Coverage / Width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `persistence` | 42.5083 | 55.7830 | +0.3202 | 116.0000 | 18.5107 | 28.2696 | 43.5554 | 67.4919 | — |
| `short_horizon_lightgbm` (30m/60m only) | — | — | — | — | **15.0905** | **22.3994** | — | — | 89.64% / 91.43% (`0%` abstain) |
| `lgbm_broad` | 27.8776 | 38.5481 | -10.1667 | 84.8976 | 16.0060 | 23.2986 | 30.5959 | 35.9747 | — |
| `lgbm_recent` | 31.2582 | 42.8027 | -8.7321 | 96.7283 | 17.0455 | 25.0711 | 36.2938 | 41.2642 | — |
| `lgbm_parent` | 28.5702 | 39.3992 | -9.6765 | 88.2338 | 16.3597 | 23.3613 | 31.0636 | 36.9982 | — |
| `contextual_lstm` | 28.1920 | 39.5842 | -9.5048 | 92.0168 | 16.5822 | 23.8399 | 31.2575 | **34.6415** | — |
| `equal_ensemble` (`0.5/0.5`) | 27.9715 | 38.6378 | -9.5907 | 91.6317 | 16.2279 | 23.2904 | **30.6397** | 35.5186 | — |
| `calibrated_ensemble` | **27.9659** | **37.8991** | -6.6878 | **87.7934** | 16.1971 | 23.2421 | 30.7126 | 35.2525 | 87.18% / 116.32 |
| `phase111_hybrid_repair_v1` (research only) | 32.3385 | 43.3868 | -12.3268 | 99.1345 | 30.7111 | 31.6327 | 31.2104 | 36.6298 | `0` NaNs; `15,120` masked |

---

## 2. Dataset Growth & `< 2` Day Coverage Explanation
- **Why `< 2` days (`560` origins, `46.58h`) from an updated export:**
  1. The previous snapshot (`processed/`) already extended `4.02h` past `phase19_baseline_epoch`'s `last_origin_utc` (because the last `4h` of CGM in `v1` were censored by the `48`-step / `4h` forecast horizon).
  2. The updated CGM stream in `processed_v2/` extended **`46.67` hours** (`+560` canonical CGM rows: `408,697 -> 409,257`; `+550` Trio CGM rows: `3,189 -> 3,739`; `275` modified CGM rows from Trio's ~24h HealthKit rewrite window; `+492` insulin rows; `+3` meal rows; `+1,360` wearable rows).
  3. After `4.02h` horizon-48 censoring at the tail of `processed_v2/`, exactly **`560` new eligible 5-minute origins** (`46.58h` = `1.941` days) remain after `last_origin_utc`.
- **Trio-Era Origin Growth:** `3,128 -> 3,688` (`+560` origins, **`+17.90%`**). Overlapping 5-minute origins are not independent physiological episodes.
- **Evaluation History Registry:** Maintained privately in `data_local/reports/evaluation_history_registry.json` without modifying `phase19_baseline_epoch`.
