# Phase 1.18 — Retained Portfolio & Reliability Reassessment

**Branch:** `aegis`  
**Status:** Offline observational research only; `phase19_baseline_epoch` and `reliability_method_c_v2` preserved; no model promotion authorized.

## 1. Retained Portfolio vs. `Arm B` Matched Control

`Arm B` (`phase118_arm_b_v1`) uses the `125`-feature contract trained with direct horizon-specific L2 LightGBM on `70,525` finite development rows (`train=243,082` total, `val=43,238`).

### Historical Holdout (`n = 77,838`)

| Horizon | `broad_lgbm` | `recent_lgbm` | `parent_lgbm` | `contextual_lstm` | `raw_ensemble` | `cal_ensemble` | `Arm B` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `30m` | `14.9204` | `15.9014` | `15.1834` | `15.3041` | `14.5761` | `14.6400` | **`14.2479`** |
| `60m` | `22.9446` | `24.7283` | `22.9461` | `22.7861` | **`22.1191`** | `22.2656` | `22.1194` |
| `120m` | `31.6900` | `35.0318` | `31.6529` | `31.6699` | **`30.2493`** | `30.7217` | `30.4479` |
| `240m` | `36.5533` | `37.9377` | `35.9056` | `36.8960` | **`35.2669`** | `36.0981` | `35.4672` |

### Recent Trio `560` (`n = 560`)

| Horizon | `broad_lgbm` | `recent_lgbm` | `parent_lgbm` | `contextual_lstm` | `raw_ensemble` | `cal_ensemble` | `Arm B` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `30m` | `16.0060` | `17.0455` | `16.3597` | `16.5822` | `16.2279` | `16.1971` | **`14.9201`** |
| `60m` | `23.2986` | `25.0711` | `23.3613` | `23.8399` | `23.2904` | `23.2421` | **`22.0857`** |
| `120m` | `30.5959` | `36.2938` | `31.0636` | `31.2575` | `30.6397` | `30.7126` | **`29.2472`** |
| `240m` | `35.9747` | `41.2642` | `36.9982` | **`34.6415`** | `35.5186` | `35.2525` | `36.2250` |

**Interpretation:**
- `Arm B` outperforms `parent_lgbm`, `cal_ensemble`, and `raw_ensemble` at `30m` on both splits, and outperforms `cal_ensemble` across `30m/60m/120m` on `recent_trio_560`.
- On the large `77,838`-origin holdout, `raw_ensemble` (`0.5 * parent_lgbm + 0.5 * contextual_lstm`) remains slightly better or tied at `60m`, `120m`, and `240m`, and `contextual_lstm` leads at `240m` on `recent_trio_560` (`34.6415`).
- Why `Arm B` is strong: direct horizon-specific L2 LightGBM over the `125`-feature union contract on `70,525` finite rows avoids the high-bias `recent_lgbm` component inside `parent_lgbm` without needing Glooko bolus features. No model promotion is made in Phase 1.18; `Arm B` is preserved as an offline research candidate (`phase118_arm_b_v1`).

## 2. Reliability Context-Availability Comparability (`Method C` vs `Method D`)

In `aegis-research/ml_research/phase116/run_reliability_final.py`, `recent_trio_560` previously computed `context_avail_frac` on a different tensor definition than `fit_data` (`prep.contextual`), producing an artificial covariate shift (`SMD = +6.5898`).

After aligning `recent_trio_560` to compute `context_avail_frac` from `feat_560["windows"]` (`(560, 288, 19)`) identically to `prep.contextual` (`(408210, 288, 19)`):
- **`context_avail_frac` shift vs. fit:** `ref_mean = 0.8351` (`std = 0.0088`) vs. `target_mean = 0.8478` (`std = 0.0058`), reducing `SMD` from `+6.5898` to **`+1.4424`**.
- **Matched-point `recent_trio_560` results:**
  - `A_frozen_intervals`: `cov = 0.8718`, `width = 116.3213`, `score = 167.8285`, `hi_dis = 0.7315`
  - `B_horizon_empirical`: `cov = 0.8715`, `width = 116.0265`, `score = 167.9867`, `hi_dis = 0.7296`
  - **`C_disagreement_conformal` (`reliability_method_c_v2`):** `cov = 0.8807`, `width = 111.0401`, `score = 158.6066`, `hi_dis = 0.7764`, `C - A = -9.2219 [-13.2108, -5.0911]`
  - `D_multivariable_conformal`: improved from `cov = 0.8302` / `score = 185.0209` to `cov = 0.8691`, `width = 106.7547`, `score = 163.2992`, `hi_dis = 0.7344`, `D - A = -4.5293 [-15.7329, +9.5198]`
- **Cross-process restoration parity:** `0.0` max diff (`runtime = 103.255s`).

**Conclusion:** Removing the `context_avail_frac` extraction mismatch substantially improves `Method D`, but `C_disagreement_conformal` (`reliability_method_c_v2`) remains the strongest and best-calibrated reliability candidate.
