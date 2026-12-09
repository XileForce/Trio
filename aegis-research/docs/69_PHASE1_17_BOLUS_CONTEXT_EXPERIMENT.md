# Phase 1.17 — Controlled Matched LightGBM Bolus-Context Experiment

**Branch:** `aegis`  
**Disposition:** **`NO_MEANINGFUL_INCREMENTAL_VALUE`**  
**Subsequent Neural-Context Retraining:** **NOT JUSTIFIED (`NONE`)**  
**Runner:** `uv run --project aegis-research python -m ml_research.phase117.run_bolus_context_experiment`

---

## 1. Prespecified Experimental Design (`runtime = 45.55s`)

- **Arm A (`Arm_A_frozen_lgbm`):** Frozen `phase17_lightgbm_holdout.npy` reference (no retraining).
- **Arm B (`Arm_B_matched_control`):** `LGBMRegressor` (`n_estimators=500, lr=0.04, num_leaves=31, min_child_samples=80, seed=42`, early stopping 50 on `cal_rows[sel] = 43,238`) trained on `train_rows = 243,082` using `tabular.mmap` (`125` Apple Health features only).
- **Arm C (`Arm_C_glooko_bolus`):** Identical LightGBM configuration, splits, seed, and `125` base features + the `7` observed-bolus columns (`obs_bolus_u_{30m,2h,6h}`, `mins_since_last_obs_bolus`, `obs_bolus_avail_{30m,2h,6h}`).
- **Negative Control (`Neg_ctrl_permuted`):** Identical to Arm C with training/val bolus columns randomly permuted across origins.

## 2. Matched Holdout Leaderboard (`n = 77,838` Origins)

| Horizon | Arm A (Frozen) MAE | Arm B (Control) MAE | Arm C (Glooko Bolus) MAE | Neg. Ctrl MAE | Paired `C - B` MAE Diff (95% 6h Block CI) |
|---|---:|---:|---:|---:|---|
| `30m` | 15.1834 | **14.2479** | 14.4876 | 14.2709 | `+0.2397` `[+0.1643, +0.3208]` (`1,097` blocks) |
| **`60m` (Primary)** | 22.9461 | **22.1194** | 22.3463 | 22.0880 | **`+0.2269` `[+0.0809, +0.3337]` (`1,096` blocks)** |
| `120m` | 31.6529 | **30.4479** | 30.9235 | 30.5467 | `+0.4755` `[+0.3043, +0.6379]` (`1,096` blocks) |
| `240m` | 35.9056 | 35.4672 | **35.3038** | 35.5127 | `-0.1633` `[-0.2635, -0.0611]` (`1,096` blocks) |

## 3. Subgroup, Era-Transfer, and Robustness Analysis (`60m` Primary Endpoint)

| Subgroup / Stress Test (`n`) | Arm B MAE | Arm C MAE | Paired `C - B` MAE Diff (95% 6h Block CI) |
|---|---:|---:|---|
| `recent_bolus_6h` (`56,311`) | **22.6806** | 22.9814 | `+0.3008` `[+0.1575, +0.4196]` (`1,000` blocks) |
| `no_recent_bolus_6h` (`21,094`) | **20.5087** | 20.5569 | `+0.0482` `[-0.1923, +0.3288]` (`625` blocks) |
| `unavailable_bolus_6h` (`433`) | 27.9663 | 27.2975 | `-0.6688` `[-2.3025, +0.5957]` (`6` blocks) |
| `era_pre_trio` (`74,515`) | **22.1321** | 22.3374 | `+0.2053` `[+0.0783, +0.3379]` (`1,049` blocks) |
| `era_earlier_trio` (`3,323`) | **21.8341** | 22.5462 | **`+0.7121` `[+0.1810, +1.3756]` (`48` blocks)** |
| `+300s` delay sensitivity (`77,178`) | **22.1194** | 22.4013 | `+0.2818` `[+0.1381, +0.3892]` (`1,096` blocks) |
| All bolus masked (`77,178`) | **22.1194** | 22.2786 | `+0.1592` `[+0.0975, +0.2318]` (`1,096` blocks) |

**Conclusion:** Adding observed Glooko boluses without automated Omnipod 5 basal delivery or complete meal carbs **degrades** 30m, 60m (`+0.2269 mg/dL`), and 120m LightGBM accuracy, degrades Trio-era transfer (`+0.7121 mg/dL`), and performs worse than the permuted negative control (`22.3463` vs `22.0880`). Disposition is **`NO_MEANINGFUL_INCREMENTAL_VALUE`**; retraining the contextual hybrid LSTM is **not** justified.
