# Phase 1.19 — Corrected Bolus Disposition & Complete Portfolio Leaderboard

**Branch:** `aegis`  
**Disposition (Bolus Context):** `NO_MEANINGFUL_INCREMENTAL_VALUE` (further historical bolus-only searches **DEFERRED**)  
**Status:** Offline observational research only; no model promotion authorized; `Gate 1C` pending.

## 1. Glooko v4 Remediation & Corrected Bolus Experiment (`132` Features)

`aegis-research/ml_research/phase119/glooko_v4_causal.py` remediates:
1. **Fail-closed cache verification (`verify_glooko_cache_integrity_v4`):** requires non-empty `table_parquet_sha256` across all 5 canonical parquet tables (`cgm`, `bolus`, `basal_scheduled`, `basal_suspend`, `daily_totals`); regenerated `data_local/cache/glooko_v4_verified/` directly from immutable `glooko_export/`.
2. **Non-future-informed coverage (`_build_causal_coverage_intervals_v4`):** removes all bolus/insulin-presence dependence and Apple Health min..max extrapolation; derives `4` causal intervals strictly from aligned CGM segments minus the March 8 – June 5, 2025 gap (`8,117` Glooko boluses added, `9,333` unified rows, `713` unaligned rejections).
3. **Exact feature count:** `BOLUS_FEATURE_NAMES` has **`7`** features (`125 + 7 = 132` total for `Arm C` and `Arm N`, correcting the Phase 1.18 doc typo of `8` / `133`).

### Corrected Bolus Comparison (`Arm B` vs `Arm C` vs `Arm N`, Materialized Population)

| Split / Horizon | `Arm B` MAE | `Arm C` MAE | `Arm N` MAE | Paired `C - B` (6h blocks) |
|---|---:|---:|---:|---|
| Holdout `30m` (`n=77,311`) | `14.2123` | `14.0891` | `14.2186` | `-0.1233` `[-0.1583, -0.0916]` (`1,097`) |
| Holdout `60m` *(Primary, `n=77,178`)* | `22.0582` | `21.8547` | `22.0564` | `-0.2035` `[-0.2657, -0.1480]` (`1,096`) |
| Holdout `120m` (`n=77,082`) | `30.5388` | `30.4439` | `30.5967` | `-0.0949` `[-0.2072, +0.0091]` (`1,096`) |
| Holdout `240m` (`n=76,933`) | `35.4316` | `35.4757` | `35.5455` | `+0.0441` `[-0.0638, +0.1370]` (`1,096`) |
| `recent_trio_560` `30m` (`n=560`) | `15.3036` | `15.5842` | `15.7506` | `+0.2806` `[+0.0633, +0.5187]` (`9`) |
| `recent_trio_560` `60m` (`n=560`) | `22.7423` | `21.9807` | `22.2153` | `-0.7616` `[-1.3920, -0.0280]` (`9`) |
| `recent_trio_560` `120m` (`n=560`) | `29.2421` | `29.6491` | `29.4870` | `+0.4070` `[-0.5033, +1.4321]` (`9`) |
| `recent_trio_560` `240m` (`n=559`) | `37.0373` | `36.6977` | `36.6115` | `-0.3396` `[-1.3876, +0.7931]` (`9`) |

**Disposition (`NO_MEANINGFUL_INCREMENTAL_VALUE`):** At the primary `60m` endpoint, the 6h-block CI upper bound (`-0.1480`) does not clear the prespecified `-0.15 mg/dL` minimum improvement of interest (`12h`: `[-0.2656, -0.1502]`; `24h`: `[-0.2746, -0.1449]`). In `60m` subgroups, `no_recent_bolus_6h` (`n=21,329`, `C-B = -0.2636 [-0.3870, -0.1629]`) improved more than `recent_bolus_6h` (`n=56,118`, `C-B = -0.1847 [-0.2587, -0.1272]`), `era_earlier_trio` (`n=3,323`) crossed zero (`-0.0933 [-0.3614, +0.1516]`), `unavailable_bolus_6h` (`n=391`) degraded (`+0.3757 [-0.0945, +0.7856]`), and `recent_trio_560` degraded at `30m` (`+0.2806 [+0.0633, +0.5187]`). Further historical bolus-only searches are **DEFERRED**.

## 2. Complete Common-Matched Portfolio Leaderboard

### Historical Holdout (Common-Matched Cells)

| Horizon (`n_common`) | `dedicated_short` | `broad_lgbm` | `recent_lgbm` | `parent_lgbm` | `contextual_lstm` | `raw_ensemble` | `cal_ensemble` | `Arm B` (Direct) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `30m` (`77,060`) | `14.4552` | `14.8482` | `15.8364` | `15.1133` | `15.2325` | `14.5077` | `14.5720` | **`14.1527`** |
| `60m` (`76,930`) | `22.2041` | `22.8832` | `24.6778` | `22.8876` | `22.7222` | `22.0615` | `22.2089` | **`22.0057`** |
| `120m` (`77,082`) | `—` | `31.6900` | `35.0318` | `31.6529` | `31.6699` | **`30.2493`** | `30.7217` | `30.5388` |
| `240m` (`76,933`) | `—` | `36.5533` | `37.9377` | `35.9056` | `36.8960` | **`35.2669`** | `36.0981` | `35.4316` |

### Recent Trio `560` (Common-Matched Cells)

| Horizon (`n_common`) | `dedicated_short` | `broad_lgbm` | `recent_lgbm` | `parent_lgbm` | `contextual_lstm` | `raw_ensemble` | `cal_ensemble` | `Arm B` (Direct) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `30m` (`560`) | **`15.0905`** | `16.0060` | `17.0455` | `16.3597` | `16.5822` | `16.2279` | `16.1971` | `15.3036` |
| `60m` (`560`) | **`22.3994`** | `23.2986` | `25.0711` | `23.3613` | `23.8399` | `23.2904` | `23.2421` | `22.7423` |
| `120m` (`560`) | `—` | `30.5959` | `36.2938` | `31.0636` | `31.2575` | `30.6397` | `30.7126` | **`29.2421`** |
| `240m` (`559`) | `—` | `35.9747` | `41.2642` | `36.9982` | **`34.6415`** | `35.5186` | `35.2525` | `37.0373` |

*(Full native per-model tables including `RMSE`, `bias`, `med_ae`, `p95_ae`, `p99_ae`, `directional_accuracy_pct`, `availability_pct`, and `abstention_pct` are recorded in `data_local/reports/phase119_evaluation_private.json`.)*

## 3. Paired Statistical Comparisons (`Arm B` vs References, 6h Blocks)

- **Historical Holdout (`30m`, `1,097` blocks):** `Arm B` outperforms `dedicated_short` (`-0.3024 [-0.3610, -0.2395]`), `raw_ensemble` (`-0.3638 [-0.5392, -0.1933]`), `calibrated_ensemble` (`-0.4277 [-0.6060, -0.2577]`), `parent_lgbm` (`-0.9711 [-1.2188, -0.7410]`), and `contextual_lstm` (`-1.0918 [-1.2624, -0.8945]`).
- **Historical Holdout (`60m`, `1,096` blocks):** `Arm B` outperforms `dedicated_short` (`-0.1984 [-0.3101, -0.0857]`), `parent_lgbm` (`-0.8879 [-1.1998, -0.5890]`), and `contextual_lstm` (`-0.7279 [-1.0120, -0.3714]`), and is statistically tied with `raw_ensemble` (`-0.0608 [-0.3012, +0.2221]`).
- **Historical Holdout (`120m` & `240m`, `1,096` blocks):** `Arm B` is statistically tied with `raw_ensemble` (`+0.2895 [-0.2236, +0.8738]` at `120m`; `+0.1647 [-0.7314, +1.0140]` at `240m`).
- **Recent Trio `560` (`9` blocks):** All `Arm B` vs reference 95% CIs cross zero (`30m` vs `dedicated_short`: `+0.2131 [-0.1684, +0.6285]`; `60m` vs `dedicated_short`: `+0.3429 [-0.5141, +1.3290]`; `120m` vs `cal_ens`: `-1.4705 [-3.7780, +0.5547]`; `240m` vs `lstm`: `+2.3958 [-4.7141, +7.4186]`).

## 4. Horizon Specialization & Model-Diversity Diagnostics

| Horizon | Historical Exploratory Leader | Recent Trio `560` Leader | `ErrCorr(ArmB, LSTM)` | `ErrCorr(ArmB, Parent)` | `Corr(|ArmB-LSTM|, |Err_ArmB|)` |
|---|---|---|---:|---:|---:|
| `30m` | `Arm B` (`14.1527`) | `dedicated_short` (`15.0905`) | `0.8450` | `0.8678` | `0.1872` |
| `60m` | `Arm B` / `raw_ens` (`22.01–22.06`) | `dedicated_short` (`22.3994`) | `0.8729` | `0.9087` | `0.1900` |
| `120m` | `raw_ensemble` (`30.2493`) | `Arm B` (`29.2421`) | `0.8242` | `0.8953` | `0.1932` |
| `240m` | `raw_ensemble` (`35.2669`) | `contextual_lstm` (`34.6415`) | `0.8097` | `0.8918` | `0.1731` |

This confirms complementary short- vs. extended-horizon specialization: direct/short LightGBM models are competitive at `30m–60m`, while the `contextual_lstm` / `raw_ensemble` retains strength at `120m–240m`. No adaptive switching or operational selection is implemented.
