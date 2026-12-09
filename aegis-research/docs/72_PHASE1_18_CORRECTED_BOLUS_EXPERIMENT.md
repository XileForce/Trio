# Phase 1.18 — Corrected Causal Bolus Experiment

**Branch:** `aegis`  
**Artifact:** `aegis-research/ml_research/phase118/run_reassessment.py` (resumable CLI `--mode all|prepare|fit|evaluate|report`)  
**Disposition:** `NO_MEANINGFUL_INCREMENTAL_VALUE`

## 1. Prespecified Experiment Design

Retaining the exact LightGBM configuration, matched chronological partitions (`train=243,082` total / `70,525` finite tabular rows, `cal=86,572` / `val=43,238`, `holdout=77,838`), and `recent_trio_560` (`560` origins) with the `125`-feature contract:
- **Arm A:** Frozen forecasting references (`broad_lgbm`, `recent_lgbm`, `parent_lgbm`, `contextual_lstm`, `raw_ensemble`, `calibrated_ensemble`)
- **Arm B (`phase118_arm_b_v1`):** Matched contextual control (`125` features, no Glooko bolus)
- **Arm C (`phase118_arm_c_v1`):** Arm B + 8 causal Glooko v3 bolus features (`133` features)
- **Arm N (`phase118_arm_n_v1`):** Availability-preserving negative control (permutes bolus values strictly within `avail_6h == 1` rows)

## 2. Historical Holdout Results (`n = 77,838`)

| Horizon | Arm B MAE | Arm C MAE | Arm N MAE | Paired `C - B` (6h blocks) | `C - B` (12h blocks) | `C - B` (24h blocks) |
|---|---:|---:|---:|---:|---:|---:|
| `30m` | `14.2479` | `14.4614` | `14.1547` | `+0.2135` `[+0.1398, +0.2937]` (`1097`) | `+0.2135` `[+0.1387, +0.2900]` (`550`) | `+0.2135` `[+0.1389, +0.2901]` (`277`) |
| `60m` *(Primary)* | `22.1194` | `22.3942` | `21.9505` | `+0.2748` `[+0.1425, +0.3957]` (`1096`) | `+0.2748` `[+0.1392, +0.3913]` (`550`) | `+0.2748` `[+0.1475, +0.3985]` (`277`) |
| `120m` | `30.4479` | `30.9267` | `30.7079` | `+0.4788` `[+0.2863, +0.6414]` (`1096`) | `+0.4788` `[+0.2996, +0.6347]` (`550`) | `+0.4788` `[+0.3046, +0.6518]` (`277`) |
| `240m` | `35.4672` | `35.3320` | `35.4791` | `-0.1351` `[-0.2377, -0.0257]` (`1096`) | `-0.1351` `[-0.2631, -0.0347]` (`550`) | `-0.1351` `[-0.2483, -0.0230]` (`277`) |

At the primary `60m` horizon:
- `Arm C` degrades MAE by `+0.2748 mg/dL` (`95%` 6h-block CI `[+0.1425, +0.3957]`) vs. `Arm B`, consistent with the Phase 1.17 finding (`+0.2269`, `[+0.0809, +0.3337]`).
- `Arm N` (availability-preserving permutation) achieves `21.9505` (`N - B = -0.1689`, `[-0.2283, -0.1043]`).

## 3. Subgroup & Robustness Analysis (`60m`, Historical Holdout)

| Slice | `n` | Arm B MAE | Arm C MAE | Paired `C - B` (6h blocks) |
|---|---:|---:|---:|---:|
| `recent_bolus_6h` | `55,976` | `22.6984` | `23.1003` | `+0.4019` `[+0.2663, +0.5455]` (`1003`) |
| `no_recent_bolus_6h` | `21,202` | `20.5910` | `20.5301` | `-0.0608` `[-0.3057, +0.1538]` (`630`) |
| `unavailable_bolus_6h` | `0` | `—` | `—` | `—` |
| `era_pre_trio` | `73,898` | `22.1321` | `22.3839` | `+0.2518` `[+0.1229, +0.3721]` (`1049`) |
| `era_earlier_trio` | `3,280` | `21.8341` | `22.6259` | `+0.7918` `[+0.2198, +1.3972]` (`48`) |

Sensitivity on `Arm C` (`60m`, `n = 77,178`):
- `delay_300s`: `MAE = 22.4824`, `RMSE = 30.1135`, `bias = -3.8539`
- `all_bolus_masked`: `MAE = 22.2671`, `RMSE = 29.6550`, `bias = -2.1725`

## 4. Recent Trio `560` Window

| Horizon | Arm B MAE | Arm C MAE | Arm N MAE | Paired `C - B` (6h, `9` blocks) |
|---|---:|---:|---:|---:|
| `30m` | `14.9201` | `14.5447` | `14.7923` | `-0.3754` `[-1.2394, +0.5769]` |
| `60m` | `22.0857` | `20.6489` | `21.6194` | `-1.4368` `[-3.3163, +0.1104]` |
| `120m` | `29.2472` | `29.0490` | `29.3607` | `-0.1982` `[-3.1814, +2.5545]` |
| `240m` | `36.2250` | `36.1177` | `35.8523` | `-0.1073` `[-1.2734, +1.3972]` |

Although `Arm C` is lower on the `560`-origin (`9`-block) Trio slice at `60m`, all 95% CIs cross zero and the large `77,838`-origin holdout (`1,096` blocks) shows statistically significant degradation at `30m`, `60m`, and `120m`. Historical Glooko bolus features are **not** adopted (`NO_MEANINGFUL_INCREMENTAL_VALUE`).

## 5. Runtime & Artifact Persistence

- Cold `--mode all`: `60.84s` (`hits=0`, `fits=12`)
- Warm `--mode evaluate`: `11.17s` (`hits=12`, `fits=0`, bolus feature generation `0.006s`)
- Models saved to `data_local/models/phase118_arm_{b,c,n}_v1/` with restoration parity verified (`atol=1e-6`).
