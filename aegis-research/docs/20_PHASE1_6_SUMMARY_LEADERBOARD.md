# Phase 1.6 summary leaderboard

Aggregate scorecard for branch `aegis`. Endpoint MAE is the primary comparison. Mean-step trajectory error is a different quantity and is not in this table. Personalized weights and per-window rows are not in Git.

## Gates

| Gate | Verdict |
| --- | --- |
| Gate 1A | `PASS` |
| Gate 1B | `RETAIN_LIGHTGBM_INCUMBENT` |
| Gate 1C | `PASS_FREEZE_READY` |
| Mobile portability | `NATIVE_VALIDATION_REQUIRED` for compact PatchTST and LSTM. `MOBILE_EXPORT_BLOCKED` for Chronos-3 Mini |
| Native observational | `PASS_LINUX_SWIFT_NATIVE_VALIDATION_REQUIRED` |

Prospective status: `NO_POST_FREEZE_DATA_AVAILABLE` (`n_post_freeze_cutoffs` = 0).

## Holdout endpoint MAE (mg/dL)

Matched origins, n = 12,785 at 30 and 60 minutes. Frozen LightGBM and Ridge have no 120-minute head.

| Model | 30 | 60 | 120 | 180 | 240 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LightGBM-only ensemble | 13.85 | 21.76 | — | — | — |
| LightGBM hybrid | 13.86 | 21.90 | — | — | — |
| LightGBM direct | 13.94 | 21.90 | — | — | — |
| Chronos-3 Tiny | 14.16 | 24.55 | 39.52 | 49.49 | 54.75 |
| Chronos-3 Mini contextual | 14.26 | 22.34 | 31.90 | cache ends | cache ends |
| Chronos-2 small full | 14.28 | 23.80 | 37.20 | 45.34 | 48.94 |
| Chronos-2 small LoRA | 14.31 | 24.19 | 38.22 | 46.79 | 50.67 |
| Chronos-2 small zero-shot | 14.34 | 24.28 | 38.40 | 47.03 | 50.94 |
| Chronos-3 Mini CGM | 14.68 | 22.98 | 33.36 | cache ends | cache ends |
| Ridge frozen | 14.74 | 23.57 | — | — | — |
| PatchTST compact | 15.90 | 24.24 | 33.61 | 38.06 | 38.73 |
| Damped trend | 16.73 | 28.85 | 45.97 | 58.76 | 66.41 |
| Persistence | 16.85 | 28.22 | 45.43 | 57.80 | 65.16 |
| LSTM compact | 17.03 | 25.80 | 37.14 | 43.25 | 45.44 |

120 / 180 / 240 counts are 12,690 / 12,673 / 12,666. Trio-era n = 498 and insulin-observed n = 694 keep the same 30- and 60-minute ranking. The CGM-only mask on this cut is empty.

## What was retained

LightGBM-only ensemble at 30 and 60 minutes. Every challenger skill interval at block length 72 is entirely negative at 60 minutes. The dev-fit MAE blend (PatchTST 0.430, LSTM 0.000, Chronos-2 full 0.177, Chronos-3 Tiny 0.393) is 13.84 at 30 minutes and 23.00 at 60 minutes. The 30-minute interval includes zero. The 60-minute interval does not.

Chronos-3 Mini contextual remains the best 120-minute path in the existing cache (MAE 31.90) and still loses at 30 and 60. Compact PatchTST is the best 48-step model at 180 and 240 minutes (MAE 38.06 and 38.73) and loses the primary horizons by about 2.0 and 2.5 mg/dL.

## What did not advance

Chronos-3 fine-tuning is unsupported. Chronos-3 Small did not beat Tiny by 1 mg/dL, so Base and Large were not loaded. The 120M zero-shot rescore lost to Chronos-2 small (60-minute MAE 25.72 versus 24.71 on 256 windows). Distillation did not open. CGM-LSM, GluFormer, GlucoFM, and TimesFM 3.0 stay blocked or deferred.

## Checks on this delivery

| Check | Result |
| --- | --- |
| pytest `aegis-research/tests/` | 160 collected, 156 passed, 4 skipped `BLOCKED` |
| ruff `ml_research tests scripts` | passed |
| Cross-language fixture blobs | identical, including timing `cf6f2654…` |
| Linux Swift 6.2.3 at `5f6113c1` | 56 passed, 0 failed. Sources unchanged since that commit |
| `Trio/`, `LoopKit/`, `TrioTests/`, `.github/` | empty diff versus `origin/main` and the Phase 1.5 baseline |

Pins stayed torch `2.11.0+cu128`, chronos-forecasting `3.0.0`, transformers `5.27.0`.
