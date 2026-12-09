# Correction: Phase 1.9 short-horizon paired line

This note corrects one line. It does not replace `39_PHASE1_9_2F_FINAL_ACCEPTANCE_REPORT.md` or `38_PHASE1_9_2F_AGGREGATE_LEADERBOARD.md`. Those documents stay as accepted. The frozen ensemble is not retrained. Calibration is not refit on the holdout. Gate 1C stays `PROSPECTIVE_VALIDATION_PENDING`. Nothing here promotes a model.

## The line being corrected

`36_PHASE1_9JKLMN_NEURAL_ENSEMBLES_CALIBRATION.md` reports paired skill versus the Phase 1.8 ensemble. The short-horizon row is:

| Model | Improvement | 6h low | 6h high |
| --- | ---: | ---: | ---: |
| short_horizon_lightgbm | 8.9155 | 8.4325 | 9.3789 |

That subtraction is not a skill claim. The short-horizon forecast emits steps 5 and 11 only, which are 30 and 60 minutes. The ensemble path averages the finite steps across the 48-step horizon. The published 8.9155 mg/dL is the mean of those two different path lengths. A positive number meant the short path MAE was lower than the 48-step path MAE.

## How the bytes were checked

The correction uses stored holdout predictions only. The incumbent was not refit. Each file below had a checksum, and the checksum matched the bytes. The baseline LSTM also has a provenance manifest whose content hash and holdout-origin hash matched. None of these files is a phase110 content-addressed hit. A legacy array without a sidecar would have been left unscored.

| Store | Role | Check |
| --- | --- | --- |
| `broad_lgbm_holdout.npy` | Parent, broad | sha256 `adef34c1e25faf2bc85eaea373a64aa8d3dbcce337b66411d904361ed314260b` |
| `recent_lgbm_holdout.npy` | Parent, recent | sha256 `de4732b3a30c46205194414187fae54c8aa49f03e21c96d5421cb566cb14a903` |
| phase18 LSTM holdout cache | Ensemble member | content sha256 `924ee6148b0afba477c5e3138e0e7ccb3a08e80203740b4cf5f4e506ea7898d4` |
| `incumbent_holdout.npy` | Short-horizon LightGBM | sha256 `2a94de0ce632bd1f6213ad89183800f3a0d8abfa23915322d93f8a99ef7aeaec` |

The equal-weight ensemble is the stored parent blend averaged with the stored LSTM, weights 0.5/0.5. Reproduced path MAE is 27.4101 for that ensemble and 18.4492 for the short-horizon model. Both match the published leaderboard. Recomputing the unequal-path subtraction on these bytes returns 8.9155, with the 6-hour interval 8.4325 to 9.3789. That reproduction shows the bytes are the ones behind the line. It does not rehabilitate the line.

The target cache checksum and the origin-vector hash were checked before the holdout rows were indexed. Personal series and per-origin forecasts stay outside Git.

## Corrected pair

Shared steps are 5 and 11. A cell counts only when the outcome and both forecasts are finite. Positive improvement means the short-horizon model has the lower absolute error. The interval is the 6-hour elapsed-time block bootstrap, 400 draws, seed 42. Cell-weighted and origin-weighted means are both shown. Six-hour blocks are not treated as independent samples.

77,379 origins. 153,966 cells.

| Weighting | Short MAE | Ensemble MAE | Improvement | 6h low | 6h high |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cell | 18.4492 | 18.3737 | -0.0755 | | |
| Origin | 18.4785 | 18.4019 | -0.0765 | -0.1904 | 0.0480 |

The origin-weighted interval includes zero. On the shared horizon the short-horizon model is not ahead of the ensemble.

| Horizon | Step | n | Short MAE | Ensemble MAE | Improvement | 6h low | 6h high |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 min | 5 | 77,050 | 14.6075 | 14.6243 | 0.0168 | -0.0753 | 0.1174 |
| 60 min | 11 | 76,916 | 22.2976 | 22.1296 | -0.1680 | -0.3081 | -0.0281 |

The 30-minute interval includes zero. The 60-minute interval lies below zero, so on that step the ensemble has the lower error in the block interval. The published horizon columns in doc 36 are each model's own finite cells. The ensemble's own 30-minute MAE, 14.6815, is not the matched-cell figure 14.6243. The short-horizon 30- and 60-minute MAEs match the published cells because those cells are the ones the short model emits.

The short-horizon incumbent remains the short-horizon model because that was the adoption rule for the 30- and 60-minute forecast it emits. The 8.9155 line is not evidence that it beats the 48-step ensemble. The extended portfolio remains the equal-weight Phase 1.8 ensemble.
