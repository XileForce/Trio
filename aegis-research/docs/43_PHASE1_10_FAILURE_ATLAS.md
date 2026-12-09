# Phase 1.10 Wave 3 failure atlas

Observational offline research. The frozen ensemble is not retrained. No rejected challenger is promoted. Calibration is not refit on the holdout. The feature decision stays `RETAIN_EXISTING_FEATURE_SET`. Rare events stay `INSUFFICIENT_EVIDENCE`. Gate 1C stays `PROSPECTIVE_VALIDATION_PENDING`. The retained contract is unchanged: LightGBM with 72 features, LSTM `lstm_typed_step_v1`, context 288, 19 channels plus 19 masks, packed width 38, 48 steps, 31,177 parameters, weights 0.5/0.5. Context 144 stays rejected.

Native Trio scenarios are not reconstructed and are not pooled with this historical replay. Nothing here is treatment advice.

## Inputs that were trusted

Legacy Wave 3 prediction arrays are checksum-verified file bytes. They are not phase110 content-addressed hits. A missing sidecar would not have been scored. The following digests matched their sidecars, and the published path MAEs reproduced to 0.0001 mg/dL:

| Array | Role | SHA-256 |
| --- | --- | --- |
| `broad_lgbm_holdout.npy` | Extended LightGBM parent, broad | `adef34c1e25faf2bc85eaea373a64aa8d3dbcce337b66411d904361ed314260b` |
| `recent_lgbm_holdout.npy` | Extended LightGBM parent, recent | `de4732b3a30c46205194414187fae54c8aa49f03e21c96d5421cb566cb14a903` |
| `incumbent_holdout.npy` | Short-horizon LightGBM | `2a94de0ce632bd1f6213ad89183800f3a0d8abfa23915322d93f8a99ef7aeaec` |
| Phase 1.8 LSTM content | Contextual LSTM | `924ee6148b0afba477c5e3138e0e7ccb3a08e80203740b4cf5f4e506ea7898d4` |
| `enhanced_lgbm_holdout.npy` | Enhanced LightGBM | `ee24dbbd3023ee5ec167ecdeabaf03130a07424703aa41ee5e7afbdcdbdb6712` |
| `b_contextual_holdout.npy` | Feature LSTM | `8842d748f9b80f647a601df152c5a62c2d13080691c2d75d2f43a86da7fa1ad4` |
| `hybrid_holdout.npy` | Hybrid LSTM median | `e43c63534caa27a041d8ef8a051a6615c20f64282e4581de002280138054b11e` |

The first four digests are the ones Wave 2 already matched. The LSTM provenance manifest also matched the holdout origin hash, and the target cache matched its origin hash. Reproduced full-holdout path MAE is 27.4101 for the equal-weight ensemble and 18.4492 for the short-horizon model.

The hybrid sidecar was trusted for a different reason. `load_checkpoint` checked the weight hash, the tabular names match the selected contract in order (125 columns), and a fresh forward pass on 128 holdout rows (64 Trio-era, 64 other) matched the stored median with maximum absolute difference 0 on CUDA. That is cache parity for those rows. It is still not a phase110 content-addressed hit.

The parent sequence map was read for the workout flag and the reference histories. Its Phase 1.8 coverage record names the file and a content hash. This wave did not rehash that multi-gigabyte map. The flag conclusion is the production rule, confirmed on the holdout read, and locked by synthetic cases.

Regime labels use the existing insulin-source rule. The Trio-era count is 3,128 origins, which matches the published slice. Every Trio insulin event in the processed table falls at or after the holdout boundary: 2,647 events, 0 before that boundary.

## Hybrid Trio-era verdict

Verdict: `engineering_defect`.

Published slice, reproduced from the arrays above. 3,128 origins. 148,036 finite cells.

| Forecast | Path MAE | Bias | p99 absolute error |
| --- | ---: | ---: | ---: |
| Equal-weight ensemble | 25.8941 | -2.4214 | 108.4025 |
| Feature LSTM | 25.9378 | -2.9127 | 104.3291 |
| Enhanced LightGBM + hybrid | 68.6858 | -3.2449 | 307.8872 |
| Hybrid LSTM | 106.9901 | -9.1729 | 519.1568 |

Outside that slice the hybrid path MAE is 28.6986. The feature LSTM and the ensemble stay near their full-holdout errors. Enhanced LightGBM alone, which reads the same table as trees rather than as z-scores, has Trio-era path MAE 26.8476 and stays inside about 75 to 335 mg/dL. The outcomes on this slice are predictable. The hybrid head is not failing because the glucose series became unpredictable.

`mins_since_last_carb` was fit as a constant sentinel. The hybrid sidecar stores center 999 and scale 1. The trainer floors a standard deviation below 1e-6 to 1, so a column that never varied in the fit is not dropped and is not left missing. The value 999 is the logged-absence sentinel, and the column is never NaN, so the missingness mask never turns on. A real minute count is then `(minutes - 999) / 1`.

On the Trio-era slice, 1,111 origins have a real minute count and hybrid path MAE 167.7595. The other 2,017 origins are the sentinel and have path MAE 72.9873. Elsewhere in the holdout, 430 origins with a real minute count have hybrid path MAE 164.9633, and the 74,280 sentinel origins have path MAE 27.9027. The same broken scale appears wherever a carbohydrate time was logged. It is common on the Trio-era slice (about 35.5 percent of origins) and rare elsewhere (about 0.6 percent), which is why the published Trio-era number looks like an era failure.

The residual Trio-era error on sentinel rows is the same class of input. Insulin-timing columns were absent on the fit, so their scales also collapsed to 1 with center 0. On sentinel Trio-era rows those columns are present about 93 percentage points more often than on other sentinel rows. `mins_since_last_bolus` is one of them. Populating a column the head only saw as missing is not a glucose-unit forecast.

Trio-era hybrid cells have mean 155.2 mg/dL and standard deviation 158.6. The minimum is -1003.5 and the maximum is 1092.9. About 10.4 percent are negative and about 1.3 percent exceed 600. The outcomes on the same cells run from 41 to 331. The feature LSTM and the ensemble on those cells stay inside a glucose range. Target denormalization is ordinary: center 163.21, scale 48.61. The explosion is in the tabular pack, not in a forgotten output scale.

Blanking the tabular input on the first 64 Trio-era origins, without changing weights, drops that probe's path MAE from 271.1071 to 34.3337. The stored probe matches the fresh forward pass. The sequence tower is not the source.

This wave does not claim a corrected scale would match the ensemble. That model was not trained. The stored hybrid forecasts are not a skill estimate.

### Artifacts the defect invalidates

- Hybrid LSTM point and quantile caches, including the wearables-hidden copies.
- `enhanced_lgbm_plus_hybrid` and `baseline_lgbm_plus_hybrid`, because they blend the hybrid member. The 68.6858 figure is that blend, not an independent ensemble failure.
- Calibrators fit on a hybrid-member forecast.

### Artifacts the defect does not invalidate

The equal-weight ensemble, the contextual LSTM, the extended LightGBM parent, the short-horizon LightGBM, the feature LSTM, enhanced LightGBM as a tree model, and `phase19_baseline_epoch`. Those forecasts were not produced by the collapsed tabular scale. Their holdout numbers above were reproduced and left in place. No incumbent input was changed.

## Workout flag

Verdict: the sequence flag is true on every holdout origin, and that is a definition defect. It does not invalidate the frozen scores, and the incumbent inputs were not changed.

On the holdout read, 77,838 of 77,838 origin steps have `workout_observed` above one half. Elapsed minutes are missing on every one of those steps. The flag is 1 because minutes since a completed workout are finite, which the production rule treats as observed. It is not an in-workout indicator. The earliest 5,000 eligible origins, before a workout is visible, have the flag at 0 with elapsed missing. That 0 is missing history. It is not coded as elapsed 0, and it is not inactivity.

The processed workout table has 448 rows. None end before they start. None have a negative availability time. 443 have availability after the end, and every row is marked `CONSERVATIVE_HISTORICAL_HEALTHKIT` with availability taken from `record_created_utc`. Two duration values disagree with end minus start by more than one minute. The median disagreement is under a hundredth of a minute. Thirty-two intervals overlap under start order; the production scan lets the later write replace elapsed. The table has no timezone column. Synthetic cases keep the workout on the UTC grid when the CGM offset changes.

Synthetic cases, all through the production builder, and none of them rewrite a stored sequence:

| Case | Result |
| --- | --- |
| None | Flag 0 and elapsed missing. Not elapsed 0. |
| Start and end | Elapsed is finite inside the interval. After the end the flag stays 1 and elapsed is missing. |
| Multiple and overlap | The later workout replaces elapsed on the overlap. |
| Stale | A workout that ended before the window keeps the flag on with elapsed missing. |
| Missing | Same as none. Missing is not inactivity. |
| Retrospective entry | Hidden until `available_utc`. After that, the flag turns on even though the bout has ended. |
| Future | A start after the cutoff does not enter the origin, even if availability is already past. |

Dependents of this channel definition: the contextual LSTM, the feature LSTM, and the hybrid sequence tower. Train and score used the same function, so the frozen ensemble's path MAE is not withdrawn. The channel still does not mean exercise. The exercise rows in the atlas use `exercise_mins_30m` greater than 0. On the holdout that column is either positive (12,161 origins) or missing (65,675). A recorded zero does not occur. The missing rows are not called rest.

## Failure atlas

The atlas is the frozen equal-weight ensemble on the checksum-verified holdout. Masks are prespecified outcome shapes, a recorded local hour decoded from the stored sine and cosine, recorded exercise minutes, wearable observation flags, whether a carbohydrate time is present in the feature, and the insulin coverage code. A rise is not read as a meal. The manual alcohol column is not used. No physiology is inferred. No treatment is recommended.

Path MAE is the cell mean. The interval is the origin-level path error, 6-hour elapsed-time blocks, 400 draws, seed 42. Six-hour blocks are not independent samples. Share is that group's fraction of the sum of origin path errors.

| Group | Origins | Path MAE | Bias | p99 | Share | 6h low | 6h high |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rapidly rising | 7,711 | 42.9311 | -32.2779 | 139.2924 | 0.1549 | 41.1443 | 44.7485 |
| Rapidly falling | 5,382 | 27.5865 | 9.1678 | 103.8671 | 0.0697 | 26.6942 | 28.8085 |
| Trend deceleration | 9,318 | 29.8081 | -7.7931 | 118.6041 | 0.1301 | 28.8735 | 30.7191 |
| Turning-point origins | 10,970 | 32.8733 | -13.3763 | 133.4665 | 0.1699 | 31.2042 | 35.1964 |
| Sustained elevation | 20,763 | 31.0581 | -17.8247 | 124.3077 | 0.3019 | 29.7677 | 32.6405 |
| Low glucose, first hour | 194 | 28.4268 | 11.3978 | 76.8077 | 0.0026 | 24.5135 | 31.8412 |
| Exercise minutes > 0 | 12,161 | 33.1096 | -11.0473 | 129.9655 | 0.1890 | 32.0194 | 34.3974 |
| Exercise minutes missing | 65,675 | 26.3546 | -4.2969 | 117.2214 | 0.8110 | 25.6805 | 27.0943 |
| Wearables all missing | 41,503 | 26.1467 | -3.4288 | 115.3609 | 0.5085 | 25.3993 | 26.9234 |
| Any wearable observed | 36,333 | 28.8560 | -7.5523 | 123.8019 | 0.4915 | 28.0580 | 29.7858 |
| Carbohydrate time present | 1,541 | 26.3190 | -0.4941 | 102.6582 | 0.0190 | 23.4452 | 29.3837 |
| Carbohydrate time absent | 76,295 | 27.4322 | -5.4503 | 119.9427 | 0.9810 | 26.7489 | 28.2606 |
| Insulin context complete | 3,838 | 24.9256 | 0.5780 | 95.6296 | 0.0447 | 22.8048 | 27.0130 |
| Insulin context partial | 340 | 25.9326 | -5.4346 | 120.8686 | 0.0041 | 19.2326 | 32.5436 |
| Insulin context unavailable | 73,658 | 27.5463 | -5.6599 | 120.3196 | 0.9512 | 26.9409 | 28.3376 |
| Local hour 00–06 | 19,498 | 19.1830 | 3.8195 | 75.8904 | 0.1750 | 18.4445 | 19.9295 |
| Local hour 06–12 | 19,456 | 28.9958 | -4.1241 | 124.1451 | 0.2643 | 28.0724 | 30.1938 |
| Local hour 12–18 | 19,403 | 31.4138 | -10.4800 | 128.8109 | 0.2866 | 30.3151 | 33.0249 |
| Local hour 18–24 | 19,479 | 30.1273 | -10.7177 | 122.5669 | 0.2740 | 28.5597 | 31.6618 |
| Loop era | 1,123 | 23.4078 | 6.8280 | 83.8013 | 0.0123 | 21.0919 | 26.2037 |
| Trio era | 3,128 | 25.8941 | -2.4214 | 108.4025 | 0.0380 | 22.7575 | 28.8053 |
| Unknown controller, G7 | 73,518 | 27.5503 | -5.6667 | 120.2615 | 0.9493 | 26.8073 | 28.3723 |

Mixed-controller insulin has 67 origins. Its 6-hour block interval is `INSUFFICIENT_DATA`. The point path MAE on those origins is 11.5298, and that count is too small to treat as a stable stratum.

Bias is forecast minus outcome. Rises are where the ensemble sits low (bias -32.3). The worst tenth of origins, by path error, holds 0.2465 of the summed absolute error. Their path MAE is 67.5983.

Horizon cells for the same ensemble:

| Minutes | n | MAE | RMSE | Bias | p99 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15 | 77,406 | 9.7257 | 13.5580 | -1.0827 | 44.3418 |
| 30 | 77,311 | 14.6815 | 19.9643 | -1.8397 | 62.7283 |
| 60 | 77,178 | 22.1810 | 29.6686 | -3.5445 | 91.1087 |
| 120 | 77,082 | 30.5380 | 40.4343 | -6.4008 | 118.9561 |
| 180 | 76,987 | 34.1610 | 44.8719 | -7.2066 | 131.7683 |
| 240 | 76,933 | 35.2463 | 46.2456 | -7.8092 | 135.0809 |

Slope error on 70,829 fully finite paths is 0.1861 mg/dL per minute. Path-minimum MAE is 20.8368 and path-maximum MAE is 30.7617. A turning point in this audit is a sign change of at least 10 mg/dL. That rule marks 10,970 outcome paths. The ensemble path contains such a reversal on so few origins that the intersection is 18. On those 18, the timing error is 71.3889 minutes and the value error is 44.0906 mg/dL. The forecast is smooth relative to the outcome's reversals. That is a description of the stored paths, not a prompt to treat.

Stored equal-weight intervals, not refit: 30-minute coverage 0.9057 at width 64.718 (n 77,311); 60-minute coverage 0.9030 at width 96.795 (n 77,178); simultaneous coverage 0.9049 (n 77,836). Raw path MAE 27.4101. The calibrated point MAE is 27.5344. Sixty-minute Winkler score 131.9509. Sixty-minute pinball 11.1105.

## Same-information references

Each reference sees the same holdout origins and only information available at the origin. The linear extrapolation is the existing damped line: last 15 minutes, damp 0.85 every 15 minutes. That damp was not fit here. The short-horizon model emits steps 5 and 11 only. Its path is not subtracted from a 48-step path. The 30-and-60-minute column is the shared pair of steps.

| Reference | 48-step MAE | 48-step bias | 6h low | 6h high | 30 and 60 min MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistence | 43.1357 | 0.1069 | 42.0772 | 44.3495 | 23.5155 |
| Prespecified linear extrapolation | 43.7899 | 0.1007 | 42.8694 | 44.9584 | 23.7830 |
| Extended LightGBM | 28.6078 | -4.1691 | 27.9535 | 29.3415 | 19.0865 |
| Contextual LSTM | 27.7808 | -6.5340 | 27.1144 | 28.5914 | 18.6993 |
| Frozen ensemble | 27.4101 | -5.3516 | 26.7441 | 28.1991 | 18.4280 |
| Short-horizon LightGBM | 18.4492 | -2.1229 | 18.0553 | 18.8648 | 18.4492 |

The short-horizon 6-hour interval is the origin mean of the two steps it emits (18.4785), not a 48-step path. Persistence beats the prespecified line on this holdout. The frozen ensemble remains the lowest 48-step error in the table. No native scenario forecast was added.

## What this wave does not do

The hybrid is not retrained and not promoted. The incumbent inputs are unchanged. `phase19_baseline_epoch` is unchanged. Wave 5 was not started. Pins were not changed. `Trio/`, `LoopKit/`, `TrioTests/`, and `.github/` were not edited.
