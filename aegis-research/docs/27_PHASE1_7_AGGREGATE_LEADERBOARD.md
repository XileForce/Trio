# Phase 1.7 aggregate research leaderboard

Scorecard for branch `aegis`. Each table names its protocol. A MAE in one table is not a delta against a MAE in another table. Personalized weights, per-window predictions, and caches are not in Git. The acceptance verdicts are in `26_PHASE1_7_AND_2D_FINAL_ACCEPTANCE_REPORT.md`.

Endpoint MAE is mg/dL. Path MAE is the mean absolute error over the finite 5-minute steps of a 48-step trajectory. `—` means the head does not emit that horizon.

## Status

| Item | Verdict |
| --- | --- |
| Retained portfolio | Contextual LightGBM multi-horizon ensemble + contextual typed LSTM |
| LightGBM | Kept |
| Short-horizon specialist | Contextual LSTM, short delta. Not the retained full-trajectory head |
| Extended-horizon portfolio | Retained ensemble at 120 and 180 minutes. Contextual LightGBM independent horizons at 240 minutes on the bounded holdout |
| Desktop foundation experiment | Chronos-2 Small 14-day LoRA. Not retained |
| Additional personalization | Not supported by the size, step, or distillation gates |
| Native Apple execution | `NATIVE_VALIDATION_REQUIRED` |
| Chronos mobile conversion | `MOBILE_EXPORT_BLOCKED` |
| Prospective evidence | `PROSPECTIVE_VALIDATION_PENDING`, `n_post_freeze_cutoffs = 0` |

## Phase 1.6 reference (`phase16_stride6_historical`)

Holdout n=12,785 at 30 and 60 minutes. This lattice is not the bounded 60-day slice. Frozen LightGBM has no 120-minute head. The Phase 1.5 Chronos-3 Mini cache ends at 120 minutes.

| Model | 30 | 60 | 120 | 180 | 240 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LightGBM-only ensemble | 13.85 | 21.76 | — | — | — |
| Chronos-2 Small 14-day LoRA |  | 22.33 |  |  |  |
| Chronos-3 Mini contextual | 14.26 | 22.34 | 31.90 | cache ends | cache ends |
| Chronos-2 Small full, 256 / 100, context 288 |  | 23.68 |  |  |  |
| Chronos-3 Tiny | 14.16 | 24.55 | 39.52 | 49.49 | 54.75 |
| Compact PatchTST | 15.90 | 24.24 | 33.61 | 38.06 | 38.73 |
| Compact LSTM | 17.03 | 25.80 | 37.14 | 43.25 | 45.44 |

The 14-day LoRA and the 24-hour full fine-tune 60-minute cells are the Wave 2A full-holdout caches on this same origin count. Their 30-minute cells are not reprinted here because the Wave 2A public table reports 60 minutes for those checkpoints. Trio-era n=498 and insulin-observed n=694 on the Phase 1.6 holdout. The Phase 1.6 wearable-and-insulin complement is empty. That empty mask is not the CGM-only input contract used in Phase 1.7.

Phase 1.6 60-minute MAE on the same 12,785 rows: LightGBM 21.7551, Chronos-2 14-day LoRA 22.3296, Chronos-3 Mini 22.3409, Chronos-3 Tiny 24.5513, compact PatchTST 24.2446. The rounded table above is the Phase 1.6 scorecard. These six-decimal cells are the same holdout, printed at the precision used when the 14-day cache was scored.

## Bounded slice (`bounded_recent_60d_stride_6`)

`previously_inspected_development`. 2,824 origins, 61 distinct days, span 59.8 days. Train / development / holdout 1,626 / 535 / 543. Holdout was not used to select. Coverage of the 408,210 stride-1 eligible origins is 0.0069.

### LightGBM, 48 direct steps

No interpolation. A horizon with no training rows stays missing. Ensemble weights are a development-only NNLS simplex.

Holdout MAE:

| Contract | Model | 15 | 30 | 60 | 120 | 180 | 240 | Path | Artifact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CGM-only | Independent horizons | 10.373 | 16.225 | 25.335 | 39.011 | 46.487 | 49.392 | 35.428 | ~5.3 MB |
| CGM-only | Horizon-conditioned | 15.132 | 18.833 | 26.552 | 38.883 | 45.041 | 46.674 | 35.454 | ~0.12 MB |
| CGM-only | Statistical residual | 8.725 | 15.169 | 25.200 | 38.671 | 45.288 | 46.367 | 34.380 | ~2.8 MB |
| CGM-only | Dev-weighted ensemble | 8.718 | 15.169 | 25.021 | 38.467 | 45.015 | 46.299 | 34.167 | ~8.2 MB |
| Contextual | Independent horizons | 10.329 | 15.684 | 22.552 | 31.819 | 33.162 | 32.128 | 27.206 | ~5.4 MB |
| Contextual | Horizon-conditioned | 16.755 | 19.038 | 24.870 | 31.164 | 33.577 | 35.799 | 28.942 | ~0.12 MB |
| Contextual | Statistical residual | 9.047 | 15.184 | 24.189 | 32.303 | 36.667 | 35.477 | 28.763 | ~2.8 MB |
| Contextual | Dev-weighted ensemble | 9.014 | 14.842 | 22.738 | 30.945 | 32.969 | 32.327 | 26.834 | ~8.4 MB |

Development path MAE, same origins, different split: CGM-only independent 39.570, contextual independent 31.467, contextual ensemble 30.8838.

Direct-head prediction is about 30 ms. Residual prediction is about 100–120 ms because those heads still fit three quantile boosters. The ensemble blend itself is under 1 ms.

### CGM-only versus contextual

Development and holdout path MAE. LightGBM is the reused independent-horizon model.

| Model | Contract | Params | Dev path | Holdout path |
| --- | --- | ---: | ---: | ---: |
| Typed LSTM finalist | contextual | 31,177 | 29.923 | 28.031 |
| Typed LSTM finalist | CGM-only | 27,292 | 35.412 | 32.863 |
| Typed PatchTST finalist | contextual | 323,024 | 32.727 | 31.823 |
| Typed PatchTST finalist | CGM-only | 312,464 | 37.288 | 36.064 |
| LightGBM independent | contextual |  | 31.467 | 27.206 |
| LightGBM independent | CGM-only |  | 39.570 | 35.428 |
| Export LSTM control | CGM history | 60,048 | 37.493 | 33.452 |
| Export PatchTST control | CGM history | 109,296 | 37.057 | 31.126 |

Saved shared-absolute endpoint MAE:

| Model | Split | 15 | 30 | 60 | 120 | 180 | 240 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM contextual | dev | 11.948 | 15.798 | 23.616 | 32.225 | 36.885 | 39.653 |
| LSTM contextual | holdout | 10.992 | 15.431 | 22.617 | 31.022 | 34.627 | 35.466 |
| LSTM CGM-only | dev | 10.168 | 14.822 | 23.523 | 37.009 | 47.130 | 52.800 |
| LSTM CGM-only | holdout | 9.843 | 15.508 | 24.571 | 36.546 | 42.340 | 44.119 |
| PatchTST contextual | dev | 14.261 | 19.274 | 26.016 | 36.089 | 39.416 | 41.599 |
| PatchTST contextual | holdout | 12.878 | 18.667 | 25.061 | 34.535 | 38.612 | 43.224 |
| PatchTST CGM-only | dev | 22.889 | 23.684 | 28.984 | 38.819 | 45.588 | 49.671 |
| PatchTST CGM-only | holdout | 20.637 | 23.947 | 28.958 | 38.803 | 44.384 | 44.858 |
| LightGBM contextual independent | dev | 12.733 | 17.537 | 25.017 | 34.963 | 38.359 | 41.532 |
| LightGBM contextual independent | holdout | 10.329 | 15.684 | 22.552 | 31.819 | 33.162 | 32.128 |

At 15 minutes the CGM-only LSTM finalist is slightly tighter on development (10.168 versus 11.948). From 120 minutes onward the contextual LSTM is ahead by about 5 to 13 mg/dL. The contextual LSTM leads the contextual PatchTST at every reported horizon. It leads LightGBM independent on the development path and trails it on the holdout path. Holdout was not a selector.

### Capacity

Development path MAE selects. The ~1M tier had to beat the best smaller tier by 1.0 mg/dL. Both families missed. The 2M–5M tier was not trained. Tag: capacity is not the limit.

| Model | Params | Dev path | Holdout path |
| --- | ---: | ---: | ---: |
| Contextual LSTM, hidden 64, 2 layers | 64,457 | 31.596 | 27.492 |
| Contextual LSTM, hidden 128, 1 layer | 94,921 | 33.689 | 28.675 |
| Contextual LSTM, hidden 192, 2 layers | 487,881 | 32.837 | 28.919 |
| Contextual LSTM, ~1M | 1,063,497 | 33.940 | 29.316 |
| Contextual PatchTST, width 32, 2 layers | 132,368 | 35.183 | 31.237 |
| Contextual PatchTST, width 64, 2 layers | 338,320 | 34.748 | 32.419 |
| Contextual PatchTST, ~1M | 1,169,168 | 38.301 | 32.117 |
| CGM-only typed LSTM, compact | 60,572 | 37.769 | 35.262 |
| CGM-only typed PatchTST, compact | 123,248 | 35.954 | 33.956 |

Matched compact context gap on development path (CGM-only minus contextual): LSTM +6.173, PatchTST +0.771.

Optuna, 24 trials per family, development path MAE as the returned value. LSTM finished 13 and pruned 11. PatchTST finished 17 and pruned 7. The winners are the saved finalists in the CGM-versus-contextual table (LSTM 31,177 parameters, context 144; PatchTST 323,024 parameters, context 96). Both are tagged overfitting (LSTM gap 6.853, PatchTST gap 10.795). MSE, Huber, robust scaling, and a 50-epoch budget did not improve the development path. Extra seeds were scored and did not replace seed 42.

### Objectives

Contextual LSTM, development. Short and extended rows score only the horizons they emit.

| Objective | Path | 15 | 30 | 60 | 120 | 180 | 240 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared absolute | 29.923 | 11.948 | 15.798 | 23.616 | 32.225 | 36.885 | 39.653 |
| Shared delta | 30.628 | 9.398 | 14.933 | 23.414 | 32.970 | 38.842 | 42.503 |
| Weighted absolute | 31.502 | 11.963 | 15.452 | 23.831 | 34.169 | 40.211 | 42.509 |
| Weighted delta | 30.930 | 9.544 | 15.590 | 23.271 | 33.877 | 40.191 | 42.575 |
| Short absolute | emitted only | 10.544 | 15.328 | 24.274 | — | — | — |
| Short delta | emitted only | 9.156 | 14.857 | 23.108 | — | — | — |
| Extended absolute | emitted only | — | — | — | 32.701 | 38.252 | 41.735 |
| Extended delta | emitted only | — | — | — | 36.326 | 42.424 | 45.253 |

Contextual PatchTST, development:

| Objective | Path | 15 | 30 | 60 | 120 | 180 | 240 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared absolute | 32.727 | 14.261 | 19.274 | 26.016 | 36.089 | 39.416 | 41.599 |
| Shared delta | 33.223 | 10.521 | 17.020 | 26.086 | 36.102 | 41.933 | 44.742 |
| Weighted absolute | 32.840 | 14.842 | 20.132 | 25.543 | 36.254 | 40.839 | 39.689 |
| Weighted delta | 34.252 | 11.261 | 16.636 | 27.136 | 36.924 | 44.031 | 45.389 |
| Short absolute | emitted only | 11.839 | 16.346 | 24.410 | — | — | — |
| Short delta | emitted only | 10.564 | 16.054 | 24.361 | — | — | — |
| Extended absolute | emitted only | — | — | — | 34.663 | 41.295 | 43.154 |
| Extended delta | emitted only | — | — | — | 35.643 | 42.730 | 42.654 |

Short delta is the best 15- and 30-minute LSTM head. Shared absolute is the best full trajectory and beats the dedicated extended head at 120, 180, and 240. Delta helps short endpoints and raises long-horizon error inside a shared head.

### Ensembles

Development path MAE is the selector.

| Control | Scheme | Dev path | Holdout path |
| --- | --- | ---: | ---: |
| LightGBM only | equal | 30.8838 | 26.8343 |
| LightGBM + PatchTST | equal | 29.8906 | 27.4921 |
| LightGBM + LSTM | regularized | 29.3659 | 26.3126 |
| LightGBM + Chronos-2 14-day LoRA | regularized | 30.6446 | 26.7191 |
| LightGBM + Chronos-3 | no shared lattice |  |  |
| Diverse scored set | regularized | 28.9399 | 26.3253 |

Sequential retention against a prespecified margin:

| Added to | Component | Dev gain | Margin | Kept |
| --- | --- | ---: | ---: | --- |
| LightGBM | LSTM | 1.5179 | 0.5 | yes |
| LightGBM + LSTM | PatchTST | 0.2229 | 0.5 | no |
| LightGBM + LSTM | Chronos-2 14-day LoRA | 0.2529 | 1.0 | no |

Retained weights: 0.491768 LightGBM, 0.508232 LSTM. Holdout endpoints 14.4181 / 21.9337 / 29.3836 / 32.5342 / 32.8693 at 30 / 60 / 120 / 180 / 240 minutes.

Leave-one-out of the diverse set, development path: drop PatchTST 29.113, drop LSTM 29.542, drop Chronos-2 29.143, full set 28.940.

Sixty-minute split-conformal interval on the retained ensemble: holdout coverage 0.9251, n=534, mean width 107.2, Winkler 130.9.

### Cohorts, 60-minute MAE

Block-72 skill versus the matched LightGBM contract. Negative skill means the model is worse than that LightGBM.

| Cohort | n | Model | MAE | Skill 72 |
| --- | ---: | --- | ---: | --- |
| Historical | 2,824 | contextual LSTM | 21.31 | -8.0% (-11.9, -5.0) |
| Trio-era | 521 | contextual LSTM | 23.02 | +0.2% (-7.7, +5.9) |
| Contextual inputs | 2,824 | contextual LSTM | 21.31 | same rows as historical |
| Insulin-observed | 720 | contextual LSTM | 22.77 | +1.3% (-3.7, +6.2) |
| CGM-only inputs | 2,824 | CGM-only LSTM | 24.14 | -8.0% (-13.1, -4.3) |
| Missing context | 2,824 | contextual LSTM, non-glucose channels masked | 28.15 | -42.6% (-52.3, -35.7) |
| Delayed input, 6 steps | 2,824 | contextual LSTM | 24.73 | -25.2% (-29.9, -20.6) |
| Historical | 2,824 | contextual PatchTST | 22.27 | -12.8% (-16.5, -8.7) |

Contextual LightGBM on the historical rows: 60-minute MAE 19.74 (n=2,783 finite). The LSTM historical skill interval is entirely negative. Trio-era and insulin intervals cross zero. Both input contracts are non-empty.

## Chronos-2 (`phase17_wave2a_stride6_ctx288`)

Selection metric: 60-minute MAE on 256 validation windows drawn across the validation span. Holdout did not choose the checkpoint. Samples are a linspace across the whole pool, nested, not the earliest contiguous segment.

### Learning curve, LoRA, 100 steps, context 288

Promotion margin 0.25 mg/dL. None cleared it.

| Windows | Validation | Development, n=256 |
| ---: | ---: | ---: |
| 256 | 25.21 | 26.76 |
| 1,024 | 25.24 | 26.79 |
| 4,096 | 25.23 | 26.73 |
| 16,384 | 25.19 | 26.73 |

### Step budget, LoRA, n=256, context 288

| Steps | Validation | Development, n=256 | Peak reserved |
| ---: | ---: | ---: | ---: |
| 100 | 25.21 | 26.76 | 320 MiB |
| 300 | 24.98 | 26.37 | 320 MiB |

### Modes

| Mode | Context | Validation | Development, n=256 |
| --- | ---: | ---: | ---: |
| Zero-shot Small | 288 | 25.35 | 26.95 |
| Personal calibration | 288 | fit set | 26.78 |
| Personal residual | 288 | fit set | 26.78 |
| LoRA, 256 / 100 | 288 | 25.21 | 26.76 |
| Full fine-tune, 256 / 100 | 288 | 24.81 | 25.84 |
| Full fine-tune, 256 / 300 | 288 | 25.08 | 25.88 |
| Recent 90-day LoRA, 256 / 300 | 288 | 25.02 | 26.55 |
| LoRA, 256 / 100 | 4,032 | 23.36 | 24.79 |
| 120M LoRA, 256 / 100 | 288 | 25.25 | 27.07 |

Path MAE on the 256-window development slice: zero-shot 35.12, calibration 35.04, residual 35.12, 100-step full fine-tune 32.92, 14-day LoRA 29.42.

### Context length, zero-shot, 128 paired development origins

Every length was fully consumed. Fourteen days beat 24 hours by 2.15 mg/dL, which cleared the 1.0 promotion threshold, so one LoRA was trained at 4,032 steps.

| Context | Steps | 60-minute MAE |
| --- | ---: | ---: |
| 12 h | 144 | 29.83 |
| 24 h | 288 | 27.63 |
| 48 h | 576 | 26.37 |
| 3 d | 864 | 26.28 |
| 7 d | 2,016 | 25.61 |
| 14 d | 4,032 | 25.48 |

### Full eligible windows, after selection

| Checkpoint | Context | Development n=14,233 | Holdout n=12,785 |
| --- | ---: | ---: | ---: |
| Small zero-shot | 288 | 26.10 | 24.28 |
| Small full, 256 / 100 | 288 | 25.27 | 23.68 |
| Small 14-day LoRA | 4,032 | 23.89 | 22.33 |
| 120M LoRA, 256 / 100 | 288 | 26.05 | 24.15 |

Trainable counts: Small LoRA rank 8 is 411,264 / 28,345,888. Full fine-tune updates 27,934,624 / 27,934,624. 120M LoRA is 1,206,912 / 120,684,576. Peak reserved memory: Small LoRA 320 MiB, Small full fine-tune 600 MiB, 14-day LoRA training 422 MiB, 120M LoRA 1,228 MiB on an 8,188 MiB RTX 4060. Full fine-tune of 120M was not attempted. Chronos-3 `fit` raises `NotImplementedError`. Base and Large were not loaded.

Coverage of the 256-window fit sample: span 771.51 days, 256 origin days, 0 overlapping windows, median gap 66 hours. From 1,024 windows up, every selected window overlaps a neighbor.

## Rare events

Phase 1.6 low-glucose windows: 32, matching the earlier report. Independent clustered episodes: 14. Episodes in the surrounding span: 15. Windows without a matching episode: 2. Onset unchanged (merge 900 s, prior euglycemia 3,600 s, internal gap 1,800 s, threshold 70 mg/dL). Thresholds were not tuned. Status `SCORED` because 14 is at least 10.

Predicted 60-minute minimum under 70, on 12,546 finite windows:

| Model | Precision | Recall | TP | FP | FN | Interval-min MAE | Interval-max MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chronos-2 14-day LoRA | 0.556 | 0.312 | 10 | 8 | 22 | 13.01 | 15.02 |
| Chronos-3 Mini | 0.625 | 0.312 | 10 | 6 | 22 | 13.20 | 15.69 |

Phase 1.6 LightGBM is finite only at 30 and 60 minutes, so the 12-step event table is `INSUFFICIENT_EVIDENCE`. Its 60-minute absolute-error distribution (n=12,785): MAE 21.755, median 16.62, 90th 47.14, 95th 59.42, 99th 87.69. The bounded holdout of the selected ensemble has 0 positive low windows, so those counts stay `INSUFFICIENT_EVIDENCE`.

## Distillation

Gap versus the worse of LightGBM and compact PatchTST. Positive would be the teacher ahead. The gate needs +1.0 at both 30 and 60 minutes.

| Teacher | 30 min | 60 min | License | Student |
| --- | ---: | ---: | --- | --- |
| Chronos-2 14-day LoRA | +0.15 | -0.57 | Apache-2.0 | not fit |
| Chronos-2 Small full | -0.42 | -2.05 | Apache-2.0 | not fit |
| Chronos-3 Tiny | -0.31 | -2.80 | Apache-2.0 | not fit |
| Chronos-3 Mini | -0.41 | -0.59 | Apache-2.0 | not fit |

## Native export and parity footprint

Synthetic weights and a synthetic archive. The published research checkpoint was not loaded for the ONNX measurement.

| Item | Value |
| --- | --- |
| Exported members | `lstm_typed_step_v1`, contextual LightGBM multi-horizon ensemble |
| Not exported | PatchTST, CGM-only LSTM, CGM-only PatchTST, Chronos-2 LoRA, Chronos-3 Mini |
| LSTM parameters | 31,177 |
| LSTM shapes | `batch × 144 × 38` to `batch × 48 × 3` |
| Synthetic weight SHA-256 | `0cf3db6e2401c2282473f664bae0d9a31a5d592adda976c9a4a642cb5d433cb5` |
| Published checkpoint SHA-256, not loaded | `079825301b377b731b4f94d3ae6cc55c698c575ce011b362fa80ba5c3b5453a5` |
| ONNX | opset 18, embedded 130,944 bytes, external package 131,588 bytes |
| ORT max abs, batch 1 and 2 | `1.192e-7` |
| Cold session / warm median | 0.004783 s / 0.000170 s |
| Core ML FP32 / FP16 packages | 145,120 / 78,486 bytes, not executed |
| Eager CPU FP16 max abs | `4.76e-4`. Not Core ML FP16 |
| Core ML and Apple execution | `NATIVE_VALIDATION_REQUIRED` |
| Chronos-2 Small and Chronos-3 Mini | `MOBILE_EXPORT_BLOCKED` |
| Raw-trajectory fixture | 2,381,880 bytes, SHA-256 `a8a8b4488cc96fc4c380c3262379ae65e606ddbfae537ee4ed9991e1f7abd46f` |
| Feature contract | `aegis.phase17_native_contextual.v1`, 13 columns |
| Research feature max abs, including the hidden 999 mg/dL row | 0 |
| Library evaluator versus JSON blend | `5.68e-14` |
| Swift feature gap / trajectory gap on the Linux run | 0 / 0 |

Research-venv pytest skips the LSTM conversion test with a reason that starts with `BLOCKED`. The export virtualenv, which was not this workstation's research environment, ran that conversion and recorded the ONNX and Core ML sizes above.
