# Phase 1.7 Wave 2B multivariate neural models and forecast objectives

Wave 2B trains typed LSTM and PatchTST graphs on the Wave 1 causal
sequence contract, screens capacity, runs a persistent Optuna study, and
compares forecast objectives. It does not replace the Phase 1.3, 1.4,
1.5, or 1.6 freeze epochs, and it does not rewrite the Phase 1.5
Chronos-3 caches or the Wave 1 artifacts.

## Protocol identity

Every number below is `previously_inspected_development` on
`bounded_recent_60d_stride_6` (2,824 origins, 61 distinct days, span
59.8 days). Train / development / holdout sizes are 1,626 / 535 / 543.
The inner fit uses 1,422 rows and the purged inner validation uses 144.
These absolute errors are not comparable with Phase 1.5, Phase 1.6, or
`genuine_future_observations`.

CGM-only and contextual are different input contracts
(`wave2b_matched_cgm_only` and `wave2b_matched_contextual`). A gap
between them is a paired MAE difference across contracts. It is not a
`LabeledAbsoluteError` subtraction. The reused Wave 1 LightGBM numbers
share the same origins and the same trajectory targets, and they use a
different eligibility id. They are a matched-origin reference.

Holdout was scored after each fit. It was not used to choose capacity,
hyperparameters, the loss, the normalization, the objective, or the
saved seed. Seed 42 is the saved finalist. Seeds 7 and 99 are a
robustness check.

## What changed in the sequence model

The published compact LSTM (60,048 parameters, 2 channels, hidden 64,
2 layers, context 96) and the explicit-matmul PatchTST control (109,296
parameters, context 288, patch 16, width 32, 2 layers) stay as
CGM-history controls. Those controls still place a missing glucose step
at 0 beside an observation mask of 0. They have no insulin channel.

The new typed graphs do not read a missing value as a numeric zero.
Each value channel has a learned missing embedding. Indicator channels
keep a real 0. An observed insulin or glucose zero stays on the value
path. Contextual PatchTST gives every channel its own patch projection
and a type embedding, then mixes channels with the same explicit matmul
attention used by the Phase 1.6 export graph. The glucose channel is
the fused token. Covariates are not averaged. `nn.MultiheadAttention`
and `nn.TransformerEncoder` are not used. Head count, patch count, and
channel count are Python integers.

The six-way screen uses the typed compact widths on both contracts,
plus the two export controls, plus the reused Wave 1 LightGBM
`independent_horizon` trajectories. Treatment channels stay out of this
screen. Insulin history that is not a complete stream remains missing.

## Capacity

Development path MAE is the mean absolute error, in mg/dL, over the
finite 5-minute steps. The 2M–5M tier was allowed only if the ~1M tier
beat the best smaller tier by at least 1.0 mg/dL on development. Both
families missed that bar, and the larger tier was not trained.

| Model | Params | Dev path | Holdout path |
| --- | ---: | ---: | ---: |
| Contextual LSTM, hidden 64, 2 layers | 64,457 | 31.596 | 27.492 |
| Contextual LSTM, hidden 128, 1 layer | 94,921 | 33.689 | 28.675 |
| Contextual LSTM, hidden 192, 2 layers | 487,881 | 32.837 | 28.919 |
| Contextual LSTM, hidden 288, 2 layers | 1,063,497 | 33.940 | 29.316 |
| Contextual PatchTST, width 32, 2 layers | 132,368 | 35.183 | 31.237 |
| Contextual PatchTST, width 64, 2 layers | 338,320 | 34.748 | 32.419 |
| Contextual PatchTST, width 128, 3 layers | 1,169,168 | 38.301 | 32.117 |
| CGM-only typed LSTM, hidden 64, 2 layers | 60,572 | 37.769 | 35.262 |
| CGM-only typed PatchTST, width 32, 2 layers | 123,248 | 35.954 | 33.956 |
| Export LSTM control | 60,048 | 37.493 | 33.452 |
| Export PatchTST control | 109,296 | 37.057 | 31.126 |

At the matched compact width, contextual inputs lower LSTM development
path MAE by 6.173 mg/dL (37.769 to 31.596). The same comparison for
PatchTST is 0.771 mg/dL (35.954 to 35.183), below the 1.0 mg/dL
context-gain mark. Wider networks did not improve development path MAE.
The ~1M LSTM is 2.344 mg/dL worse than the compact LSTM. The ~1M
PatchTST is 3.553 mg/dL worse than the width-64 PatchTST. Peak
allocated GPU memory on the 8 GB card stayed under 600 MB.

## Optuna

Each family has a persistent study of 24 trials
(`phase17_wave2b_v1_lstm`, `phase17_wave2b_v1_patchtst`) with a median
pruner, validation early stopping (30 epochs, patience 5), and
development path MAE as the objective. Loss and normalization stayed
fixed at pinball and z-score so the pruner compared one validation
scale. The search covered context length, width, depth, patch size,
learning rate, weight decay, dropout, and batch size. LSTM cells at
hidden 320 and 3 layers were pruned because the capacity gate was
closed. The LSTM study finished 13 complete and 11 pruned trials. The
PatchTST study finished 17 complete and 7 pruned trials.

| Family | Dev path | Holdout path | Chosen graph |
| --- | ---: | ---: | --- |
| LSTM | 29.923 | 28.031 | context 144, hidden 64, 1 layer, dropout 0, 31,177 parameters |
| PatchTST | 32.727 | 31.823 | context 96, width 64, 3 layers, 4 heads, patch 8, dropout 0.2, 323,024 parameters |

Both winners use pinball loss, z-score inputs, batch size 32, and seed
42. Paired probes on those graphs (MSE, Huber, robust scaling, and a
50-epoch budget) did not improve development path MAE. The longer
budget restored the same development score, so the 30-epoch cap was
not what stopped the selected weights.

The LSTM winner's training path MAE is 23.070 and its development path
MAE is 29.923 (gap 6.853). The PatchTST winner's gap is 10.795
(21.932 train, 32.727 development). Both are tagged overfitting. The
compact CGM-only LSTM transfer has a gap of 2.472 and a much higher
development path MAE (35.412), so that contract is limited by its
inputs. Extra width made the contextual development error worse, so
the shared-head error is not a lack of capacity.

## CGM-only versus contextual

Development and holdout path MAE, mg/dL. LightGBM is the reused Wave 1
`independent_horizon` model.

| Model | Contract | Dev path | Holdout path |
| --- | --- | ---: | ---: |
| Typed LSTM finalist | contextual | 29.923 | 28.031 |
| Typed LSTM finalist | CGM-only | 35.412 | 32.863 |
| Typed PatchTST finalist | contextual | 32.727 | 31.823 |
| Typed PatchTST finalist | CGM-only | 37.288 | 36.064 |
| LightGBM independent | contextual | 31.467 | 27.206 |
| LightGBM independent | CGM-only | 39.570 | 35.428 |
| Export LSTM | CGM history | 37.493 | 33.452 |
| Export PatchTST | CGM history | 37.057 | 31.126 |

Endpoint MAE for the saved shared absolute heads, mg/dL:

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
| LightGBM contextual | dev | 12.733 | 17.537 | 25.017 | 34.963 | 38.359 | 41.532 |
| LightGBM contextual | holdout | 10.329 | 15.684 | 22.552 | 31.819 | 33.162 | 32.128 |

Context helps the LSTM most after 60 minutes. At 15 minutes the
CGM-only LSTM finalist is slightly tighter on development (10.168
versus 11.948). From 120 minutes onward the contextual LSTM is ahead
by about 5 to 13 mg/dL. The tuned contextual LSTM also leads the tuned
contextual PatchTST at every reported horizon. Against the reused
LightGBM contextual model, the LSTM is ahead on the development path
(29.923 versus 31.467) and behind on the holdout path (28.031 versus
27.206). That holdout gap was not a selection input.

Seed 42 is the checkpoint that was saved. Extra seeds on the same
LSTM contextual graph scored 28.974 (seed 7) and 31.802 (seed 99) on
development. The PatchTST contextual seeds scored 35.066 and 33.807
against the saved 32.727. The saved weights were not replaced.

## Forecast objectives

Dedicated short heads emit only 15, 30, and 60 minutes. Dedicated
extended heads emit only 120, 180, and 240 minutes. Unemitted horizons
are `NOT_PROVIDED`. Full-trajectory MAE is reported only for heads that
emit all 48 steps. Delta heads predict the change from the last
observed glucose and are scored after adding that origin back, in
mg/dL. The objective grid uses pinball loss on the winning widths.
Horizon weights were fixed before the run: 2, 3, 3, 2, 2, and 2 at
15, 30, 60, 120, 180, and 240 minutes, and 1 on the other steps.

Contextual LSTM, development MAE:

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

Contextual PatchTST, development MAE:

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

A dedicated short delta LSTM is the best 15- and 30-minute development
head (9.156 and 14.857). It does not emit the later horizons. The
shared absolute LSTM remains the best full trajectory (29.923) and is
also tighter than the dedicated extended head at 120, 180, and 240
minutes. Prespecified horizon weights did not beat uniform pinball on
the full path. Delta targets help the short endpoints and raise the
long-horizon error inside a shared head.

## Saved finalists

Winning shared absolute weights, configs, and content-addressed
development and holdout predictions are under private `models_local/`
and `data_local/` paths (`phase17_wave2b`). They are not in Git.
Standardization was fit on the inner-fit rows only. The sidecar next
to each weight file records the tensor shapes and the channel schema
for a later ONNX or Core ML export.

| Finalist | Input tensor | Forecast tensor | Last state |
| --- | --- | --- | --- |
| Contextual LSTM | batch × 144 × 38 | batch × 48 × 3 | LSTM index 143 |
| CGM-only LSTM | batch × 144 × 8 | batch × 48 × 3 | LSTM index 143 |
| Contextual PatchTST | batch × 96 × 38 | batch × 48 × 3 | 12 patches, glucose token |
| CGM-only PatchTST | batch × 96 × 8 | batch × 48 × 3 | 12 patches, glucose token |

The feature width is two times the channel count: standardized values,
then the observation mask in the same order. Quantiles are 0.05, 0.50,
and 0.95, with a softplus gap around the median. Mixed precision was
bf16 after a one-batch check against fp32 (max absolute difference
0.0014).

## Runtime

Sequence construction dominated the wall clock (379 s of 718 s). The
capacity screen took 43 s, the two Optuna studies 162 s, and the
probes, objectives, seed checks, and CGM transfers 132 s. GPU fits
themselves were a few seconds each. The 2M–5M tier was not the
bottleneck, because it was not trained.
