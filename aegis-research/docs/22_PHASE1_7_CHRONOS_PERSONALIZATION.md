# Phase 1.7 Wave 2A Chronos personalization

Wave 2A personalizes Chronos-2 on the inspected development split and
rechecks Chronos-3 training support. It does not replace the Phase 1.3,
1.4, 1.5, or 1.6 freeze epochs, and it does not rewrite the Phase 1.5
Chronos-3 caches.

## Protocol

Absolute errors below use `previously_inspected_development` with split
`phase17_wave2a_stride6_ctx288`, window id `stratified_temporal_v1`, and
eligibility `phase17_wave2a_cgm_rows_ok`. The input is a CGM-only slice
locked at the forecast origin. These scores are not Phase 1.5, Phase 1.6,
or Wave 1 numbers, and they are not a future-observation result.

The selection metric is 60-minute MAE on 256 validation origins drawn
across the validation span. A paired 256-origin development slice is
reported beside it. Full development (14,233 windows) and holdout
(12,785 windows) forecasts were cached after that choice. Holdout did
not choose the checkpoint.

## What the library accepts

Pinned `chronos-forecasting==3.0.0`.

Chronos-2 `fit` supports `full` and `lora`. The library default learning
rate is `1e-6`; the LoRA recommendation is `1e-5`. The default step
budget is 1,000 and the default batch size is 256 series, counting
covariates. This screen kept the Phase 1.6 control settings: batch 4,
full learning rate `1e-6`, LoRA learning rate `1e-5`, and a 24-hour
(288-step) context, except for the context ladder below. `fit` does not
resume an optimizer state. This wave resumes by stage manifest and
config hash. A missing LoRA adapter that falls back to full fine-tuning
is a failure.

The Small checkpoint's context cap is 8,192 steps. Every length below
was fully consumed. Predict did not warn about truncation.

LoRA ranks were counted on a copy of Small, with alpha `2r` and the
library targets (`self_attention` q, k, v, o, and
`output_patch_embedding.output_layer`). Training used the library
default rank 8.

| Rank | Trainable | Total | Trainable share |
| --- | ---: | ---: | ---: |
| 4 (counted) | 205,632 | 28,140,256 | 0.73% |
| 8 (trained) | 411,264 | 28,345,888 | 1.45% |
| 16 (counted) | 822,528 | 28,757,152 | 2.86% |

Full fine-tuning of Small updates all 27,934,624 base parameters.
The 120M LoRA trained 1,206,912 of 120,684,576 parameters (1.00%).

## Splits and sampling

Stride-6 origins with a 24-hour context and a 4-hour horizon: 33,678 fit,
6,442 validation, 14,233 development, 12,785 holdout, after a 30-hour
purge between fit and validation. Samples are a reproducible linspace
across the whole pool, including both ends. Smaller size stages are
nested inside larger ones. No stage is the earliest contiguous segment.

Training draws batches uniformly from the staged pool for the requested
step count. One hundred steps at batch 4 is 400 draws. A larger pool
changes which windows can be drawn. It does not add steps.

Coverage uses the context window behind each origin. Independent days
are distinct day indexes of those origins. Overlap means the gap to a
neighbor is shorter than the context.

| Pool | Windows | Span days | Covered days | Origin days | Overlapping windows | Median gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit, all eligible | 33,678 | 771.51 | 719.94 | 719 | 33,678 | 30 min |
| LoRA/full, n=256 | 256 | 771.51 | 255.11 | 256 | 0 | 66 h |
| LoRA, n=1,024 | 1,024 | 771.51 | 716.65 | 715 | 1,024 | 16.5 h |
| LoRA, n=4,096 | 4,096 | 771.51 | 719.19 | 718 | 4,096 | 4 h |
| LoRA, n=16,384 | 16,384 | 771.51 | 719.86 | 719 | 16,384 | 60 min |
| Recent 90 days, n=256 | 256 | 90.00 | 91.00 | 91 | 256 | 8.5 h |
| Development eval, n=256 | 256 | 303.04 | 255.11 | 256 | 0 | 28 h |

The 256 validation origins are the same linspace rule on the 6,442
validation windows. The validation pool itself spans 136.36 days, covers
137.36 days, and has a 30-minute median gap.

Mean observed fraction inside the 24-hour context is 0.98 to 0.99.
The 256-window fit sample does not overlap because the gap between
selected origins is longer than 24 hours. From 1,024 windows up, every
selected window overlaps a neighbor.

## Dataset size, 100 LoRA steps

Validation 60-minute MAE. Promotion required a 0.25 mg/dL gain over the
previous size. None of the larger sizes cleared it, so the operating
size stayed 256 and the all-eligible fit (33,678 windows) was not run.

| Windows | Validation | Development (256) |
| ---: | ---: | ---: |
| 256 | 25.21 | 26.76 |
| 1,024 | 25.24 | 26.79 |
| 4,096 | 25.23 | 26.73 |
| 16,384 | 25.19 | 26.73 |

## Step budget, LoRA, 256 windows

The ladder continues only while validation improves by at least 0.25
mg/dL. Three hundred steps gained 0.23, so 1,000 and 3,000 were not run.
Every run finished its requested step count. The scored weights are the
best validation-loss checkpoint, not necessarily the last step.

| Steps | Validation | Development (256) | Stage seconds | Peak reserved MiB |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 25.21 | 26.76 | 7.4 | 320 |
| 300 | 24.98 | 26.37 | 15.8 | 320 |

## Mode comparison

Sixty-minute MAE. Weight updates are eligible to win. Calibration and
the per-horizon residual are fit on validation and scored on the
256-window development slice, so they have no validation number here.
The 14-day row is the paired 256-origin rescore of the checkpoint that
was trained at that context. Its in-run manifest had scored only the
64-window trainer slice (validation 26.84). That slice is not the
selection metric.

| Mode | Context | Validation | Development (256) |
| --- | ---: | ---: | ---: |
| Zero-shot Small | 288 | 25.35 | 26.95 |
| Personal calibration | 288 | fit set | 26.78 |
| Personal residual | 288 | fit set | 26.78 |
| LoRA, 256 windows, 100 steps | 288 | 25.21 | 26.76 |
| Full fine-tune, 256 windows, 100 steps | 288 | 24.81 | 25.84 |
| Full fine-tune, 256 windows, 300 steps | 288 | 25.08 | 25.88 |
| Recent 90-day LoRA, 256 windows, 300 steps | 288 | 25.02 | 26.55 |
| LoRA, 256 windows, 100 steps | 4,032 | 23.36 | 24.79 |
| 120M LoRA, 256 windows, 100 steps | 288 | 25.25 | 27.07 |

At 60 minutes the residual matches the single calibration bias, because
both are the median validation error at that step. Path MAE on the
256-window development slice is 35.12 zero-shot, 35.04 calibration,
35.12 residual, 32.92 for the 100-step full fine-tune, and 29.42 for
the 14-day LoRA.

The weight winner is the 14-day Small LoRA. Among 24-hour models, the
100-step full fine-tune of Small is best (validation 24.81).

## Context length

Zero-shot screen on 128 paired development origins. Each length was
fully consumed (cap 8,192). A length is promoted when it beats 24 hours
by at least 1 mg/dL. Fourteen days did, by 2.15, so one 100-step LoRA
was trained at that context. Batch size was 2 at 7 days and 14 days,
and 4 at the shorter lengths.

| Context | Steps | 60-minute MAE |
| --- | ---: | ---: |
| 12 h | 144 | 29.83 |
| 24 h | 288 | 27.63 |
| 48 h | 576 | 26.37 |
| 3 d | 864 | 26.28 |
| 7 d | 2,016 | 25.61 |
| 14 d | 4,032 | 25.48 |

## Chronos-2 120M

Profiled on one development window before any fine-tune. Bounded LoRA
was allowed because a 288-step forward at batch 1 reserved 480 MiB,
under the 6,500 MiB cap. A 10-step smoke on 32 windows reserved 1,228
MiB, under the 7,000 MiB training cap. The 100-step LoRA then used the
same peak. Full fine-tuning of 120M was not attempted.

| Probe | Peak allocated MiB | Peak reserved MiB | Time |
| --- | ---: | ---: | ---: |
| Forward, context 144, batch 1 | 465.42 | 480 | 0.25 s |
| Forward, context 288, batch 1 | 465.77 | 480 | 0.02 s |
| Forward, context 288, batch 2 | 465.77 | 480 | 0.02 s |
| LoRA, 256 windows, 100 steps | 1,208.14 | 1,228 | 28.1 s |

Device: NVIDIA GeForce RTX 4060, 8,188 MiB. The 120M LoRA does not beat
Small on the 256-window validation set (25.25 versus 24.81 for the
24-hour full fine-tune, and 23.36 for the 14-day LoRA).

## Chronos-3

`Chronos3Pipeline.fit` raises `NotImplementedError` with the message
"Fine-tuning Chronos-3 is not supported." No Chronos-3 weights were
loaded or trained. Base and Large stay unloaded: Phase 1.6 already
found that Chronos-3 Small did not beat Tiny by 1 mg/dL, so there is no
scaling hypothesis that would justify them.

## Full-split caches

Scored after selection. Same protocol, every eligible window. Sixty-minute
MAE.

| Checkpoint | Context | Development n=14,233 | Holdout n=12,785 |
| --- | ---: | ---: | ---: |
| Small zero-shot | 288 | 26.10 | 24.28 |
| Small full fine-tune, 256 / 100 | 288 | 25.27 | 23.68 |
| Small 14-day LoRA (winner) | 4,032 | 23.89 | 22.33 |
| 120M LoRA, 256 / 100 | 288 | 26.05 | 24.15 |

The 14-day forecasts consume 4,032 steps. Peak reserved memory for that
full-split predict was 172 MiB.

Private artifacts, not in git:

- `models_local/phase17_wave2a/runs/context_promotion_4032/finetuned-ckpt`
- `models_local/phase17_wave2a/runs/chronos2_small_full_n256_s100/finetuned-ckpt`
- `models_local/phase17_wave2a/runs/chronos2_120m_lora_n256_s100/finetuned-ckpt`
- content-addressed arrays under `data_local/cache/phase17_wave2a/`

Wave 3 can load the PEFT adapters with the pinned base revision plus
the adapter directory. The 24-hour full fine-tune is a complete
checkpoint directory.
