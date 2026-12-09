# Phase 1.7 ensembles, historical evaluation, and the research freeze

Wave 3 scores incumbent-inclusive ensembles, reconciles the Phase 1.6
low-glucose windows with independent episodes, reports matched cohort
coverage, applies the distillation gate, and seals a new `phase17_epoch`.
Phase 1.3, 1.4, 1.5, and `phase16_epoch` are unchanged. The Phase 1.5
Chronos-3 caches are unchanged. Nothing here is a treatment authorization.

## Protocol

Neural and LightGBM trajectory scores use `previously_inspected_development`
on `bounded_recent_60d_stride_6` (2,824 origins). Weights and the conformal
interval are fit on the development mask of that slice. The holdout mask
is scored after selection. It is not a weight-selection set.

That slice sits in the Phase 1.6 holdout calendar, but not on the Phase 1.6
stride lattice. Exact origin overlap is 0. The nearest cached origin is a
median of 668 seconds away, and 2,783 of 2,824 origins fall within 30
minutes. Development weights on this slice are not an independent replay of
the Phase 1.6 holdout. Phase 1.6 holdout scores were not used to choose
weights.

Historical Phase 1.6 numbers use `phase16_stride6_historical` (12,785
holdout origins). They are not subtracted from the bounded-slice errors.

Stride 6 is not exhaustive. There are 408,210 eligible stride-1 origins.
The bounded slice covers 2,824 of them (coverage 0.0069). The Phase 1.6
holdout covers 12,785 (coverage 0.0313). A measured contextual sequence
costs 0.219 seconds per origin, about 24.8 hours for every eligible origin.
Stride-1 feature construction for LightGBM was estimated at 1,520 seconds
from a 200-origin probe. Neural and Chronos finalists are therefore marked
sampled.

## Ensembles

All schemes below are fit on development rows only. The selected scheme is
the lowest development path MAE. Ties keep the earlier scheme name.

| Control | Scheme | Dev path MAE | Holdout path MAE |
| --- | --- | ---: | ---: |
| LightGBM only | equal | 30.8838 | 26.8343 |
| LightGBM + PatchTST | equal | 29.8906 | 27.4921 |
| LightGBM + LSTM | regularized | 29.3659 | 26.3126 |
| LightGBM + Chronos-2 14-day LoRA | regularized | 30.6446 | 26.7191 |
| LightGBM + Chronos-3 | not scored on this lattice |  |  |
| Diverse scored set (LightGBM, PatchTST, LSTM, Chronos-2) | regularized | 28.9399 | 26.3253 |

Chronos-2 14-day LoRA forecasts were not in the Phase 1.6 or Wave 2A caches
for these origins. The adapter was run on the 2,824 unmatched origins
(context 4,032). Chronos-3 mini remains on the Phase 1.6 lattice only
(model-specific coverage 0 there, 0 on the bounded slice). Common matched
coverage among the four models that have bounded forecasts is 2,824.
Common coverage that also requires Chronos-3 on the same origins is 0.

The retained portfolio is LightGBM + contextual LSTM, regularized weights
0.4918 and 0.5082. Development path MAE is 29.3659. Holdout path MAE is
26.3126. Holdout endpoints: 30 min 14.4181 (n=537), 60 min 21.9337
(n=534), 120 min 29.3836, 180 min 32.5342, 240 min 32.8693.

Components are added only when the development gain over the portfolio so
far clears a prespecified margin: 0.5 mg/dL for a neural model and 1.0
mg/dL for Chronos. Pairwise gains against LightGBM alone are not enough
once another model is already in.

| Added to | Component | Dev gain (mg/dL) | Margin | Kept |
| --- | --- | ---: | ---: | --- |
| LightGBM | LSTM | 1.5179 | 0.5 | yes |
| LightGBM + LSTM | PatchTST | 0.2229 | 0.5 | no |
| LightGBM + LSTM | Chronos-2 14-day LoRA | 0.2529 | 1.0 | no |

PatchTST does beat LightGBM alone by 0.9932 mg/dL. That gain collapses
once LSTM is present. The diverse blend's lower development MAE (28.9399)
does not override the margin.

Chronos-3 has no full development cache on a shared lattice, so no fitted
weight was estimated. The prespecified equal-weight blend on the Phase 1.6
holdout has 30-minute MAE 13.5494 and 60-minute MAE 21.3102 (n=12,785),
against LightGBM 13.8524 and 21.7551. The gains, 0.30 and 0.44 mg/dL, are
below the 1.0 mg/dL margin. Chronos-3 is not added.

The selected ensemble's 60-minute interval is a split-conformal pad fit on
the later development slice. Holdout coverage is 0.9251 (n=534), mean
width 107.2 mg/dL, Winkler score 130.9. The nominal target is 0.90.

## Rare events

The Phase 1.6 count of 32 positive low-glucose forecast windows matches an
independent recount. Those windows belong to 14 clustered episodes under
the established onset rule (merge 900 seconds, prior euglycemia 3,600
seconds, internal gap 1,800 seconds, threshold 70 mg/dL). Fifteen episodes
fall in the surrounding span, and 2 of the 32 windows do not meet an
episode. Episode count 14 clears the prespecified minimum of 10, so the
reconciliation is scored. Thresholds were not tuned.

On the 12,546 finite 60-minute windows, event counts for a predicted
minimum under 70 mg/dL:

| Model | Precision | Recall | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chronos-2 14-day LoRA | 0.5556 | 0.3125 | 10 | 8 | 22 |
| Chronos-3 mini | 0.6250 | 0.3125 | 10 | 6 | 22 |

Interval-minimum MAE is 13.01 (Chronos-2) and 13.20 (Chronos-3 mini).
Interval-maximum MAE is 15.02 and 15.69. The Phase 1.6 LightGBM incumbent
is finite at 30 and 60 minutes only, so the 12-step event table is
`INSUFFICIENT_EVIDENCE`. Its 60-minute absolute-error median is 16.62 and
the 95th percentile is 59.42 (n=12,785). The bounded holdout of the
selected ensemble has no positive low window, so its event counts stay
`INSUFFICIENT_EVIDENCE`.

## Matched cohorts

CGM-only is an input configuration. It is non-empty: the CGM-only LSTM and
PatchTST were scored on all 2,824 bounded origins. The Phase 1.6 complement
of wearable and insulin rows has size 0 and is not that cohort.

Sixty-minute MAE on the bounded slice, with block-72 skill against the
matched LightGBM contract:

| Cohort | n | Contextual LSTM MAE | Skill vs LightGBM (72) |
| --- | ---: | ---: | --- |
| Historical | 2,824 | 21.31 | -8.0% (-11.9, -5.0) |
| Trio-era | 521 | 23.02 | +0.2% (-7.7, +5.9) |
| Contextual inputs | 2,824 | 21.31 | same as historical |
| Insulin-observed | 720 | 22.77 | +1.3% (-3.7, +6.2) |
| CGM-only LSTM | 2,824 | 24.14 | -8.0% (-13.1, -4.3) |
| Missing context, LSTM re-inference | 2,824 | 28.15 | -42.6% (-52.3, -35.7) |
| Delayed context (30 min), LSTM | 2,824 | 24.73 | -25.2% (-29.9, -20.6) |

Contextual LightGBM on the same historical rows has 60-minute MAE 19.74.
The LSTM's historical skill interval is entirely negative. Trio-era and
insulin intervals cross zero.

Phase 1.6 holdout 60-minute MAE (n=12,785): LightGBM 21.7551, Chronos-2
14-day LoRA 22.3296, Chronos-3 mini 22.3409, Chronos-3 tiny 24.5513,
compact PatchTST 24.2446. Trio-era rows: 498. Insulin-observed rows: 694.
Contextual wearable rows: 12,785.

## Distillation

License eligibility now comes from verified model-card metadata at the
pinned revision. Chronos-2 small, Chronos-3 tiny, Chronos-3 mini, and the
14-day LoRA checkpoint are Apache-2.0 and eligible. An omitted card is
unverified, not silently dropped.

The gate still requires a 1.0 mg/dL improvement over both LightGBM and
compact PatchTST at 30 and 60 minutes, with the block-72 skill interval
above zero. Gap versus the worse of those two baselines:

| Teacher | 30 min | 60 min | Run |
| --- | ---: | ---: | --- |
| Chronos-2 14-day LoRA | +0.15 | -0.57 | no |
| Chronos-2 small full | -0.42 | -2.05 | no |
| Chronos-3 tiny | -0.31 | -2.80 | no |
| Chronos-3 mini | -0.41 | -0.59 | no |

No teacher cleared the gate. No student was fit.

## Freeze and prospective status

`phase17_epoch` is a new directory. It was sealed once for publication
after the sequential retention decision. It stores the synthetic
restoration models, copies of the neural finalists (weights and full
contracts), the contextual LightGBM ensemble weights, and SHA-256 hashes
of the LightGBM component files, the Chronos-2 adapter (config and
weights), and the Chronos-3 mini checkpoint. Configuration hashes cover
the restoration contract, the sequence channel list, and the retained
component list. The manifest records 64 internal files and 222 external
files, with no hash mismatches.

Restoration from the synthetic archive runs causal features, frozen neural
inference, frozen LightGBM inference, the trajectory, the ensemble, the
conformal interval, abstention, and matured-outcome scoring. Reload error
is 0. The neural forecast is not persistence. Matured 60-minute MAE on
the synthetic holdout is 10.86 (n=24).

Four statuses are separate:

| Question | Status |
| --- | --- |
| Engineering freeze | READY |
| Synthetic end-to-end evaluation | READY |
| Historical replay of already collected rows | AVAILABLE |
| Prospective evidence | `PROSPECTIVE_VALIDATION_PENDING` |

`n_post_freeze_cutoffs` is 0. Gate 1C is not PASS. An existing epoch is
not a prospective pass.

## What Cloud Track B should export

The selected research portfolio is:

- Contextual LightGBM multi-horizon ensemble. It stays in the portfolio.
- Contextual LSTM `lstm_typed_step_v1`, context 144, 19 typed channels
  packed to width 38, weight SHA-256
  `079825301b377b731b4f94d3ae6cc55c698c575ce011b362fa80ba5c3b5453a5`.
  Use the saved sidecar scales. Do not re-estimate them.

PatchTST, both CGM-only neural finalists, Chronos-2 14-day LoRA, and
Chronos-3 mini were scored and were not retained. They are not export
targets for the selected ensemble.
