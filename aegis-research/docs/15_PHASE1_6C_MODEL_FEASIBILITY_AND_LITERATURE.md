# Phase 1.6C — Model feasibility and literature

**Repository:** `XileForce/Trio`  
**Branch:** `aegis`  
**Reviewed baseline:** `e7b78a05375f59d3336ec051e341a24c2a91ceac`  
**Verification date:** 8 December 2026 (Pacific Time)  
**Scope:** Offline research selection only. No treatment use, no pump or dosing path, no claim that a published RMSE is an Aegis result.

This note decides which Tier A and Tier B models the `Ryans-Work-PC` training worker should actually run. The machine is an 8 GB RTX 4060, Python 3.12, PyTorch `2.11.0+cu128`, and a virtualenv that already pins `chronos-forecasting==3.0.0`. A model is a **Go** only when a real checkpoint or a real training API can be used there without replacing that pin and without pretending a randomly initialized network is a published foundation model.

Phase 1.5 incumbents, already measured on the owner’s holdout, stay the comparison point. They are not re-benchmarked here. On that protocol the LightGBM-only ensemble was about 14.6 mg/dL MAE at 30 minutes and about 22.2 mg/dL MAE at 60 minutes. Chronos-3 Mini was not fine-tuned. Those numbers are not a license to rank outside papers on the same scale.

## 1. Verdict

| Rank | Model | Role | Verdict for `Ryans-Work-PC` |
| --- | --- | --- | --- |
| 1 | Chronos-2 Small `autogluon/chronos-2-small` | Personalized fine-tune, with an untouched zero-shot control | **Go** |
| 2 | Chronos-3 Mini `amazon/chronos-3-mini` | Keep the pinned zero-shot incumbent | **Keep. Fine-tuning is No-Go** |
| 3 | Compact LSTM and compact PatchTST | From-scratch sequence models in the existing PyTorch env | **Go**, no external checkpoint |
| 4 | TimesFM 2.5 `google/timesfm-2.5-200m-pytorch` | Univariate zero-shot continuous forecast | **Conditional Go**, after an import smoke test that does not move `torch` or `chronos-forecasting` |
| 5 | Chronos-2 `amazon/chronos-2` (120M) | Optional desktop reference | **Later**, only if the 28M fine-tune is healthy and peak VRAM is measured |
| 6 | Crossformer (`Thinklab-SJTU/Crossformer`) | From-scratch multivariate forecaster | **Low-priority port.** No glucose checkpoint |
| 7 | CGM-LSM | Published glucose foundation model | **No-Go.** Weights are not available |
| 8 | GluFormer (Nature 2026) | Published CGM foundation model | **No-Go.** Official weights are not published, and the repo pins Torch 2.3.1 |
| 9 | Google GlucoFM | CGM representation model | **No-Go.** No official checkpoint. The published task is not this forecast |
| 10 | TimesFM 3.0 `google/timesfm-3.0-pytorch` | Newer general forecaster | **No-Go** for this project. Self-hosted weights are non-commercial |
| 11 | TimesFM 2.0 `google/timesfm-2.0-500m-pytorch` | Older general forecaster | **Skip.** 2.5 is the Apache-2.0 model to try |

Gate 1B is not decided here. A feasibility Go means the training worker may spend a bounded screen. It does not mean the model beat LightGBM.

## 2. Package rule

PyPI’s current `chronos-forecasting` release, checked 8 December 2026, is **3.0.0**. The GitHub default branch still reports `__version__ = "3.0.0"`. That release already contains Chronos-3 inference and Chronos-2 `fit`. Do not upgrade it, and do not install a second environment’s `requirements.txt` into this virtualenv.

These pins would break the working research env if installed in place:

| Source | Pin that must stay out of the Chronos env |
| --- | --- |
| `JHU-CDHAI/cgmlsm` | Torch 1.9, Hugging Face 4.44.2, and a private Welldoc dataset |
| `Guylu/GluFormer` | `torch==2.3.1` |
| `Thinklab-SJTU/Crossformer` | `torch==1.8.1`, Python 3.7.10 |
| TimesFM 2.5 XReg extra | JAX |
| TimesFM 3.0 weights | Non-commercial weight license, separate from the Apache-2.0 code |

`peft` is the one extra that Chronos-2 LoRA needs. In `chronos-forecasting` 3.0.0 it is declared as `peft>=0.18.1,<1` inside the `extras` extra. Install that package only, not the whole extra (the extra also pulls `fev`). If `peft` is missing, `finetune_mode="lora"` logs a warning and **falls back to full fine-tuning**. Treat that fallback as a failed LoRA run.

Personalized adapters and full fine-tunes stay under gitignored `aegis-research/models_local/`. Nothing personal is uploaded to Hugging Face.

## 3. Tier A

### 3.1 CGM-LSM — No-Go

Paper: [npj Health Systems, 10.1038/s44401-025-00039-y](https://www.nature.com/articles/s44401-025-00039-y). Code: [JHU-CDHAI/cgmlsm](https://github.com/JHU-CDHAI/cgmlsm), default branch inspected 8 December 2026. The repo has no `LICENSE`, no GitHub release, and no weight file. A Hugging Face search for `cgmlsm` returned no model. The pretrain script builds `CgmLsmLMHeadModel(config)` with a fresh config and calls `Trainer.train()` on a local disk dataset named `CgmLsm_WellDoc_ds0p10`. That dataset is not in the repository.

Training a randomly initialized GPT-2-shaped network on the owner’s glucose and calling it pretrained CGM-LSM is prohibited. The paper itself says patient-specific fine-tuning was not studied.

**What the paper actually is.** CGM-LSM is a decoder-only Transformer. The published config class uses GPT-2-small width: 12 layers, hidden size 768, 12 heads, 1024 positions. The executable tokenizer in `run_cgmlsm_pretrain.py` is a word-level vocabulary of `PAD`, `UNKNOWN`, `MASK`, seven `Other_*` tokens, and the integer strings `"10"` through `"400"`. The README also describes 288 time-of-day tokens and a 10–401 mg/dL range. Those time tokens are not added to the tokenizer in the pretrain script. Glucose is a categorical token. The loss is cross-entropy. Generation takes the previous 24 hours and emits the next token by argmax, one step at a time, out to 2 hours. It is not a quantile model and not a direct multi-horizon regressor.

**Data.** Pretraining uses de-identified Welldoc CGM, initially 21,215,912 records from 617 patients, reduced to 592 patients (291 type 1, 301 type 2). The results section counts 15,961,183 valid *instances*. An instance is one patient plus one timestamp that already has 288 CGM points in the prior 24 hours and 24 points in the next 2 hours. Those windows overlap, so the instance count is not 15.96 million independent readings. The abstract’s “1.6 million CGM records” does not match that results count. Both figures are reported here rather than averaged. OhioT1DM is an external benchmark: the paper says it was not used for pretraining or fine-tuning. After the same complete-window filter the authors count 12 type 1 patients and 58,414 instances (44,275 train, 4,925 validation, 9,214 test). The train split is for the baselines they fit on Ohio, not for CGM-LSM.

**The OhioT1DM rMSE of 9.02 / 15.90 / 26.88 mg/dL is not an Aegis score.** Those are the paper’s 30-minute, 60-minute, and 120-minute root mean square errors. They cannot be placed next to the Phase 1.5 MAE table:

- The population is 12 OhioT1DM adults, not this owner, and not the Trio-era controller regimes.
- A row exists only when both the 24-hour history and the 2-hour future are complete. Aegis scores scheduled cutoffs and counts missing input, unmatured outcomes, and abstention separately. Complete-case windows are an easier subset.
- Adjacent instances overlap. The paper does not report a block bootstrap or an embargo, so the effective sample size is smaller than 9,214 test instances. A temporal split without a 26-hour purge can also let a training window’s future sit inside a later test context. That is a protocol risk, not a proven leak.
- The forecast is an autoregressive argmax over 1 mg/dL bins. Aegis compares direct or jointly modeled continuous forecasts, with MAE as the primary endpoint. RMSE and MAE are not interchangeable, and a 6-step or 12-step token rollout is not a 30-minute or 60-minute direct model.
- Other Ohio protocols land much higher. A 2025 preprint (PMID 40463699) reports Crossformer at 15.6 mg/dL RMSE for 30 minutes on OhioT1DM. An ISAIMS 2025 paper reports LSTM at 18.37 ± 1.75 mg/dL RMSE for 30 minutes. The gap is the protocol, not a target for Aegis to beat.
- There is no wearable context, no probabilistic interval, and no personalized adapter.

**License and portability.** The article is CC BY-NC-ND 4.0. The code repository has no license. Welldoc data are not redistributable. Even if a weight file appeared, a 12-layer width-768 autoregressive decoder would be a desktop model until a separate export study said otherwise. No ONNX or Core ML artifact is published.

### 3.2 Chronos-2 Small — Go

The Hugging Face id is **`autogluon/chronos-2-small`**. There is no `amazon/chronos-2-small`. Checked live on 8 December 2026:

| Field | `autogluon/chronos-2-small` | Optional reference `amazon/chronos-2` |
| --- | --- | --- |
| Parameters | 27,934,624 | 119,477,664 |
| Weight file | 111,749,048 bytes, float32 | 477,930,472 bytes, float32 |
| Hub SHA | `ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a` | `29ec3766d36d6f73f0696f85560a422f50e8498c` |
| License | Apache-2.0, not gated | Apache-2.0, not gated |
| Context | 8,192 | 8,192 |
| Native one-pass horizon | 64 patches × 16 steps = 1,024 | same |
| Quantiles in `config.json` | 13 levels, 0.01 to 0.99 | 21 levels, 0.01 to 0.99 |
| Architecture | 6 layers, `d_model` 512, 8 heads | the 120M Chronos-2 checkpoint |

The family model card’s “21 quantiles” describes `amazon/chronos-2`, not the small checkpoint. Use the small config.

A 4-hour trajectory at 5 minutes is 48 steps, inside the 1,024-step native horizon. Context of 6 hours through 14 days fits in 8,192 steps. A 30-day context is 8,640 steps and does not fit. Do not report a 30-day Chronos-2 run as if the full context was consumed.

**Fine-tuning API.** `Chronos2Pipeline.fit` in `chronos-forecasting` 3.0.0, tag `v3.0.0`, is the supported interface. It copies the model, trains the copy, and returns a new pipeline. Signature:

```python
def fit(
    self,
    inputs,
    prediction_length: int,
    validation_inputs=None,
    finetune_mode: Literal["full", "lora"] = "full",
    lora_config=None,
    context_length: int | None = None,
    learning_rate: float = 1e-6,
    num_steps: int = 1000,
    batch_size: int = 256,
    output_dir=None,
    min_past: int | None = None,
    finetuned_ckpt_name: str = "finetuned-ckpt",
    callbacks=None,
    remove_printer_callback: bool = False,
    disable_data_parallel: bool = True,
    **extra_trainer_kwargs,
) -> Chronos2Pipeline
```

`inputs` uses the same forms as `predict`. For covariates, the docstring points at `chronos.chronos2.preprocess.from_data_frame` and `from_list_of_dicts`. `past_covariates` are 1-d arrays the same length as the history. `future_covariates` are length `prediction_length`, and their keys must be a subset of the past keys. Wearable series are past-only. They go in `past_covariates` and must not be copied into `future_covariates`. Known-future calendar terms are the only legitimate future covariates, and only when the time zone is known.

Default LoRA, used when `finetune_mode="lora"` and `lora_config` is omitted:

```python
LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=[
        "self_attention.q",
        "self_attention.v",
        "self_attention.k",
        "self_attention.o",
        "output_patch_embedding.output_layer",
    ],
)
```

The docstring recommends a higher learning rate for LoRA, with `1e-5` as the example. Full fine-tuning stays at the default `1e-6` until a dev sweep says otherwise. `predict(..., cross_learning=False)` is already the default on Chronos-2. Keep it false so one window cannot learn from another window in the batch.

**8 GB plan.** The trainer enables bf16 and TF32 when the GPU is compute capability 8 or higher. An RTX 4060 is 8.9, so those flags turn on. `batch_size` counts series, including covariate channels, not just glucose targets. The default of 256 at the default context (the checkpoint’s 8,192 if `context_length` is left as `None`) is not an 8 GB setting. Pass `context_length` and `batch_size` explicitly. Start with context 288, `prediction_length` 48, and `batch_size` 8, record `torch.cuda.max_memory_allocated`, then move to the 2,016-step context only if the smoke fits. The weight file itself is 112 MB. Full fine-tuning of 28 million parameters is the right first mode. LoRA is the second mode, with `peft` installed so it cannot silently fall back. The 120M checkpoint is a later reference, not the first job: its float32 file is 478 MB, and activations at long context are the thing that will run out of memory.

Public pretraining corpora listed on the card are `autogluon/chronos_datasets` and `Salesforce/GiftEvalPretrain`. The owner’s export is not in those corpora. Zero-shot error on this person is not public-benchmark contamination. It is also not evidence the model has seen this physiology.

**Runs worth doing, in order:** untouched zero-shot, full fine-tune on glucose only, LoRA on glucose only, the better of those two with causal wearable past covariates, then a LightGBM residual or ensemble only after the fine-tune has a dev result. Dev selection stays chronological. The holdout is not a training set.

### 3.3 Chronos-3 Mini — keep zero-shot, do not fine-tune

**`amazon/chronos-3-mini`** is the pinned incumbent.

| Field | Value |
| --- | --- |
| Parameters | 46,430,990, stored float16 |
| Weight file | 92,882,932 bytes |
| Hub revision | `5cb6b99d5bc3d8c2817dd54045e683835aba4746` |
| License | Apache-2.0, not gated |
| Context / horizon | 32,768 steps; 64 × 16 = 1,024-step native forecast |
| Quantiles | 103 levels from 0.001 to 0.999 |
| Card `last_modified` | 4 December 2026 |

The model card table says fine-tuning is “coming soon” for Chronos-3 and supported for Chronos-2. The installed code matches the card. In tag `v3.0.0`, `Chronos3Pipeline.fit` is:

```python
def fit(self, *args, **kwargs):
    raise NotImplementedError("Fine-tuning Chronos-3 is not supported")
```

There is no official PEFT path and no official full fine-tune. A homemade training loop around this class would not be “fine-tuned Chronos-3” in the sense Phase 1.6 asks for. Keep the untouched checkpoint as the zero-shot reference, including the existing contextual and ensemble runs. Inference covariates already work and were used in Phase 1.5. `cross_learning` must stay false there, because Chronos-3 defaults it to true.

The card’s training cutoff is 15 January 2025. fev-bench and TIME series were removed from training, including their train portions. Some GIFT-Eval train portions were included and the test portions were not. That decontamination statement is about those public benchmarks. It does not change the personal-data rule.

Mobile export of this checkpoint is already `MOBILE_EXPORT_BLOCKED` from Phase 1.5H. This note does not reopen that.

### 3.4 Compact LSTM and compact PatchTST — Go, from scratch

These are Tier A in the Phase 1.6C spec and do not depend on an outside checkpoint. Train them in the existing PyTorch 2.11 env: direct multi-horizon output, missingness indicators, no zero-fill for missing insulin or meals, and a compact width aimed at a later mobile path. The PMID 40463699 preprint is a reason to include PatchTST in the screen. It is not a pretrained PatchTST to download. Hyperparameters belong to the training worker’s chronological dev split, not to this note.

## 4. Tier B

### 4.1 Crossformer — low-priority port

[Thinklab-SJTU/Crossformer](https://github.com/Thinklab-SJTU/Crossformer) is the ICLR 2023 multivariate forecaster. The code license is Apache-2.0 (copyright 2023 Yunhao Zhang and Junchi Yan). It trains from scratch. The README ships no glucose checkpoint and no foundation-model weights. The architecture does forecast a continuous multivariate horizon: dimension-segment embedding, two-stage attention, and a hierarchical decoder that sums scale-wise forecasts. That is the right task family, unlike a classifier or a meal-response probe.

It is not a drop-in. The documented stack is Python 3.7.10 and Torch 1.8.1. Installing that requirements file in the Chronos env is a break. A small reimplementation (`d_model` 256, a few layers) would fit in 8 GB if someone ports it. It should not block Chronos-2, LSTM, or PatchTST. The Ohio RMSE of 15.6 mg/dL in PMID 40463699 is a from-scratch Crossformer trained on DCLP3, not a weight file in this repo.

### 4.2 Google GlucoFM — No-Go

[arXiv:2605.30865v2](https://arxiv.org/html/2605.30865v2) (25 August 2026, Google Research). GlucoFM is a dual-stream encoder. It aligns irregular CGM to a 24-hour grid, keeps an observation mask, and separates a slow glycemic trend from a short-term deviation. Pretraining is masked contextual latent prediction plus temporal dynamics prediction, on 109,066 hours from 477 subjects. The paper’s own size is 0.72 million trainable parameters and 1.18 million total during pretraining, because of an EMA target branch.

The published evaluation is subject-disjoint linear probing on seven phenotype tasks (diabetes risk, beta-cell dysfunction, insulin resistance), plus cross-dataset transfer and few-shot adaptation. A second use freezes the encoder and, together with recent CGM, meal nutrition, and subject context, predicts two-hour postprandial response: trajectory, incremental area, peak rise, and peak timing. That is meal-conditioned response prediction and metabolic classification. It is not a validated continuous multi-horizon forecast from causal CGM history alone, which is the Aegis task.

No official code or weight repository is linked from the paper HTML read for this audit. Hugging Face search for `glucofm` returned one repository, `eugenehp/glucofm-encoder`, a third-party feature-extraction upload under MIT. That is not the Google checkpoint and must not be loaded as GlucoFM. The model is small enough to revisit if Google releases weights. Until then there is nothing to fine-tune.

### 4.3 GluFormer — No-Go

The Nature paper is [10.1038/s41586-025-09925-9](https://www.nature.com/articles/s41586-025-09925-9) (Lutsker et al.). The official code is [Guylu/GluFormer](https://github.com/Guylu/GluFormer), Apache-2.0. The README describes a generative Transformer trained by next-token prediction on more than 10 million glucose measurements from 10,812 adults, mostly without diabetes, then applied to 19 external cohorts. The tasks the repo and the PubMed abstract actually emphasize are latent representations, diabetes and cardiovascular-risk stratification, long-horizon outcome ranking, imputation, synthetic 24-hour traces, and a diet-token extension for glycemic response to meals.

The README does not publish a checkpoint, a Hugging Face id, or a download. A Hugging Face search for `gluformer` returns community uploads, including `njeffrie/Gluformer` and `njeffrie/Gluformer-tiny`, tagged `arxiv:2209.04526`. That arXiv id is the earlier ICASSP Gluformer, not this Nature paper. Do not load those weights as the Nature model. A December 2026 medRxiv preprint (2026.11.28.26369190) states that the original GluFormer weights were unavailable and that the authors used a smaller retrained GluFormer-tiny. That sentence is someone else’s report, not a Weizmann release note. It agrees with the empty official repo.

The code that does exist pins `torch==2.3.1` and was developed on A40 or A100 GPUs. Installing it into the Chronos virtualenv would downgrade Torch. Training a new GluFormer from the Apache-2.0 code, on one person’s history, would not be the published foundation model.

### 4.4 TimesFM — Conditional Go for 2.5 only

Google’s current family, confirmed on the [timesfm README](https://github.com/google-research/timesfm) and the Hugging Face hub on 8 December 2026:

| Checkpoint | Params / file | License | Use here |
| --- | --- | --- | --- |
| `google/timesfm-2.0-500m-pytorch` | 500M class, Apache-2.0 | Apache-2.0 weights | Skip. Larger and shorter context than 2.5 |
| `google/timesfm-2.5-200m-pytorch` | 231,289,280 float32 params, file 1,850,366,368 bytes, SHA `1d952420fba87f3c6dee4f240de0f1a0fbc790e3` | Apache-2.0, not gated | **Conditional Go**, univariate zero-shot |
| `google/timesfm-2.5-200m-transformers` | Apache-2.0 | Apache-2.0 | Only if a separate LoRA smoke is worth it |
| `google/timesfm-3.0-pytorch` | Current flagship | Code Apache-2.0. **Weights: `timesfm-non-commercial-license-v1.0`** | **No-Go.** Self-hosted weights are non-commercial and non-production. Aegis is being built as optional research software inside Trio, so this license does not fit |

PyPI `timesfm` is at 3.0.2. Its core dependencies are `numpy`, `huggingface_hub`, and `safetensors`. The Torch extra is `torch>=2.0.0` and does not pin `transformers`. The 3.0.2 package still exports `TimesFM_2p5_200M_torch` when `timesfm[torch]` imports. It also exports the TimesFM 3 classes. Load the 2.5 class and the 2.5 repo id on purpose.

The README’s September 2025 notes give 2.5 a 16,384-step context, down from the 2.0 parameter count, plus a continuous quantile head. The hub example compiles with `max_context=1024` and `max_horizon=256` and calls `forecast`. For a 4-hour, 5-minute trajectory, set `max_horizon` to at least 48. The example’s `horizon=12` is a demo, not the Aegis horizon. `torch_compile=True` in that example can raise memory use. The first 8 GB smoke should pass `torch_compile=False`.

Covariates on 2.5 were added back as XReg, and the `xreg` extra depends on JAX. Do not install JAX into the Chronos env. TimesFM 3.0 is the version with native past-only and past-and-future covariates, and its weights are the non-commercial ones. So the 2.5 run is CGM-only. Wearable context stays a Chronos-2 experiment.

A LoRA example dated 9 April 2026 lives under `timesfm-forecasting/examples/finetuning/` and targets the Transformers checkpoint plus PEFT. It was not imported in this virtualenv. Full fine-tuning of 231 million float32 parameters is a poor fit for 8 GB: the weight file alone is 1.85 GB, and Adam state is several times the parameter bytes before activations. If a later screen fine-tunes 2.5, LoRA on the Transformers checkpoint is the only plausible path, in a throwaway env if the import moves `transformers`.

Inference of the 1.85 GB file can fit in 8 GB at a modest context. That is a forecast to measure, not a promise. Peak VRAM is part of the screen.

Commercial use of TimesFM 3.0 through BigQuery ML is a Google Cloud service. It is not an offline, local, no-upload path. Personal glucose does not go there.

## 5. Literature

None of these papers share Aegis’s protocol: one person, chronological purge and embargo, 5-minute endpoints at 30 and 60 minutes, MAE against the LightGBM-only ensemble, block bootstrap, missingness counted rather than deleted. A lower RMSE in a paper is not a better Aegis model. Clarke Error Grid zones and ISO 15197 meter tolerances are not evidence that a forecast is safe to use for treatment. Aegis does not use forecasts for treatment.

### 5.1 PMID 40463699 — transformer comparison, preprint

Karagoz, Breton, and El Fathi, arXiv preprint, posted through PubMed as PMID 40463699. Not a journal article. They compare point-wise, patch-wise, series-wise, and hybrid embeddings for multi-horizon glucose, with history up to one week and horizons up to 4 hours, using CGM, insulin, and meals. Train, validation, and test are an 80/10/10 split of DCLP3 (n = 112). OhioT1DM (n = 12) is an external test. On Ohio they report Crossformer at 15.6 mg/dL RMSE for 30 minutes, and PatchTST at 24.6, 36.1, and 46.5 mg/dL RMSE for 1, 2, and 4 hours. Patch models improved as the history grew, with the best history at one week.

Relevance: this is the clearest published reason to keep compact PatchTST, and a secondary reason to keep Crossformer on the bench. The limitation is the usual one. DCLP3 and Ohio are not this owner. The preprint does not release the trained weights. The Ohio numbers are still complete-cohort RMSEs, not a matched MAE against a gradient-boosted incumbent on a multi-year personal series.

### 5.2 ISAIMS 2025 — LSTM versus trees on a simulator and Ohio

Shen, [10.1145/3777577.3777710](https://dl.acm.org/doi/10.1145/3777577.3777710), published 14 January 2026, CC BY 4.0. The paper compares Ridge, Random Forest, LightGBM, LSTM, GRU, and a Transformer. The simulator is UVA/Padova T1DMS, three virtual adults, 360 days each, no sensor gaps, insulin timed with meals. The real set is described as six OhioT1DM adults on Medtronic Enlite pumps, official last-10-days test. The sequence task uses 60 minutes of history to predict 30 minutes ahead. On the simulator, LSTM RMSE is 7.42 ± 0.37 mg/dL. On Ohio, LSTM RMSE is 18.37 ± 1.75 mg/dL and LightGBM is 20.31 ± 2.10. The paper then treats an MAE of 12.8 mg/dL as meeting ISO 15197. ISO 15197 is a blood-glucose *meter* accuracy standard, not a forecast-safety standard and not a treatment-safety standard.

Other limits: the real cohort is six people while the citation is the 2020 twelve-person Ohio update. Missing insulin and meals are filled with zero. The horizon never leaves 30 minutes. Simulated RMSE near 7 mg/dL shows what a noiseless simulator allows, not what an on-body CGM allows. The useful residue for Aegis is narrower: a compact LSTM can beat a lightly featured tree on a short Ohio window, and a small Transformer trained from scratch on a few people does not. That does not displace the Phase 1.5 LightGBM result.

### 5.3 GluFormer — Nature 2026

[10.1038/s41586-025-09925-9](https://www.nature.com/articles/s41586-025-09925-9). Generative foundation model, next-token CGM, large mostly non-diabetic pretraining corpus, external cohorts across countries and devices. The official repository’s evaluation story is representation quality, diabetes progression, cardiovascular mortality over long follow-up, and meal-token response. Those endpoints answer a different question from “what is glucose at +30 and +60 minutes, versus LightGBM, on this person’s held-out weeks.” Section 4.3 records the missing weights and the Torch pin. No-Go stands.

### 5.4 JMIR Medical Informatics 2023 — network meta-analysis through 2022

Liu et al., [10.2196/47833](https://medinform.jmir.org/2023/1/e47833/), 46 studies, search through November 2022, PROSPERO CRD42022375250. Pooled mean RMSE was 18.88 (SD 19.71), 21.40 (SD 12.56), 21.27 (SD 5.17), and 30.01 (SD 7.23) mg/dL at 15, 30, 45, and 60 minutes. Neural networks ranked highest among the model classes they compared. Hypoglycemia prediction had a pooled positive likelihood ratio of 8.3 and a negative likelihood ratio of 0.31. The authors report statistically significant heterogeneity in every subgroup. A pooled mean with an SD of 19.71 mg/dL at 15 minutes is not a bar. The search also ends before Chronos, TimesFM 2.5, CGM-LSM, GlucoFM, and GluFormer.

### 5.5 JMIR 2026 — the heterogeneity result to keep

Yang et al., [10.2196/100653](https://www.jmir.org/2026/1/e100653), search through 12 April 2026, PROSPERO CRD420261366978. They separated continuous forecasting from binary event prediction. Of 270 included studies, 19 reports entered the quantitative pool. Pooled RMSE was 1.18 mmol/L (95% CI 1.01–1.34), about 21 mg/dL, and pooled MAE was 0.90 mmol/L (95% CI 0.78–1.02), about 16 mg/dL. Of 28 PROBAST assessments, 24 were high risk of bias. External validation was 4.0% of eligible studies, prospective evaluation 0.7%, calibration 4.8%. The authors’ conclusion is the one this project should use: the pooled numbers summarize a biased, heterogeneous literature and are not a deployable benchmark.

## 6. What the training worker should run

1. Leave `chronos-forecasting==3.0.0` and the pinned Chronos-3 Mini checkpoint untouched. Call `Chronos3Pipeline.fit` only if a future package actually implements it. On 3.0.0 it raises `NotImplementedError`.
2. Fine-tune `autogluon/chronos-2-small` with the `fit` signature in section 3.2. Glucose-only zero-shot, full fine-tune, and LoRA first. Then past-only wearable covariates. Record peak VRAM. Write adapters only under `models_local/`.
3. Train compact LSTM and compact PatchTST from scratch on the same causal tensors, direct 5-minute trajectories through 240 minutes where the screen budget allows. Primary comparison remains 30- and 60-minute MAE against the LightGBM-only ensemble.
4. Optionally smoke-test TimesFM 2.5 univariate zero-shot if, and only if, the resolver does not change Torch, Transformers, or `chronos-forecasting`. Do not download `google/timesfm-3.0-pytorch`.
5. Do not download, initialize, or label anything as pretrained CGM-LSM, pretrained GluFormer, or official GlucoFM.

## 7. Sources checked on 8 December 2026

- CGM-LSM paper and `JHU-CDHAI/cgmlsm` (`README.md`, `1-CGMLSM/run_cgmlsm_pretrain.py`, `code/pipeline/nn/cgmlsm/configuration_cgmlsm.py`, repo root listing, empty release list).
- Hugging Face model records and `config.json` for `autogluon/chronos-2-small`, `amazon/chronos-2`, `amazon/chronos-3-mini`, and the TimesFM ids above. Hub search for `cgmlsm`, `glucofm`, and `gluformer`.
- `amazon-science/chronos-forecasting` tag `v3.0.0`: `src/chronos/chronos2/pipeline.py` `fit` and `predict`, `src/chronos/chronos3/pipeline.py` `fit`, `pyproject.toml`, `src/chronos/__about__.py`. PyPI `chronos-forecasting` version 3.0.0.
- `google-research/timesfm` README and `pyproject.toml` at the default branch (package version 3.0.2), including the TimesFM 3.0 weight-license notice and the `TimesFM_2p5_200M_torch` export.
- GlucoFM arXiv HTML `2605.30865v2`. GluFormer README, `pyproject.toml`, `LICENSE`, and repo root. Crossformer `readme.md` and `LICENSE`.
- PMID 40463699, ACM 10.1145/3777577.3777710, Nature 10.1038/s41586-025-09925-9 via the official repository and PubMed record, JMIR 10.2196/47833, and JMIR 10.2196/100653.

## 8. Addendum, 8 December 2026 (Pacific Time)

Checked the same day, after the first version of this note. This section supplements sections 3.2, 3.3, and 6. It does not change the Chronos-3 fine-tuning block or the CGM-LSM, GluFormer, or Google GlucoFM No-Go.

### 8.1 GlucoFM-Bench is not Google GlucoFM

[arXiv:2606.06881v2](https://arxiv.org/abs/2606.06881) (25 November 2026, cs.LG, CC BY-NC-SA 4.0) is Lu, Liang, Pontius, Tang, and Prioleau, Dartmouth and Emory. The Google model in section 4.2 is a different paper, arXiv:2605.30865. Code: [Augmented-Health-Lab/GlucoseML_benchmark](https://github.com/Augmented-Health-Lab/GlucoseML_benchmark). Data: [glucofmbench/GlucoFM-Bench](https://huggingface.co/datasets/glucofmbench/GlucoFM-Bench). Personal glucose does not get uploaded there.

The benchmark compares eight architectures on 15 diabetes CGM datasets, 1,117 people, univariate glucose only. Protocols are zero-shot, few-shot (5% of the open-access training pool), and full-shot. The headline table uses a 12-hour context and scores the final step at 30 minutes. Appendix metrics also cover 15, 60, and 90 minutes. The supervised LSTM is the Martinsson et al. 2019 model. The full-shot training table lists batch 1024, Adam on negative log-likelihood, learning rate 10⁻³, a 1000-epoch cap, stride 12, and early stopping with patience 50. Foundation models in the comparison include Chronos-2 and TimesFM 2.5.

On that 30-minute, 12-hour protocol the paper reports:

- Full-shot overall RMSE: LSTM 17.97 mg/dL, Chronos-2 18.79 mg/dL (0.82 mg/dL higher). The abstract’s “4–21%” is the LSTM’s full-shot margin over TSFMs, not an Aegis skill number.
- Few-shot overall RMSE: Chronos-2 18.95 mg/dL. The abstract says the best zero-shot model is within 5% of the best full-shot supervised model.
- TimesFM overall RMSE moves from 18.75 in few-shot to 19.47 in full-shot. Moirai moves from 19.48 to 20.30. More fine-tuning made those two worse. The paper calls that early overfitting.
- A persistence baseline is cited at 22.25 mg/dL overall RMSE in the zero-shot discussion.

The authors’ own limits: no carbohydrate or insulin covariates, because most public sets do not record them cleanly; not every new foundation model is included; the study is a retrospective benchmark, not a clinical decision system. Clarke and Surveillance Error Grid numbers in the paper are not treatment safety, and they are not an Aegis endpoint.

For this project the useful residue is narrow. A compact supervised LSTM stays in the screen, because on a large pooled CGM corpus it beat fine-tuned general foundation models by a small margin at 30 minutes. That corpus is not this person, the metric is participant-level RMSE of one future step, and the inputs are CGM only. It does not predict that the LSTM will beat personalized Chronos-2 or the LightGBM-only ensemble here. It is a reason not to spend the 8 GB budget on a large fine-tune before the 28M Chronos-2 run and the compact LSTM exist.

### 8.2 Chronos-3 sizes

All five public Chronos-3 checkpoints exist, are ungated, and are Apache-2.0. Each `config.json` has context 32,768, patch 16, and `max_output_patches` 64, so one forward pass covers 1,024 steps. Each has 103 quantiles. Weights are float16. Hub records checked 8 December 2026:

| Repo | Hub SHA | Parameters | Weight file | Shape |
| --- | --- | ---: | ---: | --- |
| `amazon/chronos-3-tiny` | `2e83f1493447bff4ff28c9e810298afca3d52273` | 24,742,254 | 49,500,804 bytes | 4 layers, `d_model` 384, 8 heads |
| `amazon/chronos-3-mini` | `5cb6b99d5bc3d8c2817dd54045e683835aba4746` | 46,430,990 | 92,882,932 bytes | pinned incumbent |
| `amazon/chronos-3-small` | `807c03969daac1d7048aa2af2b7dadcee11d4747` | 155,645,134 | 311,325,628 bytes | 12 layers, `d_model` 768, 12 heads |
| `amazon/chronos-3-base` | `82143e8cca0640097599f53020829e66423e1f20` | 473,358,766 | 946,782,092 bytes | 24 layers, `d_model` 1024, 16 heads |
| `amazon/chronos-3-large` | `7145d9f8c5e26d06b13dd03a26cb3276e22be9f6` | 1,507,479,406 | 3,015,053,300 bytes | 36 layers, `d_model` 1536, 24 heads |

`Chronos3Pipeline.fit` is still `NotImplementedError` for every size. These are zero-shot inference options only.

`cross_learning` is one flag on that shared pipeline, default `True`. `False` forecasts each series with its own covariates alone. The docstring says that path is faster and somewhat less accurate, and that a `True` forecast depends on the other series in the batch and on `batch_size`. Text forces `False`. Pass `cross_learning=False` on every Chronos-3 size. Chronos-2 already defaults this flag to `False`.

This addendum did not run the checkpoints on an RTX 4060. The memory figures below are the weight-file size and the same count stored as float32 (4 bytes per parameter). Activations, a long context, and covariates sit on top of that, so peak VRAM is still a measurement the training worker has to record.

| Size | Float16 file | Float32 weight-resident | 8 GB inference |
| --- | ---: | ---: | --- |
| Tiny | 50 MB | 99 MB | Fits. Optional zero-shot control beside Mini |
| Mini | 93 MB | 186 MB | Already the incumbent |
| Small | 311 MB | 622 MB | Fits |
| Base | 947 MB | 1.89 GB | Weights fit. Run a short-context smoke and record peak memory before any 7-day or 30-day holdout |
| Large | 3.02 GB | 6.03 GB | **Deferred.** Weights alone, once upcast to float32, leave too little of an 8 GB card for activations |

### 8.3 Chronos-2 120M LoRA, and distillation under Apache-2.0

`amazon/chronos-2` is 12 layers, `d_model` 768, `d_kv` 64, `d_ff` 3072, 21 quantiles, float32 file 477,930,472 bytes. The LoRA targets are not special to the 28M checkpoint. `Chronos2Pipeline.fit` in tag `v3.0.0` uses the same default for every Chronos-2 model:

```python
LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=[
        "self_attention.q",
        "self_attention.v",
        "self_attention.k",
        "self_attention.o",
        "output_patch_embedding.output_layer",
    ],
)
```

Those names match the code. Each encoder block has `TimeSelfAttention` and `GroupSelfAttention`, and each attention module is an `MHA` whose `q`, `k`, `v`, and `o` are bias-free `Linear(768, 768)` (`inner_dim = 12 * 64`). `output_patch_embedding.output_layer` is `Linear(3072, 21 * 16)`. At `r=8` that is 1,179,648 attention parameters plus 27,264 head parameters, about 1.21 million trainable parameters, 1.0% of 119,477,664. The worker must still read the runtime count. PEFT’s log line is `Using LoRA. Number of trainable parameters: ..., total parameters: ...`.

If `peft` is not importable, `fit` warns and sets `finetune_mode` back to `"full"`. That fallback is a failed LoRA run. Assert it this way:

```python
import warnings
from peft import PeftModel

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    finetuned = pipeline.fit(inputs, prediction_length=48, finetune_mode="lora",
                             context_length=288, batch_size=8, learning_rate=1e-5)
if any("Falling back" in str(w.message) for w in caught):
    raise RuntimeError("LoRA fell back to full fine-tuning")
if not isinstance(finetuned.model, PeftModel):
    raise RuntimeError("no PEFT adapter attached")
trainable, total = finetuned.model.get_nb_trainable_parameters()
if trainable > 0.05 * total:
    raise RuntimeError(f"trainable {trainable} of {total}; expected a small adapter")
```

Start at context 288 and batch 8, then 2,016 only if the smoke fits. Optimizer state for about 1.21 million LoRA parameters is small next to the 478 MB base file. This note does not claim a measured peak on the 4060. Full fine-tuning of the 120M model is still not the first experiment. Bounded LoRA is allowed after the 28M Chronos-2 run, not instead of it.

Apache-2.0, as attached to `autogluon/chronos-2-small`, `amazon/chronos-2`, `amazon/chronos-3-tiny`, `amazon/chronos-3-mini`, `amazon/chronos-3-small`, `amazon/chronos-3-base`, `amazon/chronos-3-large`, and `google/timesfm-2.5-200m-pytorch`, grants the right to reproduce the work and to prepare derivative works. The license text has no non-commercial clause and no distillation ban. None of those hub repos has a `NOTICE` file. That includes `autogluon/chronos-2-small`, `amazon/chronos-2`, all five `amazon/chronos-3-*` checkpoints, and `google/timesfm-2.5-200m-pytorch`. Local offline training of a compact student on this machine, including training it on the teacher’s outputs, is not forbidden by that text. If a student, adapter, or copy of the teacher weights is redistributed, ship the Apache-2.0 license and keep the upstream copyright and attribution notices. A student that stays under `models_local/` should still record the teacher id, revision, and license in the private manifest. This is a reading of the license text, not a legal opinion. It does not cover `google/timesfm-3.0-pytorch`.
