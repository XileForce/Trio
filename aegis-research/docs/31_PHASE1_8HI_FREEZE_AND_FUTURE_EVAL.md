# Phase 1.8H–1.8J freeze and future evaluation

Wave 4 seals the selected research portfolio as a local epoch and adds an executable future-evaluation entry point. Personalized weights, channel statistics, and the inspected-history boundary stay under `aegis-research/models_local/`. This note publishes identities, hashes, and aggregate checks only.

The epoch is `phase18_epoch`, freeze version `phase1.8_v1`. It was created at 1:00:59 AM Pacific on December 9, 2026 (`2026-12-09T09:00:59Z`). The implementation commit recorded in the manifest is `888f0f323696ae7690591a2982966922cb10208b`. The manifest SHA-256 is `71ac2f31481b136aa7dc166d66b1596c102c7688e8756df833779dd748754fdd`. The epoch holds 106 content files plus that manifest, and 9 external hashes. Installed identities recorded with the freeze: Python 3.12.12, NumPy 2.5.5, LightGBM 4.7.0, PyTorch 2.11.0+cu128, scikit-learn 1.9.1. Those pins were read from the research environment. They were not upgraded for this wave.

`prohibited_for_treatment` is true. Gate 1C stays `PROSPECTIVE_VALIDATION_PENDING`.

## Selected portfolio

The retained portfolio is the Wave 3 equal-weight blend of the Wave 2 contextual LightGBM member and the Wave 2 contextual LSTM. Weights are 0.5 and 0.5. The scheme is `equal`. Weights were fixed on the calibration slice. This freeze does not refit them.

The LSTM checkpoint file SHA-256 is `7da5f40d4bf7b68f3770961463e23c1c984fef03d3a2009066d9b043a84d5d23`. The sidecar file SHA-256 is `c909e82a19206d9bc90a249b1ddf20ffcccab661db18a82b4d839f2f1d2fb86a`. The state-dict hash inside the sidecar is `82794ee97ea6984f8bb638a06bb64e14e6a574fbac678f1d4171294b664186cf`. The network is the typed contextual LSTM: hidden 64, one layer, context 288, horizon 48, 19 channels, dropout 0. Channel names match `CONTEXTUAL_CHANNELS`. Normalization is the stored sidecar center and scale. Restoration applies those stored values. It does not recompute them.

LightGBM features are the contextual masked matrix, width 72, contract `phase18_masked_feature_matrix_v1`. The first name is `bg_now` and the last is `manual_unknown_flag`. LSTM windows use `phase17_sequence_v1`.

Calibration is the copied `calibration48.json` (`420a13948adf67efc8ccd79e356170b78617600299a7651162861f0903e967f9`): per-horizon median residual offsets and `floor_pads` from the symmetric split-conformal absolute-residual pads at alpha 0.10. The reported interval uses the elementwise wider of the full-context pad and the wearables-hidden pad. Eligibility abstains on a non-finite point or interval, caps width at 160 mg/dL at 30 minutes and 220 mg/dL at 60 minutes, and does not treat missing insulin as zero. `historical_holdout_is_prospective` is false. Live alerts and live switching are off.

## What the epoch can execute

Wave 2 wrote independent-horizon boosters for the full-history stride-6 fit and the recent-60-day stride-1 fit. It wrote `complete.json` for the selected blend and stored the blend's `union_pred.npy`. Conditioned trees, residual trees, and the per-horizon blend coefficients were not written. Applying a recovered mean weight to the independent boosters would be a different model, so this freeze does not do that.

The executable LightGBM member is `independent_full_s6`: the 48 persisted full-history boosters. The recent-60-day independent set is frozen beside it with role `frozen_component_not_blended`. The scored blend is identified by its `complete.json` (`4bbcd73afaece53c406b52a8af697c2401973011255145ae4c7c90ae858752b4`) and by the external hashes of both `union_pred.npy` arrays. `regenerable_from_persisted_trees` is false.

A 32-row probe of independent booster output against the stored ensemble array, on the contextual feature cache, has maximum absolute difference 42.773 mg/dL (full stride 6) and 42.012 mg/dL (recent 60-day stride 1). That gap is the reason the executable graph is labeled `independent_full_s6`. It is not a claim that the scored blend was reconstructed.

The executable graph is:

`raw observations -> frozen preprocessing -> frozen independent full-history LightGBM -> frozen contextual LSTM -> equal 0.5/0.5 blend -> frozen offsets and floor pads -> eligibility`

Inference for the comparison is CPU float32. The CUDA bfloat16 path is not used for the agreement check.

## Restoration

`verify_actual_restoration` runs that graph twice on one synthetic origin: once from the epoch copies and once from the original local checkpoint files. Calibration, schema, and eligibility still come from the epoch. The maximum absolute difference on features, LightGBM output, LSTM output, the blended point, and both interval edges is 0.0 mg/dL. `refit` is false. No replacement weights were trained for this check.

Public CI keeps a separate synthetic engineering epoch. Those tests train tiny stand-in models, label them `synthetic_engineering`, and set `distinguished_from_personalized` true. They do not load the personalized checkpoint.

## Manifest contract

Verification rejects a missing mandatory field, a bad internal hash, an external hash that does not match the file, an unsafe path, ensemble weights other than 0.5/0.5 on the actual portfolio, a holdout used to fit, missing insulin treated as zero, live alerts, a prospective reading of the historical holdout, and `gate_1c_pass` true. The LSTM file hash and the sidecar channel list are part of that check.

Prior epochs were checked by content hash before publication and again after it. File count is recorded and is not the pass rule. A same-count, different-byte tree fails. All five passed, and their content hashes were unchanged by this publication:

| Epoch | Content SHA-256 | Files | Manifest entries checked |
| --- | --- | ---: | ---: |
| `data_local/freeze/phase15_epoch` | `1b6ef1482b1f03e80cd0a557c49a5d046c111435096528f433ed55adaaa707e7` | 21 | 0 |
| `data_local/freeze/phase16_epoch` | `aa01e41dbc62682afa735da006c44c597f63a53fdde8efa6c80d9290ec6071d4` | 4 | 5 |
| `data_local/freeze/phase17_epoch` | `ec7a866f1877d1b2fa9b8ed1e256a6e33f5e685fc9bd01c8704b198cf402df93` | 65 | 286 |
| `models_local/frozen_phase1_3` | `9dcff190bce0c8c248a4f8bc7b7199a1931a3baa23f0e052ddf75d8f53973529` | 19 | 0 |
| `models_local/epochs/phase1_4_selected_research_candidates` | `80d890e581236eeea1e48da46344d82a520b4c8197b768d53d7bad77a992c8f8` | 19 | 0 |

Phase 1.5 Chronos-3 caches were not opened for writing and were not content-hashed. Publication writes a staging directory and renames it onto `models_local/phase18_epoch` only after the manifest verifies.

The last inspected boundary is the stride-1 contextual lattice: context 288, horizon 48, 408210 parent origins, 77838 holdout origins. The ordered holdout-origin SHA-256 is `8d557220bcefa3b065f1182623e0d7e11b4c827d5cab32dc8cc739fa98d14ba6`. The private manifest also stores the last origin timestamp. That timestamp is not reprinted here.

## Future evaluation

`python -m ml_research.phase18.future_eval` reads the frozen epoch and an explicitly supplied local archive. It does not collect or export phone data. `collect_from_phone` raises. With no archive, the result is `mode=not_supplied`, `scored=false`, `n_post_freeze_cutoffs=0`, and `PROSPECTIVE_VALIDATION_PENDING`.

The four scored modes stay distinct:

| Mode | When it applies |
| --- | --- |
| `synthetic_engineering` | The archive or the epoch is labeled synthetic. It does not count as prospective evidence. |
| `historical_replay` | Every supplied origin is at or before the last inspected boundary. |
| `post_freeze_replay` | Origins fall after the boundary and no forecast was recorded before its outcome. |
| `genuine_prospective` | A forecast timestamp is at or after the freeze and before the outcome, on an origin after the boundary. |

Even a prerecorded future forecast leaves Gate 1C at `PROSPECTIVE_VALIDATION_PENDING` and `gate_1c_pass` false. Evaluation calls the frozen graph. It does not fit.

## Chronos follow-up

Phase 1.8J is `DEFERRED`. A fixed-compute versus longer-optimization comparison, across dataset sizes, against the 14-day LoRA and a zero-shot control, does not fit the remaining budget after the freeze, the restoration check, the Phase 2E merge, and the acceptance gates. Phase 1.7 already measured that ladder and the evidence was against further personalization spend. Chronos-3 fine-tuning was not attempted. Existing Chronos artifacts were not opened for writing.
