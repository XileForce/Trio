# Phase 1.9O–1.9P future evaluation, epochs, and portability

Offline observational research. The retained portfolio is the restored Phase 1.8 equal-weight ensemble. The feature-intelligence gate stays REJECT. This note does not authorize treatment, a phone export, or a merge into `main`.

The epoch was created at 8:42 AM Pacific on December 9, 2026 (`2026-12-09T16:42:36Z`). The implementation commit in the manifest is `20bad73f613ce09dd53d51615a6be7010a2c0c59`. The manifest SHA-256 is `938bf13e802ed0c4b0cdea12f30369b4e004240c936ea033b0af81ff1d75fbd1`. The content tree SHA-256 is `e71e848f40f200a69fe876849f62c5ed5b5d4354efd048592b9c803ff669cf2d`. The manifest lists 302 content files. Personalized weights stay under `aegis-research/models_local/`.

## Retained epoch

`models_local/phase19_baseline_epoch` is the executable Phase 1.8 portfolio:

`raw observations -> causal preprocessing -> 72-column features -> complete LightGBM parent graphs -> per-horizon parent blend -> contextual LSTM -> equal 0.5/0.5 blend -> stored floor calibration -> eligibility`

| Piece | Identity |
| --- | --- |
| Broad parent `graph.json` | `4d78b91185d5af97a63420db15587dea3bcd58fe9bb7a6a9774153d72aee483a` |
| Recent parent `graph.json` | `cfe2fc2751c6c98a990a90aba29efcc7b0e1bd7af568407f6f13aa732b5efa19` |
| LSTM file | `7da5f40d4bf7b68f3770961463e23c1c984fef03d3a2009066d9b043a84d5d23` |
| LSTM state | `82794ee97ea6984f8bb638a06bb64e14e6a574fbac678f1d4171294b664186cf` |
| Parent blend weights | `df43e4463c16ab62ce1d815b045c154fcd77761f9f138d70c70b05f8cf760a6c` |
| Equal-weight calibrator | `8e4c15bd3fecbeffd4f9844ee45a7241653f34a44f8351e2346e6ccd766e5e8e` |

`retained_portfolio` is true. `decision` is `RETAIN_EXISTING_FEATURE_SET`. `feature_gate` is `REJECT`. `prohibited_for_treatment` is true. `phone_export` is `NOT_PERFORMED`. `refit` is false. The applied calibration pad is the stored `floor` vector. Holdout rows were not a fit argument.

The enhanced graph is not this epoch. It is copied only to `models_local/phase19_rejected_challengers`, with `adopted` false, `selected_portfolio` false, and role `rejected_research_challenger`. That tree's content SHA-256 is `8aa903e52b9755028619d9e1701c99f44092ded2e2b2289ad51fbd5da2b3bacd`. There is no `phase19_candidate_epoch`.

Publication wrote a staging directory and renamed it into place. Prior epochs were content-hashed before the rename and again after it. The hashes did not change:

| Epoch | Content SHA-256 | Files |
| --- | --- | ---: |
| `data_local/freeze/phase15_epoch` | `1b6ef1482b1f03e80cd0a557c49a5d046c111435096528f433ed55adaaa707e7` | 21 |
| `data_local/freeze/phase16_epoch` | `aa01e41dbc62682afa735da006c44c597f63a53fdde8efa6c80d9290ec6071d4` | 4 |
| `data_local/freeze/phase17_epoch` | `ec7a866f1877d1b2fa9b8ed1e256a6e33f5e685fc9bd01c8704b198cf402df93` | 65 |
| `models_local/frozen_phase1_3` | `9dcff190bce0c8c248a4f8bc7b7199a1931a3baa23f0e052ddf75d8f53973529` | 19 |
| `models_local/epochs/phase1_4_selected_research_candidates` | `80d890e581236eeea1e48da46344d82a520b4c8197b768d53d7bad77a992c8f8` | 19 |
| `models_local/phase18_epoch` | `1af7d0191613ec901b653b077dd868545e78acbd9866d006dd983431c7cbfb2a` | 107 |

Phase 1.3 and Phase 1.4 are the last two rows. Phase 1.5 Chronos-3 caches were not opened for writing.

## Actual-model restoration

`verify_actual_restoration` ran one synthetic origin through the stored personalized weights. No replacement weights were fit. The source files and the epoch copies were both executed:

`raw -> causal preprocessing -> features -> independent, conditioned, and residual components -> parent blend -> LSTM -> 0.5/0.5 ensemble -> calibration`

Maximum absolute difference: **0.0 mg/dL**. `weight_class` is `actual_personalized`. `refit` is false.

Public tests use `synthetic_fixture_restoration` and `seal_synthetic_epoch`. Those fixtures are labeled `synthetic_engineering` and `distinguished_from_personalized`. They do not load the personalized checkpoint.

## Future evaluation

`ml_research.phase19.future_eval` classifies each record:

| Class | Rule |
| --- | --- |
| `synthetic_engineering` | The record is marked synthetic. It is never prospective evidence. |
| `previously_inspected_historical_replay` | The origin is at or before the last inspected boundary. |
| `post_freeze_replay` | The origin is after the boundary and the stored forecast was not recorded at or after the freeze, before its outcome. |
| `genuine_prospective` | The origin is after the boundary and the stored forecast was generated at or after the freeze and before the outcome. |

A mixed archive returns `reports_by_class`. Classes are not pooled. The score uses `stored_forecast` only. A `recomputed_point` is ignored. `replace_stored_forecast` raises. `collect_from_phone` raises. A second record with the same class and origin is excluded, so a duplicate cannot inflate the absolute-error sum or the record count.

With no archive, the sealed epoch returns `status=PROSPECTIVE_VALIDATION_PENDING`, `scored=false`, `n_eligible_future_observations=0`, `gate_1c_pass=false`, `phone_export=NOT_PERFORMED`, and `refit=false`. Eligible future observations are matured genuine-prospective records. None are on disk. Gate 1C is not a pass. A matured genuine record would still leave `gate_1c` at `PROSPECTIVE_VALIDATION_PENDING`.

Scored reports include horizon MAE, RMSE, and bias, trajectory error, interval coverage, width, and Winkler score, outcome coverage, abstention, missing outcomes, paired comparison, independent duration at a 6-hour gap, and a 6-hour time-aware interval.

## Section 19 portability

The retained mobile-candidate feature list is empty. No new features are ported. Families A–G, circadian, and wearable sleep stay out of the portable contract, including families B, C, D, and circadian that the development screen had retained and the holdout gate then rejected.

The portability baseline remains the existing context-288 contract from the Phase 2F merge: `lstm_typed_step_v1`, context 288, 19 channels plus 19 masks, packed width 38, horizon 48, 31,177 parameters. Context 144 stays rejected. The shared fixture `context288_lstm_contract_v1.json` matches byte for byte between the Python and Swift trees (545 bytes, SHA-256 `4004608cfcf0e3e0a19ae1c1d64887c4686cf70aa14a82d3143e9f8ce1940562`). The representative ensemble fixture is unchanged at `1a33b89783a11d660d22d7364ec87208ea388a7f0a6da3a38f566698a0770e40`.
