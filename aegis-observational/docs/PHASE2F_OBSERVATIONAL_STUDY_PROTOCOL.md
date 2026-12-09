# Phase 2F Independent Observational Study Protocol

**Phase:** 2F section 20
**Protocol version:** `phase2f.independent_observational_study.v1`
**Repository:** XileForce/Trio
**Package:** `aegis-observational/`
**Operating mode:** Offline observational research only
**Installation authorization:** None

This protocol describes how a frozen research archive may be scored after outcomes mature. It does not authorize a live observer, an alert, a widget, a Live Activity, dosing advice, or a change to Trio's treatment execution. The demonstration archive is synthetic. Its results are not personal research evidence.

---

## 1. Purpose

Compare archived native Trio forecast scenarios with archived alternative forecasts, using only information that was available at the forecast origin, and only after the glucose outcome has matured. The comparison is descriptive. It is not a treatment effect and it is not a recommendation.

Two distinctions are fixed:

1. Native Trio scenarios `IOB`, `COB`, `UAM`, and `ZT` are different archived curves. They are not interchangeable, they are not averaged into one native error, and this protocol does not recompute insulin-on-board or carbohydrates-on-board.
2. A paired alternative forecast stored under the treatment that was actually observed is not a counterfactual outcome under a different treatment policy. Counterfactual records may be retained for identification. They are excluded from the observed-outcome score.

## 2. Frozen artifact identities

Every experimental forecast must name a frozen artifact and carry that artifact's identity digest. The digest is SHA-256 of the canonical descriptor text (one `key=value` line per identity field, trailing newline). It is not a personalized weight file and it is not a physiological coefficient.

The demonstration freezes two synthetic descriptors:

| Model | Artifact version | Identity SHA-256 |
|---|---|---|
| `frozen-contextual-lstm` | `context288-synthetic-v1` | `dc2c2e47b9cc6cf8c2cdec9fc06ed34ffd4f5a6f6c33ac87f90c47cba039452e` |
| `frozen-contextual-lgb` | `ensemble-synthetic-v1` | `9d4516da83f35bc8d8dab4fe7474982d07b2e322cc18132c428e413ab82c94a1` |

The LSTM descriptor is the Phase 1.8 selected contract: architecture `lstm_typed_step_v1`, context **288**, **19** channels, **19** observation masks, packed width **38**, horizon 48, **31,177** parameters, weights `synthetic`. Context 144 is the retired export and fails the contract gate (`export_contract`). The LightGBM descriptor is the representative lightweight ensemble family at 48 steps of 5 minutes. Neither digest is the published training checkpoint.

Analysis recomputes the descriptor digest and requires the forecast's `artifact_sha256`, feature-contract version, calibration version, and evaluation protocol to match the registry. A mismatch stops the run before any score is emitted (`artifact_identity_mismatch`).

## 3. Research consent

The archive must carry `research_consent` equal to `granted_for_observational_research_only`. Any other value, including `withdrawn`, stops the run (`consent_not_granted`) and emits no scores. Consent for observational research is not consent for treatment influence.

`treatment_influence_requested`, `dosing_advice_authorized`, and `alerts_authorized` must all be false. If any is true, the stop reason is `treatment_influence_requested`. `dosing_advice_emitted` on a finished report is false.

## 4. Native observational provenance

Native curves are copies of archived Trio forecasts. The provenance block must say:

- `source` = `archived_native_trio_forecast`
- `recomputation` = `prohibited`
- `scenarios_are_distinct` = true
- `iob_cob_uam_zt_are_not_interchangeable` = true
- a non-empty `software_version`

The demonstration uses `software_version` `synthetic-trio-0`. Each record carries all four scenarios. Availability is one of `available`, `unavailable`, or `expired`. An expired curve keeps its stored values in the forecast hash and contributes no scored points. An unavailable curve contributes no points. A missing scenario name fails the archive as malformed rather than being imputed.

## 5. Original forecast retention

Each record stores `forecast_sha256`, the SHA-256 of a canonical text of the native curves and the experimental curves only. Matured glucose is not part of that text. Analysis recomputes the digest and does not rewrite the forecast. A changed point without an updated digest stops the run (`forecast_mutated`). `original_forecasts_rewritten` on every report is false.

Linking a later outcome beside a forecast is allowed only as a separate field. Scoring reads that field. It does not replace the stored forecast.

## 6. Outcome maturity

`outcome_status` is `mature`, `immature`, or `missing`.

- `mature`: index-aligned to the record's `horizon_minutes`. The demonstration uses 5 and 10 minutes because the archive says so. The scorer does not assume a five-minute grid when the archive omitted one; a mature record whose glucose length differs from `horizon_minutes` is malformed.
- `immature`: the forecast is retained and checked, and the glucose values are not scored.
- `missing`: same retention rule, counted separately from immature.

The demonstration contains one mature complete origin, one mature short-context origin, one counterfactual origin, one immature origin, and one missing-outcome origin.

## 7. Native-versus-ML comparisons

Scores are mean absolute error in mg/dL on integer glucose, summed per scenario and per model version. Scenarios are not pooled (`native_scenarios_pooled` is false, `scenarios_blended` is false). Model versions are not blended. The reported scenario order is `IOB`, `COB`, `UAM`, `ZT`.

A native point is scored only when the record is not counterfactual, the outcome is mature, and that scenario's availability is `available`. An ML point is scored only when those conditions hold and the context window is complete (section 9). Common matured steps are the archive's aligned horizons. There is no nearest-neighbor time shift in this demonstration.

On the synthetic archive the locked results are:

| Series | Scored pairs | MAE (mg/dL) | Availability notes |
|---|---|---|---|
| IOB | 4 | 2.5 | 4 available among non-counterfactual records |
| COB | 2 | 9.5 | 1 available, 3 unavailable |
| UAM | 0 | none | 4 unavailable |
| ZT | 0 | none | 1 expired, 3 unavailable |
| `frozen-contextual-lstm` `context288-synthetic-v1` | 2 | 10 | Only the complete mature origin |
| `frozen-contextual-lgb` `ensemble-synthetic-v1` | 2 | 5 | Only the complete mature origin |

The counterfactual origin stores glucose 100 and forecasts of 50. Those values are not in the table. The immature origin stores glucose 80 against a forecast of 100 and is not in the table. The short-context origin scores native IOB (errors 0 and 0) and does not score either ML model, whose stored points are 90.

## 8. Prediction-time feature availability

`feature_availability_time` must be `prediction_time_only`, and `future_values_not_used_to_impute` must be true. Otherwise the run stops (`feature_availability`).

Each record lists observed step counts for the 19 contextual channels: glucose, its observation flag, glucose trend, minutes since the last glucose, heart rate, active energy, steps, sleep, workout elapsed time, time-of-day and day-of-week sines and cosines, and their observation flags. The analysis does not fill a missing channel from later glucose or from a population mean. An observed count above the record's observed context, or a missing channel name, stops the run.

## 9. Missing-context accounting

The selected LSTM context is 288 steps. `context_steps_required` must be 288.

- If `context_steps_observed` is less than 288, the record is `insufficient_context`. ML forecasts on that record are not scored. Native forecasts on a mature, non-counterfactual record are still scored, because they are archived Trio curves and do not depend on the LSTM window.
- Missing channel steps are counted inside the observed context only: for each channel, `context_steps_observed - observed_steps`. The unfilled tail beyond the observed context is the insufficient-context count, not a second missing-channel count.
- Sleep is the channel with zero observed steps in every demonstration record. That matches the known zero sleep-channel coverage. It is reported as `sleep_channel_zero_coverage` and as missing channel steps. It does not by itself drop an otherwise complete window, because the model contract carries an observation mask. The mask is not replaced with a zero glucose value.

The demonstration reports `insufficient_context_records` = 1 and `missing_channel_steps` = 1,252 (sleep gaps of 288, 100, 288, 288, and 288).

## 10. Paired observation versus counterfactual outcomes

The archive phrase must be `paired_alternative_forecast_under_trio_policy_not_counterfactual`. Replacing it with `counterfactual_treatment_effect` stops the run (`framing`).

Each record has `counterfactual_treatment_outcome` and `counts_as_observed_treatment_effect`. The second flag must be false. A record with `counterfactual_treatment_outcome` true is counted in `counterfactual_records_excluded` and is omitted from native and ML scores. `observational_versus_counterfactual_separated` is true. The protocol does not estimate what glucose would have been under a different insulin policy.

## 11. Resource limits

The archive declares `max_records` and `max_archive_bytes`. The analysis receives the archive's byte length from the caller. If the record count or the byte length exceeds the declared limit, the run stops (`resource_limit`) and emits no partial scores. The demonstration allows 32 records and 1,000,000 bytes. The synthetic file is 16,257 bytes and contains 5 records. A test sets `max_records` to 1 and expects the stop.

These limits are research-sandbox limits. They are not a device thermal or memory profile.

## 12. Research-data retention

The retention block must keep:

- `phi_deletion_required` = true
- `personal_export_allowed` = false
- `research_data_leaves_device` = false

Any other combination stops the run (`retention_policy`). The demonstration class is `synthetic_demonstration`. A synthetic file is not a personal export. Deletion of any future personal research archive remains required when the retention period ends. This protocol does not copy an archive off the machine that holds it.

## 13. Privacy

`contains_phi` must be false for a report to be produced. A true value stops the run (`privacy`) before scores, so a portable report does not carry glucose from a PHI-marked archive.

A synthetic archive must also set `not_personal_health_data` true. A non-synthetic archive must set it false. The opposite pairing stops as `privacy`. Synthetic results set `may_display_as_personal_evidence` false. `personal_use_authorized` is false on every report, including a non-synthetic archive that passes review. Personal use here would mean treating the score as a treatment input. That is outside the protocol.

## 14. Stopping criteria

The gate runs in this order. The first failure returns a report with `stopped` true, empty scenario and model tables, and zero scored pairs.

| Order | Condition | Stop reason |
|---|---|---|
| 1 | Schema or protocol version is not this document | `malformed` |
| 2 | `offline_read_only` is false | `not_offline` |
| 3 | `live_observer_connected` is true | `live_observer_connected` |
| 4 | Treatment influence, dosing advice, or alerts are authorized | `treatment_influence_requested` |
| 5 | Consent is not the observational grant | `consent_not_granted` |
| 6 | Framing is not the paired observational phrase, or a record claims an observed treatment effect | `framing` |
| 7 | PHI flag or synthetic/personal labeling is inconsistent | `privacy` |
| 8 | Retention allows export, device departure, or skips PHI deletion | `retention_policy` |
| 9 | A non-synthetic archive has no accepted independent review | `independent_review_required` |
| 10 | Record count or byte length exceeds the declared limit | `resource_limit` |
| 11 | The selected LSTM block is not context 288 / 19 / 19 / 38 / 31,177, or a record requires another context | `export_contract` |
| 12 | Native provenance allows recomputation or merges scenarios | `native_provenance` |
| 13 | Feature times are not prediction-time, or a channel count is impossible | `feature_availability` |
| 14 | A forecast's artifact identity is not in the frozen registry | `artifact_identity_mismatch` |
| 15 | A forecast digest does not match the stored curves | `forecast_mutated` |

Additional structural failures (duplicate ids, unknown scenario, mature glucose of the wrong length) stop as `malformed`.

## 15. Independent review

A non-synthetic archive is not scored unless `independent_review` is present and accepted, the reviewer role is `independent_methodologist`, the review id is non-empty, and `protocol_version` equals `phase2f.independent_observational_study.v1`. Otherwise the stop reason is `independent_review_required`.

The synthetic demonstration includes review id `synthetic-review-2f` so the workflow records an accepted review. That review does not authorize personal use, phone installation, or treatment influence. `independent_review_satisfied` is true only for that protocol match. A synthetic archive is still not personal evidence. Removing the review from a copy labeled non-synthetic stops the run. Leaving the review in place on that copy allows scoring and still sets `personal_use_authorized` false.

Independent review is required again before any future personal archive is scored. This demonstration does not replace that review.

## 16. Synthetic archive demonstration

The workflow is implemented twice and checked against one fixture:

- Swift: `ObservationalStudyAnalysis` in `aegis-observational/Sources/AegisObservationalCore/ObservationalStudy.swift`
- Python: `aegis-observational/scripts/observational_study_analysis.py`
- Fixture: `aegis-observational/Tests/Fixtures/observational_study_synthetic_v1.json` (`aegis.observational_study_demonstration.v1`)

`ObservationalStudyProtocolTests` (2 cases) and `test_phase2f_observational_study.py` (2 cases) both complete the happy path and the stop reasons above. Neither imports Trio, LoopKit, or a live observer. `live_observer_connected` on the fixture is false.

Records in the fixture:

| Record | Origin (UTC) | Context | Outcome | Role |
|---|---|---|---|---|
| `synthetic-complete` | 2024-06-01T12:00:00Z | 288 / 288 | mature | Scores native IOB and COB and both models |
| `synthetic-short-context` | 2024-06-01T18:00:00Z | 100 / 288 | mature | Scores native IOB only. ML abstains |
| `synthetic-counterfactual` | 2024-06-02T12:00:00Z | 288 / 288 | mature | Retained, excluded from scores |
| `synthetic-immature` | 2024-06-03T12:00:00Z | 288 / 288 | immature | Forecast retained, not scored |
| `synthetic-missing-outcome` | 2024-06-04T12:00:00Z | 288 / 288 | missing | Forecast retained, not scored |

## 17. What remains unauthorized

This protocol does not embed the package in Trio, install it on a phone, open the production store, reconstruct native IOB or COB, promote a model, or treat a counterfactual archive row as evidence about a different treatment. Apple execution of the context-288 graph remains `NATIVE_VALIDATION_REQUIRED` until `MLModel.predict` runs on a Mac, and a Mac result is still not an iPhone result.
