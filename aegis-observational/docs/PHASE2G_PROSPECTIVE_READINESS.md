# Phase 2G Prospective Readiness

**Protocol version:** `phase2g.shared_evidence.v1`
**Schema:** `aegis.evidence.v1`
**Repository:** XileForce/Trio
**Package:** `aegis-observational/`
**Operating mode:** Readiness review only
**Study:** Not started
**Gate 1C:** `PROSPECTIVE_VALIDATION_PENDING` (`gate_1c_pass` false)

This document says what would have to be true before a later observational archive could be scored. It does not enroll anyone, open a collection window, or treat the synthetic fixture as personal evidence. The Phase 2F study protocol remains the retrospective demonstration. This contract is the shared accept/reject gate for evidence rows. Passing a synthetic row does not pass Gate 1C.

---

## 1. Review

No independent review of a personal archive was requested or recorded. The Phase 2F rule still stands for any future non-synthetic archive: the reviewer role is `independent_methodologist`, the review id is non-empty, and the protocol version matches before scoring. This readiness note is not that review. `study_started` true is rejected as `study_not_authorized` and emits no scores. Every report from this contract sets `study_started` false.

## 2. Consent and withdrawal

`research_consent` must be `granted_for_observational_research_only`. The value `withdrawn` stops the archive as `consent_withdrawn` before any score. Any other value stops as `consent_not_granted`. Consent for observational scoring is not consent for treatment influence, dosing advice, or alerts. Withdrawal does not rewrite a stored forecast. It stops the report.

## 3. Frozen identities

The epoch descriptor is canonical text, one `key=value` line, trailing newline, in this key order: `architecture`, `channels`, `context_steps`, `epoch_id`, `horizon_steps`, `observation_masks`, `packed_width`, `parameters`, `step_minutes`, `weights`. The archive's `epoch_sha256` must be the SHA-256 of that text. Each record's `artifact_sha256` must equal it. The forecast digest is a separate SHA-256 of the forecast text. Outcome glucose is not part of the forecast text, so appending an outcome does not change the forecast identity. A digest is not a timestamp.

The accepted descriptor is:

| Field | Value |
|---|---|
| Architecture | `lstm_typed_step_v1` |
| Context | 288 |
| Channels | 19 |
| Observation masks | 19 |
| Packed width | 38 |
| Horizon steps | 48 |
| Parameters | 31,177 |
| Step | 5 minutes |
| Weights | `synthetic` |
| Epoch id | `phase2g-synthetic-lstm` |
| Epoch SHA-256 | `8eef5d1d33ab70ca8094d87a5810b328cde240b88271c53127a121f5ba4ad044` |

Context 144 stops as `export_contract` even when its own descriptor hash is internally consistent. Ensemble weights stay 0.5 / 0.5. This phase does not retune them and does not read a personalized weight file. `phase19_baseline_epoch` is untouched.

A wrong artifact digest or a forecast digest that does not match the stored curves stops as `artifact_identity_mismatch`. The first failure emits no scores.

## 4. Contemporaneous provenance

Every record carries `origin_utc`, `forecast_generated_utc`, `input_cutoff_utc`, `recording_utc`, and `target_utc`. Clocks are `YYYY-MM-DDTHH:MM:SSZ`. The input cutoff cannot be after the origin or after generation. Generation cannot precede the origin. Recording cannot precede generation. Each target must equal the origin plus the archive's horizon minute. A broken clock stops as `bad_time_order`.

Classification uses those clocks. It does not infer a class from a finite glucose value.

| Condition | Class |
|---|---|
| Origin at or before `last_inspected_origin_utc` | `previously_inspected_historical_replay` |
| Origin after that boundary, and generation before `freeze_utc` | `post_freeze_replay` |
| Outcome availability at or before generation | `post_freeze_replay` |
| Origin after the inspected boundary, generation at or after the freeze, and the outcome was not available at generation | `genuine_prospective` |

A stated class that disagrees with the clocks stops as `prospective_mechanics`. Generation before the outcome is available is not prospective. The required delay policy is `score_only_after_outcome_available_strictly_after_generation`. The synthetic fixture uses freeze `2024-06-01T00:00:00Z` and last inspected origin `2024-05-15T00:00:00Z`. Those instants are demonstration clocks, not a study window.

## 5. Local storage

The contract reads an archive that the caller already has. It does not collect from a phone (`collect_from_phone` true stops as `phone_collection_refused`) and it does not attach a live observer. `max_records` and `max_archive_bytes` are declared on the archive. Exceeding either stops as `resource_limit` with an empty score. The demonstration limit is 32 records and 1,000,000 bytes. The case `resource_limits` sets `max_records` to 1 and holds two records.

These limits are sandbox limits. They are not a device thermal or memory profile, and file protection on iOS was not executed.

## 6. Maturity

`outcome_status` is `mature`, `partial`, or `missing`.

- `mature`: every horizon cell has an integer glucose, and `outcome_available_utc` is at or after the last target.
- `partial`: a prefix of cells is present and the rest are null. Availability is at or after the last present target and strictly before the first missing target, and strictly after generation.
- `missing`: every cell is null and availability is null. The forecast is retained and not scored.

A cell is scored only when the forecast availability is `available`, the outcome time is strictly after generation, the cell is not abstaining, and the outcome value is present. Expired availability keeps the forecast hash and contributes no scored cells.

## 7. Metrics

Scored error is the absolute difference of integer mg/dL point and outcome. The report gives `absolute_error_sum` and `scored_cells` for the archive and again per record class. Classes are not pooled. A two-step grid is not compared with a 48-step grid: every record in one archive must use that archive's `horizon_minutes`. The model output width remains 48. The fixture's scored grid is 5 and 10 minutes, the same length on every row in a case.

Abstaining cells are excluded from the error sum and counted in `abstained_cells`. Identical canonical ids with the same forecast digest and the same outcome payload are deduped to the first copy. Conflicting copies are quarantined. The contract does not keep the first conflict. Quarantined rows are not scored.

The synthetic prospective case scores two cells with absolute error sum 6. That number is a fixture lock. It is not a prospective performance claim. `gate_1c_pass` is false on that case and on every other case.

## 8. Duration

A later analysis that is actually prospective would have to report origins, eligible origins, matured targets, distinct days, gaps, and contiguous coverage, and it would have to keep elapsed-time dependence explicit. Six-hour segments are not independent samples. This fixture does not do that. Each case is a few synthetic rows on a constructed clock. No effective sample size is claimed, and no autocorrelation estimate is offered, because there is no study series to estimate.

## 9. Missing data

Missing outcomes are counted and retained. Partial outcomes score only the matured prefix. A hole in the middle of a partial outcome is `bad_time_order`, not an imputation. Abstain flags are not replaced with a glucose value. Null interval bounds are allowed on an abstaining cell only when both bounds are null. A non-abstaining cell with a missing or inverted bound stops as `corrupted_intervals` (`q05 <= point <= q95`, and both bounds inside 1 through 900 mg/dL). Missing context is not filled from later glucose. Context 144 is not accepted as a shorter substitute for context 288.

## 10. Stopping

The first failure returns `accepted` false, `stop_reason` set, and zero scored cells. Later gates do not run.

| Order | Condition | Stop reason |
|---|---|---|
| 1 | Schema, contract version, or units are not this document | `malformed` |
| 2 | `study_started` is true | `study_not_authorized` |
| 3 | `collect_from_phone` is true | `phone_collection_refused` |
| 4 | `live_observer_connected` is true | `live_observer_connected` |
| 5 | PHI is set, or a synthetic archive is labeled as personal data | `privacy` |
| 6 | The archive is not synthetic | `personal_evidence_refused` |
| 7 | Consent is `withdrawn` | `consent_withdrawn` |
| 8 | Consent is any other non-grant | `consent_not_granted` |
| 9 | The generation-delay policy does not match | `prospective_mechanics` |
| 10 | Freeze or inspected clocks are unusable, or the inspected boundary is after the freeze | `prospective_mechanics` |
| 11 | Record count or submitted byte length exceeds the declared limit | `resource_limit` |
| 12 | The epoch is not context 288 / 19 / 19 / 38 / 48 / 31,177, including context 144 | `export_contract` |
| 13 | The epoch digest does not match the descriptor | `artifact_identity_mismatch` |
| 14 | `horizon_minutes` is empty, non-positive, or not strictly increasing | `inconsistent_horizons` |
| 15 | A record's arrays do not match that horizon | `inconsistent_horizons` |
| 16 | A record digest does not match the epoch or the stored forecast | `artifact_identity_mismatch` |
| 17 | Clocks or outcome shape are impossible | `bad_time_order` |
| 18 | The stated class does not match the clocks | `prospective_mechanics` |
| 19 | Interval bounds are inverted, missing on a scored cell, or out of range | `corrupted_intervals` |

Structural failures inside a record also stop as `malformed` when a required field is the wrong JSON type.

## 11. Privacy

A report is produced only when `synthetic` is true, `not_personal_health_data` is true, and `contains_phi` is false. This contract refuses a non-synthetic archive as `personal_evidence_refused` rather than scoring it. The Phase 2F workflow still requires a separate reviewed path before any future personal archive, and that path is not opened here.

Every report sets:

- `synthetic_is_personal_evidence` false
- `may_display_as_personal_evidence` false
- `personal_use_authorized` false
- `phone_export` `NOT_PERFORMED`
- `prospective_evidence` `PROSPECTIVE_VALIDATION_PENDING`
- `gate_1c_pass` false

The shared fixture file says the same at the top level: `personal_evidence` false and `gate_1c_pass` false.

## 12. Treatment isolation

This phase does not emit dosing advice, an alert, a pump command, or a change to treatment execution. `Trio/`, `LoopKit/`, `TrioTests/`, and `.github/` are not modified. Native Trio scenarios are not reconstructed and are not pooled into the evidence-row score. A paired forecast in this contract is not a counterfactual treatment effect. The Phase 2F protocol remains the place that keeps IOB, COB, UAM, and ZT distinct.

## 13. Shared fixture

`evidence_contract_cases_v1.json` is byte-identical at:

- `aegis-research/tests/fixtures/evidence_contract_cases_v1.json`
- `aegis-observational/Tests/Fixtures/evidence_contract_cases_v1.json`

Python `aegis-observational/scripts/evidence_contract.py` and Swift `EvidenceContract` both evaluate those cases. Expected counts in the fixture are literals in the builder. They are not produced by calling the evaluator and writing its output back. Seventeen cases:

| Case | Decision |
|---|---|
| `prospective_mechanics` | Accepted as `genuine_prospective`. Two cells, absolute error sum 6. Gate 1C false. |
| `post_freeze_replay` | Accepted as replay. Not prospective. Absolute error sum 6. |
| `historical_replay` | Accepted as `previously_inspected_historical_replay`. Absolute error sum 5. |
| `missing_outcome` | Accepted, retained, nothing scored. |
| `partial_outcome` | Accepted. One matured cell, absolute error sum 3. |
| `identical_duplicate` | Accepted. Second copy deduped. Scored once, absolute error sum 6. |
| `conflicting_duplicate` | Accepted archive. Both copies quarantined. Nothing scored. |
| `expired_forecast` | Accepted, retained, nothing scored. |
| `abstention` | Accepted. One cell abstained, one scored, absolute error sum 2. |
| `bad_identity` | Rejected. `artifact_identity_mismatch`. |
| `bad_time_order` | Rejected. `bad_time_order`. |
| `inconsistent_horizons` | Rejected. `inconsistent_horizons`. |
| `corrupted_intervals` | Rejected. `corrupted_intervals`. |
| `consent_withdrawal` | Rejected. `consent_withdrawn`. |
| `resource_limits` | Rejected. `resource_limit`. |
| `rejected_context_144` | Rejected. `export_contract`. |
| `study_not_authorized` | Rejected. `study_not_authorized`. |

## 14. What remains unauthorized

This document does not start a study, pass Gate 1C, install a package on a phone, open the production store, promote a model, or treat a synthetic `genuine_prospective` row as personal research evidence. Apple execution of the context-288 graph remains `NATIVE_VALIDATION_REQUIRED`.
