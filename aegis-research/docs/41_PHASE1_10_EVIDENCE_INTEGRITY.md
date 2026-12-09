# Phase 1.10 Wave 2 evidence integrity

Observational offline research. The frozen ensemble is not retrained. Calibration is not refit on the holdout. The feature decision stays `RETAIN_EXISTING_FEATURE_SET`. Rare events stay `INSUFFICIENT_EVIDENCE`. Gate 1C stays `PROSPECTIVE_VALIDATION_PENDING`. The retained contract is unchanged: LightGBM with 72 features, LSTM `lstm_typed_step_v1`, context 288, 19 channels plus 19 masks, packed width 38, 48 steps, 31,177 parameters, weights 0.5/0.5. Context 144 stays rejected.

The Phase 1.9 acceptance report is unchanged: `39_PHASE1_9_2F_FINAL_ACCEPTANCE_REPORT.md`. The short-horizon paired line in `36_PHASE1_9JKLMN_NEURAL_ENSEMBLES_CALIBRATION.md` is corrected in `42_PHASE1_9_PAIRED_LINE_CORRECTION.md`.

## Classification

`ml_research.phase19.future_eval` classifies each record. A forecast generated before its outcome matures is not prospective. Finite glucose is not maturity. Unverifiable and pending records are not scored.

| Class | Rule |
| --- | --- |
| `synthetic_engineering` | The record is marked synthetic. It is never personal evidence. |
| `previously_inspected_historical_replay` | The origin is at or before the last inspected boundary. |
| `post_freeze_replay` | The origin is after that boundary, and generation is missing, before the freeze, or not strictly before outcome availability. |
| `genuine_prospective` | The origin is after the boundary, and every proof field below agrees. |
| `pending` | Those identity fields agree, and the outcome has not arrived. |
| `unverifiable` | Generation precedes a maturity time, or glucose is finite, and the proof is otherwise incomplete. |

Genuine prospective proof, all required:

1. Generation time is at or after the freeze.
2. Recording time is at or after generation.
3. Input cutoff is at or before the origin and at or before generation.
4. Target times are strictly increasing and later than the origin.
5. Artifact identity is present.
6. The generation-delay policy is `score_only_after_outcome_available_strictly_after_generation`.
7. Outcome availability is strictly after generation.

A historical outcome is scored only when maturity is attested (`outcome_matured`, `outcome_status` of `mature` or `partial`, or an availability time). A partial outcome scores the leading finite cells and does not treat a later finite cell, after a gap, as matured. Conflicting duplicates are quarantined. The first copy is not kept. Identical duplicates keep one copy. `collect_from_phone` and a live observer raise. Gate 1C stays pending when a synthetic genuine record scores.

## Versioned archive

`ml_research.phase110.archive_contract` evaluates schema `aegis.evidence.v1`, contract `phase2g.shared_evidence.v1`. Units are mg/dL. The epoch identity is checked before any score. A mismatched epoch hash scores nothing. The original forecast hash covers the point, the interval edges, the abstention mask, availability, the canonical id, and the origin. Appended outcome glucose is not part of that hash. A hex digest in a timestamp field is not a time.

Identical canonical ids with the same outcome identity dedupe. Conflicting copies are all quarantined. Abstention is left out of the absolute error. Reversed interval bounds reject the archive. Context 144 rejects the archive. Phone collection, a live observer, a started study, withdrawn consent, and a personal archive are refused. `gate_1c_pass` is false. `content_addressed_prediction_hit` is false. Synthetic acceptance is not personal evidence.

The Swift sources for this contract are on pull request 10 and are not copied here. The Python evaluator was run against that pull request's 17 synthetic cases. Every expected field matched. Those fixture bytes are not in this commit.

## Paired horizons, abstention, and duration

A paired comparison uses the intersection of emitted steps. The mask is a finite outcome, a finite forecast from both sides, and eligibility on both sides. Cell-weighted and origin-weighted means are both reported. A 2-step path is not subtracted from a 48-step path. The elapsed-time block bootstrap is unchanged: 6-hour blocks, 400 draws, seed 42.

Abstention is excluded from the point score and from marginal coverage, simultaneous coverage, width, Winkler score, and pinball loss. Selective MAE is reported next to retained coverage. When a record stores both a raw point and a calibrated point, both are scored on that same mask. No calibrator is fit.

Duration reports origins, eligible origins, matured targets, distinct UTC days, contiguous duration, and gaps longer than six hours. Those gaps describe the series. They are not independent samples. No effective sample size is claimed. The prospective analysis protocol is `FOR_LATER_REVIEW`, with `automatic_promotion` false and `study_started` false.

## What this wave does not claim

Legacy Wave 3 prediction arrays remain loadable without a phase110 manifest so an existing resume does not rescore. A matching `.sha256` sidecar verifies the file bytes. It is not a content-addressed hit. The corrected pair in doc 42 uses checksum-verified arrays that reproduce the published path MAEs. It does not bind a new phase110 identity, and it does not treat a missing sidecar as valid.

No personalized weights, per-origin forecasts, or phone export are in this commit. `Trio/`, `LoopKit/`, `TrioTests/`, and `.github/` are untouched. Prior freeze epochs are not rewritten.
