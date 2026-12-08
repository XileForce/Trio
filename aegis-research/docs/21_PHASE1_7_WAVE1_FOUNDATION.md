# Phase 1.7 Wave 1 foundation

Wave 1 adds protocol identity, content-addressed cache provenance, the
causal sequence contract for LSTM and PatchTST, and direct 5-minute
LightGBM trajectories through 240 minutes. It does not replace the Phase
1.5 or Phase 1.6 freeze epochs.

## Protocol identity

Absolute errors are comparable only when the protocol id, origin
fingerprint, and eligibility fingerprint all match.

| Protocol id | Origin contract | What it is |
| --- | --- | --- |
| `phase15_exhaustive_historical` | stride 1, full history, historical replay | Phase 1.5 exhaustive evaluation |
| `phase16_stride6_historical` | stride 6, full history, historical replay | Phase 1.6 historical evaluation |
| `previously_inspected_development` | inspected development, split-specific | Evidence already looked at during development |
| `genuine_future_observations` | post-freeze, not yet collected | `PROSPECTIVE_VALIDATION_PENDING` |

The Wave 1 LightGBM numbers below use
`previously_inspected_development` on a bounded recent 60-day slice at
origin stride 6 (`bounded_recent_60d_stride_6`). Development and holdout
are different splits. CGM-only and contextual are different input
contracts. None of those absolute errors can be subtracted from a Phase
1.5 or Phase 1.6 MAE.

## Cache schema

New prediction and sequence caches live under private `data_local/` and
`models_local/` paths. A hit requires every provenance field plus a
SHA-256 of the array bytes. A path that merely exists is a miss. A
checksum mismatch is rejected and the file is left in place. Writes are
atomic. Payloads can resume from completed chunks. An immutable manifest
is not replaced.

Provenance fields:

- source-data content fingerprint
- SHA-256 and count of the exact ordered forecast origins
- preprocessing version
- availability scenario
- input feature contract
- model artifact hash
- checkpoint revision
- context length
- forecast horizon in steps and minutes
- numerical precision
- dependency versions
- config hashes

Phase 1.6 forecast files and the older feature caches do not carry this
manifest. The audit leaves them unchanged and marks them ineligible for
reuse. Phase 1.5 Chronos-3 caches and the freeze epochs were not rewritten.

The Phase 1.6 `SharedReuseStore` now refuses a hit unless the payload key
and the array-file checksum both match.

## Sequence contract

LSTM and PatchTST share one causal tensor. Channel 0 is glucose. CGM-only
uses glucose, its observation mask, glucose trend, and minutes since the
last glucose. Contextual adds heart rate, activity energy, steps, sleep,
workout elapsed time, circadian features, and observation masks. Insulin
and meals are appended only for origins whose insulin history is
sufficiently complete (`VERIFIED_COMPLETE`, `HIGH_ESTIMATED_COVERAGE`, or
`CONFIRMED_SUSPENSION`).

A missing insulin or meal value is NaN with an explicit missing or
withheld flag. It is not stored as 0. Observed insulin zero is used only
when the insulin stream itself is complete. Meal bins without a carb
record stay missing even in that cohort. IOB, COB, and PK/PD deltas are
not reconstructed in this tensor. Future and not-yet-available rows do
not enter it.

On the bounded 60-day slice, both the CGM-only input contract and the
contextual contract are non-empty (2,824 origins each). The older
complement mask, origins with neither wearable context nor insulin, is
empty on this slice, which matches the Phase 1.6 finding. A synthetic
fixture in the unit tests contains origins that are CGM-only and not
contextual.

## LightGBM 240-minute trajectories

Each architecture emits all 48 five-minute steps by direct prediction.
Missing horizons stay missing. Feature values come from the existing
feature-matrix builder, unchanged. The comparison is the bounded
development slice above: 1,626 train origins, 535 development origins,
543 holdout origins. At 60 minutes, 534 holdout origins had a matched
glucose. Trees: 40 for the direct heads (`num_leaves` 31) and 20 for the
existing residual-over-Ridge architecture. Ensemble weights are a
non-negative simplex fit on the development split only.

Holdout MAE (mg/dL). These figures are not Phase 1.5 or Phase 1.6 errors.

| Contract | Model | 15m | 30m | 60m | 120m | 180m | 240m | Full path |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CGM-only | Independent horizons | 10.373 | 16.225 | 25.335 | 39.011 | 46.487 | 49.392 | 35.428 |
| CGM-only | Horizon-conditioned | 15.132 | 18.833 | 26.552 | 38.883 | 45.041 | 46.674 | 35.454 |
| CGM-only | Statistical residual | 8.725 | 15.169 | 25.200 | 38.671 | 45.288 | 46.367 | 34.380 |
| CGM-only | Dev-weighted ensemble | 8.718 | 15.169 | 25.021 | 38.467 | 45.015 | 46.299 | 34.167 |
| Contextual | Independent horizons | 10.329 | 15.684 | 22.552 | 31.819 | 33.162 | 32.128 | 27.206 |
| Contextual | Horizon-conditioned | 16.755 | 19.038 | 24.870 | 31.164 | 33.577 | 35.799 | 28.942 |
| Contextual | Statistical residual | 9.047 | 15.184 | 24.189 | 32.303 | 36.667 | 35.477 | 28.763 |
| Contextual | Dev-weighted ensemble | 9.014 | 14.842 | 22.738 | 30.945 | 32.969 | 32.327 | 26.834 |

Development-split MAE is stored in the private aggregate summary and is a
different origin contract from the holdout column.

Artifact size is about 5.3 MB for a 48-model independent head, about 0.12
MB for one horizon-conditioned model, about 2.8 MB for the residual heads,
and about 8.2–8.4 MB for an ensemble that keeps all three components.
Holdout inference is about 30–40 ms for the direct heads, about 100–120 ms
for the residual heads, and under 1 ms to apply the ensemble weights.

The slowest stage inside the comparison was contextual fitting (9.2 s).
The sequence-cohort sample over 24 origins took 5.5 s, dominated by the
wearable index. Cache audit took 3.4 s. Loading the processed tables took
1.6 s.
