# Phase 1.28 native research contract inventory

Reference baseline: `547dc9f2b1360559a48441f58c0544478ca5640b`.
The [synthetic fixture](../Tests/Fixtures/native_contract_phase128_v1.json)
contains the ordered arrays directly, along with the Python reference identities,
source revision, generator version, units, shapes and tolerances. `null`
denotes an unavailable numeric cell, not a zero. Nonfinite input is not treated
as an observation. `source-native` denotes a source feature's original
representation where the fixture does not assert a physical unit conversion.

| Contract | Public source of truth | Exact vs provisional | §24 status |
|---|---|---|---|
| Dedicated short horizon 44, 30/60 min | `phase120/audits.py`, `phase120/new_export_eval.py`: frozen bundle supplies `feature_names` | 44-slot explicit ordered synthetic projection from real public builder names; **not** the dedicated frozen feature order or model | `PARTIAL_SYNTHETIC_COMPATIBILITY` |
| Dedicated frozen feature indices/order for 30 and 60 min | Same source, frozen bundle manifests | Cannot derive exact retained order from a width or synthetic projection | `BLOCKED_PRIVATE_METADATA_REQUIRED` |
| Public extended 72 | `features.build_feature_matrix` → `phase18.lightgbm_broad.masked_feature_contracts` → `phase18.restoration.preprocess_lightgbm` | Exact public default ordered masked matrix; schema validates count, names and order. Native graph consumes Python-built vectors; does not rebuild all 72 features. | `SYNTHETIC_STRUCTURAL_PARITY_VERIFIED` for schema and consumption; `PARTIAL_SYNTHETIC_COMPATIBILITY` for raw-input construction |
| Frozen broad/recent artifacts | `phase19/graph.py`, `phase18/restoration.py` | Frozen graph manifests and booster names must be checked against the public ordering. Neither personalized artifact was loaded. | `BLOCKED_PRIVATE_METADATA_REQUIRED` |
| Arm B 125 | `phase119/causal_features_125.py::build_causal_125_features` | Public candidate inventory only, not a native implementation | `NOT_PERFORMED` |
| Arm C 132 | `phase119/run_phase119.py`, Arm B plus 7 causally observed bolus columns from `BOLUS_FEATURE_NAMES` | Public candidate inventory only, not a native implementation | `NOT_PERFORMED` |
| Context 288 | `phase18.sequence_builder.build_optimized_sequences`, `phase17.sequence_contract`, `phase17.typed_channels.roles_for`, `phase17.neural_data` | 19 ordered channels and 19 observation masks, `[1,288,38]`; 31,177 parameters and `[1,48,3]` output. Context 144 is rejected. Python constructs the raw window; native verifies normalization/packing from that window. | `SYNTHETIC_STRUCTURAL_PARITY_VERIFIED` for packing; `PARTIAL_SYNTHETIC_COMPATIBILITY` for raw-input construction |
| Frozen context parameters | `phase18.restoration.predict_lstm` | Frozen checkpoint, sidecar order/normalization and inverse-target values unverified | `BLOCKED_PRIVATE_METADATA_REQUIRED` |

## Causal and graph boundaries

- CGM history and quality/clock columns: 10 retrospective cutoffs × 25
  columns compare against the existing point-in-time feature builder. Inputs
  include an empty origin, a gap, deliberately shuffled rows, same-time
  duplicate sources, later high-priority revisions, separate event and
  availability timestamps, a local midnight, and the spring DST transition.
  Time provenance is provided in the input like the Python raw CGM contract;
  the Swift tabular subset does not infer UTC offsets from local time. The
  three partial contextual windows are constructed by Python and verified from
  ordered channels through normalization, masks, and inference in Swift.
- The complete raw-to-72 and raw-to-19 pipelines are not implemented in Swift.
  Treatment completeness/masking and raw wearable, workout, sleep, meal,
  insulin, PK/PD, manual context aggregation and contextual timezone/offset
  fallback remain unverified natively; nulls in source-generated vectors are
  consumed as received. No production adapters were added.
- The reusable graph executes independent boosters, a booster conditioned on
  `horizon_minutes`, masked ridge with frozen-shaped imputation, means, scales,
  coefficients and intercept plus a residual booster, and three weights per
  horizon. Python uses loaded, manually authored LightGBM stumps as reference
  (no fit); native reuses compiled numeric split trees. The Python component
  ensemble suppresses an entire batch horizon when any constituent cell is
  unavailable; the broad/recent parent blend propagates unavailable cells.
- Native supports existing JSON numeric `<=` trees within the compiled format,
  including the existing NaN/default, None and Zero missing routes. The new
  Python-backed graph fixture verifies only the numeric NaN route. Direct
  ingestion of native LightGBM text, categorical splits, linear leaves,
  multiclass/other objective transforms, and boosters outside the compiled
  schema/topology bounds are `UNSUPPORTED_NATIVE_REPRESENTATION`.
  No private boosters were inspected to infer whether they use these forms.
- The extended composition uses `predict_blend`, `blend_equal`,
  `apply_frozen_calibration` (which delegates to `calibration48`), and
  `DisagreementReliabilityArtifact.predict_uncertainty`. The forecast chart
  stays a labeled Phase 1.25 toy demonstration. The Phase 1.28 diagnostic and
  archive results are separate; they never use the chart's 75/25 mix.
