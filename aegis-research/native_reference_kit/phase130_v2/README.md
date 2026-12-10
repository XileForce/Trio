# Phase 1.30 corrected native reference kit (v2)

The original `phase129_v1` kit remains unchanged. This kit is usable directly from Git; no private model directory, clinical data, or fitted values are needed.

- `structural_spec.json` is the allowlisted manifest for the Phase 1.30 preprocessing and model fixtures, with source revision, reference identities, ordered schemas, tolerances, and SHA-256 digests.
- `preprocessing.json` includes seven full raw Context-288 windows, their masks and packed tensors, populated synthetic event streams, source-backed 72-slot tabular expectations, and six prepared conditional-masking cases.
- `models.json` contains independently inspected bounded LightGBM 4.7.0 numeric engineering trees and LightGBM/Python expected predictions, including 30/60-minute point and quantile heads and the depth-21 probe. Its balanced 61-node tree is repeated by the native structural-scale benchmark; repetition is for execution size, not statistical fidelity.
- `integration.json` uses the existing Phase 1.28 fixture schema with three Phase 1.30 observed-stream windows and synthetic graph/calibration/reliability parameters. Its SHA-256 is `5c43efaced922c00e7c6d77c53e00f24d4228a385801e66041fa727ed1391a3b`. Its Core ML expectation uses the preserved synthetic FP32 package.

From `aegis-research`, use the pinned venv and run:

```sh
OMP_NUM_THREADS=1 python -m ml_research.phase130 native_reference_kit/phase130_v2
OMP_NUM_THREADS=1 python ../aegis-observational/scripts/generate_native_contract_fixture.py \
  /path/to/lstm_typed_step_v1_fp32.mlpackage native_reference_kit/phase130_v2/integration.json \
  --offline-kit native_reference_kit/phase130_v2
```

The controlled LightGBM serializer constructs numeric tree topology before invoking LightGBM; it does not accept arbitrary model text. The conversion validates the published LightGBM dump's split operator, missing mode, default direction, objective, feature order, tree count, thresholds and constant leaves before emitting native nodes. Swift independently validates the supported numeric representation and tests against the original reference predictions. No training or fitting occurs.

See the [feature coverage matrix](../../../aegis-observational/docs/PHASE130_NATIVE_FEATURE_COVERAGE.md) and [acceptance report](../../../aegis-observational/docs/PHASE130_NATIVE_ACCEPTANCE.md).
