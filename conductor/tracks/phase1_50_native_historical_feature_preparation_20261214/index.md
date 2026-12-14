# Track: Phase 1.50 — Native Historical Feature Preparation

- **Status:** Complete
- **Branch:** `aegis`
- **Baseline:** `667328f83523207688fb577141ebd5d4cf93e17e`
- **Report:** [124_PHASE1_50_NATIVE_HISTORICAL_FEATURE_PREPARATION.md](../../../aegis-research/docs/124_PHASE1_50_NATIVE_HISTORICAL_FEATURE_PREPARATION.md)

## Deliverables

- `aegis-offline-parity/Package.swift` & `aegis-offline-parity/Sources/AegisOfflineParityCLI/main.swift`: Added `--prepare-offline` reusing `AegisObservationalCore` (`OfflineResearchPreparation`, `NativeCausalResearchFeatures`, `ResearchContext288`, `ResearchFeatureSchema`) and `NativeContextualLSTMPreprocessor`.
- `aegis-research/tests/test_phase150_historical_feature_preparation.py`: Differential tests for `47` raw historical features (plus `25` explicit unsupported treatment features), `maskPrepared`, `[288, 19]` contextual window construction, `[288, 38]` packing, causality regression, and preprocessing acceptance enforcement.
- `aegis-research/ml_research/phase147/run_owner_authorized_parity.py`: Added `evaluate_preprocessing_acceptance` (`OWNER_AUTHORIZED_PREPROCESSING_FAIL` on threshold/shape/mask/finiteness failure) and closed provenance metadata (`conversion_manifest_sha256`, `reference_manifest_sha256`, `origin_count`, `dirty_diff_sha256`, `sourceSidecarSHA256`).
- `aegis-research/docs/124_PHASE1_50_NATIVE_HISTORICAL_FEATURE_PREPARATION.md`: Phase 1.50 technical report.

## Verification

- `swift test --package-path /Users/ryan/Documents/GitHub/Trio/aegis-offline-parity`: `13/13` passed (`0.015s`).
- Targeted Python regression (`10` files): `39/39` passed (`12.14s`).
- `run_owner_authorized_verification`: `OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS`, `PREPROCESSING_PARITY_PASS` (`350,208` cells, `0.0` max abs error, `0` mask mismatches), `NUMERICAL_PARITY_PASS` (`11` components, `20,352` cells, `max_abs_error: 4.658330408346956e-05` mg/dL, `6.15s`).
