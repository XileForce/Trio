# Track: Phase 1.49 — End-to-End Native Input Verification

- **Status:** Complete
- **Branch:** `aegis`
- **Baseline:** `5aec28509d400ae5c0666b371b19260616f032bc`
- **Report:** [123_PHASE1_49_END_TO_END_NATIVE_INPUT_VERIFICATION.md](../../../aegis-research/docs/123_PHASE1_49_END_TO_END_NATIVE_INPUT_VERIFICATION.md)

## Deliverables

- `aegis-offline-parity/Sources/DesktopExecutionCandidate/NativeExecutionEngines.swift`: `AuthenticatedLSTMSidecarArtifact` extended with `channelRoles` and `channelStats`.
- `aegis-offline-parity/Sources/AegisOfflineParityCLI/main.swift`: `--preprocess-lstm` and `lstmRawWindows` support in `--execute-bundle` running `NativeContextualLSTMPreprocessor.preprocess`.
- `aegis-research/tests/test_phase149_native_preprocessing_differential.py`: Shared-fixture Python-to-Swift contextual LSTM preprocessing differential tests (`[288, 19] -> [288, 38]`).
- `aegis-research/ml_research/phase147/run_owner_authorized_parity.py`: Connected native Swift contextual LSTM preprocessing (`NATIVE_SWIFT_CONTEXTUAL_PREPROCESSING`), `git_head_sha`, `git_dirty`, and `executable_sha256` provenance tracking.
- `aegis-research/docs/123_PHASE1_49_END_TO_END_NATIVE_INPUT_VERIFICATION.md`: Phase 1.49 technical report.

## Verification

- `swift test --package-path /Users/ryan/Documents/GitHub/Trio/aegis-offline-parity`: 13/13 passed (`0.015s`).
- `ruff check` + targeted 9-file `pytest` regression: 35/35 passed (`5.59s`).
- `run_owner_authorized_verification`: `OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS`, `NUMERICAL_PARITY_PASS`, `preprocessing_max_abs_error: 0.0`, `preprocessing_mask_mismatches: 0`, `max_abs_error: 4.658330408346956e-05` mg/dL (`11` components, `20,352` cells, `5.988s`).
