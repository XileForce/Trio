# Track: Phase 1.51 — Personalized Historical Input Acceptance

- **Status:** Complete
- **Branch:** `aegis`
- **Baseline:** `a9a4647cf82daaaef7895a555ce2257d040a53d4`
- **Report:** [125_PHASE1_51_PERSONALIZED_HISTORICAL_INPUT_ACCEPTANCE.md](../../../aegis-research/docs/125_PHASE1_51_PERSONALIZED_HISTORICAL_INPUT_ACCEPTANCE.md)

## Deliverables

- `aegis-research/ml_research/phase147/personalized_historical_acceptance.py`: 32-origin personalized historical feature (`47/72`), contextual sequence (`175,104` raw cells / `350,208` packed cells), and treatment boundary (`25` features, `2,304` `maskPrepared` cells) differential runner.
- `aegis-research/ml_research/phase147/run_owner_authorized_parity.py`: Hardened `evaluate_preprocessing_acceptance` (positive origin guard, binary mask validation) and fixed `source_sidecar_sha256` / `derived_sidecar_sha256` / `origin_binding_sha256` provenance checks.
- `aegis-research/tests/test_phase151_personalized_input_acceptance.py`: Historical edge-case differential tests and binary-mask/origin-count acceptance tests.
- `aegis-research/docs/125_PHASE1_51_PERSONALIZED_HISTORICAL_INPUT_ACCEPTANCE.md`: Phase 1.51 technical report.

## Verification

- `swift test --package-path /Users/ryan/Documents/GitHub/Trio/aegis-offline-parity`: `13/13` passed (`0.018s`).
- `run_personalized_historical_acceptance` (`32` origins): `47/47` raw features (`5.68e-14` max diff, `0` missingness mismatches), `175,104` raw context cells (`0` NaN mismatches, `4.09e-06` max diff), `350,208` packed cells (`0.0` max diff, `0` mask mismatches), `2,304` `maskPrepared` cells (`0` mismatches).
- Targeted Python regression (`11` files): `41/41` passed (`13.01s`).
- `run_owner_authorized_verification`: `OWNER_AUTHORIZED_NATIVE_EXECUTION_PASS` (`11/11` components, `20,352` cells, `max_abs_error: 4.658330408346956e-05` mg/dL, `5.591s`).
