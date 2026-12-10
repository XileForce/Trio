# Execution Plan — Phase 1.23 & 2T

- [x] **Step 1:** Set up Conductor track `phase1_23_2t_native_portfolio_handoff_20261209`.
- [x] **Step 2 (Wave 1):** Create `ml_research/phase123/lineage_and_validation.py` to reconcile `frozen_phase1_3` vs `phase15_epoch` and verify per-lineage inference parity.
- [x] **Step 3 (Wave 2):** Add `MethodCReliability.swift` + `MethodCReliabilityTests.swift` and upgrade `AegisSyntheticHarness` to eliminate zero-substitution and emit 3 multi-case synthetic records.
- [x] **Step 4 (Wave 3):** Strengthen `shadow_archive.py` (`validate_record_v2`, streaming bounds, `merge_archive_generation`, `available_utc` + `invalid_observation`/`unsupported_horizon` reconciliation).
- [x] **Step 5 (Wave 4):** Extract `_compute_full_scorecard()` in `new_export_eval.py` and verify complete target/origin/bundle manifests in `--mode evaluate-cached`.
- [x] **Step 6 (Waves 5 & 6):** Run Darwin cross-compilation probes, add `tests/test_phase123_portfolio_and_handoff.py`, run full validation (`ruff`, `pytest`, `swift test` x2, `execute_gate1a()`, isolation), publish `docs/89`–`91`, mark `[x]`, commit and push on `aegis`.
