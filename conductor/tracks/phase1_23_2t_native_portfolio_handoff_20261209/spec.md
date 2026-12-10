# Specification — Phase 1.23 & 2T: Native Portfolio Completion and Disconnected Validation Readiness

- **Repository / Branch:** `XileForce/Trio` / `aegis` (baseline `a53203e568f5a9a01a4952e30a037c56e8e37142`)
- **Scope:** Strictly offline, synthetic, and observational. Zero new glucose-model training, zero reliability fitting, zero recalibration, zero model promotion, zero production Trio (`Trio/`, `LoopKit/`, `TrioTests/`, `.github/`) changes, zero HealthKit writes, zero live phone collection.
- **Waves:**
  1. Reconcile `models_local/frozen_phase1_3` vs `data_local/freeze/phase15_epoch` lineage and verify `0.0` parity for each against its own reference path.
  2. Add `SyntheticMethodCReliability` in Swift and upgrade `AegisSyntheticHarness` to propagate missingness/abstention without zero-substitution and emit 3 diverse synthetic records.
  3. Strengthen `aegis_shadow_archive_v2` consistency, streaming/line bounds, `available_utc` + `invalid_observation`/`unsupported_horizon` outcome reconciliation, and immutable `merge_archive_generation()`.
  4. Verify complete cached-evaluation artifact identities (`targets_48_manifest.json`) and reuse `_compute_full_scorecard()` in `--mode evaluate-cached`.
  5. Cross-compile Darwin targets, document the reproducible Apple-native validation handoff (`validate_macos_native.sh` + `validate_coreml_lstm.py`), run full validation, and publish `docs/89`–`91`.
