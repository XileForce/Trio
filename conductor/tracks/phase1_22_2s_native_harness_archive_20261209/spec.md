# Specification — Phase 1.22 & 2S: Native Research Harness and Cross-Platform Archive Parity

- **Repository / Branch:** `XileForce/Trio` / `aegis` (baseline `36cb55114e5689190f5161b3b38af64dafc69816`)
- **Scope:** Strictly offline, synthetic, and observational. Zero new model training, zero reliability fitting, zero recalibration, zero model promotion, zero production Trio (`Trio/`, `LoopKit/`, `TrioTests/`, `.github/`) changes, zero HealthKit writes, zero live phone collection.
- **Waves:**
  1. Audit real `xtool` / Darwin Swift SDK and cross-compile isolated Swift targets (`arm64-apple-ios`, `arm64-apple-macosx`).
  2. Add `AegisSyntheticHarness` executable in `aegis-observational` demonstrating synthetic ensemble inference + `context288_lstm_contract_v1` validation + `aegis_shadow_archive_v2` export.
  3. Unify `aegis_shadow_archive_v2` schema, record-level digest verification, immutable archive generations, Swift-to-Python archive parity, and 48-step outcome reconciliation.
  4. Fix `new_export_eval.py` (Method C explicit component/normalization IDs, check-mode matured-outcome gating, short-horizon quantiles/abstain persistence, truthful `evaluate-cached` metric recalculation) and verify `frozen_phase1_3` vs `phase15_epoch` lineage.
  5. Measure corrected Python & Linux Swift latency/memory benchmarks and produce the 9-row Native Platform Readiness Matrix.
