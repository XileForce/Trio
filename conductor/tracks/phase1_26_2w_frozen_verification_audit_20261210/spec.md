# Specification — Phase 1.26 & 2W: Frozen Portfolio Verification and Native Contract Audit

- **Assigned Agent:** Local Windows / GPU coding agent only (no Apple-native runtime operations).
- **Repository / Branch:** `XileForce/Trio` / `aegis` (baseline `5925ce7c763cdebf22742a27667434b370e4e3d2`).
- **Scope:** Zero new training, zero reliability fitting, zero recalibration, zero model promotion, zero production Trio changes, zero native app modifications.
- **Waves:**
  1. Synchronize workspace to `5925ce7c7...`, verify `verify_research_freeze(..., verify_epoch_tree=True)` (`94afb3a35848ae8c...`) and Phase 1.9 sealed epoch.
  2. Run and verify all 6 previously skipped private integration tests individually.
  3. Inventory all 11 frozen components, verify 32-origin deterministic restoration parity and calibrated output semantics.
  4. Audit tree (44/72/125/132) & Context-288 LSTM contracts vs Phase 1.25 synthetic application (`SyntheticIntegratedResearch.swift`).
  5. Verify cached evaluation scorecard reproducibility (`COMPLETE_VERIFIED_BUNDLE` vs `PARTIAL_LEGACY_EVIDENCE`), Phase 1.25 archive compatibility, and new-export readiness (`--mode check`).
  6. Run full local regression suite (`ruff`, `pytest`, 6 private tests, `swift test` x2, `execute_gate1a()`, isolation) and publish `docs/93`–`95`.
