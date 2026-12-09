# Execution Plan — Phase 1.18 & 2O

- [x] **Wave 1:** Implement `glooko_v3_causal.py` (non-future-informed coverage, `event_utc` vs `available_utc`, segment-specific TZ, content-hash cache verification) + adversarial tests.
- [x] **Wave 2:** Implement `run_reassessment.py` (resumable persisted Arm B/C, availability-preserving Arm N, fast block-sum bootstrap, `recent_trio_560` + historical holdout) and execute corrected experiment.
- [x] **Wave 3:** Compare Arm B against full retained portfolio and document verified explanation of improvement.
- [x] **Wave 4:** Fix `context_avail_frac` comparability in `run_reliability_final.py` and verify `reliability_method_c_v2` provenance.
- [x] **Wave 5:** Run full validation (`ruff`, `pytest`, `swift test` x2, `execute_gate1a`, isolation), publish docs `71`–`74`, mark track `[x]`, and commit on `aegis`.
