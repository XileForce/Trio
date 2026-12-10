# Execution Plan — Phase 1.20 & 2Q

- [x] **Step 1 (Wave 2):** Complete prepared/model/prediction/source cache integrity in `run_phase119.py` & `glooko_v4_causal.py`.
- [x] **Step 2 (Waves 2 & 3):** Implement & run `phase120/audits.py` (retained references, Glooko 548 CGM-only days, reliability `cal_rows[sel]` cohort, batch scaling).
- [x] **Step 3 (Waves 4 & 5):** Implement `phase120/freeze_and_registry.py` and `phase120/new_export_eval.py` (`READY_AWAITING_NEW_OBSERVATIONS`).
- [x] **Step 4 (Wave 7):** Add `tests/test_phase120_freeze_and_integrity.py` and run targeted tests.
- [x] **Step 5 (Wave 7):** Run full validation (`ruff`, `pytest`, `swift test` x2, `execute_gate1a`, isolation), publish `docs/79`–`81`, mark track `[x]`, and commit on `aegis`.
