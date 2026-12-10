# Plan — Phase 1.27A

1. **Step 1:** Conductor track setup.
2. **Step 2:** Harden `ml_research/phase127/artifact_manager.py` & `ml_research/phase127/__init__.py`.
3. **Step 3:** Expand `tests/test_phase127_artifact_portability.py` with all 13 Section 11 tests.
4. **Step 4:** Run one verified end-to-end frozen-workspace backup and clean-checkout restoration.
5. **Step 5:** Update `docs/97`, publish `docs/99_PHASE1_27A_TRANSACTIONAL_HARDENING_REPORT.md`, run final validation (`ruff`, targeted tests, full `pytest`, `execute_gate1a()`, isolation checks), mark `[x]`, and commit on `aegis`.
