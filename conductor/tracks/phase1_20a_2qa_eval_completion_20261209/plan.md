# Execution Plan — Phase 1.20A & 2QA

- [x] **Step 1 (Wave 1):** Separate `create_research_freeze_manifest` from `load_research_freeze_manifest` / `verify_research_freeze`, bind full artifact identities, and reconcile persistent `EvaluationHistoryRegistry`.
- [x] **Step 2 (Waves 2–4):** Extend `new_export_eval.py` to evaluate full frozen portfolio (`dedicated_short`, `broad`, `recent`, `parent`, `lstm`, `raw_ens`, `cal_ens`, `Arm B`, `Arm C` status, `Method C` uncertainty), 48-step targets, maturity checks, and truthful `--mode check|evaluate`.
- [x] **Step 3 (Wave 5):** Refine provenance distinction in `phase120/audits.py`.
- [x] **Step 4 (Wave 5):** Add portable synthetic E2E tests in `tests/test_phase120a_eval_completion.py`.
- [x] **Step 5 (Wave 5):** Create immutable freeze, verify `--mode check`, run full validation (`ruff`, `pytest`, `swift test` x2, `execute_gate1a`, isolation), publish `docs/82`, mark track `[x]`, and commit on `aegis`.
