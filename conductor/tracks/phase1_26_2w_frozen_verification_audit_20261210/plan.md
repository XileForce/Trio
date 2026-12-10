# Execution Plan — Phase 1.26 & 2W

- [x] **Step 1:** Synchronize to `5925ce7c7...`, set up Conductor track, and read Phase 1.25 docs/source.
- [x] **Step 2:** Run the 6 previously skipped private integration tests on `5925ce7c7...` and resolve any genuine regressions.
- [x] **Step 3:** Implement and run `ml_research/phase126/portfolio_and_contract_audit.py` (workspace/env, freeze, 11-component inventory, 32-origin restoration parity, 44/72/125/132 & Context-288 contract audit, scratch cached scorecard parity, Phase 1.25 archive compatibility, readiness check).
- [x] **Step 4:** Add `tests/test_phase126_portfolio_audit.py` and run full local regression suite (`ruff`, `pytest`, 6 private tests, `swift test` x2, `execute_gate1a()`, isolation).
- [x] **Step 5:** Write public-safe aggregate docs (`docs/93`–`95`), update Conductor track `[x]`, restore `uv.lock`, commit, and push on `aegis`.
