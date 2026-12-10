# Plan — Phase 1.33 & 2AD

1. **Step 1:** Fast-forward to `cad33013f`, verify Windows `phase130_v2` fixture SHA-256 & WSL2 Swift tests, verify pinned freeze & Phase 1.31 assertions.
2. **Step 2:** Implement `ml_research/phase133/{__init__.py,offline_parity_audit.py}`.
3. **Step 3:** Run 32-origin offline numerical parity, WSL2 Debug/Release SHA-256 benchmark, and add `tests/test_phase133_offline_parity.py`.
4. **Step 4:** Publish `docs/104_PHASE1_33_OFFLINE_NUMERICAL_PARITY_AND_IDENTITY_AUDIT.md` and `docs/105_PHASE1_33_PERFORMANCE_ENVIRONMENT_AND_ACCEPTANCE.md`.
5. **Step 5:** Run `ruff`, targeted + full `pytest`, WSL2 Swift tests, `execute_gate1a()`, privacy/isolation checks, mark track `[x]`, commit on `aegis`, and push via `git -c http.sslBackend=openssl push origin aegis`.
