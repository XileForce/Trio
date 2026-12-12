# Plan — Phase 1.35 & 2AF

1. **Step 1:** Fast-forward to `525c1b158`, create Conductor track, verify `.gitattributes` LF byte identities on Windows across `phase130_v2`, `graph_binding_v1`, `segment_archive_v1`, and historical fixtures.
2. **Step 2:** Run WSL2 Swift suites (`aegis-observational`, `aegis-telemetry`) and Phase 1.34A archive tests (`test_phase134a_segment_verification.py`).
3. **Step 3:** Run pinned freeze verification, 32-origin parity audit, readiness check, `execute_gate1a()`, `ruff`, and full `pytest -rs`.
4. **Step 4:** Publish `docs/106_PHASE1_35_RESEARCH_BASELINE_ACCEPTANCE_REPORT.md` and `docs/107_PHASE1_35_INDEPENDENT_SAFETY_AND_HARDWARE_REQUIREMENTS.md`.
5. **Step 5:** Mark track `[x]`, restore `uv.lock`, verify isolation, commit on `aegis`, and push via `git -c http.sslBackend=openssl push origin aegis`.
