# Plan — Phase 1.31 & 2AB

1. **Step 1:** Fast-forward to `717f5ed45`, create Conductor track, verify pinned freeze receipt (`94afb3a3...`), and inspect Phase 1.30 Swift/reference-kit files.
2. **Step 2:** Implement `ml_research/phase131/{__init__.py,frozen_verification.py}`.
3. **Step 3:** Run frozen verification audits, portable WSL2 `swift test`, archive-scaling/init-overhead analysis, and add `tests/test_phase131_frozen_verification.py`.
4. **Step 4:** Publish `docs/102_PHASE1_31_FROZEN_REPRESENTATION_AND_BOUNDARY_AUDIT.md` and `docs/103_PHASE1_31_PERFORMANCE_AND_ACCEPTANCE_HANDOFF.md`.
5. **Step 5:** Run `ruff`, targeted + full `pytest`, `execute_gate1a()`, privacy/isolation checks, mark track `[x]`, commit on `aegis`, and push via `git -c http.sslBackend=openssl push origin aegis`.
