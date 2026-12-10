# Plan — Phase 1.29 & 2Z

1. **Step 1:** Fast-forward to `a7cd0bc28`, create Conductor track, verify pinned freeze receipt (`94afb3a3...`) and Phase 1.9 sealed epoch, and review Phase 1.28 Swift contracts.
2. **Step 2:** Implement `ml_research/phase129/{__init__.py,structural_audit.py,reference_kit_builder.py}` and generate `native_reference_kit/phase129_v1/`.
3. **Step 3:** Run Wave 5 audits (batch availability, calibration/composition validity, restoration input identity) and add `tests/test_phase129_native_reference_kit.py`.
4. **Step 4:** Publish `docs/100_PHASE1_29_FROZEN_MODEL_STRUCTURAL_SPEC_AND_COMPATIBILITY.md` and `docs/101_PHASE1_29_ACCEPTANCE_AND_NATIVE_HANDOFF.md`.
5. **Step 5:** Run `ruff`, targeted tests, full local `pytest`, `execute_gate1a()`, privacy/isolation checks, mark track `[x]`, commit on `aegis`, and push via `git -c http.sslBackend=openssl push origin aegis`.
