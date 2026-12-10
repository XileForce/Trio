# Execution Plan — Phase 1.23A

- [x] **Step 1:** Set up Conductor track `phase1_23a_apple_handoff_corrections_20261210`.
- [x] **Step 2:** Fix cached evaluation integrity in `new_export_eval.py` (remove fabricated fallbacks, verify `targets_48_manifest.json`, embedded origins, `intervals_48_sha256`, `method_c_sha256`).
- [x] **Step 3:** Fix archive outcome eligibility in `shadow_archive.py` (`available_utc >= event_utc`, explicit missing-availability provenance, `scored_prediction` / `n_scored_predictions`).
- [x] **Step 4:** Complete `MethodCReliability.swift` validation (required dependency IDs, invalid coefficient rejection, finiteness checks, independent point preservation) + Swift tests.
- [x] **Step 5:** Make `validate_macos_native.sh` fail-closed with dynamic simulator discovery, all 6 Mac/Core ML/harness checks, and `bash -n` syntax check.
- [x] **Step 6:** Add `tests/test_phase123a_handoff_corrections.py`, run full validation (`ruff`, `pytest`, `swift test` x2, iOS cross-compile, `execute_gate1a()`, isolation), write `docs/92`, update Conductor, commit and push on `aegis`.
