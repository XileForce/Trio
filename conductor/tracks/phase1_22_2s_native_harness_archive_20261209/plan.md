# Execution Plan — Phase 1.22 & 2S

- [x] **Step 1:** Set up Conductor track `phase1_22_2s_native_harness_archive_20261209`.
- [x] **Step 2 (Wave 1):** Fix iOS `fileProtection` compilation defect in `ResearchStorage.swift` and run real `xtool` / Darwin SDK iOS & macOS cross-compilation probes.
- [x] **Step 3 (Waves 2 & 3):** Add `AegisSyntheticHarness` Swift executable and upgrade `shadow_archive.py` to `aegis_shadow_archive_v2` with record-level digests, immutable generations, Swift-to-Python parity, and 48-step outcome reconciliation.
- [x] **Step 4 (Waves 4 & 5):** Fix Method C dependencies, check-mode maturity, short-horizon persistence, and `evaluate-cached` recalculation in `new_export_eval.py`; implement `phase122/audit_and_benchmark.py`.
- [x] **Step 5 (Wave 7):** Add `tests/test_phase122_harness_and_archive.py`, run all validations (`ruff`, `pytest`, `swift test` x2, `execute_gate1a()`, isolation), publish `docs/86`–`88`, mark track `[x]`, commit and push on `aegis`.
