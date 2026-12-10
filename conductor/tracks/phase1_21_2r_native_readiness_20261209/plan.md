# Execution Plan — Phase 1.21 & 2R

- [x] **Step 1 (Wave 1):** Complete `verify_sealed_epoch` integration, honest Arm C status, `cal_npz["floor"]` parity, full prediction persistence, `evaluate-cached`/`report` modes, and registry/partial-trajectory fixes.
- [x] **Step 2 (Waves 1, 3, 4, 5):** Implement `phase121/readiness_audit.py` (parity vs `phase114_real_eval`, host/Apple toolchain audit, native compatibility inventory, isolated Python & Linux Swift benchmark).
- [x] **Step 3 (Section 28):** Implement `phase121/shadow_archive.py` (`.jsonl.gz` export, incremental merge/dedupe, fail-closed verification, offline CGM outcome reconciliation).
- [x] **Step 4 (Wave 7):** Add `tests/test_phase121_readiness_and_archive.py`.
- [x] **Step 5 (Wave 7):** Run audits, full validation (`ruff`, `pytest`, `swift test` x2, `execute_gate1a`, isolation), publish `docs/83`–`85`, mark track `[x]`, and commit on `aegis`.
