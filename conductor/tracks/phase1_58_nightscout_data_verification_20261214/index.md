# Track: Phase 1.58 — Actual Nightscout Data Verification

- **Status:** Complete (Importer Integrity Hardened; Awaiting Owner Nightscout & Apple Health Exports)
- **Branch:** `aegis`
- **Baseline:** `2175eef29b002a08068a5fca180417deed268b7d`
- **Report:** [132_PHASE1_58_NIGHTSCOUT_DATA_VERIFICATION.md](../../../aegis-research/docs/132_PHASE1_58_NIGHTSCOUT_DATA_VERIFICATION.md)

## Deliverables

- `aegis-research/ml_research/phase147/trio_devicestatus_import.py`: Added `exclude_upload_fallback=True`, earliest `upload_utc` preservation on deduplication, `n_eligible_blocks_6h` vs `n_blocks_6h`, `per_family_horizon_steps`, `upload_delay_sec`, and `check_devicestatus_pagination`.
- `aegis-research/tests/test_phase158_nightscout_verification.py`: Regression tests for upload-fallback exclusion, earliest availability, off-grid timestamp preservation, eligible 6h blocks, and pagination truncation.
- `aegis-research/docs/132_PHASE1_58_NIGHTSCOUT_DATA_VERIFICATION.md`: Phase 1.58 report.

## Verification

- `ruff check`: `All checks passed!`.
- Targeted `pytest` (`6` files): `20/20` passed (`4.23s`).
