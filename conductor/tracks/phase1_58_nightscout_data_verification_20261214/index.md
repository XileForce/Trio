# Track: Phase 1.58 — Actual Nightscout Data Verification

- **Status:** Complete (Importer Integrity Hardened; Awaiting Owner Nightscout & Apple Health Exports)
- **Branch:** `aegis`
- **Baseline:** `2175eef29b002a08068a5fca180417deed268b7d`
- **Report:** [132_PHASE1_58_NIGHTSCOUT_DATA_VERIFICATION.md](../../../aegis-research/docs/132_PHASE1_58_NIGHTSCOUT_DATA_VERIFICATION.md)

## Deliverables

- `aegis-research/ml_research/phase147/trio_devicestatus_import.py`: Added `exclude_upload_fallback=True`, earliest `upload_utc` preservation on deduplication, `n_eligible_blocks_6h` vs `n_blocks_6h`, `per_family_horizon_steps`, `upload_delay_sec`, and `check_devicestatus_pagination`.
- `aegis-research/tests/test_phase158_nightscout_verification.py`: Regression tests for upload-fallback exclusion, earliest availability, off-grid timestamp preservation, eligible 6h blocks, and pagination truncation.
- `aegis-research/docs/132_PHASE1_58_NIGHTSCOUT_DATA_VERIFICATION.md`: Phase 1.58 report (plus Phase 1.58A amendment).
- `aegis-research/ml_research/phase120/new_export_eval.py`: Phase 1.58A mandatory `meets_retro_14d_20blocks` fail-closed maturity gate for independent evaluation.
- `aegis-research/tests/test_phase158a_eval_integrity.py`: Phase 1.58A regression tests for insufficient-maturity blocking and origin-grid/6h-block audit.

## Verification

- `ruff check`: `All checks passed!`.
- Targeted `pytest` (`6` files, incl. Phase 1.58A): `20/20` passed (`3.66s`).
- Actual Nightscout export verified (`data_local/`): `265` devicestatus (`263` enacted / `263` suggested origins, `24,650` suggested future cells, `24,619` enacted future cells, `49,269` total future cells, `265` top-level `openaps.iob`/`pump` records quarantined), `278` entries, `279` treatments (`0.962` days, `5` 6h blocks; earliest 14d retro `2026-12-28T03:26:08Z`, 28d prosp `2027-01-11T03:26:08Z`).
- Phase 1.58A origin-grid audit (`audit_origin_grid_and_blocks`): `exact_cgm_timestamp_matches = 0`, `262/263` within `3..260s` after CGM (`median 7s` suggested / `9s` enacted), `259/259` `suggested`/`enacted` pairs within `60s` have identical `predBGs` curves, `occupied = valid_trio = matured_outcome = comparable_paired = 5` 6h blocks (`< 20` required).
