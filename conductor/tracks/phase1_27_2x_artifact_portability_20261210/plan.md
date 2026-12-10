# Plan — Phase 1.27 & 2X

1. **Step 1:** Conductor track setup, install/verify Windows `restic`, verify pinned Phase 1.20A freeze receipt and Phase 1.9 sealed epoch.
2. **Step 2:** Implement `ml_research/phase127/artifact_manager.py` (`inventory`, `backup`, `list`, `verify`, `restore`, `status`, `doctor`) and `config/aegis_backup.example.json`.
3. **Step 3:** Harden `.gitignore`, redact exact boundary timestamp in Phase 1.26 docs (`docs/93`, `docs/94`), apply bounded Phase 1.26 audit fixes in `ml_research/phase126/portfolio_and_contract_audit.py`.
4. **Step 4:** Add `tests/test_phase127_artifact_portability.py` covering all 12 failure cases, security/quiescent checks, and Phase 1.26 bounded audit checks.
5. **Step 5:** Run encrypted incremental backup benchmarks and isolated clean-checkout restoration simulation on a local gitignored Restic repository.
6. **Step 6:** Publish public-safe docs (`docs/96`–`docs/98`), run full mandatory validation (`ruff`, targeted tests, full `pytest`, `execute_gate1a()`, isolation checks), mark track `[x]`, and commit on `aegis`.
