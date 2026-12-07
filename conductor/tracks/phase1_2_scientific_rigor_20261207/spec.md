# Specification — Phase 1.2: Scientific Validity, Data Integrity & Model Optimization

## Overview
Strengthen data integrity, causal validity, privacy protection, insulin-history completeness, regime separation, hypoglycemia research, uncertainty diagnostics, zero-pickle reproducibility, and performance engineering on branch `aegis` without modifying Trio production code or starting Phase 2.

## Tracks Covered
- **1.2A:** Privacy remediation, `data_local/reports/` isolation, `privacy.py`, pre-commit hook, private historical disclosure inventory.
- **1.2B:** Standardized temporal provenance, Scenarios A (`ORACLE_AVAILABILITY_RESEARCH_ONLY`), B (`CONSERVATIVE_HISTORICAL_HEALTHKIT`), C (`SIMULATED_LATENCY_SENSITIVITY`), Trio 24h HK verification.
- **1.2C:** Point-in-time CGM deduplication (`cgm_raw.parquet` vs `cgm_canonical.parquet`) and end-to-end historical prefix invariance + negative-control leakage tests.
- **1.2D:** `InsulinHistoryQuality` (`COMPLETE`, `PARTIAL`, `UNKNOWN`, `NO_RECORDED_HISTORY`, `CONFIRMED_NO_DELIVERY`) and strict abstention gating.
- **1.2E-1.2K:** Controller regimes, regime transfer, PK/PD verification, pre-onset hypo research, 12 standardized feature groups, uncertainty/Winkler/CRPS/selective prediction, expanded models & GPU GRU/TCN, rolling-origin validation & block-length sensitivity.
- **1.2L-1.2N:** Zero-pickle safe artifacts & Manifest v2, causal feature cache, private benchmark report v2, public-safe summary & frozen protocol, and Gate 1A/1B/1C reassessment.
