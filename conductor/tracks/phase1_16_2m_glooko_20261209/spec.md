# Specification — Trio Aegis Phase 1.16 & 2M

- **Branch:** `aegis` (reviewed baseline `df9a54dc34175b2e084ab4be081247880ad0dad4`)
- **Scope:** Offline research only. Retain `phase19_baseline_epoch`, zero glucose-model retraining, zero promotion, zero production Trio/LoopKit/CI changes.
- **Waves:**
  1. Glooko source inspection & reusable importer (`ml_research/phase116/glooko_ingest.py`).
  2. Timestamp alignment against Apple Health CGM & bolus/basal/daily-total semantics.
  3. Unified `apple_health_glooko_v1` dataset & cross-source reconciliation.
  4. Enrichment report, reassessment of 27 masked hybrid features, management-era reconciliation (`3,128` vs `3,323`), and bounded future contextual experiment proposal.
  5. Finalize adaptive uncertainty research: matched-point vs end-to-end comparisons, archive provenance audit, chronological partition validation, tied-rank Spearman & fail-closed calibration, reusable serialized Method C artifact + restoration parity, Method D shift diagnosis, and reproducible CLI/runner.
  6. Pipeline integrity corrections: prior feature-artifact hash verification in `_predict_with_incremental_reuse`, warm-epoch verification, 7-component recovery verification.
  7. Reversal-event interpretation, prospective protocol, Trio complementarity prerequisites, and consolidated portfolio specification.
  8. Full validation (`ruff`, `pytest`, `swift test` observational & telemetry, `execute_gate1a`, privacy/isolation) and public-safe reports.
