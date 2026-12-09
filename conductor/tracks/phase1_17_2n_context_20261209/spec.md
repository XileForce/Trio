# Specification — Trio Aegis Phase 1.17 & 2N

- **Branch:** `aegis` (reviewed baseline `a48fb1628dfec7adda13cce097271fa06666097e`)
- **Scope:** Offline observational research only. Retain `phase19_baseline_epoch`, zero LSTM retraining, zero promotion, zero production Trio/LoopKit/CI changes.
- **Waves:**
  1. Correct reliability feature extraction (`origin_cgm`, `volatility_60m`, `slope_15m`, local timezone), reevaluate Method C (`reliability_method_c_v2`), bind complete training/model/dependency fingerprints.
  2. Segment-level Glooko timestamp alignment audit, `apple_health_glooko_v2` enriched dataset, 4 observed-bolus features + availability masks & delay sensitivity.
  3. Bounded matched LightGBM experiment (Arm A frozen reference, Arm B matched control, Arm C Glooko bolus-enriched challenger, plus negative control), subgroup & era transfer, missing-context robustness, disposition.
  4. Warm-epoch verification on complete cache hits + provenance preservation.
  5. Full validation (`ruff`, `pytest`, `swift test` x2, `execute_gate1a`, privacy/isolation) and public-safe reports.
