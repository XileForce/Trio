# Specification — Trio Aegis Phase 1.18 & 2O

- **Branch:** `aegis` (reviewed baseline `c58a7cfb43099200ae99f71a137deb3725dce46a`)
- **Scope:** Offline observational research only. Retain `phase19_baseline_epoch`, `reliability_method_c_v2`, `processed/`, `processed_v2/`, `processed_glooko_v1/`, `processed_glooko_v2/`. Zero LSTM retraining, zero promotion, zero production Trio/LoopKit/CI changes.
- **Waves:**
  1. Causal bolus feature semantics (`glooko_v3_causal.py`): remove future-informed calendar-day availability, separate `event_utc` vs `available_utc`, segment-specific TZ + DST/nonexistent handling, content-hash cache verification, adversarial tests.
  2. Corrected matched LightGBM experiment (`run_reassessment.py`): persisted Arm B/C + availability-preserving Arm N, resumable CLI, block-level fast paired bootstrap, all evaluation populations including `recent_trio_560`.
  3. Full retained-portfolio comparison (30m/60m dedicated, broad/recent/parent LightGBM, contextual LSTM, raw/calibrated ensemble) & explanation of Arm B's improvement.
  4. Reliability context-availability comparability (`build_feature_matrix` / matched contract across fit & recent_trio_560).
  5. Full validation (`ruff`, `pytest`, `swift test` x2, `execute_gate1a`, privacy/isolation) and public-safe reports (`71`–`74`).
