# Specification — Trio Aegis Phase 1.15 & 2L

- **Branch:** `aegis` (reviewed commit `4b4f660bc447dfc52591f83996b1551142c7d334`)
- **Scope:** Offline research & pipeline correctness only. Retain `phase19_baseline_epoch` (zero glucose-model retraining, zero promotion). No production Trio, LoopKit, TrioTests, CI, or treatment modifications.
- **Waves:**
  1. Material correctness fixes (cross-export reuse identity, full 7-component dependency recovery, trusted epoch manifest digest check, calibration/trajectory coverage & empty/nonfinite metric fixes, direction-consistent reversal-event clustering & matching).
  2. Reliability research data recovery (`86,572`-origin calibration split, `77,838`-origin historical holdout, `560`-origin recent Trio-era window) and compact causal feature registry.
  3. Prespecified bounded Aegis Reliability Estimator & adaptive uncertainty calibration experiment (Methods A–D), dependence-aware CIs, and distribution-shift robustness.
  4. Prospective protocol & Trio complementarity readiness + contract hardening.
  5. Full validation (`ruff`, `pytest`, `swift test`, `execute_gate1a`, privacy/isolation) and public-safe aggregate deliverables.
