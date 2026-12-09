# Execution Plan — Phase 1.15 & 2L

- [x] **Wave 1:** Fix `_predict_with_incremental_reuse` identity & row-level input verification, complete 7-component dependency recovery, enforce trusted epoch manifest digest in `verify_sealed_epoch`, fix `reliability_and_temporal.py` metrics & direction-consistent reversal clustering/matching, and harden `trio_complementarity.py`.
- [x] **Wave 2:** Verify & organize chronological reliability research partitions (archived calibration, historical holdout, recent Trio-era window) and compact causal feature registry.
- [x] **Wave 3:** Run prespecified bounded Reliability Estimator & adaptive calibration experiment (Methods A–D), dependence-aware block-bootstrap/HAC CIs, and distribution-shift evaluation.
- [x] **Wave 4:** Publish prospective & Trio complementarity readiness summary + pipeline/reliability/acceptance reports (`60`–`62`).
- [x] **Wave 5:** Run full validation (`ruff`, `pytest`, `swift test`, `execute_gate1a`, isolation), update Conductor to `[x]`, and commit on `aegis`.
