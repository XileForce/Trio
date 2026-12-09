# Specification — Phase 1.14 & 2K

- **Wave 1 (Surgical Pipeline Corrections):**
  - Expose `--short-horizon-dir` in `phase112/cli.py`, bind short-horizon bundle identities to the graph, and move short-horizon prediction into `predictions` stage via `PredictionCache` (zero inference on metric/report changes).
  - Dependency-specific component cache recovery (regenerate only missing/corrupted components; quarantine corrupt cache bundles).
  - Fix uncertainty artifact semantics: distinguish `point_only`, `native_quantiles`, `ensemble_derived`, `calibrated_intervals`, and `unavailable` instead of applying ensemble floor to individual components.
  - Strengthen `verify_sealed_epoch()` to include pinned `CALIBRATION_SHA256` and require explicit synthetic mode for synthetic epochs (never allow `weight_class` change to bypass personalized checks).
  - Integrate `incremental_reuse_arrays()` into `real_pipeline.py` so unaffected origins are reused and outcome updates do not invalidate unchanged forecasts.
- **Wave 2 (Forecast Reliability Research):**
  - Reproduce reliability findings with exact retained coverage counts (accounting for ties).
  - Remove horizon confounding (15m, 30m, 60m, 120m, 180m, 240m separately) vs horizon, volatility, trend, missing context, time of day, and interval width.
  - Check historical holdout (`77,838` / cached arrays if available) vs new 560-origin window.
  - Evaluate marginal vs simultaneous trajectory calibration quality and define one prespecified future reliability hypothesis.
- **Wave 3 (Temporal Intelligence):**
  - Circadian analysis across larger historical predictions where available + evening bias check.
  - Event-clustered offline trajectory-reversal evaluation (no overlapping 5m double-counting).
  - Directional reference comparisons (recent-trend continuation, linear extrapolation) with explicit denominator (`|delta| >= 5 mg/dL`) and rising/falling/stable breakdown.
- **Wave 4–6:** Retain `phase19_baseline_epoch` (zero retraining/promotion), harden `trio_complementarity.py` against all 9 adversarial provenance cases, preserve fast iteration, run full validation (ruff, pytest, Swift, Gate 1A, isolation), publish privacy-safe aggregate reports `57`–`59`, mark track `[x]`, and commit on `aegis`.
