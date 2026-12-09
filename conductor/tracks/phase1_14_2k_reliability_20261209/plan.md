# Execution Plan — Phase 1.14 & 2K

- [x] **Wave 1:** Short-horizon CLI & cached prediction stage, dependency-specific component recovery, uncertainty semantics (`point_only` vs `native_quantiles` vs `calibrated_intervals`), pinned `CALIBRATION_SHA256` epoch verification, and incremental origin reuse in `real_pipeline.py`.
- [x] **Wave 2:** Horizon-conditioned reliability (15m/30m/60m/120m/180m/240m), alternative indicators, historical reliability robustness, calibration quality, and prespecified hypothesis.
- [x] **Wave 3:** Circadian robustness, event-clustered turning-point evaluation, and directional reference comparisons.
- [x] **Wave 4:** Model disposition & preserved hypotheses.
- [x] **Wave 5:** Harden `trio_complementarity.py` (availability, target ordering, native generation, missing/malformed uncertainty, mixed synthetic/personal, conflicting duplicates) + adversarial tests.
- [x] **Wave 6:** Benchmarks, full validation (ruff, pytest, Swift, Gate 1A, isolation), deliverables `57`–`59`, mark track `[x]`, and commit on `aegis`.
