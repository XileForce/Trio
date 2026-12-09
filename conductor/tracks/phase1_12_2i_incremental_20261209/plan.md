# Execution Plan — Phase 1.12 & 2I

- [ ] **Wave 1:** Immutable source snapshots, streaming incremental ingestion + reconciliation, affected-window invalidation, parity tests, process `C:\Github\Trio\apple_health_export\export.xml`, and dataset growth report.
- [ ] **Wave 2:** Separate synthetic integration harness (`np.roll()` fix) from real personalized Aegis pipeline adapter (`real_pipeline.py`), bind stage graph to real content/artifact identities, incremental origin evaluation, and documented CLI workflow.
- [ ] **Wave 3:** Freeze evaluation protocol, score `phase19_baseline_epoch` + references on the newly available window without retraining, produce updated leaderboard and Trio-era context coverage report.
- [ ] **Wave 4:** Recover & verify `phase111_hybrid_repair`, audit normalization/checkpoint parity, and evaluate on the new window without retraining.
- [ ] **Wave 5:** Benchmark actual end-to-end workloads (wall time, RAM, VRAM, cache hits/misses, train counts) and verify LSTM optimization parity.
- [ ] **Wave 6:** Harden `phase111/trio_complementarity.py` provenance, evidence-class separation, per-target availability, and adversarial tests.
- [ ] **Wave 7:** Investigate & fix Swift `IsolationTests` failure (`aegis-observational`) and run isolated ONNX/native export validation where supported.
- [ ] **Wave 8:** Run full validation (ruff, full pytest, Swift suite, Gate 1A, privacy, isolation), write deliverables `50_...` onward, mark track complete, and commit milestones on `aegis`.
