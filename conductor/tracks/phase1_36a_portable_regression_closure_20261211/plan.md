# Plan — Phase 1.36A

1. **Step 1:** Fast-forward to `92ca1bfb4`, create Conductor track, restore `native_contract_phase128_v1.json` LF bytes, and run targeted WSL2 `ArchiveCacheResearchTests` + `SegmentedArchiveTests`.
2. **Step 2:** Fix unsupported-platform disposition in `SyntheticShadowArchive.swift`, verify ext4 vs DrvFs semantics, and add portable `ComputeUnitParityEvaluator` + tests in `SyntheticComputeUnitComparison.swift` / `ComputeUnitComparisonTests.swift`.
3. **Step 3:** Run complete WSL2 `aegis-observational`, `aegis-telemetry`, `test_phase134a_segment_verification.py`, fixture SHA-256 verification, and isolation checks.
4. **Step 4:** Publish `docs/108_PHASE1_36A_PORTABLE_REGRESSION_CLOSURE.md`, mark track `[x]`, commit on `aegis`, and push via `git -c http.sslBackend=openssl push origin aegis`.
