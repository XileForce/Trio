# Specification — Phase 1.12 & 2I

## Mission & Scope
- Preserve existing processed datasets (`aegis-research/data_local/processed/`), frozen epochs (`phase19_baseline_epoch`, etc.), and previous export (`aegis-research/data_local/apple_health_export/export.xml`).
- Implement reusable streaming incremental Apple Health reconciliation and affected-window invalidation, and process the updated export (`C:\Github\Trio\apple_health_export\export.xml`) into an immutable new processed snapshot (`data_local/processed_v2/` or versioned snapshot directory) with full incremental/full parity verification.
- Separate the synthetic orchestration harness in `phase110/real_stages.py` from an actual personalized Aegis research pipeline adapter wired to real ingestion, features, context-288 sequences, partitions, frozen LightGBM + LSTM + equal-weight ensemble + calibration, and strict `PredictionCache`.
- Fix synthetic target generation (`np.roll()` wrapping) in the synthetic harness.
- Freeze evaluation protocol before scoring the newly available ~3-day window without retraining incumbents; produce updated leaderboard and Trio-era context coverage report.
- Recover and verify `phase111_hybrid_repair` (`data_local/reports/phase111_hybrid_repair_private.json`, `data_local/models_local/phase111_hybrid_repair/`) and evaluate it on the new window without retraining.
- Benchmark actual workloads and verify LSTM optimization parity (CPU vs GPU accumulation, buffer synchronization).
- Harden `phase111/trio_complementarity.py` against caller-boolean trust, mixed evidence classes, missing identities, per-target availability, and duplicates.
- Investigate and resolve the preexisting Swift `IsolationTests` failure (`23` assertions on `RetrospectiveResearchViews.swift`) without loosening safety checks, and run optional ONNX validation in an isolated environment if supported.
- Strictly offline and observational. Zero modifications to `Trio/`, `LoopKit/`, `TrioTests/`, `.github/`, signing, or distribution.
