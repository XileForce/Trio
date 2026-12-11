# Phase 1.34/2AE Final Gap Matrix

Synthetic-only research boundary. All statuses as of the Phase 1.34 final
acceptance commit on branch `aegis`. Nothing in this matrix authorizes
treatment, live observation or personalized deployment.

| Capability | Status | Evidence |
|---|---|---|
| Frozen Python restoration parity | PENDING_LOCAL_EXECUTION | Requires private frozen models on the owner workspace; not run on macOS in Phase 1.34 (the audit's restoration tests skip with "Workspace frozen models not present"). The audit now derives restoration status from measured parity records, with shape validation, instead of hardcoded success |
| Portable synthetic numerical parity | VERIFIED | Swift macOS suite 140 tests, 0 failures (staged fixtures); independent Python verification of trees, sequences, calibration, Method C and archive integrity |
| Apple-native synthetic parity | VERIFIED | iPhone 17 simulator (iOS 26.5) suite passes with staged synthetic Core ML fixtures; integrated workflow parity within existing tolerances; full-scale prediction SHA-256 `3129d7cc…f566e` unchanged across the point-only migration and the CryptoKit SHA-256 adoption |
| Structural-scale initialization | VERIFIED at scale | Exactly 356,240 point nodes, 5,840 trees, 194 boosters, two graphs; cold initialization measured in debug and optimized release builds (see PHASE134_NATIVE_ACCEPTANCE.md) |
| Long-duration archive integrity | VERIFIED synthetic | Segmented `aegis_shadow_segment_v1` archive measured at 128/512/1,024/2,048/8,064 generations with independent Python cross-verification; publication no longer re-verifies the full history per record |
| Personalized native parity | NOT_PERFORMED | Requires private frozen artifacts on the user's local workspace; synthetic interfaces are ready but no personalized weights were accessed |
| Unsupported raw transformations | DOCUMENTED, not implemented | Direct LightGBM model-text ingestion, categorical splits, linear leaves, non-identity objectives, zero-as-missing in the numeric converter, trees beyond native limits |
| Physical-device validation | NOT_PERFORMED | All performance numbers are macOS or simulator measurements and must not be extrapolated to physical iPhone hardware |
| Independent safety review | NOT_PERFORMED | No external review has been commissioned |
| Trio integration | NOT_PERFORMED | Production Trio, LoopKit and TrioTests untouched; integration boundaries documented in PHASE128_FUTURE_TRIO_OBSERVATION_BOUNDARIES.md |
| Prospective evaluation | PROSPECTIVE_VALIDATION_PENDING | Gate 1C unchanged; no live observation authorized |
| Treatment authority | PROHIBITED | No insulin recommendations, pump communication or operational alerts exist in this work |
