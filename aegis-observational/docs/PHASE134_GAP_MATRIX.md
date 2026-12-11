# Phase 1.34/2AE Final Gap Matrix (corrected in Phase 1.34A)

Synthetic-only research boundary on branch `aegis`. Nothing in this matrix
authorizes treatment, live observation or personalized deployment.

| Capability | Status | Evidence |
|---|---|---|
| Frozen Python restoration parity, historical | VERIFIED_PREVIOUSLY (owner workspace) | Recorded in Phase 1.33 (`aegis-research/docs/104_…`, `105_…`): 32 origins, 8/8 extended components + 4 short-horizon bundles. Not re-executed by Devin |
| Frozen Python restoration parity, fresh | NOT_PERFORMED in Devin | Private frozen models are absent on macOS; the restoration tests skip ("Workspace frozen models not present"). Requires owner-workspace execution |
| Synthetic desktop numerical parity | VERIFIED | macOS Swift suite 166 tests, 0 failures (staged synthetic fixtures); independent Python verification of trees, sequences, calibration, Method C, archive and segment integrity |
| Apple-native synthetic numerical parity | VERIFIED (simulator) | iPhone 17, iOS 26.5 simulator: 166 tests, 0 failures; full-scale prediction SHA-256 `3129d7cc…f566e` unchanged |
| Strict verified graph execution | VERIFIED synthetic | `VerifiedResearchGraph` scores only after artifact + numerical dependency binding against independent Python receipts (Phase 1.34A) |
| Personalized native numerical parity | NOT_PERFORMED | No personalized weights or fitted parameters were accessed |
| Unsupported treatment-derived raw input transformations | DOCUMENTED, not implemented | 25 of 72 extended features have no native raw construction (Phase 1.30): 23 are verified only for conditional masking on prepared values, 2 are masking controls |
| Unsupported model representations | DOCUMENTED, not implemented | Direct LightGBM model-text ingestion, categorical splits, linear leaves, non-identity objectives, zero-as-missing in the numeric converter, trees beyond native limits. These are representation limits, not raw feature transformations |
| Structural-scale initialization | VERIFIED at scale | 356,240 point nodes, 5,840 trees, 194 boosters; release cold initialization 606 ms (Phase 1.34) |
| Long-duration archive integrity | VERIFIED synthetic, bounded | Full integrity via `verifyIntegrity` / `verify_segmented_archive`; warm publication does not re-check sealed constituents (see PHASE134A_ACCEPTANCE.md) |
| Archive history completeness | VERIFIED only with an independently retained inventory | Without one, trailing or complete segment deletion is reported as an explicitly unverified status, not as verified history |
| iPhone Duo compatibility | DUO_SIMULATOR_NOT_AVAILABLE | No official Duo/foldable simulator type in Xcode 26.6 or 27.0 RC |
| Physical-device validation | NOT_PERFORMED | All numbers are macOS or simulator measurements |
| Independent safety review | NOT_PERFORMED | No external review commissioned |
| Trio integration | NOT_PERFORMED | Production Trio, LoopKit and TrioTests untouched |
| Prospective evaluation | PROSPECTIVE_VALIDATION_PENDING | Gate 1C unchanged; no live observation authorized |
| Treatment authority | PROHIBITED | No insulin recommendations, pump communication or operational alerts |
