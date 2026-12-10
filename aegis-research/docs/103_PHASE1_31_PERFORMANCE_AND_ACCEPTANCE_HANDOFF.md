# Phase 1.31 — Performance Investigation, Readiness & Native Handoff

**Phase:** 1.31 & 2AB (`aegis` branch, baseline `717f5ed45ee1d46d5a4d40f50b9d26b62592714d`)

## 1. Tree Initialization & Point-Only Representation Investigation

Phase 1.30 measured `97,447.384 ms` initialization for `194` boosters (`5,840` trees, `356,240` point nodes) and `37.425 ms` warm median inference. Source inspection of `OfflineResearchModels.swift` and `CompiledLightweightModel.swift` establishes:
1. **3x Point-Only Duplication:** `SyntheticNumericBooster.compile()` populates `quantileHeads["0.05"] = point` and `quantileHeads["0.95"] = point` even for point-only extended models, compiling `356,240 * 3 = 1,068,720` `FlatTreeNode` instances instead of `356,240`.
2. **Double JSON Sealing & Digest Pass:** `artifact.sealed()` encodes the 3x tree JSON payload to compute SHA-256, and `CompiledLightweightModel.init()` calls `validateIntegrity()` which re-encodes and re-hashes the JSON payload and validates every tree node in Swift.
3. **Recommendation for Devin:** Introduce a separately verified point-only `LightweightModelArtifact` representation (skipping `0.05`/`0.95` heads when `modelFamily == "lightgbm_point_only"` while preserving quantile heads for short-horizon models) and move offline sealing/digest verification ahead of runtime flat-tree loading.

## 2. Archive Growth Investigation (`SyntheticShadowArchive.swift`)

Phase 1.30 measured publication latency growing from `2.543 ms` (`0` gens) to `12.956 ms` (`128` gens). `SyntheticShadowArchive.publish()` performs an $O(N)$ directory scan reading and JSON-decoding every existing `archive_manifest.json` on each write.  
**Actionable Proposal:** Maintain an append-only digest index (e.g., `.aegis_digest_index.json` + SHA-256 sidecar) verified against the immutable `archive_manifest.json` snapshot count/digest on startup/restart, turning per-write conflict checks into $O(1)$ lookups while preserving immutable snapshots, duplicate-conflict rejection, exact replay, and restart recovery.

## 3. Independent Evaluation Readiness & Stage Runtimes

- **Readiness (`--mode check` on `processed_v2`):** `READY_AWAITING_NEW_OBSERVATIONS` (`freeze_verified: true`, `n_origins: 0`; evaluation registry untouched).
- **Stage Runtimes:** Freeze verification `0.078 s` | Schema equality `0.238 s` | 206-booster bounds `3.780 s` | Short-horizon audit `0.009 s` | 32-origin restoration `8.348 s` | Masking & readiness `1.925 s` (total `14.378 s`).

## 4. Portable WSL2 Swift & Python Regression Results

- **WSL2 Swift (`aegis-observational`):** `93 passed, 1 failed` (`OfflineResearchVerificationTests.testSourceBackedOfflineContracts` threw `fixture("kit integrity")` due to Windows Git `core.autocrlf=true` CRLF vs macOS LF SHA-256 in `phase130_v2/*.json`).
- **WSL2 Swift (`aegis-telemetry`):** `3 passed, 0 failed`.
- **Sanitized Requirements for Next Devin Track:** (1) Enforce `OfflineResearchPreparation.maskPrepared` inside integrated extended graph evaluation; (2) add explicit `requires_insulin` guard to `SyntheticShortHorizon`; (3) benchmark point-only artifact envelope without 3x quantile duplication; (4) implement verified $O(1)$ archive digest index.

## 5. Final Statuses (Section 21)

| Item | Status |
|---|---|
| Existing forecasting portfolio | `RETAINED` |
| Research candidates (`Arm B`, `Arm C`) | `FROZEN` |
| New training / recalibration / reliability fitting / model promotion / production changes | `NONE` |
| Frozen representation verification | `VERIFIED` (`206/206` boosters within limits) |
| Frozen Python restoration | `VERIFIED` (`8/8` components, `32` origins) |
| Portable synthetic native verification | `PARTIAL_CRLF_FIXTURE` (`93/94` WSL observational, `3/3` WSL telemetry) |
| Personalized Apple-native inference & physical-device validation | `NOT_PERFORMED` |
| Live observation | `NOT_AUTHORIZED` |
| Gate 1A | `PASS` (freshly verified) |
| Gate 1C | `PROSPECTIVE_VALIDATION_PENDING` |
| Native Trio complementarity | `NOT_MEASURED` |
| Treatment | `PROHIBITED` |
