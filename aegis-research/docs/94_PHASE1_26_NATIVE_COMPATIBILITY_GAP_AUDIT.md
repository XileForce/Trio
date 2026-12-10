# Phase 1.26 — Native Compatibility Gap Audit (Actual vs Synthetic)

**Phase:** 1.26 & 2W (`aegis` branch, baseline `5925ce7c763cdebf22742a27667434b370e4e3d2`)

## 1. Source-Backed Compatibility Matrix

Compared against `aegis-observational/Sources/AegisObservationalCore/SyntheticIntegratedResearch.swift`, `PHASE125_INTEGRATED_NATIVE_ACCEPTANCE.md`, and `PHASE125_LOCAL_AND_DISCONNECTED_CHECKLIST.md`:

| Dimension | Phase 1.25 Synthetic App | Actual Frozen Personalized Portfolio | Gap Classification |
|---|---|---|---|
| Tree Model Family & Width | 3 representative `CompiledLightweightModel` trees (`60` features + `horizon_minutes`) | `frozen_phase1_3` (`44`f), `phase19` `broad`/`recent` (`72`f), `Arm B` (`125`f), `Arm C` (`132`f) | **REPRESENTATIVE_SYNTHETIC** (real LightGBM boosters not exported to JSON) |
| Contextual LSTM Architecture | `lstm_typed_step_v1`, `ctx=288`, `19ch + 19mask = 38`, `31,177` params, `[1,48,3]` | Identical architecture (`TypedLSTM`, `ctx=288`, `19ch`, `38` packed, `31,177` params, `48` steps; `144` rejected) | **EXACT_CONTRACT_MATCH** (weights are synthetic vs private) |
| Contextual Normalization & Inverse Transform | Toy affine `(raw - 2) / 4` and `110 + 12 * q50` | Frozen per-channel stats (`sidecar["channel_stats"]`) + `target_scale` / `target_center` in `mg/dL` | **TOY_VS_FROZEN_GAP** |
| Ensemble Weights & Calibration | `0.75 * tree + 0.25 * lstm + 2` | `parent_blend` (`broad`+`recent`) blended `0.5 / 0.5` with `lstm` + 48 `offsets` + `floor` | **TOY_VS_FROZEN_GAP** |
| Method C Reliability Arithmetic | Exact formula (`max(a + b * |lg - ls|, 1.0)`, `q * errHat`) with toy `[3, 0.125, 1.5]` | Exact same formula in Python (`DisagreementReliabilityArtifact`) with 48 fitted `(a, b, q)` vectors | **EXACT_FORMULA_TOY_COEFFICIENTS** |
| Archive V2 Schema & Integrity | `aegis_shadow_archive_v2` JSONL + SHA-256 digests + atomic generations | Verified 100% compatible with `shadow_archive.py`; repeated scenario IDs rejected on conflict | **EXACT_COMPATIBLE_CONTRACT** |
| Apple Runtime / Core ML / Simulator | Measured PASS on Mac (`Xcode 26.6`, `iPhone 17` sim) using synthetic fixtures | Not run on personalized artifacts (`PENDING_TRUSTED_APPLE_ENVIRONMENT`) | **APPLE_RUNTIME_UNEXECUTED_ON_PRIVATE** |

## 2. Tree & Contextual Feature Contract Audit

- **44-feature (`frozen_phase1_3` / `phase15_epoch`):** Causal CGM history and clock features (zero treatment inputs).
- **72-feature (`phase19_baseline_epoch` broad/recent):** Causal CGM, wearables/sleep/activity, circadian clock, and masked treatment slots (`mask_unobserved_treatments`).
- **125-feature (`phase119_arm_b_v1`):** `build_causal_125_features` contract verified exact match (`arm_b_direct_125: 125`, `x_125_matches_arm_b: true`).
- **132-feature (`phase119_arm_c_v1`):** Exact 125 base features + `7` Glooko v4 observed-bolus features (`BOLUS_FEATURE_NAMES`).
- **Native Gap:** `NativeContextualFeatures.swift` currently defines a 13-feature retrospective interface and `SyntheticIntegratedResearch.swift` maps 60 synthetic slots; full 44/72/125/132 causal feature builders and frozen 19-channel `IndexedSequenceBuilder` + `channel_stats` normalization are not yet implemented in Swift.

## 3. Cached Scorecard, Archive & Readiness Audit

- **Cached Scorecard (`COMPLETE_VERIFIED_BUNDLE`):** Scratch evaluation on 32 workspace origins + `targets_48_manifest.json` + `embed_origins=True` matched `_compute_full_scorecard()` exactly (`by_horizon_exact_match: true`, `uncertainty_exact_match: true`, `fits: 0`, `recalibrations: 0`, `inference_calls: 0`).
- **Phase 1.25 Archive Compatibility:** Verified `1` record round-trip and confirmed conflicting duplicate scenario record IDs (`"ordinary"`) are rejected (`repeated_scenario_id_conflict_rejected: true`).
- **Independent Evaluation Readiness (`--mode check` on `processed_v2`):** `READY_AWAITING_NEW_OBSERVATIONS` (`freeze_verified: true`, `evaluation_registry_present: true`, `min_independent_origin_utc: <redacted_local_boundary>`, `n_origins: 0`). *(Exact boundary timestamp redacted in Phase 1.27; prior Git history is unchanged.)*
