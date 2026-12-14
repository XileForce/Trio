# Aegis Phase 1.41A — Offline Parity Hardening & Review Closure

Date: 2026-12-14
Branch: `aegis` (baseline `e55e1382534b86fbda7933db0cbf0de17185b059`)
Environment: Apple M5 Pro, 24GB unified memory, Xcode 27.2, Swift 6.4.2, Python 3.12.12

## 1. Executive Summary

Phase 1.41A is a bounded corrective patch resolving demonstrated safety, contract, provenance, and desktop-isolation defects in the Phase 1.41 standalone offline parity utility (`aegis-offline-parity/`), reference-generation tooling (`aegis-research/ml_research/phase141/reference_generator.py`), and synthetic fixture staging (`aegis-observational/scripts/stage_synthetic_fixtures.py`).

No model training, recalibration, promotion, production Trio edits, or personalized native inference were executed.

## 2. Defects Corrected

### 2.1 Priority 0 — Safe Synthetic Fixture Staging (`aegis-observational/scripts/stage_synthetic_fixtures.py`)
- Replaced destructive `shutil.rmtree(dest)` on arbitrary `--dest` paths with `_validate_destination()`.
- Rejects symlink destinations, symlink components inside the repository, protected repository/private artifact roots (`models_local`, `data_local`, `aegis-research`, `aegis-observational`, `Trio`, etc.), and any existing non-empty directory lacking `OWNERSHIP_MARKER` (`.aegis_synthetic_fixture_stage.json` with schema `aegis.synthetic_fixture_stage.v1`).
- Stages into a unique `tempfile.TemporaryDirectory` under the destination parent, acquires an exclusive `fcntl.flock` lock file, and performs atomic directory replacement with backup rollback on failure.
- Validates generated `lstm_typed_step_v1_fp32.mlpackage` and `lstm_typed_step_v1_fp16.mlpackage` `weight.bin` SHA-256 digests against independently pinned Phase 1.24 manifests (`aegis-observational/docs/phase124-native-evidence/fp32.manifest.json`, `fp16.manifest.json`) and `reference_tensors.npz` (`53e5a20c...`) before publication.
- Added disposable safety tests in `aegis-research/tests/test_phase141a_fixture_staging.py` verifying rejection of non-empty unowned directories, private/repo roots, symlink destinations, and preservation of existing valid fixtures when staging fails before publication.

### 2.2 Priority 1 — Hardened Offline Parity Contracts (`aegis-offline-parity/`)
- **Evidence Authenticity (`ParityContract.swift`, `ParityEngine.swift`, `main.swift`):** Separated supplied-array numerical comparison (`comparisonScope`) from `artifactAuthenticity` and `executionProvenance`. Explicitly rejects `authorized_private_offline` and non-synthetic comparison scopes until independent review establishes an authenticated private execution boundary (`VERIFICATION_NOT_EXECUTED`).
- **Component-Specific Contracts (`ComponentSpec`):** Replaced the single global tensor shape/feature contract with per-component specifications covering `featureSchema`, `featureOrder`, `inputShape`, `outputShape`, `horizons`, `expectedOriginIds`, `tolerance`, and `minimumRequiredTolerance`. Rejects empty/duplicate IDs, non-positive dimensions/horizons, unknown tolerance keys, and tolerance overrides looser than component minimums (retaining the 0.001 mg/dL FP32 ceiling).
- **Origin & Horizon Completeness:** Validates exact expected `expectedOriginIds` coverage (detecting missing, unexpected, duplicate, or reordered origins), required horizon coverage, and validity-mask agreement. Horizons with zero valid comparison cells return `REFERENCE_UNAVAILABLE` rather than reporting zero error.
- **Numerical Robustness (`stableStats`):** Replaced naive squared-error accumulation with scaled sum-of-squares (`scale = maxAbs`) and explicit finite guards across subtraction, squaring, RMSE, and JSON encoding.

### 2.3 Priority 2 — Reference-Generation Integrity (`aegis-research/ml_research/phase141/reference_generator.py`)
- **Explicit Provenance & Origin Binding:** Preserves `NEWLY_GENERATED_FROZEN_PYTHON_REFERENCE` provenance (`build_reference_manifest` with schema `aegis.phase141_reference_manifest.v1`) and binds `origin_ids` directly into the NPZ archive alongside component roles, horizons, and feature schema SHA-256 digests.
- **Complete Short-Horizon Verification (`validate_short_horizon_repeat_and_quantiles`):** Verifies deterministic repeat agreement across all four arrays (`point`, `low`, `hi` / `high`, `abstention`), quantile ordering, finite values on valid cells, and exact origin counts (rejecting empty/incomplete samples).
- **Method C Reference Contract (`compute_method_c_reference_arrays`):** Validates `(N>0, 48)` input shapes, finite valid outputs, and validity-mask consistency without modifying or recalibrating the frozen Method C artifact.
- **Safe Output Publication (`generate_frozen_private_references`):** Validates destination via `assert_private_output_path` before directory creation, refuses silent overwrites when `allow_overwrite=False`, and keeps `aegis-research/data_local/phase141_references/` separate from `models_local/` and the pinned freeze receipt (`94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4`).

### 2.4 Priority 3 — Mechanically Enforced Desktop Isolation
- Added compile-time `#if !os(macOS) #error(...) #endif` guards across `aegis-offline-parity/Sources/AegisOfflineParityCore/ParityContract.swift`, `ParityEngine.swift`, and `aegis-offline-parity/Sources/AegisOfflineParityCLI/main.swift`.
- `aegis-offline-parity/Package.swift` has zero dependencies on `Trio`, `LoopKit`, `HealthKit`, or iOS targets. Note: having no network-dependent code is distinct from OS-level sandbox network denial, which is not claimed here.

## 3. Verification & Regression Results

### 3.1 Targeted Phase 1.41A Runs (Executed After Final Edits)
| Suite / Check | Command | Executed | Passed | Failed | Skipped | Runtime |
|---|---|---:|---:|---:|---:|---:|
| Offline Parity Swift | `swift test --package-path aegis-offline-parity` | 5 | 5 | 0 | 0 | 0.003s |
| Targeted Python (ref gen, staging, privacy) | `.venv/bin/pytest -v tests/test_phase141_reference_generation.py tests/test_phase141a_fixture_staging.py tests/test_privacy.py tests/test_phase16_privacy.py` | 17 | 17 | 0 | 0 | 4.19s |
| Ruff lint (`aegis-research` modified files) | `.venv/bin/ruff check ml_research/phase141/reference_generator.py ml_research/privacy.py tests/test_phase141_reference_generation.py tests/test_phase141a_fixture_staging.py tests/test_privacy.py` | — | pass | 0 | — | <1s |
| macOS Observational Swift (with staged fixtures) | `stage_synthetic_fixtures.py` + `AEGIS_INTEGRATED_FIXTURES=... swift test --package-path aegis-observational` | 172 | 172 | 0 | 0 | 4.026s |
| Telemetry Swift | `swift test --package-path aegis-telemetry` | 3 | 3 | 0 | 0 | 0.004s |

Note on `stage_synthetic_fixtures.py` lint: `ruff check` under `aegis-research/pyproject.toml` (80-char line limit) reports 30 `E501` line-length warnings on `aegis-observational/scripts/stage_synthetic_fixtures.py` (which sits outside `aegis-research`).

### 3.2 Preserved Phase 1.41 Historical Baselines (Not Re-Run in Full)
- iPhone 17 simulator (`AegisObservationalTests`): `172 passed, 0 skipped, 0 failed` (Phase 1.41 baseline).
- Official iPhone Duo simulator (`iOS-27-2-iPhone19-4`, `AegisObservationalTests`): `172 passed, 0 skipped, 0 failed` (Phase 1.41 baseline).
- Full Python suite (81 files, Phase 1.41 baseline): `470 collected: 458 passed, 2 failed` (historical-cache-gated: `test_phase15_inventory_does_not_claim_unhashed_lightgbm_forecasts`, `test_actual_restoration_when_the_baseline_epoch_is_published`), `10 skipped, 0 deselected` (`4` excluded in `test_phase16_wave2_training.py`, `2` uncollected optional modules).

## 4. Independent Review Checklist (`aegis-offline-parity` & Reference Tooling)

1. **Exact source revision:** Branch `aegis`, Phase 1.41A commit (parent `e55e1382534b86fbda7933db0cbf0de17185b059`).
2. **Trust-boundary architecture:** Desktop-only macOS SwiftPM package (`aegis-offline-parity`) accepting explicit JSON comparison requests; no `Trio`, `LoopKit`, `HealthKit`, pump, or live sensor linkage; synthetic-only harnesses in `aegis-observational` remain unchanged.
3. **Artifact identity limitations:** `ParityEngine` verifies supplied expected-vs-observed metadata strings and explicitly flags `artifactAuthenticity` and `executionProvenance` as unverified for supplied JSON arrays; it does not itself authenticate private Core ML packages on disk.
4. **Reference provenance & completeness:** Private references generated by `reference_generator.py` carry `NEWLY_GENERATED_FROZEN_PYTHON_REFERENCE`, bind `origin_ids` in the NPZ and `aegis.phase141_reference_manifest.v1`, and do not overwrite existing accepted references without `allow_overwrite=True`.
5. **Numerical acceptance criteria:** Per-component tolerances enforced; FP32 ceiling `0.001 mg/dL`; `ComponentSpec.tolerance` cannot be loosened below `minimumRequiredTolerance`; zero-cell horizons return `REFERENCE_UNAVAILABLE`.
6. **Negative test evidence:** `OfflineParityTests` (5 tests) covers rejected `authorized_private_offline` / untrusted scope, missing/reordered/duplicate origins, 0-cell horizons, tolerance loosening, nonfinite/overflow inputs, and `VERIFICATION_NOT_EXECUTED`; `test_phase141_reference_generation.py` (4 tests) and `test_phase141a_fixture_staging.py` (2 tests) cover incomplete repeats, Method C shape/nonfinite guards, overwrite refusal, and unsafe staging destinations.
7. **Privacy restrictions:** `assert_private_output_path` and `safe_open_private_output` enforce local private containment; no private weights, observations, or reference arrays enter Git or remote context.
8. **Desktop isolation evidence:** `#if !os(macOS)` compile-time error guards in all `aegis-offline-parity` Swift sources; zero mobile targets in `Package.swift`; explicit CLI invocation only.
9. **Remaining private execution authorization requirements:**
   - *Software / numerical reviewer (independent of coding agent):* Review `aegis-offline-parity/`, `reference_generator.py`, and the future private Core ML loader / freeze-receipt authenticator before permitting `authorized_private_offline` execution.
   - *Clinical / operational safety reviewer:* Required separately before any prospective evaluation or non-research operational use (not required merely to review the isolated array comparator).

## 5. Retained Dispositions

```text
Portfolio: RETAINED
Candidates: FROZEN
Training: NONE
Recalibration: NONE
Model promotion: NONE
Production modifications: NONE
Personalized native parity: AWAITING_REVIEW
Gate 1C: PROSPECTIVE_VALIDATION_PENDING
Live observation: NOT_AUTHORIZED
Treatment: PROHIBITED
```
