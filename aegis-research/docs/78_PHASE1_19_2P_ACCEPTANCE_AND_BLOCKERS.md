# Phase 1.19 & 2P — Acceptance Verification, Runtime & Blockers

**Branch:** `aegis`  
**Reviewed Baseline:** `1a668e5d9c99dd31256575e80a709bf88b6dd0d9`  
**Status:** Complete (offline observational research only)

## 1. Resumable Artifact & Prediction Cache Verification

- **Model cache (`_save_or_load_arm_model_v2`):** binds `x_tr_sha256`, `y_tr_sha256`, `tr_origins_sha256`, `x_va_sha256`, `y_va_sha256`, `va_origins_sha256`, `materialization_mask_sha256`, `feature_names`, `horizon`, `availability_semantics`, `source_impl`, `dependency_versions`, and `model_sha256`, with immediate restoration parity (`atol=1e-6`).
- **Prediction cache (`data_local/phase119_predictions/`):** persists per-arm/per-split/per-horizon `.npz` + `.manifest.json` (`pred_sha256`, `origins_sha256`, `model_sha256`) and verifies checksums + origin alignment before metric evaluation.
- **Truthful 5-mode execution:** `--mode evaluate` (`fits=0`, `inference_calls=0`, `9.883s`) and `--mode report` (`fits=0`, `inference_calls=0`, `0.005s`) perform zero model fitting and zero inference.

## 2. Runtime & Resource Report

| Stage | Command | Observed Wall Time | Notes |
|---|---|---:|---|
| Matrix Audit | `python -m ml_research.phase119.audit_matrix` | `14s` | Audited `408,210` rows (`70,525` mat / `172,557` unmat) |
| 125-Feature Parity | `python -m ml_research.phase119.causal_features_125` | `19s` | `256` origins, `0` mask mismatches, `0.0` max diff |
| Glooko v4 Build | `python -m ml_research.phase119.glooko_v4_causal` | `< 10s` | Regenerated verified cache from `glooko_export/` |
| `--mode prepare` | `run_phase119 --mode prepare` | `20.213s` | `8.524s` / `1k` rows (`~1,470.9s` est. for `172,557` rows) |
| `--mode fit` | `run_phase119 --mode fit` | `22.49s` | `12` fresh fits on verified materialized rows |
| `--mode predict` | `run_phase119 --mode predict` | `11.426s` | `28` inference calls (incl. dedicated `30m`/`60m`) |
| `--mode evaluate` | `run_phase119 --mode evaluate` | `9.883s` | `0` fits, `0` inference calls (`< 30s` target met) |
| `--mode report` | `run_phase119 --mode report` | `0.005s` | `0` fits, `0` inference calls (`< 5s` target met) |
| Reliability Audit | `python -m ml_research.phase119.audit_reliability` | `16s` | `0.4318` fit vs `0.7303` `560` observed mask frac |
| Full Python Suite | `pytest -q tests` | `2m11s` | `418` passed, `5` skipped, `0` failed |

## 3. Mandatory Validation Matrix

| Check | Result | Notes |
|---|---|---|
| `uv run --project aegis-research ruff check aegis-research` | `All checks passed!` | Zero lint errors |
| `uv run --project aegis-research pytest -q aegis-research/tests` | `418` passed, `5` skipped, `0` failed (`423` total) | Includes `7` new Phase 1.19 tests (`test_phase119_*`); `5` pre-existing optional/host-gated skips |
| `aegis-observational` `swift test` (WSL2) | `85` executed, `0` failures | Linux host; HealthKit/Apple UI branches remain macOS/iOS host-gated |
| `aegis-telemetry` `swift test` (WSL2) | `3` executed, `0` failures | Linux host; HealthKit runtime host-gated |
| `ml_research.phase16.gate1a.execute_gate1a()` | `overall_status = PASS` | All 6 domains (`privacy_enforcement`, `leakage_tests`, `cache_correctness`, `artifact_roundtrip`, `manifest_validation`, `trio_isolation`) `PASS` |
| `git diff main --name-only -- Trio/ LoopKit/ TrioTests/ .github/` | Empty (`0` files) | Production Trio & CI untouched |

## 4. Final Statuses & Blocker Register

- **Existing glucose champion:** `RETAINED`
- **Original datasets and epochs:** `PRESERVED`
- **Historical training-matrix defect:** `CORRECTED` (training restricted to verified materialized rows)
- **Direct LightGBM candidate (`Arm B`):** `RESEARCH_CANDIDATE` (horizon-specialized `30m–60m` research candidate; no promotion)
- **Bolus-context candidate (`Arm C`):** `NO_MEANINGFUL_INCREMENTAL_VALUE` (further historical bolus-only searches `DEFERRED`)
- **New LSTM training:** `NONE`
- **Reliability estimator (`Method C`):** `RESEARCH_ONLY`
- **Production changes / New model promotion:** `NONE`
- **Gate 1A:** `PASS`
- **Gate 1C:** `PROSPECTIVE_VALIDATION_PENDING`
- **Native Trio complementarity:** `REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED`
- **Treatment:** `PROHIBITED`
