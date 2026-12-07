# Project Aegis v3.0 — Model Export & Phase 2 Compatibility Assessment

**Branch:** `aegis` (`XileForce/Trio`)  
**Phase:** Phase 1.2 (Offline Research Only — **No Swift/Core ML implementation**)  
**Schema:** [`model_manifest_v2.schema.json`](file:///C:/Github/Trio/aegis-research/schemas/model_manifest_v2.schema.json)

---

## 1. Zero-Pickle Serialization Policy

Phase 1.2 prohibits `pickle`, `joblib`, `.pkl`, or `.pt` whole-object serialization for model artifacts to eliminate arbitrary code execution risks and ensure cross-version, cross-platform inspectability ahead of any future Phase 2 Core ML conversion.

All artifacts are persisted via `ml_research/artifacts.py` using declarative, versioned formats paired with a SHA-256 `artifact_hash` and `model_manifest_v2.schema.json` metadata.

### Serialization Inventory by Model Family

Phase 1.3 freezes **only** the three supported research champion families (`RidgeAR`, `LightGBM`, `LightGBM_Over_RidgeAR`) with verified zero-pickle round-trip parity (`max_abs_diff < 1e-5`). Unsupported experimental families are explicitly marked below and excluded from frozen prospective evaluation.

| Model Family | Phase 1.3 Frozen Support | Serialization Format | Core ML / Phase 2 Export Path |
| --- | --- | --- | --- |
| `RidgeAR` | **Supported (Frozen Champion)** | Pure JSON (`coef`, `intercept`, `scaler`, `imputer`) | Native Swift dot-product or `coremltools` linear regressor |
| `LightGBM` | **Supported (Frozen Champion)** | LightGBM native text (`model.txt` strings in JSON) + JSON gate/conformal | `coremltools` tree ensemble converter or C/Swift tree walker |
| `LightGBM_Over_RidgeAR` | **Supported (Frozen Champion)** | Composite JSON (`RidgeAR` params + residual `LightGBM` text boosters) | Two-stage linear + tree ensemble |
| `Persistence` | Stateless baseline | Stateless rule | Native Swift arithmetic |
| `PKPD` (Physiological) | Research approximation only | JSON `PKPDConfig` & constants (not therapy settings) | Pure Swift physiological estimator |
| `XGBoost` / `BayesianRidge` / `LightGBM_Recency` / `Ensemble_Convex` | **Unsupported for Freeze** | Not serialized in Phase 1.3 | Excluded from Phase 1.3 freeze |
| `CompactGRU` / `CausalTCN` (`PyTorch`) | **Unsupported for Freeze** | Not serialized in Phase 1.3 (experimental challengers only) | Deferred unless sequence challengers outperform GBDTs |

---

## 2. Manifest v2 Contract (`model_manifest_v2.schema.json`)

Every saved model bundle must validate against `schemas/model_manifest_v2.schema.json` with required fields:

- **Identity & Provenance:** `model_id`, `model_family`, `code_commit`, `config_hash`, `feature_schema_hash`, `input_data_schema`, `local_training_fingerprint`
- **Scope & Regime:** `training_cutoff`, `controller_regime`, `availability_scenario`, `forecast_horizon`, `required_feature_groups`
- **Preprocessing & Calibration:** `preprocessing_version`, `calibration_version`, `abstention_configuration`
- **Integrity & Reproducibility:** `artifact_hash` (64-hex SHA-256), `random_seeds`, `dependency_versions`
- **Safety Invariants (Const):**
  - `intended_research_use`: `"offline_observational_research_only"`
  - `prohibited_for_treatment`: `true`

Runtime loaders verify `prohibited_for_treatment is True` and `intended_research_use == "offline_observational_research_only"` alongside SHA-256 `artifact_hash` validation before scoring.

---

## 3. Phase 2 Readiness Gaps (Deferred Until Gate 1 Approval)

1. **Live HealthKit Arrival Latency:** Phase 1.2 confirmed (read-only) a Trio `UUID` vs `String` predicate mismatch causing 24h repeated CGM upserts in Apple Health. Prospective arrival latency of direct CGM / HealthKit streams on-device can only be measured in Phase 2.
2. **Core ML Numerical Parity Suite:** `coremltools` conversion and macOS/iOS parity tolerances (`max_abs_diff < 1e-4`) are explicitly deferred to Phase 2.
3. **On-Device Memory & Battery Budget:** `CompactGRU` (`safetensors`) and `LightGBM` tree ensembles are compact enough for Apple Neural Engine / CPU inference, but latency profiling on target hardware is deferred to Phase 2.
