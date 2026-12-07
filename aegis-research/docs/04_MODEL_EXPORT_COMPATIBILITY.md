# Project Aegis v3.0 — Model Export & Phase 2 Compatibility Assessment

**Branch:** `aegis` (`XileForce/Trio`)  
**Phase:** Phase 1.2 (Offline Research Only — **No Swift/Core ML implementation**)  
**Schema:** [`model_manifest_v2.schema.json`](file:///C:/Github/Trio/aegis-research/schemas/model_manifest_v2.schema.json)

---

## 1. Zero-Pickle Serialization Policy

Phase 1.2 prohibits `pickle`, `joblib`, `.pkl`, or `.pt` whole-object serialization for model artifacts to eliminate arbitrary code execution risks and ensure cross-version, cross-platform inspectability ahead of any future Phase 2 Core ML conversion.

All artifacts are persisted via `ml_research/artifacts.py` using declarative, versioned formats paired with a SHA-256 `artifact_hash` and `model_manifest_v2.schema.json` metadata.

### Serialization Inventory by Model Family

| Model Family | Phase 1.2 Serialization Format | Core ML / Phase 2 Export Path | Notes & Readiness |
| --- | --- | --- | --- |
| `Persistence` | Stateless rule | Native Swift / arithmetic | Ready (trivial) |
| `RidgeAR` / `Linear` | JSON coefficients, intercept, scaler mean/scale, imputer medians | Native Swift dot-product or `coremltools` linear regressor | Ready (exact numerical parity) |
| `BayesianRidge` | JSON posterior weights, alpha/lambda, scaler/imputer stats | Native Swift linear + analytic predictive variance | Ready (exact numerical parity) |
| `PKPD` (Physiological) | JSON `PKPDConfig` & fitted constants (`isf`, `csf`, `dia_hours`, etc.) | Pure Swift physiological state estimator | Ready (no external ML runtime) |
| `LightGBM` / `RecencyWeightedLightGBM` | LightGBM native text model (`model.txt`) + JSON preprocessing stats | `coremltools` tree ensemble converter or `LightGBM` C/Swift tree walker | Ready with `coremltools` conversion parity check in Phase 2 |
| `ResidualOverStatistical` | Composite JSON manifest referencing base linear JSON + residual LightGBM `model.txt` | Two-stage linear + tree ensemble | Ready (sum of two exportable stages) |
| `StackingEnsemble` | JSON meta-learner weights + sub-model manifest references | Swift meta-combination over exported sub-models | Ready (depends on base sub-models) |
| `CompactGRU` (`PyTorch`) | `safetensors` (`state_dict` tensors) + JSON architecture config & scaler stats | `torch.export` / `coremltools` `MLProgram` (`ct.convert`) | Ready (small fixed-sequence tensor input, `<=24` steps) |
| `ConformalCalibrator` | JSON quantile residuals (`q_lo`, `q_hi` / half-widths per horizon) | Native Swift post-processing | Ready |
| Hypo Classifiers (`Logistic` / `LightGBM` + `Platt`/`Isotonic`) | JSON coefficients or LightGBM `model.txt` + JSON calibration curve | `coremltools` + Swift piecewise-linear / sigmoid post-processing | Ready |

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
