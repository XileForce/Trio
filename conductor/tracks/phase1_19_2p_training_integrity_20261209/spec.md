# Specification — Phase 1.19 & 2P: Training Integrity and Horizon-Specialized Forecasting

**Branch:** `aegis`  
**Reviewed Baseline:** `1a668e5d9c99dd31256575e80a709bf88b6dd0d9`  
**Operating Mode:** Offline observational research only; production Trio unchanged; `Gate 1C` pending; treatment prohibited.

## Scope
1. **Wave 1:** Audit `tabular.mmap` materialization (`70,525` materialized vs `172,557` unmaterialized in `train_rows`), assess impact on Phases 1.17/1.18, and restrict training to verified materialized rows.
2. **Wave 2:** Replace `_build_125_for_recent_560()` with causal feature reconstruction (`event_utc <= origin_utc` and `available_utc <= origin_utc`), verify parity against `tabular.mmap` (`<= 1e-3`), and add adversarial tests.
3. **Wave 3:** Remediate Glooko cache verification (`glooko_v4_causal`, fail-closed `table_parquet_sha256` from immutable source) and non-future-informed coverage semantics, and run one bounded matched bolus comparison (`Arm B`, `Arm C`, `Arm N`).
4. **Wave 4:** Complete horizon-level portfolio comparison (`30m`, `60m`, `120m`, `240m`) including dedicated `30m`/`60m` LightGBM, statistical paired CIs, horizon specialization, and model-diversity diagnostics.
5. **Wave 5:** Preserve `reliability_method_c_v2` and audit `prep.contextual` / `feat_560` channel availability semantics.
6. **Waves 6–8:** Truthful 5-mode resumable CLI (`prepare`, `fit`, `predict`, `evaluate`, `report`), full training-input cache bindings, candidate inventory, future evaluation protocol, full validation, and public-safe docs `75`–`78`.
