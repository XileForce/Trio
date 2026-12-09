# Phase 1.16 — Pipeline Integrity, Portfolio Consolidation & Observational Readiness

**Branch:** `aegis`  
**Retained Champion:** `phase19_baseline_epoch`  
**Gate 1C:** `PROSPECTIVE_VALIDATION_PENDING` | **Real Trio Complementarity:** `REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED`

---

## 1. Pipeline Integrity & 7-Component Recovery Verification

- **Prior Feature-Artifact Hash Check ([`real_pipeline.py`](file:///C:/Github/Trio/aegis-research/ml_research/phase112/real_pipeline.py)):** `_predict_with_incremental_reuse()` now verifies `sha256_file(prev_features_path) == prev_ident.data_fingerprint` before loading `prev_inputs`. Tampering with `features_sequences.npz` while leaving the prediction bundle unchanged immediately disables reuse.
- **Run-Scoped Warm Epoch Verification:** `_ensure_epoch_verified()` runs `verify_sealed_epoch()` once per run (cached on `PersonalizedAegisHooks._verified_epoch_manifest`) and is enforced during `_stage_evaluation` so warm runs cannot accept tampered model trees.
- **Derived Bundle Quarantine & 7-Component Recovery (`560` origins):**

| Component | Action | Elapsed (s) | Re-inferences (`broad/recent/lstm/short`) | Blends (`parent/ens`) | Cache Hits / Misses / Quarantined |
|---|---|---:|---|---|---:|
| `broad` | corrupt | 2.018 | `1 / 0 / 0 / 0` | `1 / 1` | `6 / 0 / 3` |
| `recent` | delete | 2.177 | `0 / 1 / 0 / 0` | `1 / 1` | `6 / 1 / 2` |
| `parent` | delete | 2.176 | `0 / 0 / 0 / 0` | `1 / 1` | `6 / 1 / 1` |
| `lstm` | corrupt | 2.232 | `0 / 0 / 1 / 0` | `0 / 1` | `6 / 0 / 2` |
| `ensemble` | delete | 2.054 | `0 / 0 / 0 / 0` | `0 / 1` | `6 / 1 / 0` |
| `short_30m` | corrupt | 3.282 | `0 / 0 / 0 / 1` | `0 / 0` | `6 / 0 / 1` |
| `short_60m` | delete | 3.309 | `0 / 0 / 0 / 1` | `0 / 0` | `6 / 1 / 0` |

## 2. Reversal-Event Interpretation & Prospective Protocol

- **Reversal-Event Proxy:** `event_clustered_turning_points()` remains explicitly labeled `outcome_defined_retrospective: True` (an offline trajectory-reversal proxy, not live warning lead time).
- **Prospective Protocol (`Gate 1C`):** Retains `>= 28` days and `>= 50` non-overlapping 6-hour blocks as minimum prospective observation criteria (not proof of statistical power or clinical safety), with `120m` disagreement partial correlation and Method C vs Method A interval score as prespecified primary endpoints.
- **Trio Complementarity Prerequisites:** Keeps `IOB`, `COB`, `UAM`, `ZT` strictly separate (`ZT` conditional), requires contemporaneous on-device native forecasts and external review authorization (`REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED`).

## 3. Consolidated Research Portfolio Specification (A–G)

| ID | Component | Role | Status / Disposition | Primary Blocker (if any) |
|---|---|---|---|---|
| **A** | Dedicated 30m/60m LightGBM | Short-horizon point + native quantile forecasts | `RETAINED` (`phase15_epoch`) | Gate 1C / macOS Core ML parity |
| **B** | Extended LightGBM/LSTM Ensemble | 48-step (`0.5/0.5`) trajectory forecast | `RETAINED` (`phase19_baseline_epoch`) | Gate 1C / macOS Core ML parity |
| **C** | Frozen Uncertainty Calibration | Marginal conformal offsets + pads | `RETAINED` (`equal_weight_baseline.npz`) | — |
| **D** | Disagreement Reliability Estimator | Offline adaptive interval scaling | `FROZEN_RESEARCH_CANDIDATE` (`RESEARCH_ONLY`) | Gate 1C prospective validation |
| **E** | Contextual / Hybrid Challengers | Masked-feature tabular/LSTM challengers | `ARCHIVED` (not promoted) | Missing historical insulin/carb context |
| **F** | `apple_health_glooko_v1` Dataset | Enriched Glooko + Apple Health dataset | `PROCESSED` (`data_local/processed_glooko_v1/`) | Missing automated Omnipod 5 basal delivery |
| **G** | Context-Enriched Forecasting Exp. | 3-arm bolus-context comparison | `PROPOSED` (not executed) | Ready for next explicit research phase |
