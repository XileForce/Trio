# Phase 1.20 — Research Freeze Manifest & Independent Evaluation Protocols

**Branch:** `aegis`  
**Freeze Manifest:** `phase120_research_freeze_v1`  
**New-Export Runner Status:** `READY_AWAITING_NEW_OBSERVATIONS`  
**Gate 1C:** `PROSPECTIVE_VALIDATION_PENDING` | **Trio Complementarity:** `REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED`

## 1. Consolidated Research Freeze Portfolio (`A–G`)

| ID | Candidate | Horizons | Contract / Inputs | Disposition | Key Limitations / Notes |
|---|---|---|---|---|---|
| **A** | Dedicated `30m`/`60m` LightGBM | `30m`, `60m` | `44` causal CGM/clock features (`phase1_3_c1_near_rt_44`) | **RETAINED** | Native quantile trees; `0.32%` holdout abstention |
| **B** | Frozen Extended Ensemble (`0.5` Parent + `0.5` LSTM) | `15m..240m` | `72` base + `19`-ch `288`-step sequence (`phase19_baseline_epoch`) | **RETAINED** | Calibrated via `equal_weight_baseline.npz` |
| **C** | Contextual LSTM | `15m..240m` | `19`-ch `288`-step sequence (`contextual_288`) | **RETAINED** | Leads `recent_trio_560` at `240m` (`34.6415`) |
| **D** | Phase 1.19 Direct LightGBM (`phase119_arm_b_v1`) | `30m, 60m, 120m, 240m` | `125` causal features (`selected_contract_125`) | **FROZEN_RESEARCH_CANDIDATE** | 4 point horizons only; `recent_560` vs short inconclusive |
| **E** | Phase 1.19 Bolus LightGBM (`phase119_arm_c_v1`) | `30m, 60m, 120m, 240m` | `125` + `7` Glooko v4 bolus (`132`) | **EXPLORATORY_SIGNAL_RETAINED_FOR_INDEPENDENT_EVALUATION** | Strict MII not established; conditional on Glooko coverage |
| **F** | Method C Uncertainty (`reliability_method_c_v2`) | `15m..240m` | `Parent LGBM` + `Contextual LSTM` disagreement | **FROZEN_RESEARCH_CANDIDATE** | Offline conformal uncertainty only; not for `Arm B`/`C` |
| **G** | `phase119_arm_n_v1`, Method D, Hybrid Challengers | varies | Diagnostic / archived | **DIAGNOSTIC_OR_ARCHIVED** | Not forecasting candidates |

All candidates carry `prohibited_for_treatment: true`. No adaptive switching, weight tuning, or model promotion is authorized.

## 2. Separated Independent Evidence Protocols

| Protocol | Minimum Sample | Evidence Classification | Gate 1C Sufficiency |
|---|---|---|---|
| **New Retrospective Export Replay** | `>= 14` days & `>= 20` 6h blocks | Preliminary offline evidence (`new_retrospective_export_replay`) | Insufficient alone; does **not** lower Gate 1C |
| **Genuine Prospective Validation (`Gate 1C`)** | `>= 28` days & `>= 50` eligible non-overlapping 6h blocks | Pre-outcome predictions generated before outcome realization | Required for `Gate 1C` review (not clinical safety proof) |

Elapsed-time blocks are not assumed statistically independent; block-bootstrap CIs (`6h`, `12h`, `24h`) and dependence-aware metrics are required.

### Prespecified Comparison Families & Criteria
1. **Short-Horizon:** `dedicated_short_lgbm` vs `phase119_arm_b_v1` at `30m` and `60m`.
2. **Extended-Horizon:** `phase19_baseline_epoch` (`raw_ensemble` / `calibrated_ensemble`) & `contextual_lstm` vs `phase119_arm_b_v1` at `120m` and `240m`.
3. **Bolus Context:** `phase119_arm_c_v1` vs matched `phase119_arm_b_v1` at the prespecified `60m` endpoint (`0.15 mg/dL` MII).
4. **Uncertainty:** `reliability_method_c_v2` vs `equal_weight_baseline.npz` on `Parent LGBM` + `Contextual LSTM`.

Required metrics on identical eligible origins and common target definitions: `availability_pct`, `abstention_pct`, `MAE`, `RMSE`, `bias`, `med_ae`, `p95_ae`, `p99_ae`, `directional_accuracy_pct`, and `90%` interval score/coverage where intervals exist.

## 3. Evaluation-History Registry & Reusable New-Export Runner

- **`EvaluationHistoryRegistry` (`ml_research/phase120/freeze_and_registry.py`):** tracks `78,398` combined unique inspected origins (`77,838` historical holdout + `560` `recent_trio_560`), separating `last_inspected_origin_utc` from `last_inspected_outcome_utc` (`+ 240m`), plus `14,400s` (4h) purge boundary, and blocks any overlap.
- **Reusable Runner (`ml_research/phase120/new_export_eval.py`):** enforces registry boundaries, builds only newly eligible causal features, runs frozen candidates with `fits = 0` and `recalibrations = 0`, and currently reports **`READY_AWAITING_NEW_OBSERVATIONS`** (`n_eligible_new_origins = 0`).

## 4. Native Trio Complementarity Boundaries

- `REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED`: historical Glooko records cannot supply Trio's contemporaneous `IOB`, `COB`, `UAM`, and `ZT` curves.
- Live phone collection and treatment integration remain **PROHIBITED**; observational study authorization and macOS/iOS runtime validation are separate external prerequisites (not circularly gated on `Gate 1C` completion).
