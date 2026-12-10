# Phase 1.19 — Reliability Clarification, Candidate Inventory & Future Protocol

**Branch:** `aegis`  
**Status:** Offline observational research only; `Gate 1C` pending (`PROSPECTIVE_VALIDATION_PENDING`); `REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED`.

## 1. Reliability Research Clarification (`Method C` & `Method D`)

`aegis-research/ml_research/phase119/audit_reliability.py` audited `reliability_method_c_v2` and the 19 ordered channels in `prep.contextual` (`(408210, 288, 19)`) vs `feat_560["windows"]` (`(560, 288, 19)`) without rerunning fitting:
- **`Method C` (`reliability_method_c_v2`) preserved:** `recent_trio_560` matched-point interval score = `158.6066` vs frozen reference `167.8285`, coverage = `88.07%`, mean width = `111.04 mg/dL`, cross-process restoration parity = `0.0`.
- **Channel Availability Clarification (`np.isfinite()` vs Physiological Observation):**
  - `all_19_finite_frac`: `0.7896` (fit) vs `0.8478` (`recent_560`) — includes binary mask/flag channels that are always finite (`0.0`/`1.0`).
  - `value_channels_only_finite_frac`: `0.6668` (fit) vs `0.7590` (`recent_560`).
  - `explicit_observed_mask_positive_frac` (`*_observed > 0`): **`0.4318`** (fit) vs **`0.7303`** (`recent_560`).

## 2. Frozen Candidate Inventory

| Candidate | Supported Horizons | Required Inputs | Artifact Identity | Status | Notes |
|---|---|---|---|---|---|
| Dedicated `30m`/`60m` LightGBM | `30m`, `60m` | `44` causal CGM/clock features (no treatment) | `models_local/frozen_phase1_3/C1_NEAR_RT_{30m,60m}_LightGBM.*` | **RETAINED** | Leads `recent_trio_560` at `30m`/`60m`; abstention-aware. |
| Extended Calibrated Ensemble (`0.5` Parent + `0.5` LSTM) | `15m..240m` (48-step) | `72` base + `19`-ch `288`-step sequence | `models_local/phase19_baseline_epoch/` | **RETAINED** | Strongest `120m`/`240m` holdout anchor; preserved as baseline. |
| Contextual LSTM | `15m..240m` (48-step) | `19`-ch `288`-step sequence | `models_local/phase19_baseline_epoch/lstm/` | **RETAINED** | Leads `recent_trio_560` at `240m` (`34.6415`). |
| `Arm B` Direct LightGBM (`phase119_arm_b_v1`) | `30m, 60m, 120m, 240m` | `125` causal base+glucose+circadian features | `data_local/models/phase119_arm_b_v1/` | **RESEARCH_CANDIDATE** | Materialized-row corrected; competitive at `30m–60m`; no promotion. |
| `Arm C` Glooko v4 Bolus LightGBM | `30m..240m` | `125` + `7` Glooko v4 bolus features (`132`) | `data_local/models/phase119_arm_c_v1/` | **DEFERRED** | `NO_MEANINGFUL_INCREMENTAL_VALUE`; bolus searches stopped. |
| `Method C` Reliability Estimator | `15m..240m` | Parent LGBM + Contextual LSTM disagreement | `data_local/models/reliability_method_c_v2/` | **RESEARCH_ONLY** | Not applied to new LightGBM models; offline uncertainty only. |
| `Method D` Multivariable Conformal | `15m..240m` | `9` covariates + disagreement | Evaluated in Phase 1.18 | **DEFERRED** | Higher shift sensitivity (`cov=0.8691`, `score=163.30`). |
| Archived Hybrid Candidates | `15m..240m` | `125` tabular + sequence | `models_local/phase19_rejected_challengers/` | **ARCHIVED** | Preserved for historical reproducibility only. |

## 3. Fixed Future Independent Evaluation Protocol

1. **Evidence Tiers (Strictly Separated):**
   - *Previously inspected historical holdout* (`77,838` origins) and *previously inspected `recent_trio_560`* (`560` origins): exploratory only; never re-used as independent proof.
   - *New retrospective export observations* (strictly after `last_inspected_cutoff + 4h` purge): first independent offline check.
   - *Genuine prospective predictions* generated prior to outcome realization: required for `Gate 1C`.
2. **Prespecified Comparison:** Evaluate frozen `dedicated_short_lgbm` (`30m`/`60m`), `calibrated_ensemble` / `raw_ensemble`, `contextual_lstm`, `Arm B` (`phase119_arm_b_v1`), and `reliability_method_c_v2` with zero refitting or recalibration.
3. **Minimum Sample & Endpoints:** Require `>= 14` days (`>= 20` independent 6h blocks) of post-freeze observations; primary endpoints are `30m`/`60m`/`120m`/`240m` MAE, 6h/12h/24h block-bootstrap CIs, `p95`/`p99` tail error, and `90%` conformal interval coverage/score.

## 4. Native Trio Complementarity Prerequisites

- `REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED` remains active: historical Glooko records do not provide Trio's native contemporaneous IOB, COB, UAM, and ZT prediction curves.
- Live phone collection, treatment influence, and native Apple runtime deployment remain **PROHIBITED** pending `Gate 1C` and explicit owner authorization.
