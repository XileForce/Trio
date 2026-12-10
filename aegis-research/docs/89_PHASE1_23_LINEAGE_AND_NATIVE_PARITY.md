# Phase 1.23 — Short-Horizon Lineage & Portable Native Parity

**Phase:** 1.23 & 2T (`aegis` branch, baseline `a53203e568f5a9a01a4952e30a037c56e8e37142`)  
**Status:** Offline, synthetic, and observational only. Zero new training, zero model selection against holdout outcomes, zero production Trio changes.

## 1. Dedicated Short-Horizon Lineage Resolution (Wave 1)

Verified via [lineage_and_validation.py](file:///C:/Github/Trio/aegis-research/ml_research/phase123/lineage_and_validation.py) (`phase123_short_horizon_lineage_addendum_v1.json`, `freeze_overwritten: false`, `selection_performed: false`):

1. **`data_local/freeze/phase15_epoch` (Phase 1.5 lineage, commit `9e2a19fb2`):**
   - Referenced by `docs/59_PHASE1_14_2K_ACCEPTANCE_AND_BLOCKERS.md`, `docs/65_PHASE1_16_PORTFOLIO_AND_OBSERVATIONAL_READINESS.md`, and `data_local/phase114_real_eval`.
   - `30m` (`a7bf368a2b1ae9c4...`) and `60m` (`adca7f18a75b5bd5...`): verified `0.0` max abs diff and `0` mask mismatches against `data_local/phase114_real_eval/prediction_cache` (`parity_ok: true`).
2. **`models_local/frozen_phase1_3` (Phase 1.3 lineage, commit `257a9841f`):**
   - Referenced by `docs/77_PHASE1_19_RELIABILITY_AND_FROZEN_CANDIDATE_INVENTORY.md`, `phase120a_research_freeze_v2`, and `ml_research/phase120/new_export_eval.py`.
   - `30m` (`3e4e83b491ad470a...`) and `60m` (`6c15a341a4151333...`): verified `0.0` max abs diff and `0` mask mismatches on deterministic self-restoration (`parity_ok: true`).
3. **Preservation:** Both artifact families and the Phase 1.20A freeze receipt (`94afb3a35848ae8c...`) remain untouched.

## 2. Missingness-Safe Native Synthetic Harness & Method C Arithmetic (Wave 2)

- **No Zero-Substitution ([main.swift](file:///C:/Github/Trio/aegis-observational/Sources/AegisSyntheticHarness/main.swift)):**
  - Removed all `pointMgDl ?? 0` / `q05 ?? 0` / `q95 ?? 0` fallbacks in `AegisSyntheticHarness`.
  - When any ensemble member abstains or returns `nil`/non-finite, the step emits `NSNull()` (`null`) in `ml_forecasts[key]`, sets `forecast_availability[key] = false`, and omits `uncertainty[key]`.
- **Portable Synthetic Method C ([MethodCReliability.swift](file:///C:/Github/Trio/aegis-observational/Sources/AegisObservationalCore/MethodCReliability.swift)):**
  - Implemented `SyntheticMethodCReliability` mirroring `ml_research/phase115/reliability_estimator.py`: enforces `researchOnly` + `prohibitedForTreatment`, validates `forecastComponentIDs` and `normalizationID`, propagates `nil`/non-finite inputs to `validMask[h] = false`, clamps `errHat = max(a + b * |lg - ls|, 1.0)`, computes `halfWidth = q * errHat`, preserves `point` verbatim, and enforces `low <= point <= high`.
  - Verified by [MethodCReliabilityTests.swift](file:///C:/Github/Trio/aegis-observational/Tests/AegisObservationalTests/MethodCReliabilityTests.swift).
- **Contextual LSTM Contract Boundary:**
  - Retained `lstm_typed_step_v1` (`288` steps, `19` channels, `19` masks, `38` packed width, `48 x 3` output, `31,177` parameters; `144` rejected). Native Apple Core ML execution remains `UNAVAILABLE_HOST_FRAMEWORK_BLOCKED` on Windows/WSL2.
