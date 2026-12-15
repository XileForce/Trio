# Phase 1.56 — Independent Evaluation Data Acquisition

## 1. Verified Historical Trio Export Capabilities (Priority 0)

Read-only inspection of `Trio/Sources/Models/Determination.swift`, `Trio/Sources/Models/NightscoutStatus.swift`, `Trio/Sources/APS/OpenAPS/OpenAPS.swift`, `Trio/Sources/APS/Storage/DeterminationStorage.swift`, and `Trio/Sources/Services/Network/Nightscout/NightscoutAPI.swift`:

- **CoreData persistence (`OrefDetermination` + `Forecast` + `ForecastValue`):** Trio persists `deliverAt`, `bg`, `iob`, `cob`, `reason`, `isUploadedToNS`, and 5-minute forecast curves (`type` in `{"iob", "zt", "cob", "uam"}`, `(index, value)`).
- **Local JSON files (`enact/suggested.json`, `enact/enacted.json`):** Retain only the latest determination, not a multi-week historical archive.
- **Apple Health (`HealthKit` / `export.xml`):** Does **not** persist or export Trio `predBGs`.
- **Nightscout `devicestatus` (`/api/v1/devicestatus.json`):** `NightscoutStatus` uploads `openaps.suggested` / `openaps.enacted` (`Determination`), retaining `timestamp`/`deliverAt`, `bg`, `openaps.version`, `device`, and `predBGs` (`IOB`, `ZT`, `COB`, `UAM` `[Int]?`). This is the existing supported historical forecast export format.

## 2. Actual Original Prediction Record Availability

- Inspected `aegis-research/data_local/`: **zero** Nightscout `devicestatus.json` exports are present locally, and `data_local/processed_v2/*.parquet` contains `0` forecast columns (`native_trio_complementarity = REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED`).
- Per standing rules, missing Trio forecasts were not reconstructed and the active iPhone application container was not accessed.

## 3. Offline Import & Native Comparison Contract (Priorities 1 & 3)

Implemented `aegis-research/ml_research/phase147/trio_devicestatus_import.py`:

- `parse_trio_devicestatus_records`: parses Nightscout `devicestatus` JSON, preserves timezone-aware `timestamp`/`deliverAt`, separates `IOB`/`ZT`/`COB`/`UAM` into 48-step (`5m..240m`) arrays, distinguishes missing steps (`NaN`) from numeric `0.0`, rejects duplicate/conflicting origins, rejects missing-timezone/invalid timestamps, and preserves `openaps.version`.
- `align_trio_forecasts_for_evaluation`: aligns each curve family separately to evaluation origins (`max_lag_sec`), never pooling curves across families as independent observations.
- Validated on synthetic fixtures (`test_phase156_devicestatus_and_compat.py`).

## 4. Independent Glucose Data Availability & Eligibility (Priorities 2 & 4)

- Checked `aegis-research/data_local/`: no new Apple Health `export.xml` export is staged locally.
- `phase120a_eval_protocol_v1` (`new_export_eval --mode check`): `status = READY_AWAITING_NEW_OBSERVATIONS`, `min_independent_origin_utc = 1796973600`, `n_candidate_origins = 0`, `n_matured_60m_origins = 0`.
- Because `0` eligible new origins exist, no independent evaluation outcomes were inspected or scored.

## 5. Native Trio Baseline Coverage & Priority 5 Corrections

- **Native Trio baseline coverage:** `0` recorded origins (`UNAVAILABLE_NO_DEVICESTATUS_EXPORT`).
- **Priority 5 compatibility corrections (`treatment_input_compatibility.py`):**
  - Replaced relative ordering with `_exact_order_ok` checking exact equality against `EXTENDED_72_FEATURE_NAMES` and `SHORT_44_FEATURE_NAMES`.
  - Distinguished `evaluation_scope = "BOUNDED_PERSONALIZED_32_ORIGINS"` (`coverage_code == 2.0` observed on all `32` origins) from synthetic-only cases (`insulin_coverage_code < 2.0 masking`).
  - Required `verify_research_freeze` and `verify_conversion_provenance` before reporting `authenticated_provenance: true`.

## 6. Exact Owner Actions Required for Missing Data

1. **New glucose/context history:** Export a fresh Apple Health `export.xml` covering `>= 14` elapsed days (`>= 20` nonoverlapping 6h blocks) after `min_independent_origin_utc = 1796973600` (or `>= 28` days / `>= 50` blocks for Gate 1C prospective maturity) into a local gitignored path, and invoke `new_export_eval --export-xml <path> --mode check`.
2. **Optional native Trio comparison:** Export historical Nightscout `devicestatus.json` covering the same post-boundary window into local gitignored storage for `load_trio_devicestatus_file`.

## 7. Targeted Test Results

| Check | Outcome | Timing |
|---|---|---|
| `.venv/bin/ruff check` (Phase 1.56 files) | `All checks passed!` | — |
| `treatment_input_compatibility.py` | `authenticated_provenance: true`, `32` origins, `800` cells | `< 1s` |
| Targeted `pytest` (`4` files, incl. Phase 1.56) | `14` passed, `0` failed, `1` LightGBM deprecation warning | `2.73s` |

## 8. Dispositions

```text
Portfolio: RETAINED
Candidates: FROZEN
Training: NONE
Recalibration: NONE
Model promotion: NONE
Production modifications: NONE
Personalized mobile deployment: NONE
Gate 1C: PROSPECTIVE_VALIDATION_PENDING
Live observation: NOT_AUTHORIZED
Treatment: PROHIBITED
Evaluation data status: BLOCKED_AWAITING_OWNER_EXPORTS
```
