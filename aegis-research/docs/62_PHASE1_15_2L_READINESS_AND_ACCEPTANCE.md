# Phase 1.15 & 2L — Prospective & Trio Complementarity Readiness, Runtime, and Acceptance

**Branch:** `aegis`  
**Retained Champion:** `phase19_baseline_epoch`  
**Reviewed Baseline:** `4b4f660bc447dfc52591f83996b1551142c7d334`

---

## 1. Prospective Protocol & Trio Complementarity Readiness

- **Prospective Minimum Criteria (`Gate 1C`):** At least `28` days of post-freeze prospective observations with `>= 50` non-overlapping 6-hour blocks. Historical Apple Health replays are never classified as genuine prospective predictions.
- **Primary Prospective Endpoint:** `120m` partial correlation of `|lgbm - lstm|` vs `|ens_err|` (controlling for 60m volatility and `|15m slope|`) and Method C (`C_disagreement_conformal`) interval score / empirical coverage vs frozen Method A (`A_frozen_intervals`), evaluated with `6h`/`12h`/`24h` elapsed-time block bootstrap.
- **Trio Complementarity Readiness (`REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED`):**
  - **Native scenarios kept separate:** `IOB`, `COB`, `UAM`, `ZT` (never averaged; `ZT` treated as conditional physiological scenario).
  - **Required timestamps & provenance:** `origin_utc`, `forecast_generated_utc`, `forecast_available_utc`, `native_forecast_generated_utc`, `native_forecast_available_utc`, per-target `target_utc` and `outcome_available_utc`, `artifact_sha256`, and `native_software_id`.
  - **Authorization & privacy:** Requires `consent == "granted_for_observational_research_only"`, external `reviewer_id` distinct from `study_id`, `review_timestamp_utc`, and matching `independent_review_receipt_sha256` (self-declared `independent_review_signoff="verified"` alone is rejected).
  - **Apple runtime requirements:** On-device HealthKit delivery latency, Xcode / Core ML / iPhone Duo testing remain host-gated on macOS CI / physical hardware.

---

## 2. Runtime & Resource Summary

- **Underlying glucose-model training:** `0` (`NONE`).
- **Redundant historical inference:** `0` (reused `86,572`-origin calibration and `77,838`-origin historical holdout archives + `560`-origin `phase114_real_eval` cache).
- **Reliability estimator fit + calibration (`fit_data=43,238`, `cal_data=43,286`):** `1.0661s` (target `< 120s`).
- **Full Phase 1.15 experiment (`prepare()` + 6 subgroup evaluations + 300-rep block bootstraps + turning points):** `103.42s`.

---

## 3. Mandatory Validation & Acceptance Matrix

| Check | Result | Scope / Notes |
|---|---|---|
| `ruff check aegis-research` | `PASS` | `All checks passed!` |
| `pytest -q aegis-research/tests` | `PASS` | `400 passed, 5 skipped` (`405` total; host-gated macOS/Core ML tests skipped on Windows) |
| WSL2 `swift test` (`aegis-observational`) | `PASS` | `85` tests, `0` failures (`14.834s`) |
| WSL2 `swift test` (`aegis-telemetry`) | `PASS` | `3` tests, `0` failures (`0.023s`) |
| `execute_gate1a()` | `PASS` | `overall_status: PASS` |
| Production Trio isolation | `PASS` | `0` modified files in `Trio/`, `LoopKit/`, `TrioTests/`, `.github/` |

---

## 4. Final Phase 1.15 & 2L Statuses

- **Existing champion:** `RETAINED` (`phase19_baseline_epoch`)
- **Underlying glucose-model training:** `NONE`
- **Reliability estimator:** `RESEARCH_ONLY` (`PROMISING_FOR_INDEPENDENT_EVALUATION` for `C_disagreement_conformal`)
- **New model promotion:** `NONE`
- **Frozen calibration:** `UNCHANGED`
- **Gate 1A:** `PASS` (fresh verification)
- **Gate 1C:** `PROSPECTIVE_VALIDATION_PENDING`
- **Real Trio complementarity:** `NOT_MEASURED`
- **Rare-event adoption:** `INSUFFICIENT_EVIDENCE`
- **Treatment:** `PROHIBITED`
- **Native validation:** `85` observational + `3` telemetry Swift tests passing on Linux/WSL2; macOS Xcode / Core ML / iPhone Duo hardware validation `BLOCKED` on Windows host
