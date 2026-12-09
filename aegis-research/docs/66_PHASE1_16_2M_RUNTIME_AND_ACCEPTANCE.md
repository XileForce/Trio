# Phase 1.16 & 2M — Runtime, Validation, and Final Acceptance

**Branch:** `aegis`  
**Reviewed Baseline:** `df9a54dc34175b2e084ab4be081247880ad0dad4`

---

## 1. Runtime & Resource Summary

- **Reproducible reliability experiment (`run_reliability_final.py`, 43,238 fit + 43,286 cal + 77,838 holdout + 560 recent, end-to-end + matched-point + cross-process parity):** `92.025s` (target `< 180s`).
- **7-component deletion/corruption recovery (`560` origins):** `2.018s` (`broad`), `2.177s` (`recent`), `2.176s` (`parent`), `2.232s` (`lstm`), `2.054s` (`ensemble`), `3.282s` (`short_30m`), `3.309s` (`short_60m`).
- **Underlying glucose-model retraining:** `0` (`NONE`).
- **Glooko ingestion & cross-source reconciliation (`glooko_export/` -> `apple_health_glooko_v1`):** `parse_sec = 0.026s` (cached; cold `< 4s`), `reconcile_sec = 4.746s` (targets `< 30s` / `< 120s`).
- **Glooko ingestion tests (synthetic master archive):** `< 1s` (`2` tests).

---

## 2. Mandatory Validation Matrix

| Check | Result | Scope / Notes |
|---|---|---|
| `ruff check aegis-research` | `PASS` | `All checks passed!` |
| `pytest -q aegis-research/tests` | `PASS` | `404 passed, 5 skipped` (`409` total; 5 host-gated macOS/Core ML tests skipped on Windows) |
| WSL2 `swift test` (`aegis-observational`) | `PASS` | `85` tests, `0` failures (`12.061s`) |
| WSL2 `swift test` (`aegis-telemetry`) | `PASS` | `3` tests, `0` failures (`0.021s`) |
| `execute_gate1a()` | `PASS` | `overall_status: PASS` |
| Production Trio isolation | `PASS` | `0` modified files in `Trio/`, `LoopKit/`, `TrioTests/`, `.github/` |

---

## 3. Final Phase 1.16 & 2M Statuses

- **Glooko export:** `PROCESSED` (`glooko_export/` ingested immutably; `12` CSVs, `407,756` canonical CGM, `8,830` boluses, `1,619` basal schedule/suspend, `913` daily totals).
- **Glooko source archive:** `UNCHANGED` (`.gitignore` exclusions verified).
- **Timestamp alignment:** `MEASURED_ALIGNED` (`America/Los_Angeles`, `89.26%` matched against Apple Health CGM, `30.0s` median residual, `109` DST ambiguous rows masked).
- **Unified dataset:** `VERSIONED` (`data_local/processed_glooko_v1/`, `apple_health_glooko_v1`).
- **Original Apple Health snapshots:** `PRESERVED` (`processed/` and `processed_v2/` untouched).
- **Historical insulin enrichment:** `QUANTIFIED` (`8,830` Glooko boluses added -> `12,772` unified insulin records; `train` 6h bolus coverage `0% -> 35.77%`, `cal` `0% -> 45.09%`, `holdout` `72.60%`).
- **Actual automated basal completeness:** `PARTIAL_UNKNOWN_OMNIPOD5` (all `1,619` Glooko basal `Insulin Delivered (U)` fields empty; `548` CGM-only no-insulin days).
- **Previously unsupported 27 features:** `REASSESSED` (`4` bolus `NEWLY_SUPPORTED`, `3` basal `BLOCKED_BY_SOURCE_SEMANTICS`, `9` IOB/BGI `BLOCKED_BY_SOURCE_SEMANTICS`/`PARTIALLY_SUPPORTED`, `6` carbs/COB `PARTIALLY_SUPPORTED`, `5` fat/protein/manual `STILL_UNSUPPORTED`).
- **Existing glucose champion:** `RETAINED` (`phase19_baseline_epoch`).
- **Underlying glucose-model training:** `NONE`.
- **New contextual-model experiment:** `PROPOSED` (3-arm bounded bolus-context experiment ready for next explicit research phase).
- **Reliability estimator:** `FROZEN_RESEARCH_CANDIDATE` (`C_disagreement_conformal`, `RESEARCH_ONLY`, cross-process parity `0.0`).
- **Frozen glucose calibration:** `UNCHANGED`.
- **Production changes:** `NONE`.
- **Gate 1A:** `PASS` (fresh verification).
- **Gate 1C:** `PROSPECTIVE_VALIDATION_PENDING`.
- **Real Trio complementarity:** `NOT_MEASURED`.
- **Rare-event adoption:** `INSUFFICIENT_EVIDENCE`.
- **Treatment:** `PROHIBITED`.
- **Native validation:** `85` observational + `3` telemetry Swift tests passing on Linux/WSL2; macOS Xcode / Core ML / iPhone Duo hardware validation `BLOCKED` on Windows host.
