# Phase 1.17 — Corrected Reliability Experiment & Artifact Integrity

**Branch:** `aegis`  
**Corrected Artifact:** `data_local/models/reliability_method_c_v2/` (`FROZEN_RESEARCH_CANDIDATE`, `RESEARCH_ONLY`)  
**Runner:** `uv run --project aegis-research python -m ml_research.phase116.run_reliability_final`

---

## 1. Feature-Extraction Defect & Resolution

- **Root Cause:** Phase 1.16 flattened `prep.cgm` (`(408210, 288, 4)` sequence tensor) as a 1D vector and used `(origins // 3600) % 24` (UTC hour) instead of local time, producing artifactual `origin_cgm` (`41.0357`), `volatility_60m` (`70.3972`), and `slope_15m` (`std = 8.1052`).
- **Fix ([`reliability_estimator.py`](file:///C:/Github/Trio/aegis-research/ml_research/phase115/reliability_estimator.py)):** Added `extract_causal_origin_context()` enforcing `event_utc <= origin_utc` and `available_utc <= origin_utc` on canonical CGM records (`prep.tables["cgm"]` and `processed_v2/cgm.parquet`) and deriving local hours from `utc_offset_min` / `ZoneInfo("America/Los_Angeles")`.

## 2. Corrected Matched-Point Comparison (`alpha = 0.10`, `runtime = 76.676s`)

| Dataset (`n`) | Method | Marg. Cov | Width (mg/dL) | Interval Score | Comp. Traj. | Hi-Dis Cov | `Method - A` Score Diff (95% Block CI) |
|---|---|---:|---:|---:|---:|---:|---|
| `historical_holdout_all` (`77,838`) | A_frozen_intervals | 0.8976 | 116.2725 | 155.8730 | 0.5809 | 0.8434 | — |
| `historical_holdout_all` (`77,838`) | B_horizon_empirical | 0.8971 | 115.9784 | 155.9359 | 0.5819 | 0.8419 | — |
| `historical_holdout_all` (`77,838`) | **C_disagreement_conformal** | **0.8991** | **115.4179** | **154.3506** | 0.5683 | **0.9040** | **`-1.5224` `[-2.4454, -0.6683]` (`1,097` 6h blocks)** |
| `historical_holdout_all` (`77,838`) | D_multivariable_conformal | 0.9034 | 114.2154 | 149.9433 | 0.5682 | 0.9073 | `-5.9297` `[-7.2123, -4.8207]` (`1,097` 6h blocks) |
| `recent_trio_560` (`560`) | A_frozen_intervals | 0.8718 | 116.3213 | 167.8285 | 0.5812 | 0.7315 | — |
| `recent_trio_560` (`560`) | B_horizon_empirical | 0.8715 | 116.0265 | 167.9867 | 0.5775 | 0.7296 | — |
| `recent_trio_560` (`560`) | **C_disagreement_conformal** | **0.8807** | **111.0401** | **158.6066** | **0.5941** | **0.7764** | **`-9.2219` `[-13.2108, -5.0911]` (`9` 6h blocks)** |
| `recent_trio_560` (`560`) | D_multivariable_conformal | 0.8398 | 96.7160 | 178.7442 | 0.5037 | 0.6833 | `+10.9157` `[-21.6806, 50.4975]` (`9` 6h blocks) |

## 3. Corrected Method D Covariate Diagnostics & Artifact Integrity

| Covariate | `fit_data` Mean (Std) | `recent_trio_560` Mean (Std) | Standardized Mean Diff |
|---|---:|---:|---:|
| `context_avail_frac` | 0.8351 (0.0088) | 0.8931 (0.0520) | **+6.5898** |
| `disagreement_120m` | 19.5311 (14.6713) | 15.1935 (11.8380) | -0.2957 |
| `volatility_60m` | 11.6262 (8.5725) | 9.9613 (7.8877) | -0.1942 |
| `origin_cgm` | 174.3111 (54.1576) | 183.8500 (54.7763) | +0.1761 |
| `local_hours` | 11.4553 (6.9124) | 11.6143 (6.9863) | +0.0230 |
| `slope_15m` | -0.0010 (1.1366) | 0.0036 (0.9414) | +0.0040 |

With realistic `origin_cgm` (`174.31 vs 183.85`) and `volatility_60m` (`11.63 vs 9.96`) confirmed, **`context_avail_frac` (`SMD = +6.5898`)** is identified as the primary driver of Method D's undercoverage (`0.8398`). `DisagreementReliabilityArtifact` (`v2`) binds full input/target arrays, frozen component hashes, calibration ID, and dependency versions, validates parameter bounds on restoration, and achieves `cross_process_restoration_max_diff = 0.0` across complete arrays and validity masks.
