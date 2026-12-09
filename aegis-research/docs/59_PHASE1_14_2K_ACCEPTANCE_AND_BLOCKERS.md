# Phase 1.14 & 2K — Benchmarks, Acceptance Matrix, and Blockers

**Branch:** `aegis`  
**Retained Epoch:** `phase19_baseline_epoch`  
**Gate 1C:** `PENDING`  
**Treatment Influence:** `PROHIBITED`

---

## 1. Component-Recovery & Short-Horizon Cache Benchmark

Measured on the 560-origin new window (`data_local/processed_v2/` + `models_local/phase19_baseline_epoch/` + `data_local/freeze/phase15_epoch/`):

| Workload | Wall Time (s) | `incumbent_trains` | `lgbm_broad/recent` | `lstm_inferences` | `short_horizon_inferences` | `cache_hits / misses` |
|---|---:|---:|---:|---:|---:|---:|
| Cold run | 119.9255 | 0 | 1 / 1 | 1 | 2 | 0 / 7 |
| Report-only change | 0.1261 | 0 | 0 / 0 | 0 | 0 | 0 / 0 |
| Metric-only change | 1.9164 | 0 | 0 / 0 | 0 | 0 | 0 / 0 |
| Deleted-LSTM recovery (`resume=True`) | 2.9038 | 0 | 0 / 0 | 1 | 0 | 6 / 1 |

- Report-only and metric-only edits trigger `0` inference calls across all models, including dedicated 30m/60m short-horizon LightGBM models.
- Deleting only the LSTM bundle triggers dependency-specific recovery (`["predictions", "ensemble", "calibration", "evaluation"]`) in `2.9038s` with `6` cache hits, `1` cache miss, and `0` LightGBM or short-horizon re-inferences.

---

## 2. Verification & Acceptance Matrix

| Check | Result | Scope / Notes |
|---|---|---|
| `ruff check aegis-research` | `PASS` | `All checks passed!` |
| `pytest -q aegis-research/tests` | `PASS` | `394 passed, 5 skipped` (399 total) |
| WSL2 `swift test` (`AegisTelemetry`) | `PASS` | `85 tests, 0 failures` (`12.14s`) |
| `execute_gate1a()` | `PASS` | `overall_status: PASS` |
| Production Trio isolation | `PASS` | `0` modified files in `Trio/`, `LoopKit/`, `TrioTests/`, `.github/` |

---

## 3. Open Blockers & Host-Gated Items

- **Gate 1C:** `PENDING` (prospective post-freeze observational data required).
- **Trio Complementarity:** `REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED` (provenance validation hardened; requires Phase 2 on-device observational Trio telemetry).
- **macOS / Core ML / iPhone Duo:** `BLOCKED` on Windows host (SwiftUI build, Core ML conversion/parity, and physical device testing require macOS CI / physical hardware).
