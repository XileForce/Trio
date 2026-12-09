# Phase 1.17 & 2N — Runtime, Validation, and Final Acceptance

**Branch:** `aegis`  
**Reviewed Baseline:** `a48fb1628dfec7adda13cce097271fa06666097e`

---

## 1. Runtime & Resource Summary

- **Corrected reliability experiment (`run_reliability_final.py`, full array/mask cross-process parity):** `76.676s` (target `< 180s`).
- **Training-ready `apple_health_glooko_v2` build (`47/50` aligned segments, `8,044` verified Glooko boluses):** `6.53s` (target `< 10s` warm Glooko processing).
- **Vectorized 4 observed-bolus features + masks (`408,210` origins, `delay=0s` & `300s`):** `0.129s` (target `< 60s`).
- **Controlled matched LightGBM experiment (Arms B, C, Neg. Ctrl across `30m`, `60m`, `120m`, `240m` + subgroups + delay/masking stress):** `45.55s` (`train_times`: `30m=9.5s`, `60m=8.85s`, `120m=6.03s`, `240m=4.69s`).
- **Underlying LSTM retraining:** `0` (`NONE`).

## 2. Mandatory Validation Matrix

| Check | Result | Scope / Notes |
|---|---|---|
| `ruff check aegis-research` | `PASS` | `All checks passed!` |
| `pytest -q aegis-research/tests` | `PASS` | `407 passed, 5 skipped` (`412` total; 5 host-gated macOS/Core ML tests skipped on Windows) |
| WSL2 `swift test` (`aegis-observational`) | `PASS` | `85` tests, `0` failures (`9.809s`) |
| WSL2 `swift test` (`aegis-telemetry`) | `PASS` | `3` tests, `0` failures (`0.022s`) |
| `execute_gate1a()` | `PASS` | `overall_status: PASS` |
| Production Trio isolation | `PASS` | `0` modified files in `Trio/`, `LoopKit/`, `TrioTests/`, `.github/` |

## 3. Final Phase 1.17 & 2N Statuses

- **Original Apple Health snapshots:** `PRESERVED` (`processed/`, `processed_v2/`).
- **Original Glooko source:** `PRESERVED` (`glooko_export/`, gitignored).
- **Corrected enriched dataset:** `VERSIONED` (`data_local/processed_glooko_v2/`, `apple_health_glooko_v2`).
- **Context coverage:** `VERIFIED` (`47/50` segments, `8,044` verified Glooko boluses, `875` observed bolus days).
- **Existing glucose champion:** `RETAINED` (`phase19_baseline_epoch`).
- **New LightGBM research fits:** `COMPLETED` (`NO_MEANINGFUL_INCREMENTAL_VALUE`, `C - B = +0.2269 mg/dL` at `60m`).
- **New LSTM training:** `NONE` (subsequent neural-context retraining not justified).
- **New model promotion:** `NONE`.
- **Reliability estimator:** `FROZEN_RESEARCH_CANDIDATE` (`reliability_method_c_v2/`, `RESEARCH_ONLY`, `cross_process_restoration_max_diff = 0.0`).
- **Gate 1A:** `PASS` (fresh verification).
- **Gate 1C:** `PROSPECTIVE_VALIDATION_PENDING`.
- **Real Trio complementarity:** `NOT_MEASURED`.
- **Rare-event adoption:** `INSUFFICIENT_EVIDENCE`.
- **Treatment:** `PROHIBITED`.
- **Production changes:** `NONE`.
- **Native validation:** `85` observational + `3` telemetry Swift tests passing on Linux/WSL2; macOS Xcode / Core ML / iPhone Duo hardware validation `BLOCKED` on Windows host.
