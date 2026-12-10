# Phase 1.20 & 2Q — Runtime, Acceptance Verification & Blocker Register

**Branch:** `aegis`  
**Reviewed Baseline:** `cf4fe3ff05c3a1657b3dcbe7c70e88295e06189a`  
**Status:** Complete (offline research freeze & independent-evidence readiness)

## 1. Batch-Scaling & Zero-Fit Runtime Report

- **Zero new training / zero redundant inference:** `0` glucose-model fits, `0` reliability fits, and `0` redundant historical inference calls were executed in Phase 1.20.
- **Preserved 5-mode execution:** `run_phase119 --mode evaluate` (`fits=0`, `inference_calls=0`, `9.719s`) and `--mode report` (`fits=0`, `inference_calls=0`, `0.0049s`).
- **Batch-scaling measurement (`phase120/audits.py::measure_batch_scaling`, reusing `IndexedSequenceBuilder`):**
  - `builder_init_sec = 0.774s`
  - `288`-step sequence scaling: `n=64` (`0.246s`, `3.841s/1k`), `n=256` (`0.262s`, `1.024s/1k`), `n=512` (`0.542s`, `1.059s/1k`).
  - Full `125`-feature batch at `n=512`: `2.597s` (`5.072s/1k` marginal vs `8.524s/1k` at `n=256`), confirming fixed setup costs distorted the earlier `24.5`-minute extrapolation (`~14.6` minutes at `5.072s/1k`, deferred as future opportunity only).
- **Phase 1.20 Audit & Readiness Runtimes:** `phase120.audits` (`34s`), `phase120.freeze_and_registry` + `new_export_eval --mode check` (`19s`, `check` alone `1.554s`).

## 2. Mandatory Validation Matrix

| Check | Result | Notes |
|---|---|---|
| `uv run --project aegis-research ruff check aegis-research` | `All checks passed!` | Zero lint errors |
| `uv run --project aegis-research pytest -q aegis-research/tests` | `422` passed, `5` skipped, `0` failed (`427` total, `2m22s`) | Includes `4` new Phase 1.20 tests (`test_phase120_freeze_and_integrity.py`); `5` pre-existing optional/host-gated skips |
| `aegis-observational` `swift test` (WSL2) | `85` executed, `0` failures | Linux host; HealthKit/Apple UI branches remain macOS/iOS host-gated |
| `aegis-telemetry` `swift test` (WSL2) | `3` executed, `0` failures | Linux host; HealthKit runtime host-gated |
| `ml_research.phase16.gate1a.execute_gate1a()` | `overall_status = PASS` | All 6 domains (`privacy_enforcement`, `leakage_tests`, `cache_correctness`, `artifact_roundtrip`, `manifest_validation`, `trio_isolation`) `PASS` |
| `git diff main --name-only -- Trio/ LoopKit/ TrioTests/ .github/` | Empty (`0` files) | Production Trio & CI untouched |

## 3. Final Statuses & Explicit Blocker Register

- **Existing glucose champion:** `RETAINED`
- **Direct LightGBM (`phase119_arm_b_v1`):** `FROZEN_RESEARCH_CANDIDATE`
- **Bolus-context LightGBM (`phase119_arm_c_v1`):** `EXPLORATORY_SIGNAL_RETAINED_FOR_INDEPENDENT_EVALUATION` (strict `-0.15 mg/dL` 6h-CI criterion not established)
- **Reliability `Method C` (`reliability_method_c_v2`):** `FROZEN_RESEARCH_CANDIDATE` (`RESEARCH_ONLY`)
- **Further historical model searches:** `DEFERRED`
- **New glucose-model / reliability training:** `NONE`
- **New model promotion / Production changes:** `NONE`
- **Gate 1A:** `PASS`
- **Gate 1C:** `PROSPECTIVE_VALIDATION_PENDING`
- **Native Trio complementarity:** `REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED`
- **New-export evaluation runner:** `READY_AWAITING_NEW_OBSERVATIONS`
- **Treatment:** `PROHIBITED`
