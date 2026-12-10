# Phase 1.21 & 2R — Validation Benchmark & Acceptance Report

**Phase:** 1.21 & 2R (`aegis` branch)  
**Baseline Commit:** `b6d9985452c64ebd8ffc9d6d09e435b66f8fc6dc`  
**Gate 1C:** Pending (offline observational research only; treatment integration prohibited)

## 1. Automated Verification Results

| Check | Command / Entry Point | Result |
|---|---|---|
| Ruff Format & Lint | `uv run --project aegis-research ruff check aegis-research` | `All checks passed!` (exit `0`) |
| Full Python Test Suite | `uv run --project aegis-research pytest -q aegis-research/tests` | `431` passed, `5` skipped, `0` failed (exit `0`) |
| Phase 1.21 Readiness & Archive Tests | `uv run --directory aegis-research pytest -q tests/test_phase121_readiness_and_archive.py` | `5` passed, `0` failed (exit `0`) |
| `aegis-observational` Swift Tests | `wsl -e bash -lc "cd /mnt/c/Github/Trio/aegis-observational && swift test"` | `85` passed, `0` failed (exit `0`) |
| `aegis-telemetry` Swift Tests | `wsl -e bash -lc "cd /mnt/c/Github/Trio/aegis-telemetry && swift test"` | `3` passed, `0` failed (exit `0`) |
| Gate 1A Acceptance | `ml_research.phase16.gate1a.execute_gate1a()` | `overall_status: PASS` (`privacy_enforcement`, `leakage_tests`, `cache_correctness`, `insulin_quality`, `manifest_validation`, `artifact_roundtrip`, `trio_isolation`) |
| Production Trio Isolation | `git diff main --name-only -- Trio/ LoopKit/ TrioTests/ .github/` | Empty (zero files modified) |
| Evaluator Parity Audit | `ml_research.phase121.readiness_audit.verify_evaluator_parity` | `PASS` across all 10 checked arrays (`n_origins: 32`, `max_abs_diff <= 2.3e-5`) |
| New-Export Runner (`--mode check`) | `ml_research.phase120.new_export_eval --mode check` | `READY_AWAITING_NEW_OBSERVATIONS`, `freeze_verified: true`, `fits: 0`, `inference_calls: 0` |

## 2. Readiness Disposition

- **Offline Research Evaluator & Shadow Archive:** Ready for post-boundary prospective evaluation (`min_independent_origin_utc: 1796973600`) and immutable `.jsonl.gz` archival (`aegis_shadow_archive_v1`).
- **Apple Native / Core ML / HealthKit Runtime:** `APPLE_NATIVE_VALIDATION_BLOCKED_BY_HOST` on local Windows + WSL2 host (requires macOS + Xcode + iOS SDK / disconnected test device).
- **Treatment & Dosing Authority:** Strictly `OFF` / prohibited.
