# Phase 1.26 & 2W — Acceptance & Remaining macOS Requirements

**Phase:** 1.26 & 2W (`aegis` branch, baseline `5925ce7c763cdebf22742a27667434b370e4e3d2`)  
**Assigned Agent:** Local Windows / GPU coding agent only.

## 1. Final Local Regression Verification

| Check | Result | Notes |
|---|---|---|
| Ruff (`phase126/` + touched tests) | `All checks passed!` | Zero lint/format issues in Phase 1.26 deliverables |
| Six previously skipped private tests | `6 passed, 0 failed` (`12.29 s`) | All 6 private-artifact regressions passed on `5925ce7c7` |
| Full Python regression suite (`pytest -q aegis-research/tests`) | `445` passed, `6` skipped, `0` failed (`3m 47s`) | 5 legacy skips + 1 POSIX-shell skip (`test_native_handoff_continues_after_first_failure` on `nt`) |
| Phase 1.26 portfolio audit test (`test_phase126_portfolio_audit.py`) | `1 passed, 0 failed` | Verified freeze, 11 components, 32-origin parity, contracts, scorecard, archive compat |
| `aegis-observational` Swift tests (WSL2) | `89 passed, 0 failed` (`10.185 s`) | Includes `SyntheticIntegratedResearchTests` |
| `aegis-telemetry` Swift tests (WSL2) | `3 passed, 0 failed` (`0.121 s`) | Consent/revocation/backfill invariants |
| Gate 1A (`ml_research.phase16.gate1a.execute_gate1a()`) | `overall_status: PASS` | Fresh verification |
| Production Trio isolation (`git diff main --name-only -- Trio/ LoopKit/ TrioTests/ .github/`) | Empty | Zero production files modified |
| Portfolio & contract audit runtime (`ml_research.phase126.portfolio_and_contract_audit`) | `10.626 s` | CPU-first restoration on 32 origins |

## 2. Expected Final Statuses (Section 22)

- **Existing glucose portfolio:** `RETAINED` | **Research candidates:** `FROZEN`
- **New glucose-model training / reliability fitting / recalibration / model promotion / production modifications:** `NONE`
- **Private frozen artifact verification:** `VERIFIED` (`verify_research_freeze(..., verify_epoch_tree=True)` passed, `41` files, pinned receipt `94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4`)
- **Previously skipped regressions:** `6/6 PASSED`
- **Personalized Python restoration parity:** `PASS` (`max_abs_diff <= 2.3e-5`, `0` mask mismatches on 32 origins)
- **Native compatibility audit:** `COMPLETE` (see [94_PHASE1_26_NATIVE_COMPATIBILITY_GAP_AUDIT.md](./94_PHASE1_26_NATIVE_COMPATIBILITY_GAP_AUDIT.md))
- **Personalized Apple-native inference:** `NOT_PERFORMED`
- **Physical-device verification:** `NOT_PERFORMED`
- **Live observational collection:** `NOT_AUTHORIZED`
- **Gate 1A:** `PASS` | **Gate 1C:** `PROSPECTIVE_VALIDATION_PENDING`
- **Real Trio complementarity:** `NOT_MEASURED` | **Treatment:** `PROHIBITED`

## 3. Specific Remaining Requirements for Subsequent macOS Research Track

1. **Trusted Local Apple Environment:** Approve an isolated macOS environment authorized to hold minimum frozen personalized artifacts locally (never cloud/Devin/CI).
2. **Feature & Normalization Parity:** Implement and verify the exact 44/72/125/132-feature tree builders, 19-channel Context-288 `IndexedSequenceBuilder` + `channel_stats` normalization, `target_center`/`target_scale` inverse transform, `parent_blend`, `0.5/0.5` ensemble, `offsets` + `floor`, and fitted Method C coefficients in Swift/Core ML against Python on identical vectors.
3. **Disconnected Physical-Device Review & Gate 1C:** Complete lock-state `FileProtectionType` readback, battery/thermal profiling on a dedicated disconnected test iPhone, and independent post-boundary prospective evaluation before any live observational study authorization.
