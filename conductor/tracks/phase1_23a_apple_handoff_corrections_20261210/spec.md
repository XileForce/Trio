# Specification — Phase 1.23A: Apple Validation Handoff Corrections

- **Repository / Branch:** `XileForce/Trio` / `aegis` (baseline `6e7defc7060fa3636ac377092d124619c03d6b12`)
- **Scope:** Bounded correctness patch. Zero new training, zero recalibration, zero model promotion, zero production Trio changes.
- **Items:**
  1. Strict `--mode evaluate-cached` integrity in `new_export_eval.py` (no fabricated origins/bg_now, verify `targets_48_manifest.json`, `intervals_48_sha256`, `method_c_sha256`, embedded prediction origins).
  2. Archive outcome eligibility in `shadow_archive.py` (`available_utc >= event_utc`, `"unverified_availability_absent"` when absent, separate `scored_prediction` / `n_scored_predictions`).
  3. Complete `SyntheticMethodCReliability` validation in `MethodCReliability.swift` (required dependency IDs, invalid coefficient rejection, finiteness checks, independent point preservation).
  4. Fail-closed `validate_macos_native.sh` (all 6 Mac/simulator/Core ML/harness checks, dynamic simulator UDID discovery, stale-report cleanup, `complete_validation_disposition`, exit `1` on incomplete/failed Mac run, exit `2` on non-Darwin host).
