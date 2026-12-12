# Phase 1.35 & 2AF — Research Baseline Acceptance Report

**Phase:** 1.35 & 2AF (`aegis` branch, baseline `525c1b1581687532c25e9397aeed68c7ed1f7af2`)  
**Assigned Environment:** Local Windows Work PC (`NVIDIA GeForce RTX 4060`, Python `3.12.12`, `uv`, WSL2 `Swift 6.4.2`)

## 1. Windows Checkout & `.gitattributes` Integrity

- **`phase130_v2`:** `models.json` (`408e0a3777fabf76...`) and `preprocessing.json` (`9a4142fea59f6aee...`) match `structural_spec.json::fixtures` byte-for-byte on disk.
- **`graph_binding_v1`:** `contract.json` vs `contract.receipt` (`match: true`), `numerical_dependencies_v1.json` vs `numerical_dependencies_v1.receipt` (`match: true`), `0` CR bytes.
- **`segment_archive_v1`:** `18` files, `0` CR bytes.
- **Historical LF fixtures:** `6/7` clean LF on disk (`native_contract_phase128_v1.json` predated the Phase 1.32 `.gitattributes` addition on this working copy).

## 2. Regression Totals & Bounded Fixes

- **WSL2 Swift (`aegis-observational`):** `134 passed, 26 failed, 0 skipped` (`13.827 s` after adding `#if canImport(ObjectiveC)` `withAutoreleasePool` in `SegmentedArchiveBenchTests.swift`). All `26` failures (`ArchiveCacheResearchTests` `2`, `SegmentedArchiveTests` `24`) occur because `SyntheticShadowArchive.stamp(_:)` returns `nil` under `#else` on non-Darwin Linux (`Code=259`). Apple-only Core ML / simulator tests are excluded on WSL2.
- **WSL2 Swift (`aegis-telemetry`):** `3 passed, 0 failed` (`0.021 s`).
- **Complete Windows Python Suite (`pytest -rs`):** **`496 passed, 6 skipped, 0 failed`** (`397.80 s`). All Restic (`21`), WSL, private frozen artifact, private processed history, Chronos, and Optuna suites ran and passed. Exact `6` skips: `4` optional mobile export packages (`test_mobile_export_feasibility.py`), `1` optional ONNX export (`test_phase17_native_export.py`), `1` POSIX-shell Mac script (`test_phase123a_handoff_corrections.py`).
- **Phase 1.34A Cross-Language Archive Interoperability (`test_phase134a_segment_verification.py`):** **`16 passed, 0 failed`** (`0.62 s`), after adding Windows NTFS junction detection in `shadow_archive.py::_is_symlink_or_junction` and `mklink /J` fallback in `test_symlinked_generation_rejected`.
- **Gate 1A (`ml_research.phase16.gate1a`):** `PASS` (`57.535 s`).
- **Production Trio Isolation:** `git diff main --name-only -- Trio/ LoopKit/ TrioTests/ .github/` is empty.

## 3. Freeze, Restoration & Readiness

- **Pinned Freeze (`1.519 s`):** `verified: true`, `receipt_matches_pinned: true` (`94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4`), `41` bound files, `epoch_tree_verified: true`.
- **Bounded 32-Origin Restoration (`8.107 s`):** Extended `8/8` components passed parity (`max_abs_diff <= 2.265e-5`, `0` mask mismatches); `phase1_3` & `phase1_5` (`30m`/`60m`) produced `32/32` ordered quantiles (`lo <= pt <= hi`); Method C validated `1,536/1,536` ordered bounds (`NO_HISTORICAL_REFERENCE_ARRAY_AVAILABLE`).
- **Independent Evaluation Readiness (`2.098 s`):** `READY_AWAITING_NEW_OBSERVATIONS` (`freeze_verified: true`, `n_origins: 0`, registry preserved).

## 4. Archive Sealed-vs-Complete History Boundary & Consolidated Evidence

- **Sealed vs. Complete Archive Inventory:** `verify_segment_manifests(..., expected_inventory=...)` verifies sealed segment contiguity, chains, constituent digests, and global record identity (`segment_count`, `last_segment_sha256`, `sealed_count`). However, missing **unsealed** active generations cannot be detected from a sealed-segment-only `expected_inventory` without an independently retained active-generation inventory/watermark.
- **Consolidated Evidence References:** Architecture & historical accuracy (`docs/100`, `docs/102`, `docs/104`); candidate dispositions (`Arm B`/`Arm C` `FROZEN`); artifact portability (`docs/96`–`99`); native synthetic parity & performance (`PHASE130_NATIVE_ACCEPTANCE.md`, `PHASE132_NATIVE_ACCEPTANCE.md`, `PHASE134A_ACCEPTANCE.md`).

## 5. Remaining Blocker Matrix & Section 14 Final Statuses

| Item | Status |
|---|---|
| Forecasting portfolio | `RETAINED` |
| Candidates (`Arm B`, `Arm C`) | `FROZEN` |
| New training / recalibration / model promotion / production modifications | `NONE` |
| Gate 1A | `PASS` (freshly verified) |
| Gate 1C | `PROSPECTIVE_VALIDATION_PENDING` |
| Frozen Python restoration | `VERIFIED` (`32` origins, `8/8` extended + `4` short bundles) |
| Portable synthetic regression | `496 passed, 6 skipped` Python; `134/160` WSL observational (`stamp` Darwin-only); `3/3` WSL telemetry |
| Personalized native parity / physical-device validation / Neural Engine execution | `NOT_PERFORMED` / `NOT_MEASURED` |
| Independent safety review / native Trio complementarity | `NOT_PERFORMED` / `NOT_MEASURED` |
| Live observation | `NOT_AUTHORIZED` |
| Treatment | `PROHIBITED` |
