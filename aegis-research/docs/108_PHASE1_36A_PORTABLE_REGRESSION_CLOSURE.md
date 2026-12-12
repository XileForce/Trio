# Phase 1.36A — Portable Regression Closure Report

**Phase:** 1.36A (`aegis` branch, baseline `92ca1bfb494e6d96f69e2a4f406d85f386e8eb72`)  
**Assigned Environment:** Local Windows Work PC (`NVIDIA GeForce RTX 4060`, Python `3.12.12`, `uv`, WSL2 `Swift 6.4.2`)

## 1. Linux Compilation & Resolution of the 26 Previous WSL Failures

Phase 1.36's Glibc/Musl `lstat`/`flock` implementation in `SyntheticShadowArchive.swift` compiled cleanly on WSL2 (`Swift 6.4.2`) and resolved all `26` previously failing archive tests (`ArchiveCacheResearchTests`: `3/3` passed; `SegmentedArchiveTests`: `24/24` passed).

## 2. Filesystem & Locking Verification (ext4 vs. DrvFs)

- **Native WSL ext4 (`/tmp`):** `ArchiveCacheResearchTests` (`3/3`, `0.081 s`) and `SegmentedArchiveTests` (`24/24`, `1.038 s`) verified non-following `lstat`, regular-file/directory checks, inode/device identity, same-size `st_ctim` mutation detection, symlink rejection, `flock`, conflict detection, exact replay, restart reconstruction, and segment sealing.
- **Windows-Mounted DrvFs (`/mnt/c/...`):** `ArchiveCacheResearchTests` (`3/3`, `0.512 s`) and `SegmentedArchiveTests` (`24/24`) passed with slower metadata syscalls (~`4–5x` per-test wall time vs ext4). Note: DrvFs maps NTFS attributes onto POSIX `stat`; production/long-running Linux research archives should prefer native POSIX filesystems (`ext4`/`APFS`) over DrvFs.
- **Unsupported-Platform Disposition:** Updated `SyntheticShadowArchive.swift` to throw `ArchiveFilesystemError.unsupportedPlatform` explicitly when neither Darwin, Glibc, nor Musl is available, removing the misleading `// always fully re-verifies` fallback comment.

## 3. Archive Ordering Limitations

- **Darwin:** orders generation directories by birth time (`st_birthtimespec`), then name.
- **Linux:** orders by status-change time (`st_ctim`), then name. `st_ctim` is **not** an immutable publication timestamp (metadata updates or copies can shift `st_ctim`); however, sealed segment membership, chains, and global `record_id -> record_digest` conflict detection remain invariant.

## 4. Compute-Unit Numerical Acceptance Semantics

Added portable `ComputeUnitParityEvaluator` & `ComputeUnitParityAssessment` in `SyntheticComputeUnitComparison.swift` (outside `#if canImport(CoreML)`) and portable unit tests in `ComputeUnitComparisonTests.swift`:
- Enforces `fp32 <= 0.001` and `fp16 <= 0.05` (comparison-only); rejects unknown precision (`UNSUPPORTED_POLICY`), empty cases (`EMPTY_RESULT_SET`), length mismatches (`OUTPUT_SHAPE_MISMATCH`, no truncating `zip`), and nonfinite values (`NONFINITE_OUTPUT`).
- Distinguishes `REFERENCE_GENERATION_FAILED`, `INITIALIZATION_FAILED`, `PREDICTION_FAILED`, `NUMERICAL_PARITY_PASS`, and `NUMERICAL_PARITY_FAIL`, retaining `acceleratorAttribution: "ACCELERATOR_EXECUTION_NOT_MEASURED"` and CPU-only reference loading.

## 5. Windows Fixture Integrity & Final Regression Totals

- **Fixtures:** `phase130_v2` (`models.json` & `preprocessing.json` SHA-256 match), `graph_binding_v1` (`contract.receipt` & `numerical_dependencies_v1.receipt` match), `segment_archive_v1` (`0` CR bytes), and restored `native_contract_phase128_v1.json` (`0` CR bytes).
- **Complete WSL2 `aegis-observational` `swift test`:** **`161 passed, 0 failed, 0 skipped`** (`14.047 s`; Apple-only Core ML tests guarded by `#if canImport(CoreML)`).
- **Complete WSL2 `aegis-telemetry` `swift test`:** **`3 passed, 0 failed`** (`0.018 s`).
- **Targeted Python (`test_phase134a_segment_verification.py`):** **`16 passed, 0 failed`** (`1.10 s`).
- **Prior Phase 1.35 Python Baseline (preserved):** `496 passed, 6 skipped, 0 failed`; `Gate 1A: PASS`; pinned freeze `94afb3a3...` & 32-origin restoration verified.
- **Production Isolation:** `git diff main --name-only -- Trio/ LoopKit/ TrioTests/ .github/` is empty.

## 6. Remaining Blockers & Final Dispositions (Section 13)

- **Xcode 27.2:** `BLOCKED_BY_APPLE_AUTHENTICATION` | **Duo simulator:** `NOT_INSTALLED` | **Folded/unfolded verification:** `NOT_PERFORMED` | **Physical Neural Engine execution:** `NOT_MEASURED`
- **Portfolio:** `RETAINED` | **Candidates:** `FROZEN` | **Training / Recalibration / Production modifications:** `NONE`
- **Portable archive verification:** `VERIFIED` (`161/161` WSL observational, `3/3` WSL telemetry, `16/16` Python segment tests)
- **Personalized native parity / Physical-device validation / Independent safety review:** `NOT_PERFORMED`
- **Gate 1C:** `PROSPECTIVE_VALIDATION_PENDING` | **Live observation:** `NOT_AUTHORIZED` | **Treatment:** `PROHIBITED`
