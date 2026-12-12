# Specification — Phase 1.36A: Portable Regression Closure

## Objective
Verify Phase 1.36's portable Glibc/Musl `lstat`/`flock` archive implementation on WSL2 (`ArchiveCacheResearchTests`, `SegmentedArchiveTests`, native ext4 vs Windows-mounted DrvFs), fix unsupported-platform disposition in `SyntheticShadowArchive.swift`, isolate and harden pure compute-unit numerical parity acceptance semantics (`ComputeUnitParityEvaluator`), restore `native_contract_phase128_v1.json` LF bytes, and close out portable regressions.

## Scope & Boundaries
- Zero new training, recalibration, reliability fitting, or model promotion.
- Zero production Trio edits (`Trio/`, `LoopKit/`, `TrioTests/`, `.github/`), zero Apple authentication or Duo simulator work.
