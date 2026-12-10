# Specification — Phase 1.27 & 2X: Research Artifact Portability and Verified Workspace Restoration

## Objective
Eliminate single-machine dependency for private Aegis research artifacts by implementing a versioned, encrypted, incremental backup and staging-first restoration workflow using a supported stable Windows release of Restic, and verify clean-checkout restoration on the local Windows work PC (`RTX 4060`, Python `3.12.12`).

## Scope & Boundaries
- **Offline research only:** No new glucose/reliability training, no recalibration, no model promotion.
- **Strict isolation:** Zero edits to `Trio/`, `LoopKit/`, `TrioTests/`, `.github/`, `aegis-observational/`, or `aegis-telemetry/`. No Apple-native execution, no cloud uploads without explicit owner authorization, no merge into `main`.
- **Privacy:** Keep raw health exports, personalized weights, per-origin forecasts, precise personal timestamps, backup repositories, and credentials out of Git.
- **Profiles:** `frozen_portfolio`, `source_data`, `complete_workspace` (deduplicated via Restic).
- **Mandatory failure cases:** Incorrect password, missing snapshot, missing required artifact, corrupted backup content, interrupted restoration, incompatible source revision, conflicting destination files, conflicting evaluation registry, insufficient disk space, unsafe destination path, incomplete frozen portfolio, invalid trusted receipt.
