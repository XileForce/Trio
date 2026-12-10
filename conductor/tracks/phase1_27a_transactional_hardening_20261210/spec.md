# Specification — Phase 1.27A: Artifact Manager Transactional Hardening

## Objective
Apply bounded corrective hardening to `ml_research/phase127/artifact_manager.py`:
- Full-inventory pre/post-backup consistency checks with explicit `status:pending` -> `status:accepted` / `status:rejected` tagging (preserving rejected snapshots).
- Deterministic snapshot selection by profile, accepted status, schema, source revision, and inventory hash.
- Transactional staged publication with rollback journal on interruption or post-publication verification failure.
- Windows junction/reparse-point, path-overlap, and credential-exclusion hardening.
- Volume-aware disk-space accounting for staging + publication.
- Functional local configuration loading (`CLI > local config > defaults`) with schema, placeholder, and password-free validation.
- Deduplicated inventory accounting distinguishing required vs optional vs regenerable paths.
