# Phase 1.27A — Artifact Manager Transactional Hardening Report

**Phase:** 1.27A (`aegis` branch, baseline `bc715e96e685383e52487572916a6855b04f2d2d`)  
**Assigned Environment:** Local Windows Work PC (`NVIDIA GeForce RTX 4060`, Python `3.12.12`, `restic 0.20.0`)

## 1. Hardening Summary

1. **Full-Inventory Backup Consistency & Explicit Acceptance (`status:accepted` / `status:rejected`):**
   - `backup_workspace()` hashes every selected file (size, `mtime_ns`, SHA-256), rejects temp sentinels, unsafe links, and credential files, tags the Restic snapshot `status:pending`, re-verifies the entire selected inventory after `restic backup`, and transitions to `status:accepted` only on exact match. Any mutation/addition/removal tags the snapshot `status:rejected` (preserved for audit, never auto-deleted) and fails closed.
2. **Deterministic Snapshot Selection:**
   - `restore_snapshot()` requires `--profile` when `--snapshot latest` is used (`AMBIGUOUS_LATEST_PROFILE` otherwise), filters strictly by `schema`, `profile`, `status:accepted`, and 64-hex `inventory_sha256`, and rejects unknown profiles or unaccepted snapshots.
3. **Transactional Staged Publication & Rollback:**
   - Staging verifies inventory digest, unsafe links, pinned freeze receipt, and registry/destination conflicts before touching destination. Final publication maintains a rollback journal and re-verifies installed inventory SHA-256, pinned freeze receipt (`verify_research_freeze(..., verify_epoch_tree=True)`), and evaluation registry SHA-256 post-publication, rolling back cleanly on any interruption.
4. **Windows Path, Junction, Credential & Disk-Space Hardening:**
   - Rejects POSIX symlinks, Windows junctions/reparse points (`FILE_ATTRIBUTE_REPARSE_POINT`), path traversal, source/staging/destination overlaps, and credential files inside backup scope.
   - Same-volume disk checks require `2.15x + 64 MiB` (staging + publication); cross-volume checks require `1.15x + 64 MiB` on each volume.
5. **Functional Local Config & Deduplicated Inventory:**
   - `load_local_config()` loads `aegis-research/config/aegis_backup.local.json` or `.aegis_backup.local.json` with precedence `CLI > local config > defaults`, rejecting unresolved `<...>` placeholders and plaintext passwords while keeping `--authorize-remote` CLI-explicit.
   - `collect_inventory()` deduplicates overlapping paths (`frozen_portfolio`: `14` required paths, `0` missing, `478` unique files, `116,995,204` B).

## 2. End-to-End Frozen Workspace Restoration (`1ad75230`)

- **Backup (`frozen_portfolio`):** `BACKUP_VERIFIED`, `acceptance_status: accepted`, `6.915 s` (`478` files).
- **Clean-checkout transactional restore:** `RESTORE_VERIFIED`, `5.582 s`, `post_publication_verified: true`.
- **Freeze & registry verification:** `freeze_verified: true`, `receipt_matches_pinned: true`, `epoch_tree_verified: true`, `evaluation_registry_sha256_match: true`.
- **Restored `portfolio_and_contract_audit.py`:** `PASS` (`rc=0`, `11.819 s`).

## 3. Final Dispositions (Section 15)

| Item | Status |
|---|---|
| Existing portfolio | `RETAINED` |
| New training / model promotion | `NONE` |
| Production changes | `NONE` |
| Targeted Phase 1.27 & 1.27A suite (`test_phase127_artifact_portability.py`) | `21 passed` (see validation summary) |
| Permanent off-machine backup | `PENDING_OWNER_DESTINATION` |
| Gate 1C | `PROSPECTIVE_VALIDATION_PENDING` |
| Treatment | `PROHIBITED` |
