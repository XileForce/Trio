# Phase 1.27 & 2X — Acceptance Report

**Phase:** 1.27 & 2X (`aegis` branch, baseline `863b30bfbafb3d5f243d468c8a6ef9fb5c2661ec`)  
**Assigned Environment:** Local Windows Work PC (`NVIDIA GeForce RTX 4060`, Python `3.12.12`, `restic 0.20.0`)

## 1. Performance & Storage Benchmarks (`frozen_portfolio`)

Measured against a local gitignored encrypted Restic repository (`aegis-research/data_local/phase127_restic_repo/`):

| Operation | Result | Wall Time | Physical Storage / Delta |
|---|---|---:|---:|
| Logical `frozen_portfolio` size (`478` files) | `111.58 MiB` (`116,995,204` B) | — | — |
| Initial encrypted backup (`55c801f9`) | `BACKUP_VERIFIED` | `4.326 s` | `60.18 MiB` (`63,108,403` B) |
| Unchanged incremental backup (`a89770c3`) | `BACKUP_VERIFIED` | `1.617 s` | `+798` B |
| Synthetic `+4 KiB` change incremental backup | `BACKUP_VERIFIED` (`1` new file) | `1.461 s` | `+3,377` B |
| Full repository `check --read-data` | `REPO_VERIFIED` (`2` snapshots) | `1.516 s` | — |
| Staging-first restore (`a89770c3`) | `RESTORE_VERIFIED` (`478` files) | `3.422 s` | Peak staging `111.58 MiB` |
| Restored `portfolio_and_contract_audit.py` (CPU) | `PASS` (`rc=0`) | `11.695 s` | — |

## 2. Isolated Second-Machine Scratch Restoration Verification

1. **Clean code-only clone:** `git clone --local --branch aegis --single-branch` confirmed zero private directories (`models_local`, `data_local`, `apple_health_export`, `glooko_export`) present prior to restore.
2. **Staged restore & freeze receipt:** `restore_snapshot` restored `478` files (`116,995,204` B) and verified `verify_research_freeze(..., verify_epoch_tree=True)` against pinned receipt `94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4`.
3. **Evaluation registry preservation:** Restored `evaluation_history_registry_private.json` SHA-256 matched the source workspace identically.
4. **Six private integration tests on restored workspace:** `6 passed, 445 deselected in 16.98s`.
5. **Bounded Phase 1.26 audit on restored workspace:** `bolus_addon_7_exact_order: true`, `cached_scope: scratch_reproducibility_replay`, `method_c_historical_parity: NO_HISTORICAL_REFERENCE_ARRAY_AVAILABLE`, `conflict_record_individually_valid: true`, `repeated_scenario_id_conflict_rejected: true`.

## 3. Mandatory Failure-Case Coverage (`tests/test_phase127_artifact_portability.py`)

All `14` tests passed (`12` mandatory failure cases + remote/quiescent guards + Phase 1.26 bounded audit assertions): incorrect password, missing snapshot, missing required artifact, corrupted pack content (`check --read-data`), interrupted restoration, incompatible source revision, conflicting destination files, conflicting evaluation registry, insufficient disk space, unsafe destination path (`..` / overlap), incomplete frozen portfolio, and invalid trusted receipt.

## 4. Final Dispositions (Section 26)

| Item | Status |
|---|---|
| Existing glucose portfolio | `RETAINED` |
| Research candidates | `FROZEN` |
| New glucose-model / reliability training / recalibration / promotion | `NONE` |
| Production changes (`Trio/`, `LoopKit/`, `TrioTests/`, `.github/`) | `NONE` |
| Encrypted backup implementation (`restic 0.20.0`) | `VERIFIED_LOCAL` |
| Incremental backup verification | `VERIFIED_LOCAL` (`+798` B unchanged, `+3,377` B on `+4 KiB` change) |
| Clean-workspace restoration | `VERIFIED_LOCAL` (`478` files, `6/6` private regressions passed) |
| Original frozen artifacts | `VERIFIED` (`94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4`) |
| Evaluation-history preservation | `VERIFIED` (SHA-256 identical; conflicts fail closed) |
| Permanent off-machine backup | `PENDING_OWNER_DESTINATION` |
| Personalized Apple-native inference & physical-device verification | `NOT_PERFORMED` |
| Live observational collection | `NOT_AUTHORIZED` |
| Gate 1A | `PASS` (freshly verified) |
| Gate 1C | `PROSPECTIVE_VALIDATION_PENDING` |
| Treatment | `PROHIBITED` |
