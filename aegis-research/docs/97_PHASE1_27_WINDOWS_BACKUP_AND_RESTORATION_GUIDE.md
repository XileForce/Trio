# Phase 1.27 — Windows Backup & Restoration Guide

**Tool:** `uv run --directory aegis-research python -m ml_research.phase127.artifact_manager`  
**Config Template:** [aegis_backup.example.json](../config/aegis_backup.example.json)

> [!CAUTION]
> **Password Loss Warning:** Restic encrypts all repository metadata and data blocks with AES-256/Poly1305. Losing your repository password or `RESTIC_PASSWORD_FILE` permanently prevents restoration. Never commit passwords, `.restic-pass` files, or backup repositories to Git.

> [!NOTE]
> **Local Demo vs. Off-Machine Backup:** Phase 1.27 verified restoration using a local encrypted Restic test repository on the work PC. Permanent off-machine backup remains `PENDING_OWNER_DESTINATION` until you authorize and initialize an external drive, NAS, or approved remote repository.

## 1. Prerequisites on Windows

```powershell
winget install --id restic.restic -e --accept-source-agreements --accept-package-agreements
restic version
```

Create a local password file outside Git (e.g., `C:\Users\<user>\.aegis\restic.restic-pass`) containing your passphrase. Never pass passwords as CLI arguments.

## 2. Local Configuration & Precedence

Copy [aegis_backup.example.json](../config/aegis_backup.example.json) to a gitignored local file (`aegis-research/config/aegis_backup.local.json` or `.aegis_backup.local.json`) and replace all `<...>` placeholders with your local paths. Never store passwords in JSON config; point `password_file` to a separate `.restic-pass` file outside Git.

**Precedence order:** `1. Explicit CLI arguments` > `2. Approved local config` > `3. Safe defaults`. Remote destinations (`s3:`, `sftp:`, etc.) always require explicit `--authorize-remote` on the CLI.

## 3. Initialize & Back Up from Work PC

```powershell
# Inspect inventory & environment readiness
uv run --directory aegis-research python -m ml_research.phase127.artifact_manager --workspace .. doctor
uv run --directory aegis-research python -m ml_research.phase127.artifact_manager --workspace .. inventory

# Initialize repo & create first encrypted snapshot (using local config)
uv run --directory aegis-research python -m ml_research.phase127.artifact_manager --workspace .. backup --profile frozen_portfolio --init

# Concise subsequent incremental backup (uses local config)
uv run --directory aegis-research python -m ml_research.phase127.artifact_manager --workspace .. backup --profile complete_workspace
```

## 4. List & Verify Snapshots

```powershell
uv run --directory aegis-research python -m ml_research.phase127.artifact_manager --workspace .. list
uv run --directory aegis-research python -m ml_research.phase127.artifact_manager --workspace .. verify --read-data
```

## 5. Restore into a Clean Trio Checkout on Another Windows PC

```powershell
git clone --branch aegis https://github.com/XileForce/Trio.git C:\Github\Trio
cd C:\Github\Trio
uv sync --directory aegis-research

# Concise transactional verified restore (--profile is required when using --snapshot latest)
uv run --directory aegis-research python -m ml_research.phase127.artifact_manager `
  --repo D:\AegisBackup\restic_repo --password-file C:\Users\<user>\.aegis\restic.restic-pass `
  restore --snapshot latest --profile frozen_portfolio --target C:\Github\Trio

# Verify restored freeze + run frozen restoration audit
uv run --directory aegis-research python -m ml_research.phase127.artifact_manager --workspace . status
uv run --directory aegis-research python -m ml_research.phase126.portfolio_and_contract_audit
```

## 6. Troubleshooting

- **Python version mismatch (e.g., 3.13.9 vs 3.12.12):** Run `uv sync --directory aegis-research` so `uv` provisions Python `3.12.x` per `pyproject.toml`. Do not copy `.venv/` across machines.
- **Incompatible source revision:** Check out the matching `source_rev` commit shown by `list`, or pass `--allow-revision-mismatch` only after verifying compatibility.
- **Conflicting evaluation registry:** Restoration stops with `EVALUATION_REGISTRY_CONFLICT` if destination already holds a differing `evaluation_history_registry_private.json`. Back up or reconcile manually before retrying.
- **Insufficient disk space:** Free at least `1.15x` the snapshot logical size plus `64 MiB` (e.g., `~192 MiB` for `frozen_portfolio`, `~10.5 GiB` for `complete_workspace`).
