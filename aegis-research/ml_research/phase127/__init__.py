"""Phase 1.27 & 2X: Research artifact portability and restoration."""

from __future__ import annotations

from typing import Any

__all__ = [
    "ArtifactManagerError",
    "BACKUP_CONFIG_SCHEMA",
    "BACKUP_PROFILES",
    "SCHEMA_VERSION",
    "backup_workspace",
    "collect_inventory",
    "doctor_check",
    "list_snapshots",
    "load_local_config",
    "main",
    "restore_snapshot",
    "verify_repository",
    "workspace_status",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from ml_research.phase127 import artifact_manager

        return getattr(artifact_manager, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
