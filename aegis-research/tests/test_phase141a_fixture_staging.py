"""Disposable security tests for Phase 1.41A synthetic fixture staging."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = (
    Path(__file__).resolve().parents[2] / "aegis-observational/scripts"
)
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import stage_synthetic_fixtures as ssf  # noqa: E402


def test_rejects_unsafe_destinations(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]

    # 1. Arbitrary non-empty directory without ownership marker must be rejected
    nonempty = tmp_path / "nonempty_dir"
    nonempty.mkdir()
    sentinel = nonempty / "keep_me.txt"
    sentinel.write_text("important", encoding="utf-8")
    with pytest.raises(PermissionError):
        ssf.stage_fixtures(nonempty)
    assert sentinel.read_text(encoding="utf-8") == "important"

    # 2. Protected repository and private roots must be rejected
    for protected in (
        repo_root,
        repo_root / "aegis-research",
        repo_root / "aegis-research" / "models_local",
        repo_root / "aegis-research" / "data_local",
        repo_root / "aegis-research" / "data_local" / "nested_probe",
    ):
        with pytest.raises(PermissionError):
            ssf.stage_fixtures(protected)

    # 3. Symlink destination must be rejected
    target = tmp_path / "real_target"
    target.mkdir()
    link = tmp_path / "symlink_dest"
    link.symlink_to(target)
    with pytest.raises(PermissionError):
        ssf.stage_fixtures(link)


def test_interrupted_staging_preserves_existing_valid_fixtures(
    tmp_path: Path,
) -> None:
    dest = tmp_path / "owned_fixtures"
    dest.mkdir()
    marker = dest / ssf.OWNERSHIP_MARKER
    marker.write_text(
        json.dumps(
            {
                "schema": ssf.OWNERSHIP_SCHEMA,
                "owned_files": ["context.json"],
            }
        ),
        encoding="utf-8",
    )
    existing = dest / "context.json"
    existing.write_text('{"valid": true}', encoding="utf-8")

    with pytest.raises(RuntimeError, match="Simulated staging failure"):
        ssf.stage_fixtures(dest, simulate_failure_before_publish=True)

    # Existing fixtures must remain intact after failed staging
    assert existing.read_text(encoding="utf-8") == '{"valid": true}'
    assert marker.exists()


def test_refuses_overwrite_when_unrelated_file_added_to_owned_dir(
    tmp_path: Path,
) -> None:
    dest = tmp_path / "owned_with_extra"
    dest.mkdir()
    (dest / "context.json").write_text("{}", encoding="utf-8")
    (dest / ssf.OWNERSHIP_MARKER).write_text(
        json.dumps(
            {
                "schema": ssf.OWNERSHIP_SCHEMA,
                "owned_files": ["context.json"],
            }
        ),
        encoding="utf-8",
    )
    unrelated = dest / "unrelated_user_file.txt"
    unrelated.write_text("do not delete", encoding="utf-8")

    with pytest.raises(PermissionError, match="unowned file"):
        ssf.stage_fixtures(dest)
    assert unrelated.read_text(encoding="utf-8") == "do not delete"
