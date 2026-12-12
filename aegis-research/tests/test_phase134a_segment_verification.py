"""Phase 1.34A: Python verification of the compact Swift-written segmented
archive fixture (tests/fixtures/segment_archive_v1). Synthetic data only."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from ml_research.phase121.shadow_archive import (
    iter_archive_generations,
    verify_segment_manifests,
    verify_segmented_archive,
)

FIXTURE = Path(__file__).parent / "fixtures" / "segment_archive_v1"


@pytest.fixture()
def archive(tmp_path: Path) -> Path:
    root = tmp_path / "archive"
    shutil.copytree(FIXTURE, root)
    (root / "expected_inventory.json").unlink()
    return root


@pytest.fixture()
def inventory() -> dict:
    return json.loads((FIXTURE / "expected_inventory.json").read_text())


def _segments(root: Path) -> list[Path]:
    return sorted(root.glob("segment_*.json"))


def _resign_segment(path: Path, mutate) -> None:
    obj = json.loads(path.read_text())
    mutate(obj)
    obj["generation_count"] = len(obj["generations"])
    body = {k: v for k, v in obj.items() if k != "segment_sha256"}
    obj["segment_sha256"] = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    path.write_text(json.dumps(obj, sort_keys=True))


def _write_generation(root: Path, record: dict) -> Path:
    name = str(uuid.uuid4())
    gen = root / name
    gen.mkdir()
    line = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    payload = line + b"\n"
    manifest = {
        "schema_version": "aegis_shadow_archive_v2",
        "snapshot_id": name,
        "record_count": 1,
        "record_digests": {
            record["record_id"]: hashlib.sha256(line).hexdigest()
        },
        "archive_sha256": hashlib.sha256(payload).hexdigest(),
        "healthkit_write_prohibited": True,
        "treatment_authority": False,
        "provenance_note": "self_generated_checksum_integrity_only",
    }
    (gen / "shadow_forecasts.jsonl").write_bytes(payload)
    (gen / "archive_manifest.json").write_bytes(
        json.dumps(manifest, sort_keys=True).encode()
    )
    return gen


def _record(root: Path, record_id: str) -> dict:
    for gen in iter_archive_generations(root):
        rec = json.loads((gen / "shadow_forecasts.jsonl").read_text())
        if rec["record_id"] == record_id:
            return rec
    raise KeyError(record_id)


def test_swift_written_fixture_verifies_with_inventory(archive, inventory):
    report = verify_segmented_archive(archive, inventory)
    assert report["status"] == "verified_against_independent_inventory"
    assert report["segment_count"] == 3
    assert report["generation_count"] == 7
    assert (
        verify_segmented_archive(archive)["status"]
        == "consistent_without_independent_inventory"
    )


def test_identical_replay_accepted(archive):
    ids = [
        json.loads((g / "shadow_forecasts.jsonl").read_text())["record_id"]
        for g in iter_archive_generations(archive)
    ]
    assert ids.count("swift-record-0") == 2
    verify_segment_manifests(archive)


def test_conflicting_duplicate_rejected(archive):
    rec = _record(archive, "swift-record-1")
    rec["bench_index"] = 999
    _write_generation(archive, rec)
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        verify_segment_manifests(archive)


@pytest.mark.parametrize("which", [0, 1])
def test_first_or_intermediate_segment_removal_rejected(archive, which):
    _segments(archive)[which].unlink()
    with pytest.raises(ValueError):
        verify_segment_manifests(archive)


def test_newest_segment_removal_needs_inventory(archive, inventory):
    _segments(archive)[-1].unlink()
    with pytest.raises(ValueError, match="incomplete"):
        verify_segment_manifests(archive, inventory)
    report = verify_segmented_archive(archive)
    assert report["status"] == "consistent_without_independent_inventory"
    assert report["segment_count"] == 2


def test_all_segments_removed(archive, inventory):
    for path in _segments(archive):
        path.unlink()
    with pytest.raises(ValueError, match="incomplete"):
        verify_segment_manifests(archive, inventory)
    assert (
        verify_segmented_archive(archive)["status"]
        == "unsegmented_history_unverified"
    )


def test_inconsistent_inventory_rejected(archive, inventory):
    wrong = dict(inventory, lastSegmentSHA256="0" * 64)
    with pytest.raises(ValueError, match="inconsistent"):
        verify_segment_manifests(archive, wrong)


def test_legacy_unsegmented_archive(tmp_path):
    root = tmp_path / "legacy"
    root.mkdir()
    for gen in iter_archive_generations(FIXTURE)[:2]:
        shutil.copytree(gen, root / gen.name)
    assert (
        verify_segmented_archive(root)["status"]
        == "unsegmented_history_unverified"
    )
    empty = {
        "segmentCount": 0,
        "lastSegmentSHA256": "",
        "sealedGenerationCount": 0,
    }
    assert (
        verify_segmented_archive(root, empty)["status"]
        == "verified_against_independent_inventory"
    )


def test_segment_size_bound(archive):
    with pytest.raises(ValueError, match="size out of bounds"):
        verify_segment_manifests(archive, max_segment_size=1)


def test_duplicate_membership_rejected(archive):
    first = json.loads(_segments(archive)[0].read_text())
    name, entry = next(iter(first["generations"].items()))
    _resign_segment(
        _segments(archive)[1],
        lambda obj: obj["generations"].update({name: entry}),
    )
    with pytest.raises(ValueError, match="Duplicate segment membership"):
        verify_segment_manifests(archive)


def test_unsafe_generation_path_rejected(archive):
    def mutate(obj):
        name, entry = obj["generations"].popitem()
        obj["generations"]["../" + name] = entry

    _resign_segment(_segments(archive)[-1], mutate)
    with pytest.raises(ValueError, match="Unsafe generation path"):
        verify_segment_manifests(archive)


def test_malformed_segment_filename_rejected(archive):
    shutil.copy(_segments(archive)[0], archive / "segment_1.json")
    with pytest.raises(ValueError, match="segment filename"):
        verify_segment_manifests(archive)


def test_symlinked_generation_rejected(archive, tmp_path):
    gen = iter_archive_generations(archive)[0]
    moved = tmp_path / "elsewhere"
    shutil.move(str(gen), moved)
    is_junction = False
    try:
        gen.symlink_to(moved, target_is_directory=True)
    except OSError as exc:
        if sys.platform == "win32" and getattr(exc, "winerror", None) == 1314:
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(gen), str(moved)],
                check=True,
                capture_output=True,
            )
            is_junction = True
        else:
            raise
    try:
        with pytest.raises(ValueError, match="link"):
            verify_segment_manifests(archive)
    finally:
        if is_junction and gen.exists():
            os.rmdir(gen)


def test_corrupted_generation_manifest_rejected(archive):
    gen = iter_archive_generations(archive)[0]
    manifest = gen / "archive_manifest.json"
    obj = json.loads(manifest.read_text())
    obj["archive_sha256"] = "0" * 64
    manifest.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        verify_segment_manifests(archive)


def test_resigned_constituent_contradicts_segment(archive):
    sealed = next(
        iter(json.loads(_segments(archive)[0].read_text())["generations"])
    )
    gen = archive / sealed
    rec = json.loads((gen / "shadow_forecasts.jsonl").read_text())
    rec["bench_index"] = 12345
    shutil.rmtree(gen)
    new = _write_generation(archive, rec)
    new.rename(gen)
    manifest = json.loads((gen / "archive_manifest.json").read_text())
    manifest["snapshot_id"] = sealed
    (gen / "archive_manifest.json").write_text(
        json.dumps(manifest, sort_keys=True)
    )
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_segment_manifests(archive)
