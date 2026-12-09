"""Exact provenance checks for every cache and resume consumer.

A consumer names the full expected contract and opens that one cache
key. A partial field match is not a hit, and two matches are an error.
Checksum failure is corruption. A missing key is a stale contract.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.manifest import sha256_file
from ml_research.phase17.provenance_cache import (
    PROVENANCE_FIELDS,
    ProvenanceRecord,
    _atomic_bytes,
    hash_ordered_origins,
)
from ml_research.privacy import assert_private_output_path

_QUERY_FIELDS: tuple[str, ...] = (*PROVENANCE_FIELDS, "artifact_role")


class AmbiguousCacheError(RuntimeError):
    """More than one artifact matches the requested contract."""


class CorruptArtifactError(RuntimeError):
    """The named artifact exists but its bytes or manifest do not."""


class IncompleteProvenanceError(RuntimeError):
    """The caller did not supply the full expected contract."""


class StaleCacheError(RuntimeError):
    """No artifact matches this contract. A subset match is not reused."""


class CheckpointMismatch(RuntimeError):
    """A resumed checkpoint failed its weight or configuration check."""


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    )


def study_identity(
    *,
    data_fingerprint: str,
    objective: str,
    search_space: dict[str, Any],
    family: str,
    extra: dict[str, Any] | None = None,
) -> str:
    """Identity of one Optuna experiment. Times stay out of the payload."""
    body = {
        "data_fingerprint": data_fingerprint,
        "objective": objective,
        "search_space": search_space,
        "family": family,
        "extra": extra or {},
    }
    return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()


def open_versioned_study(
    optuna_module: Any,
    *,
    storage: str,
    family: str,
    identity: str,
    direction: str,
    sampler: Any,
    pruner: Any,
) -> Any:
    """Open a study sealed to ``identity``.

    A previous study whose data, objective, or search space differs is
    not loaded. Trials without a seal are not reused either.
    """
    name = f"aegis_{family}_{identity[:24]}"
    study = optuna_module.create_study(
        study_name=name,
        storage=storage,
        load_if_exists=True,
        direction=direction,
        sampler=sampler,
        pruner=pruner,
    )
    sealed = study.user_attrs.get("aegis_study_identity")
    if sealed is None:
        if len(study.trials) > 0:
            raise StaleCacheError(
                "Refusing Optuna trials that have no experiment identity."
            )
        study.set_user_attr("aegis_study_identity", identity)
        return study
    if sealed != identity:
        raise StaleCacheError(
            "Refusing Optuna trials from a different experiment identity."
        )
    return study


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CorruptArtifactError(
            f"Cache manifest is unreadable: {path.name}"
        ) from exc
    if not isinstance(parsed, dict):
        raise CorruptArtifactError(
            f"Cache manifest is not an object: {path.name}"
        )
    return parsed


def _require_complete(query: dict[str, Any]) -> None:
    missing = [name for name in _QUERY_FIELDS if name not in query]
    if missing:
        raise IncompleteProvenanceError(
            "Cache lookup requires the full provenance contract, missing "
            + ", ".join(missing)
        )


def _fields_equal(manifest: dict[str, Any], expected: dict[str, Any]) -> bool:
    for name in _QUERY_FIELDS:
        if manifest.get(name) != expected[name]:
            return False
    return True


def load_exact_array(
    cache_dir: str | Path,
    record: ProvenanceRecord,
    *,
    required: bool = False,
) -> np.ndarray | None:
    """Load one array addressed by the full provenance key.

    The directory is not scanned. A checksum or field mismatch raises.
    A missing key raises only when ``required`` is set.
    """
    directory = Path(cache_dir)
    key = record.cache_key()
    array_path = directory / f"{key}.npy"
    manifest_path = directory / f"{key}.manifest.json"
    present = array_path.exists() or manifest_path.exists()
    if not present:
        if required:
            raise StaleCacheError(
                "No cache entry matches the expected provenance contract."
            )
        return None
    if not array_path.exists() or not manifest_path.exists():
        raise CorruptArtifactError(
            "Cache entry is missing its array or its manifest."
        )
    manifest = _read_manifest(manifest_path)
    if manifest.get("cache_key") != key:
        raise CorruptArtifactError("Cache key does not match the manifest.")
    if not _fields_equal(manifest, record.as_dict()):
        raise CorruptArtifactError(
            "Manifest provenance does not match the expected contract."
        )
    digest = manifest.get("content_sha256")
    if not isinstance(digest, str) or sha256_file(array_path) != digest:
        raise CorruptArtifactError(
            "Cache array checksum does not match the manifest."
        )
    return np.load(array_path)


def reject_partial_or_ambiguous(
    cache_dir: str | Path, query: dict[str, Any]
) -> dict[str, Any]:
    """Find one manifest only when every contract field was supplied.

    This is the replacement for globbing manifests and keeping the first
    subset match. Incomplete queries raise. Two full matches raise.
    """
    _require_complete(query)
    directory = Path(cache_dir)
    hits: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(directory.glob("*.manifest.json")):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CorruptArtifactError(
                f"Unreadable manifest during contract check: {path.name}"
            ) from exc
        if isinstance(manifest, dict) and _fields_equal(manifest, query):
            hits.append((path, manifest))
    if len(hits) > 1:
        raise AmbiguousCacheError(
            f"{len(hits)} cache manifests match the same contract."
        )
    if not hits:
        raise StaleCacheError(
            "No cache manifest matches the full provenance contract."
        )
    path, manifest = hits[0]
    key = manifest.get("cache_key")
    if not isinstance(key, str):
        raise CorruptArtifactError("Matched manifest has no cache key.")
    array_path = directory / f"{key}.npy"
    digest = manifest.get("content_sha256")
    if (
        not array_path.exists()
        or not isinstance(digest, str)
        or sha256_file(array_path) != digest
    ):
        raise CorruptArtifactError(
            "Matched cache array failed checksum validation."
        )
    return manifest


def hash_lightgbm_directory(directory: str | Path) -> str:
    """Hash saved LightGBM blobs the way the trajectory cache key does.

    Step files are ordered by step. A missing step is the ``none`` token
    used when a horizon model was not fit. One text file is hashed whole.
    """
    folder = Path(directory)
    files = sorted(path for path in folder.glob("*.txt") if path.is_file())
    if not files:
        raise FileNotFoundError(f"No LightGBM artifact in {folder.name}")
    hasher = hashlib.sha256()
    stepped = [path for path in files if "_step_" in path.name]
    if stepped:
        by_step: dict[int, Path] = {}
        for path in stepped:
            by_step[int(path.stem.split("_step_")[1])] = path
        for step in range(48):
            path = by_step.get(step)
            hasher.update(path.read_bytes() if path is not None else b"none")
        return hasher.hexdigest()
    if len(files) != 1:
        raise RuntimeError(f"Expected one model file in {folder.name}")
    hasher.update(files[0].read_bytes())
    return hasher.hexdigest()


def hash_weight_matrix(weights: np.ndarray) -> str:
    """SHA-256 of a C-contiguous float64 weight matrix."""
    array = np.ascontiguousarray(np.asarray(weights, dtype=np.float64))
    return hashlib.sha256(array.tobytes()).hexdigest()


def hash_checkpoint_files(directory: str | Path) -> str:
    """Hash the Chronos checkpoint files named by the Wave 2A saver."""
    names = {
        "model.safetensors",
        "adapter_model.safetensors",
        "config.json",
        "adapter_config.json",
    }
    folder = Path(directory)
    files = sorted(
        item
        for item in folder.rglob("*")
        if item.is_file() and item.name in names
    )
    if not files:
        raise FileNotFoundError(f"No checkpoint files in {folder.name}")
    hasher = hashlib.sha256()
    for item in files:
        hasher.update(item.name.encode("utf-8"))
        hasher.update(item.read_bytes())
    return hasher.hexdigest()


def hash_torch_state(state: dict[str, Any]) -> str:
    """Same weight digest Wave 2B stores on ``record.json``."""
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(str(key).encode("utf-8"))
        shape = np.asarray(tensor.shape, dtype=np.int64)
        digest.update(np.ascontiguousarray(shape).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class CheckpointExpectation:
    """Training identity required before a saved run may resume."""

    wave_version: str
    contract: str
    objective: str
    target_mode: str
    normalization: str
    spec: dict[str, Any]
    train: dict[str, Any]
    source_data_fingerprint: str | None = None

    def mismatches(self, record: dict[str, Any]) -> list[str]:
        """Names of identity fields that do not match ``record``."""
        problems: list[str] = []
        pairs = (
            ("wave_version", self.wave_version),
            ("contract", self.contract),
            ("objective", self.objective),
            ("target_mode", self.target_mode),
            ("normalization", self.normalization),
        )
        for name, expected in pairs:
            if record.get(name) != expected:
                problems.append(name)
        if record.get("spec") != self.spec:
            problems.append("spec")
        if record.get("train") != self.train:
            problems.append("train")
        recorded = record.get("source_data_fingerprint")
        if self.source_data_fingerprint is not None:
            if recorded != self.source_data_fingerprint:
                problems.append("source_data_fingerprint")
        return problems


def resume_checkpoint(
    root: str | Path,
    relative: str,
    expected: CheckpointExpectation,
    *,
    loader: Any,
) -> dict[str, Any] | None:
    """Return a saved run only when weights and configuration match.

    A missing directory is a miss. A hash mismatch is corruption and
    raises. A different experiment configuration is not resumed.
    """
    dest = Path(root) / relative
    record_path = dest / "record.json"
    weight_path = dest / "model.pt"
    if not record_path.exists() or not weight_path.exists():
        return None
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CorruptArtifactError(
            "Checkpoint record is unreadable."
        ) from exc
    if not isinstance(record, dict):
        raise CorruptArtifactError("Checkpoint record is not an object.")
    if record.get("status") != "ok" or record.get("weight_sha256") is None:
        return None
    try:
        blob = loader(weight_path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError) as exc:
        raise CorruptArtifactError(
            "Checkpoint weights could not be read."
        ) from exc
    state = blob.get("state_dict") if isinstance(blob, dict) else None
    if not isinstance(state, dict):
        raise CorruptArtifactError("Checkpoint is missing state_dict.")
    actual = hash_torch_state(state)
    if actual != record.get("weight_sha256"):
        raise CorruptArtifactError(
            "Checkpoint weights do not match the recorded hash."
        )
    problems = expected.mismatches(record)
    if problems:
        raise CheckpointMismatch(
            "Refusing to resume a checkpoint whose configuration changed: "
            + ", ".join(problems)
        )
    return record


def _seal_paths(dest: Path, key: str) -> tuple[Path, Path]:
    return dest / f"{key}.manifest.json", dest / f"{key}.origins.npy"


def seal_historical_incumbent(
    dest_dir: str | Path,
    source_file: str | Path,
    record: ProvenanceRecord,
    origins: np.ndarray,
) -> str:
    """Record provenance for an existing file without rewriting it.

    The source bytes stay where they are. The seal lives in ``dest_dir``
    and stores the checksum, the contract, and the origin vector.
    """
    source = Path(source_file)
    if not source.is_file():
        raise FileNotFoundError(source.name)
    vector = np.ascontiguousarray(np.asarray(origins, dtype=np.int64))
    if hash_ordered_origins(vector) != record.ordered_origins_sha256:
        raise CheckpointMismatch(
            "Historical origins do not match the declared fingerprint."
        )
    if int(vector.shape[0]) != int(record.ordered_origins_count):
        raise CheckpointMismatch(
            "Historical origin count does not match the declared contract."
        )
    dest = assert_private_output_path(Path(dest_dir))
    dest.mkdir(parents=True, exist_ok=True)
    key = record.cache_key()
    checksum = sha256_file(source)
    for path in sorted(dest.glob("*.manifest.json")):
        current = _read_manifest(path)
        if current.get("content_sha256") != checksum:
            continue
        if _fields_equal(current, record.as_dict()) and current.get(
            "cache_key"
        ) == key:
            return key
        raise AmbiguousCacheError(
            "Historical file is sealed to more than one contract."
        )
    manifest_path, origin_path = _seal_paths(dest, key)
    manifest = record.as_dict()
    manifest.update(
        {
            "cache_key": key,
            "content_sha256": checksum,
            "source_name": source.name,
            "immutable": True,
        }
    )
    _atomic_bytes(origin_path, _npy_bytes(vector))
    _atomic_bytes(
        manifest_path, json.dumps(manifest, sort_keys=True).encode("utf-8")
    )
    return key


def _npy_bytes(values: np.ndarray) -> bytes:
    import io

    buffer = io.BytesIO()
    np.save(buffer, np.asarray(values), allow_pickle=False)
    return buffer.getvalue()


def load_sealed_history(
    dest_dir: str | Path,
    source_file: str | Path,
    record: ProvenanceRecord,
) -> tuple[np.ndarray, np.ndarray]:
    """Reload a sealed incumbent and its origin vector.

    The source file is hashed again. A changed byte is corruption.
    The lookup key is the full contract, not a subset of its fields.
    """
    source = Path(source_file)
    dest = Path(dest_dir)
    key = record.cache_key()
    manifest_path, origin_path = _seal_paths(dest, key)
    if not manifest_path.exists() or not origin_path.exists():
        raise StaleCacheError(
            "Historical incumbent has no seal for this contract."
        )
    manifest = _read_manifest(manifest_path)
    if not _fields_equal(manifest, record.as_dict()):
        raise CorruptArtifactError(
            "Historical seal provenance does not match the request."
        )
    if not source.is_file() or sha256_file(source) != manifest.get(
        "content_sha256"
    ):
        raise CorruptArtifactError(
            "Historical incumbent bytes do not match the seal."
        )
    origins = np.load(origin_path)
    return origins, manifest


def align_origins(
    source_origins: np.ndarray,
    values: np.ndarray,
    query: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Place ``values`` onto ``query`` by exact origin identity."""
    if len(source_origins) != len(values):
        raise CheckpointMismatch(
            "Historical value rows do not match the sealed origins."
        )
    index = {int(origin): row for row, origin in enumerate(source_origins)}
    width = values.shape[1] if values.ndim == 2 else 1
    out = np.full((len(query), width), np.nan, dtype=np.float64)
    hits = 0
    flat = values if values.ndim == 2 else values.reshape(-1, 1)
    for row, origin in enumerate(query):
        found = index.get(int(origin))
        if found is None:
            continue
        out[row] = flat[found]
        hits += 1
    return out, hits
